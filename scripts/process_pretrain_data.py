#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================
 Minimind 0.5B - 预训练数据处理流水线
 参考 minimind-05b-plan.html 第四节「预训练方案」
============================================================
 六阶段清洗流程:
   1. 加载 parquet (Chinese Fineweb Edu v2)
   2. 语言过滤 (中文占比 ≥ 阈值)
   3. URL/启发式过滤 (长度、重复率、质量信号)
   4. 质量打分 (Qwen3.6-27B via vLLM, 0-5 分, 仅保留 ≥3)
   5. MinHash-LSH 去重
   6. 安全过滤 (敏感词)
   7. 输出 parquet (训练就绪)

用法:
  # 前置: 先启动教师模型服务
  bash serve_teacher.sh 2 8000

  # 全量处理
  python process_pretrain_data.py \
      --vllm-url http://localhost:8000/v1 \
      --input-dir /nfs-12/liujunyi/Minimind/data/pretrain_data/downloads \
      --output-dir /nfs-12/liujunyi/Minimind/data/pretrain_data/processed \
      --qwen-min-score 3

  # 小样本测试 (每文件最多取 500 条)
  python process_pretrain_data.py --max-per-file 500 --dry-run

  # 跳过 vLLM 打分 (仅做启发式 + 原始 score 过滤, 用于快速验证)
  python process_pretrain_data.py --skip-vllm-score

  # 指定 GPU 上不在本机的远程服务
  python process_pretrain_data.py --vllm-url http://wg-4-9:8000/v1
============================================================
"""

import argparse
import asyncio
import hashlib
import json
import os
import re
import sys
import time
import glob
from collections import Counter
from dataclasses import dataclass, field, asdict
from typing import Optional

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

try:
    import aiohttp
    _HAS_AIOHTTP = True
except ImportError:
    _HAS_AIOHTTP = False


# ============================================================
# 配置常量
# ============================================================

# 启发式过滤阈值
MIN_TEXT_LEN = 200          # 最短文本长度 (字符)
MAX_TEXT_LEN = 100_000      # 最长 (超长截断)
MIN_ZH_RATIO = 0.3          # 最少中文字符占比
MAX_REPEAT_RATIO = 0.5      # 重复行最大占比
MIN_QUALITY_SCORE = 0.65    # 原始 Chinese Fineweb Edu v2 score 预过滤阈值
MAX_QUALITY_SCORE = 1.05    # 异常高分剔除

# vLLM 打分参数
SCORE_TEXT_TRUNCATE = 2000  # 送入打分的文本截断长度 (字符), 控制成本
SCORE_MAX_TOKENS = 16       # 打分输出最大 token 数
SCORE_CONCURRENCY = 128     # 并发请求数
SCORE_RETRY = 3             # 失败重试
SCORE_TIMEOUT = 30           # 单请求超时 (秒)

# MinHash-LSH 去重参数
MINHASH_NUM_PERM = 128      # MinHash 置换数
MINHASH_SHINGLE_K = 5      # 字符 n-gram 大小
LSH_BANDS = 32              # LSH 带数 (需整除 num_perm)
LSH_ROWS = 4                # 每带行数 (bands × rows = num_perm)
DEDUP_THRESHOLD = 0.8       # Jaccard 相似度阈值

# 安全过滤敏感词 (基础版, 可扩展)
UNSAFE_KEYWORDS = [
    # 政治/暴力相关简例, 实际可加载更完整词表
    "色情", "裸体", "赌博网站", "六合彩", "代开发票", "代孕",
    "枪支弹药", "毒品交易", "黑客攻击", "诈骗电话",
]


# ============================================================
# Stage 1: 数据加载
# ============================================================

def list_parquet_files(input_dir: str) -> list:
    """列出所有 parquet 文件 (排除 .json/.lock 元数据)"""
    files = []
    for f in sorted(glob.glob(os.path.join(input_dir, "*"))):
        if f.endswith((".json", ".lock")):
            continue
        if os.path.isfile(f):
            files.append(f)
    return files


def load_parquet(path: str, max_rows: Optional[int] = None) -> pd.DataFrame:
    """加载单个 parquet 文件, 规范列名"""
    df = pd.read_parquet(path)
    # 规范列: text, score, source, __index__
    keep = [c for c in ["text", "score", "source", "__index__"] if c in df.columns]
    df = df[keep].copy()
    if max_rows is not None and len(df) > max_rows:
        df = df.head(max_rows)
    df["__origin_file"] = os.path.basename(path)
    return df


# ============================================================
# Stage 2: 语言过滤
# ============================================================

_ZH_RE = re.compile(r"[\u4e00-\u9fff]")
# 常见英文/数字/标点
_ALNUM_RE = re.compile(r"[a-zA-Z0-9]")


def chinese_ratio(text: str) -> float:
    """计算中文字符占比 (相对字母数字类)"""
    if not text:
        return 0.0
    zh = len(_ZH_RE.findall(text))
    alnum = len(_ALNUM_RE.findall(text))
    total = zh + alnum
    return zh / total if total > 0 else 0.0


def passes_language_filter(text: str, min_zh: float = MIN_ZH_RATIO) -> bool:
    """中文占比过滤"""
    if len(text) < MIN_TEXT_LEN:
        return False
    return chinese_ratio(text) >= min_zh


# ============================================================
# Stage 3: URL / 启发式过滤
# ============================================================

# URL 正则
_URL_RE = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)
# 纯数字/乱码行
_BAD_LINE_RE = re.compile(r"^[=\-_*#~`|+]{3,}$")
# 重复字符 (同一字符连续 ≥10)
_REPEAT_CHAR_RE = re.compile(r"(.)\1{9,}")
# 感叹号密度
_HIGH_EXCL_RE = re.compile(r"[!！]")


def heuristic_score(text: str) -> dict:
    """启发式质量信号检测, 返回各维度指标"""
    lines = [l for l in text.splitlines() if l.strip()]
    n_lines = max(len(lines), 1)

    # 重复行占比
    line_counts = Counter(lines)
    dup_lines = sum(c - 1 for c in line_counts.values() if c > 1)
    repeat_line_ratio = dup_lines / n_lines

    # URL 数量
    n_urls = len(_URL_RE.findall(text))

    # 重复字符行数
    bad_lines = sum(1 for l in lines if _BAD_LINE_RE.match(l) or _REPEAT_CHAR_RE.search(l))

    # 感叹号密度
    n_excl = len(_HIGH_EXCL_RE.findall(text))
    excl_ratio = n_excl / max(len(text), 1)

    # 平均行长
    avg_line_len = sum(len(l) for l in lines) / n_lines

    return {
        "repeat_line_ratio": repeat_line_ratio,
        "n_urls": n_urls,
        "bad_lines": bad_lines,
        "excl_ratio": excl_ratio,
        "avg_line_len": avg_line_len,
    }


def passes_heuristic(text: str, metrics: dict) -> bool:
    """启发式过滤综合判定"""
    if metrics["repeat_line_ratio"] > MAX_REPEAT_RATIO:
        return False
    if metrics["bad_lines"] > 5:
        return False
    if metrics["excl_ratio"] > 0.05:  # 感叹号过多 (营销/标题党)
        return False
    if metrics["avg_line_len"] < 20:  # 行过短, 多为列表/导航
        return False
    if len(text) > MAX_TEXT_LEN:
        return False
    return True


# ============================================================
# Stage 4: Qwen3.6-27B 质量打分 (via vLLM)
# ============================================================

SCORE_SYSTEM_PROMPT = (
    "你是一个数据质量评估专家，负责对中文网页文本的教育价值进行打分。"
    "评分标准：\n"
    "0分：毫无教育价值（广告、垃圾信息、纯导航、乱码）\n"
    "1分：教育价值极低（重复内容、浅层信息、无实质知识）\n"
    "2分：教育价值一般（简单资讯、基础信息，深度不足）\n"
    "3分：教育价值中等（有一定深度的知识、教程、科普内容）\n"
    "4分：教育价值较高（系统性知识、详细教程、学术分析）\n"
    "5分：教育价值极高（专业学术、高质量教程、深度分析）\n"
    "要求：只回复一个0到5的整数，不要回复任何其他内容。"
)

# 复用 system prompt, 前缀缓存生效
SCORE_USER_TEMPLATE = "文本：\n{text}\n\n请回复0-5的整数评分。"


def build_score_payload(text: str, model: str) -> dict:
    """构造 vLLM chat/completions 请求体"""
    truncated = text[:SCORE_TEXT_TRUNCATE]
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": SCORE_SYSTEM_PROMPT},
            {"role": "user", "content": SCORE_USER_TEMPLATE.format(text=truncated)},
        ],
        "max_tokens": SCORE_MAX_TOKENS,
        "temperature": 0.0,
        # Qwen3.6: 关闭 thinking 直接输出评分, 大幅加速
        "chat_template_kwargs": {"enable_thinking": False},
    }


_SCORE_NUM_RE = re.compile(r"[0-5]")


def parse_score(response_text: str) -> Optional[int]:
    """从模型回复中解析 0-5 整数评分"""
    if not response_text:
        return None
    # Qwen3.6 enable_thinking=False 后, 通常直接输出数字
    # 但仍可能有少量前缀如 "评分：" 或换行
    m = _SCORE_NUM_RE.search(response_text.strip())
    if m:
        return int(m.group())
    return None


async def _score_one_async(
    session: "aiohttp.ClientSession",
    url: str,
    payload: dict,
    semaphore: asyncio.Semaphore,
) -> Optional[int]:
    """单个文本打分请求 (带重试)"""
    for attempt in range(SCORE_RETRY):
        try:
            async with semaphore:
                async with session.post(
                    url, json=payload, timeout=aiohttp.ClientTimeout(total=SCORE_TIMEOUT)
                ) as resp:
                    if resp.status != 200:
                        await asyncio.sleep(1.0 * (attempt + 1))
                        continue
                    data = await resp.json()
                    text = data["choices"][0]["message"]["content"]
                    return parse_score(text)
        except (asyncio.TimeoutError, aiohttp.ClientError, KeyError, IndexError):
            await asyncio.sleep(1.0 * (attempt + 1))
    return None


async def batch_score_texts(
    texts: list,
    vllm_base: str,
    model: str,
    concurrency: int = SCORE_CONCURRENCY,
) -> list:
    """批量异步打分, 返回与 texts 等长的 Optional[int] 列表"""
    if not _HAS_AIOHTTP:
        raise ImportError("aiohttp 未安装, 请 `pip install aiohttp`")
    url = vllm_base.rstrip("/") + "/chat/completions"
    semaphore = asyncio.Semaphore(concurrency)
    headers = {"Content-Type": "application/json"}

    connector = aiohttp.TCPConnector(limit=concurrency * 2, limit_per_host=concurrency * 2)
    async with aiohttp.ClientSession(connector=connector, headers=headers) as session:
        # 用带进度条的 gather: 包装每个 task 更新进度条
        pbar = tqdm(total=len(texts), desc="Qwen打分")

        async def _wrap(i: int, text: str) -> Optional[int]:
            payload = build_score_payload(text, model)
            r = await _score_one_async(session, url, payload, semaphore)
            pbar.update(1)
            return r

        tasks = [_wrap(i, t) for i, t in enumerate(texts)]
        results = await asyncio.gather(*tasks, return_exceptions=False)
        pbar.close()
    return results


def batch_score_texts_sync(texts: list, vllm_base: str, model: str) -> list:
    """同步入口包装异步打分"""
    return asyncio.run(batch_score_texts(texts, vllm_base, model))


# ============================================================
# Stage 5: MinHash-LSH 去重
# ============================================================

def _hash_str(s: str, seed: int = 0) -> int:
    """稳定哈希 (FNV-1a 变体), 返回 64bit int"""
    h = 14695981039346656037 ^ seed
    for b in s.encode("utf-8"):
        h ^= b
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def _shingles(text: str, k: int = MINHASH_SHINGLE_K) -> list:
    """字符 k-gram shingles"""
    t = text.replace("\n", "").replace(" ", "")
    if len(t) < k:
        return [t] if t else []
    return [t[i:i + k] for i in range(len(t) - k + 1)]


def minhash_signature(text: str, num_perm: int = MINHASH_NUM_PERM) -> tuple:
    """计算文本的 MinHash 签名 (num_perm 个置换的最小哈希)"""
    sh = _shingles(text)
    if not sh:
        return tuple([0] * num_perm)
    # 每个置换用不同 seed
    sig = []
    for i in range(num_perm):
        min_h = min(_hash_str(s, seed=i * 2654435761) for s in sh)
        sig.append(min_h)
    return tuple(sig)


def lsh_bands(sig: tuple, bands: int = LSH_BANDS, rows: int = LSH_ROWS) -> list:
    """将签名切分为 bands 个带, 每带 rows 个值, 返回各带的哈希键"""
    keys = []
    for b in range(bands):
        chunk = sig[b * rows:(b + 1) * rows]
        keys.append(hash(chunk))
    return keys


def minhash_dedup(df: pd.DataFrame, threshold: float = DEDUP_THRESHOLD) -> pd.DataFrame:
    """
    MinHash-LSH 近似去重:
      1. 计算每条文档的 MinHash 签名
      2. LSH 分带, 相同带哈希 -> 候选对
      3. 候选对计算真实 Jaccard, 超阈值视为重复, 保留先出现者
    """
    print(f"[Stage5] MinHash-LSH 去重, 输入 {len(df)} 条, 阈值 {threshold}")
    n = len(df)
    if n == 0:
        return df

    sigs = []
    for text in tqdm(df["text"].tolist(), desc="MinHash签名"):
        sigs.append(minhash_signature(text))

    # 建带倒排索引
    band_buckets = [{} for _ in range(LSH_BANDS)]
    for idx, sig in enumerate(sigs):
        for b, key in enumerate(lsh_bands(sig)):
            band_buckets[b].setdefault(key, []).append(idx)

    # 收集候选对 (同一桶内任意两索引)
    candidate_pairs = set()
    for bucket in band_buckets:
        for members in bucket.values():
            if len(members) < 2:
                continue
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    a, c = members[i], members[j]
                    if a != c:
                        candidate_pairs.add((min(a, c), max(a, c)))

    # 计算候选对真实 Jaccard (基于签名近似)
    to_remove = set()
    checked = 0
    for a, c in tqdm(candidate_pairs, desc="候选比对"):
        if a in to_remove or c in to_remove:
            continue
        sa, sc = sigs[a], sigs[c]
        # 签名级 Jaccard: 相等位比例
        equal = sum(1 for x, y in zip(sa, sc) if x == y)
        jac = equal / len(sa)
        if jac >= threshold:
            to_remove.add(c)  # 保留靠前的 a
        checked += 1

    keep_mask = [i for i in range(n) if i not in to_remove]
    df_out = df.iloc[keep_mask].reset_index(drop=True)
    print(f"[Stage5] 去重完成: 删除 {len(to_remove)} 条重复, 保留 {len(df_out)} 条")
    return df_out


# ============================================================
# Stage 6: 安全过滤
# ============================================================

def passes_safety_filter(text: str) -> bool:
    """基础敏感词过滤 (O(n), 简单包含匹配)"""
    lower = text.lower()
    for kw in UNSAFE_KEYWORDS:
        if kw in lower:
            return False
    return True


# ============================================================
# 流水线主流程
# ============================================================

@dataclass
class PipelineStats:
    """各阶段统计"""
    total_input: int = 0
    after_lang: int = 0
    after_heuristic: int = 0
    after_pre_score: int = 0
    after_vllm_score: int = 0
    after_dedup: int = 0
    after_safety: int = 0


def run_pipeline(
    input_dir: str,
    output_dir: str,
    vllm_url: str,
    model_name: str,
    qwen_min_score: int = 3,
    pre_score_min: float = MIN_QUALITY_SCORE,
    pre_score_max: float = MAX_QUALITY_SCORE,
    dedup_threshold: float = DEDUP_THRESHOLD,
    skip_vllm_score: bool = False,
    max_per_file: Optional[int] = None,
    dry_run: bool = False,
    concurrency: int = SCORE_CONCURRENCY,
) -> PipelineStats:
    """运行完整流水线"""
    os.makedirs(output_dir, exist_ok=True)
    stats = PipelineStats()
    checkpoint_path = os.path.join(output_dir, "_checkpoint_stats.json")

    files = list_parquet_files(input_dir)
    if not files:
        print(f"[ERROR] 输入目录无 parquet: {input_dir}")
        return stats
    print(f"[Pipeline] 发现 {len(files)} 个 parquet 文件")

    all_dfs = []
    for fp in tqdm(files, desc="加载parquet"):
        try:
            df = load_parquet(fp, max_rows=max_per_file)
            all_dfs.append(df)
            stats.total_input += len(df)
        except Exception as e:
            print(f"[WARN] 读取失败 {fp}: {e}")
    if not all_dfs:
        print("[ERROR] 无可用数据")
        return stats
    df = pd.concat(all_dfs, ignore_index=True)
    del all_dfs
    print(f"[Stage1] 加载完成: {len(df)} 条 (来自 {len(files)} 文件)")

    # Stage 2: 语言过滤
    print(f"[Stage2] 语言过滤 (中文占比 ≥ {MIN_ZH_RATIO}, 长度 [{MIN_TEXT_LEN},{MAX_TEXT_LEN}])")
    lang_mask = df["text"].apply(passes_language_filter)
    df = df[lang_mask].reset_index(drop=True)
    stats.after_lang = len(df)
    print(f"[Stage2] 保留 {len(df)} 条")

    # Stage 3: 启发式过滤
    print("[Stage3] 启发式过滤 (重复行/URL/感叹号/行长)")
    metrics_list = df["text"].apply(heuristic_score).tolist()
    heur_pass = [passes_heuristic(t, m) for t, m in zip(df["text"], metrics_list)]
    df = df[heur_pass].reset_index(drop=True)
    stats.after_heuristic = len(df)
    print(f"[Stage3] 保留 {len(df)} 条")

    # 原始 score 预过滤 (减少 vLLM 调用量)
    if "score" in df.columns:
        pre_mask = (df["score"] >= pre_score_min) & (df["score"] <= pre_score_max)
        df = df[pre_mask].reset_index(drop=True)
        stats.after_pre_score = len(df)
        print(f"[Stage3.5] 原始 score 预过滤 [{pre_score_min},{pre_score_max}]: 保留 {len(df)} 条")

    if skip_vllm_score:
        print("[Stage4] 跳过 vLLM 打分 (--skip-vllm-score)")
        df["qwen_score"] = -1
        stats.after_vllm_score = len(df)
    else:
        # Stage 4: Qwen3.6-27B 质量打分
        print(f"[Stage4] Qwen3.6-27B 打分 ({vllm_url}, 并发 {concurrency})")
        texts = df["text"].tolist()
        scores = batch_score_texts_sync(texts, vllm_url, model_name)
        df["qwen_score"] = scores
        # 过滤: 有效评分且 ≥ 阈值 (注意 None 会变 NaN, 用 pd.notna)
        valid_mask = df["qwen_score"].notna()
        score_mask = valid_mask & (df["qwen_score"] >= qwen_min_score)
        n_valid = int(valid_mask.sum())
        n_none = int((~valid_mask).sum())
        df = df[score_mask].reset_index(drop=True)
        stats.after_vllm_score = len(df)
        print(f"[Stage4] 有效评分: {n_valid}, 无评分: {n_none}, ≥{qwen_min_score}: {len(df)}")

    if dry_run:
        print("[DryRun] 跳过去重/安全过滤/写出, 仅输出前 5 条样本:")
        print(df.head().to_string())
        return stats

    # Stage 5: MinHash-LSH 去重
    df = minhash_dedup(df, threshold=dedup_threshold)
    stats.after_dedup = len(df)

    # Stage 6: 安全过滤
    print("[Stage6] 安全过滤")
    safe_mask = df["text"].apply(passes_safety_filter)
    df = df[safe_mask].reset_index(drop=True)
    stats.after_safety = len(df)
    print(f"[Stage6] 保留 {len(df)} 条")

    # Stage 7: 输出
    out_path = os.path.join(output_dir, "pretrain_clean.parquet")
    # 规范最终列顺序
    final_cols = [c for c in ["text", "score", "qwen_score", "source", "__index__", "__origin_file"]
                  if c in df.columns]
    df[final_cols].to_parquet(out_path, index=False)
    print(f"[Stage7] 写出: {out_path} ({len(df)} 条)")

    # 写统计文件
    with open(checkpoint_path, "w") as f:
        json.dump(asdict(stats), f, indent=2, ensure_ascii=False)
    print(f"[Pipeline] 统计: {asdict(stats)}")
    return stats


# ============================================================
# CLI
# ============================================================

def get_model_name(vllm_base: str) -> str:
    """从 /v1/models 拉取已加载模型名"""
    import urllib.request
    try:
        with urllib.request.urlopen(vllm_base.rstrip("/") + "/models", timeout=5) as r:
            data = json.loads(r.read())
        if data.get("data"):
            return data["data"][0]["id"]
    except Exception as e:
        print(f"[WARN] 自动获取模型名失败: {e}")
    return "Qwen3.6-27B"


def main():
    parser = argparse.ArgumentParser(description="Minimind 预训练数据处理流水线")
    parser.add_argument("--input-dir", default="/nfs-12/liujunyi/Minimind/data/pretrain_data/downloads",
                        help="原始 parquet 输入目录")
    parser.add_argument("--output-dir", default="/nfs-12/liujunyi/Minimind/data/pretrain_data/processed",
                        help="清洗后输出目录")
    parser.add_argument("--vllm-url", default="http://localhost:8000/v1",
                        help="vLLM 服务 base URL")
    parser.add_argument("--model-name", default=None,
                        help="模型名 (默认自动从 /v1/models 获取)")
    parser.add_argument("--qwen-min-score", type=int, default=3,
                        help="Qwen3.6-27B 打分下限 (默认3, 仅保留≥3)")
    parser.add_argument("--pre-score-min", type=float, default=MIN_QUALITY_SCORE,
                        help="原始 Chinese Fineweb Edu v2 score 预过滤下限")
    parser.add_argument("--pre-score-max", type=float, default=MAX_QUALITY_SCORE)
    parser.add_argument("--dedup-threshold", type=float, default=DEDUP_THRESHOLD,
                        help="MinHash Jaccard 去重阈值")
    parser.add_argument("--skip-vllm-score", action="store_true",
                        help="跳过 vLLM 打分 (仅启发式+原始score)")
    parser.add_argument("--max-per-file", type=int, default=None,
                        help="每文件最多取 N 条 (测试用)")
    parser.add_argument("--dry-run", action="store_true",
                        help="只跑前 4 阶段到打分, 不写文件")
    parser.add_argument("--concurrency", type=int, default=SCORE_CONCURRENCY,
                        help="vLLM 打分并发数")
    parser.add_argument("--probe", action="store_true",
                        help="仅探测 vLLM 服务是否就绪后退出")
    args = parser.parse_args()

    # 自动获取模型名
    model_name = args.model_name or get_model_name(args.vllm_url)
    print(f"[Config] model_name = {model_name}")

    if args.probe:
        ok = probe_vllm(args.vllm_url, model_name)
        sys.exit(0 if ok else 1)

    run_pipeline(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        vllm_url=args.vllm_url,
        model_name=model_name,
        qwen_min_score=args.qwen_min_score,
        pre_score_min=args.pre_score_min,
        pre_score_max=args.pre_score_max,
        dedup_threshold=args.dedup_threshold,
        skip_vllm_score=args.skip_vllm_score,
        max_per_file=args.max_per_file,
        dry_run=args.dry_run,
        concurrency=args.concurrency,
    )


def probe_vllm(vllm_base: str, model_name: str) -> bool:
    """探测 vLLM 是否就绪并跑通一次打分"""
    print(f"[Probe] 测试 vLLM 服务: {vllm_base}")
    import urllib.request
    try:
        with urllib.request.urlopen(vllm_base.rstrip("/") + "/models", timeout=5) as r:
            print(f"  /models OK: {json.loads(r.read())['data'][0]['id']}")
    except Exception as e:
        print(f"  [FAIL] /models 不可达: {e}")
        return False

    # 跑一次打分
    test_text = "勾股定理是几何学中的基本定理之一，描述直角三角形三条边的关系：两直角边的平方和等于斜边的平方。"
    try:
        score = asyncio.run(batch_score_texts([test_text], vllm_base, model_name))[0]
        print(f"  打分测试: 文本(勾股定理) -> 分数 {score}")
        return score is not None
    except Exception as e:
        print(f"  [FAIL] 打分失败: {e}")
        return False


if __name__ == "__main__":
    main()
