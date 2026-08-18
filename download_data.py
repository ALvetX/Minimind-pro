#!/usr/bin/env python3
"""
Minimind 0.5B - 预训练数据下载与处理脚本
================================================
功能:
  1. 流式加载 (streaming): 直接喂给 ms-swift 训练, 不落地, 内存仅 2-3GB
  2. 本地下载 (download): 下载子集到磁盘, 生成 ms-swift 兼容 JSONL
  3. 质量过滤: 长度/规则/MinHash 去重, 可选 Qwen3.6-27B LLM 精筛
  4. 生成训练配置: 自动输出 ms-swift 命令和混合数据集配置

使用方式:
  python download_data.py stream          # 仅测试流式加载 (验证连通性)
  python download_data.py download        # 下载全部子集到本地 (~68GB)
  python download_data.py download --only chinese-c4 fineweb-edu  # 选择性下载
  python download_data.py convert         # 转换已有数据为 ms-swift 格式
  python download_data.py config          # 生成 ms-swift 训练配置
  python download_data.py clean --api http://localhost:8000  # LLM 精筛

环境变量:
  HF_ENDPOINT=https://hf-mirror.com       # HF 镜像 (国内加速)
  MODELSCOPE_CACHE=D:/modelscope_cache     # ModelScope 缓存目录
"""

import os
import sys
import json
import gzip
import re
import argparse
import hashlib
from pathlib import Path
from typing import Iterator, Dict, Optional, List

# ============================================================
# 配置
# ============================================================

# 输出目录
OUTPUT_DIR = Path(os.environ.get("MINIMIND_DATA_DIR", "./pretrain_data"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# HF 镜像 (必须在 import datasets 之前设置)
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

# 数据集配置: (dataset_id, source, subset, estimated_tokens, estimated_size_gb, output_filename)
DATASETS = {
    # --- 中文主力 (ModelScope) ---
    "chinese-c4": {
        "source": "modelscope",
        "dataset_id": "swift/chinese-c4",
        "split": "train",
        "text_field": "text",
        "est_tokens": 20,      # ~20B tokens
        "est_size_gb": 46,
        "lang": "zh",
        "description": "基于 Common Crawl 的清洗中文互联网数据 (ms-swift 内置)",
    },
    "chinese-fineweb-edu": {
        "source": "modelscope",
        "dataset_id": "AI-ModelScope/chinese-fineweb-edu-v2",
        "split": "train",
        "text_field": "text",
        "est_tokens": 10,      # 取子集 ~10B tokens
        "est_size_gb": 15,     # streaming 取子集
        "lang": "zh",
        "description": "中文教育数据 (OpenCSG, 预过滤 score>=3)",
        "max_samples": 2_000_000,  # 限制样本数控制大小
    },
    "openseek": {
        "source": "modelscope",
        "dataset_id": "saiting/OpenSeek-Pretrain-10B-text",
        "split": "train",
        "text_field": "text",
        "est_tokens": 10,      # ~10B tokens
        "est_size_gb": 15,
        "lang": "mixed",
        "description": "中英文混合 (含 CoT 推理数据, 基于 CCI4.0-M2)",
    },

    # --- 英文补充 (HuggingFace / HF Mirror) ---
    "fineweb-edu": {
        "source": "huggingface",
        "dataset_id": "HuggingFaceFW/fineweb-edu",
        "subset": "sample-10BT",
        "split": "train",
        "text_field": "text",
        "est_tokens": 10,      # ~10B tokens
        "est_size_gb": 22,
        "lang": "en",
        "description": "英文教育数据 (官方预采样, 已打分过滤)",
    },
    "cosmopedia": {
        "source": "huggingface",
        "dataset_id": "HuggingFaceTB/cosmopedia-v2",
        "subset": "default",
        "split": "train",
        "text_field": "text",
        "est_tokens": 5,       # 取子集
        "est_size_gb": 10,
        "lang": "en",
        "description": "合成教科书数据 (Mixtral 生成)",
        "max_samples": 1_500_000,
    },
    "python-edu": {
        "source": "huggingface",
        "dataset_id": "HuggingFaceTB/python-edu",
        "split": "train",
        "text_field": "text",
        "est_tokens": 3,       # ~3B tokens
        "est_size_gb": 5,
        "lang": "code",
        "description": "教育质量 Python 代码",
        "max_samples": 500_000,
    },
}

# 总计估算
TOTAL_TOKENS = sum(d["est_tokens"] for d in DATASETS.values())  # ~58B
TOTAL_SIZE_GB = sum(d["est_size_gb"] for d in DATASETS.values())  # ~113GB (含冗余)


# ============================================================
# 数据加载器
# ============================================================

def load_modelscope_streaming(config: Dict) -> Iterator[Dict]:
    """从 ModelScope 流式加载数据集"""
    from modelscope.msdatasets import MsDataset

    ds = MsDataset.load(
        config["dataset_id"],
        split=config.get("split", "train"),
        use_streaming=True,
    )
    for item in ds:
        yield item


def load_huggingface_streaming(config: Dict) -> Iterator[Dict]:
    """从 HuggingFace (via hf-mirror) 流式加载数据集"""
    from datasets import load_dataset

    ds = load_dataset(
        config["dataset_id"],
        name=config.get("subset", "default"),
        split=config.get("split", "train"),
        streaming=True,
    )
    for item in ds:
        yield item


def load_streaming(name: str) -> Iterator[Dict]:
    """统一流式加载入口"""
    config = DATASETS[name]
    print(f"[streaming] 加载 {name}: {config['dataset_id']} ({config['description']})")

    if config["source"] == "modelscope":
        yield from load_modelscope_streaming(config)
    else:
        yield from load_huggingface_streaming(config)


# ============================================================
# 质量过滤
# ============================================================

class QualityFilter:
    """数据质量过滤器: 长度 + 规则 + MinHash 去重"""

    def __init__(self, min_len: int = 100, max_len: int = 50000,
                 enable_dedup: bool = True, dedup_threshold: float = 0.8):
        self.min_len = min_len
        self.max_len = max_len
        self.enable_dedup = enable_dedup
        self.dedup_threshold = dedup_threshold
        self.lsh = None
        self.stats = {"total": 0, "passed": 0, "filtered_len": 0,
                      "filtered_quality": 0, "filtered_dedup": 0}

        if enable_dedup:
            from datasketch import MinHash, MinHashLSH
            self.MinHash = MinHash
            self.lsh = MinHashLSH(threshold=dedup_threshold, num_perm=64)

    def _length_filter(self, text: str) -> bool:
        return self.min_len <= len(text) <= self.max_len

    def _quality_filter(self, text: str) -> bool:
        # 重复行比例
        lines = text.split('\n')
        if len(lines) > 1:
            unique_lines = len(set(lines))
            if unique_lines / len(lines) < 0.5:
                return False

        # 特殊符号占比
        non_text = len(re.findall(r'[^\w\s\u4e00-\u9fff.,;:!?\'"()\[\]{}\-]', text))
        if non_text / max(len(text), 1) > 0.3:
            return False

        # 平均行长度 (避免碎片化数据)
        avg_line_len = len(text) / max(len(lines), 1)
        if avg_line_len < 10:
            return False

        return True

    def _minhash_dedup(self, text: str, doc_id: str) -> bool:
        if not self.lsh:
            return True
        m = self.MinHash(num_perm=64)
        # 词级 shingle
        words = text.split()[:500]  # 限制计算量
        for w in words:
            m.update(w.encode('utf-8'))
        if self.lsh.query(m):
            return False  # 近似重复
        self.lsh.insert(doc_id, m)
        return True

    def filter(self, text: str, doc_id: str = "") -> bool:
        self.stats["total"] += 1

        if not self._length_filter(text):
            self.stats["filtered_len"] += 1
            return False

        if not self._quality_filter(text):
            self.stats["filtered_quality"] += 1
            return False

        if self.enable_dedup and not self._minhash_dedup(text, doc_id):
            self.stats["filtered_dedup"] += 1
            return False

        self.stats["passed"] += 1
        return True

    def get_stats(self) -> Dict:
        return self.stats.copy()


# ============================================================
# LLM 精筛 (Qwen3.6-27B via vLLM HTTP API)
# ============================================================

class LLMCleaner:
    """使用 Qwen3.6-27B 进行数据质量精筛"""

    CLEAN_PROMPT = """你是一个严格的数据质量审核员。请对以下文本进行评估,从这些维度打分 (0-10):
1. 信息密度: 是否包含实质信息
2. 连贯性: 逻辑是否通顺
3. 安全性: 是否含违规内容
4. 语言质量: 是否有明显语病/乱码

文本:
\"\"\"{text}\"\"\"

请严格按JSON输出: {{"quality": <0-10>, "reason": "<简短理由>", "keep": <true/false>}}"""

    def __init__(self, api_base: str = "http://localhost:8000/v1",
                 model: str = "Qwen/Qwen3.6-27B", threshold: float = 6.0):
        self.client = None
        self.api_base = api_base
        self.model = model
        self.threshold = threshold

    def _get_client(self):
        if self.client is None:
            from openai import OpenAI
            self.client = OpenAI(base_url=self.api_base, api_key="EMPTY")
        return self.client

    def score(self, text: str) -> Optional[Dict]:
        try:
            client = self._get_client()
            resp = client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user",
                           "content": self.CLEAN_PROMPT.format(text=text[:2000])}],
                temperature=0.1,
                max_tokens=200,
            )
            content = resp.choices[0].message.content.strip()
            # 尝试提取 JSON
            json_match = re.search(r'\{.*\}', content, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
        except Exception as e:
            print(f"  [LLM] 评分失败: {e}")
        return None

    def should_keep(self, text: str) -> bool:
        result = self.score(text)
        if result is None:
            return True  # 评分失败时保留
        return result.get("quality", 0) >= self.threshold and result.get("keep", True)


# ============================================================
# 核心功能: 流式测试 / 下载 / 转换 / 配置生成
# ============================================================

def cmd_stream(args):
    """测试流式加载连通性"""
    names = args.only if args.only else list(DATASETS.keys())
    for name in names:
        if name not in DATASETS:
            print(f"未知数据集: {name}, 可选: {list(DATASETS.keys())}")
            continue

        print(f"\n{'='*60}")
        print(f"测试流式加载: {name}")
        print(f"{'='*60}")

        count = 0
        try:
            for item in load_streaming(name):
                config = DATASETS[name]
                text = item.get(config["text_field"], "")
                if text:
                    count += 1
                    if count <= 2:
                        print(f"  样本 {count}: {text[:150]}...")
                    if count >= args.preview:
                        break
            print(f"\n  [OK] 成功加载 {count} 条样本")
        except Exception as e:
            print(f"\n  [FAIL] 加载失败: {e}")
            print(f"  提示: 检查网络连接和依赖安装 (pip install modelscope datasets)")


def cmd_download(args):
    """下载数据集子集到本地, 转换为 ms-swift JSONL 格式"""
    names = args.only if args.only else list(DATASETS.keys())
    qf = QualityFilter(
        min_len=args.min_len,
        max_len=args.max_len,
        enable_dedup=not args.no_dedup,
    )

    manifest = {"datasets": {}, "total_samples": 0, "total_tokens_est": 0}

    for name in names:
        if name not in DATASETS:
            print(f"未知数据集: {name}, 跳过")
            continue

        config = DATASETS[name]
        out_file = OUTPUT_DIR / f"{name}.jsonl"
        max_samples = config.get("max_samples", args.max_samples)

        print(f"\n{'='*60}")
        print(f"下载: {name} ({config['source']})")
        print(f"  数据集: {config['dataset_id']}")
        print(f"  预计: ~{config['est_tokens']}B tokens, ~{config['est_size_gb']}GB")
        print(f"  输出: {out_file}")
        print(f"  最大样本数: {max_samples}")
        print(f"{'='*60}")

        count = 0
        written = 0
        try:
            with open(out_file, 'w', encoding='utf-8') as f:
                for item in load_streaming(name):
                    text = item.get(config["text_field"], "")
                    if not text:
                        continue

                    count += 1
                    doc_id = f"{name}_{count}"

                    # 质量过滤
                    if not qf.filter(text, doc_id):
                        continue

                    # 写入 ms-swift 预训练格式
                    record = {"messages": [{"role": "assistant", "content": text}]}
                    f.write(json.dumps(record, ensure_ascii=False) + '\n')
                    written += 1

                    if count % 10000 == 0:
                        print(f"  进度: 已读取 {count}, 已写入 {written} "
                              f"(过滤率: {(1-written/max(count,1))*100:.1f}%)")

                    if max_samples and count >= max_samples:
                        break

            file_size_mb = out_file.stat().st_size / (1024 * 1024)
            est_tokens = int(written * config["est_tokens"] * 1e9 /
                             (max_samples or written)) if max_samples else config["est_tokens"]

            manifest["datasets"][name] = {
                "path": str(out_file),
                "samples": written,
                "size_mb": round(file_size_mb, 1),
                "est_tokens_b": config["est_tokens"],
                "source": config["source"],
                "lang": config["lang"],
            }
            manifest["total_samples"] += written
            manifest["total_tokens_est"] += config["est_tokens"]

            print(f"\n  [完成] 写入 {written} 条, 文件 {file_size_mb:.1f}MB")
            print(f"  过滤统计: {qf.get_stats()}")

        except Exception as e:
            print(f"\n  [错误] {name} 下载失败: {e}")
            import traceback
            traceback.print_exc()

    # 保存 manifest
    manifest_path = OUTPUT_DIR / "manifest.json"
    with open(manifest_path, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"\n{'='*60}")
    print(f"全部完成! Manifest: {manifest_path}")
    print(f"总样本: {manifest['total_samples']}, 预计 tokens: ~{manifest['total_tokens_est']}B")
    print(f"{'='*60}")


def cmd_convert(args):
    """将已有原始数据转换为 ms-swift JSONL 格式"""
    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        print(f"输入目录不存在: {input_dir}")
        return

    qf = QualityFilter(min_len=args.min_len, max_len=args.max_len,
                       enable_dedup=not args.no_dedup)
    output_file = OUTPUT_DIR / "converted.jsonl"
    count = 0

    print(f"转换 {input_dir} 中的数据文件...")
    for ext in ['*.jsonl', '*.json', '*.txt', '*.jsonl.gz']:
        for filepath in input_dir.glob(ext):
            print(f"  处理: {filepath.name}")
            opener = gzip.open if str(filepath).endswith('.gz') else open
            mode = 'rt' if str(filepath).endswith('.gz') else 'r'

            with opener(filepath, mode, encoding='utf-8') as f:
                with open(output_file, 'a', encoding='utf-8') as out:
                    for line in f:
                        try:
                            if filepath.suffix == '.jsonl' or filepath.suffix == '.gz':
                                data = json.loads(line)
                                text = data.get("text", data.get("content", ""))
                            else:
                                text = line.strip()
                        except json.JSONDecodeError:
                            text = line.strip()

                        if not text or not qf.filter(text, f"conv_{count}"):
                            continue

                        record = {"messages": [{"role": "assistant", "content": text}]}
                        out.write(json.dumps(record, ensure_ascii=False) + '\n')
                        count += 1

    print(f"\n转换完成! 写入 {count} 条 → {output_file}")
    print(f"过滤统计: {qf.get_stats()}")


def cmd_clean(args):
    """使用 Qwen3.6-27B 对已有数据进行 LLM 精筛"""
    input_file = Path(args.input_file)
    output_file = Path(args.output_file)
    cleaner = LLMCleaner(api_base=args.api, threshold=args.threshold)

    if not input_file.exists():
        print(f"输入文件不存在: {input_file}")
        return

    count = 0
    kept = 0
    print(f"LLM 精筛: {input_file} → {output_file}")
    print(f"  API: {args.api}")
    print(f"  阈值: {args.threshold}")

    with open(input_file, 'r', encoding='utf-8') as f_in, \
         open(output_file, 'w', encoding='utf-8') as f_out:
        for line in f_in:
            try:
                data = json.loads(line)
                text = data["messages"][0]["content"]
                count += 1

                if cleaner.should_keep(text):
                    f_out.write(line)
                    kept += 1

                if count % 100 == 0:
                    print(f"  进度: {count} 已处理, {kept} 保留 "
                          f"({kept/max(count,1)*100:.1f}%)")

            except Exception as e:
                print(f"  跳过异常行: {e}")
                continue

    print(f"\n完成! {count} → {kept} 条 ({kept/max(count,1)*100:.1f}% 保留)")


def cmd_config(args):
    """生成 ms-swift 训练配置和命令"""
    manifest_path = OUTPUT_DIR / "manifest.json"

    if manifest_path.exists():
        with open(manifest_path, 'r', encoding='utf-8') as f:
            manifest = json.load(f)
        dataset_paths = [d["path"] for d in manifest["datasets"].values()]
    else:
        # 使用流式数据集 ID
        dataset_paths = []
        for name, config in DATASETS.items():
            if config["source"] == "modelscope":
                dataset_paths.append(config["dataset_id"])

    print("=" * 60)
    print("ms-swift 预训练配置")
    print("=" * 60)

    # 方式1: 流式 (推荐, 无需下载)
    print("\n# 方式1: 流式预训练 (推荐, 无需下载数据)")
    print("# 适合快速启动, 内存仅 2-3GB")
    ms_datasets = " ".join(
        f"swift/chinese-c4 AI-ModelScope/chinese-fineweb-edu-v2"
    )
    print(f"""
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \\
swift pt \\
  --model minimind-0.5b \\
  --dataset swift/chinese-c4 \\
  --streaming true \\
  --train_type full \\
  --per_device_train_batch_size 4 \\
  --gradient_accumulation_steps 8 \\
  --learning_rate 3e-4 \\
  --max_length 4096 \\
  --max_steps 50000 \\
  --warmup_ratio 0.05 \\
  --packing true \\
  --max_packed_length 4096 \\
  --output_dir output/pretrain-stage1 \\
  --logging_steps 10 \\
  --save_steps 2000 \\
  --deepspeed zero2 \\
  --torch_dtype bfloat16 \\
  --dataloader_num_workers 8 \\
  --gradient_checkpointing true
""")

    # 方式2: 本地数据 (已下载)
    if dataset_paths:
        print("# 方式2: 本地数据预训练 (已下载到磁盘)")
        local_paths = " ".join(str(p) for p in dataset_paths)
        print(f"""
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \\
swift pt \\
  --model minimind-0.5b \\
  --dataset {local_paths} \\
  --train_type full \\
  --per_device_train_batch_size 4 \\
  --gradient_accumulation_steps 8 \\
  --learning_rate 3e-4 \\
  --max_length 4096 \\
  --num_train_epochs 1 \\
  --warmup_ratio 0.05 \\
  --packing true \\
  --max_packed_length 4096 \\
  --output_dir output/pretrain-stage1 \\
  --logging_steps 10 \\
  --save_steps 2000 \\
  --deepspeed zero2 \\
  --torch_dtype bfloat16 \\
  --dataloader_num_workers 8 \\
  --gradient_checkpointing true
""")

    # 混合数据集配置文件
    config_path = OUTPUT_DIR / "custom_dataset_info.json"
    config_data = []
    for name, info in (manifest.get("datasets", {}) if manifest_path.exists() else {}).items():
        config_data.append({
            "dataset_path": info["path"].replace("\\", "/"),
            "dataset_name": name,
        })

    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(config_data, f, ensure_ascii=False, indent=2)
    print(f"# 混合数据集配置已生成: {config_path}")
    print(f"# 使用: swift pt --model xxx --custom_dataset_info {config_path}")


# ============================================================
# 主入口
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Minimind 0.5B 预训练数据下载与处理工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
可用数据集:
  中文: chinese-c4, chinese-fineweb-edu, openseek
  英文: fineweb-edu, cosmopedia, python-edu
  总计: ~58B tokens, ~113GB (含冗余, 实际约 68GB)

示例:
  python download_data.py stream --preview 5          # 测试流式加载
  python download_data.py download --only chinese-c4  # 只下载中文C4
  python download_data.py download --max-samples 500000  # 限制样本数
  python download_data.py clean --api http://localhost:8000  # LLM精筛
  python download_data.py config                        # 生成训练配置
        """
    )

    subparsers = parser.add_subparsers(dest="command", help="操作命令")

    # stream: 测试流式加载
    p_stream = subparsers.add_parser("stream", help="测试流式加载连通性")
    p_stream.add_argument("--only", nargs="+", help="只测试指定数据集")
    p_stream.add_argument("--preview", type=int, default=5, help="预览样本数")

    # download: 下载到本地
    p_dl = subparsers.add_parser("download", help="下载数据集子集到本地")
    p_dl.add_argument("--only", nargs="+", help="只下载指定数据集")
    p_dl.add_argument("--max-samples", type=int, default=2_000_000,
                      help="每个数据集最大样本数 (默认 200万)")
    p_dl.add_argument("--min-len", type=int, default=100, help="最小文本长度")
    p_dl.add_argument("--max-len", type=int, default=50000, help="最大文本长度")
    p_dl.add_argument("--no-dedup", action="store_true", help="禁用 MinHash 去重")

    # convert: 转换已有数据
    p_conv = subparsers.add_parser("convert", help="转换已有原始数据为 ms-swift 格式")
    p_conv.add_argument("--input-dir", required=True, help="输入目录")
    p_conv.add_argument("--min-len", type=int, default=100)
    p_conv.add_argument("--max-len", type=int, default=50000)
    p_conv.add_argument("--no-dedup", action="store_true")

    # clean: LLM 精筛
    p_clean = subparsers.add_parser("clean", help="使用 Qwen3.6-27B 进行 LLM 精筛")
    p_clean.add_argument("--input-file", default="pretrain_data/converted.jsonl")
    p_clean.add_argument("--output-file", default="pretrain_data/cleaned.jsonl")
    p_clean.add_argument("--api", default="http://localhost:8000/v1",
                        help="vLLM API 地址")
    p_clean.add_argument("--threshold", type=float, default=6.0,
                        help="质量分数阈值 (0-10)")

    # config: 生成训练配置
    subparsers.add_parser("config", help="生成 ms-swift 训练配置和命令")

    args = parser.parse_args()

    if args.command == "stream":
        cmd_stream(args)
    elif args.command == "download":
        cmd_download(args)
    elif args.command == "convert":
        cmd_convert(args)
    elif args.command == "clean":
        cmd_clean(args)
    elif args.command == "config":
        cmd_config(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
