# Minimind 0.8B MoE

> 融合 DeepSeek-V4 与 Kimi-K3 架构的稀疏 MoE 小型 Transformer 从零训练全流程项目
> **0.8B 总参数 / ~473M 激活参数 · thinking / non-thinking 双模式推理 · 对标 Qwen3.5-0.8B**

Minimind 0.8B MoE 是一个将大模型前沿架构技术（DeepSeek MLA + Kimi K3 KDA/AttnRes/LatentMoE）融合到 0.8B 小模型尺度的实验性项目，原生支持 thinking / non-thinking 双模式推理，在 8 卡 A100 上即可完成预训练、SFT、GRPO/MOPD 全流程，对标 Qwen3.5-0.8B 在相同 Benchmark 上双模式出分。

- **架构**: KDA + MLA + AttnRes + LatentMoE（3:1 KDA:MLA 混合，24 层，8 路由专家 Top-2 + 1 共享专家，半宽投影 d_latent=640）
- **训练**: ms-swift（预训练+SFT）+ verl（GRPO+MOPD）+ MuonClip 优化器
- **数据**: 96K 词表 · 220B tokens 语料
- **硬件**: 8× A100 80GB · 预训练约 19 小时墙钟

## 目录

- [架构设计](#架构设计)
- [项目结构](#项目结构)
- [环境配置](#环境配置)
- [安装步骤](#安装步骤)
- [数据准备](#数据准备)
- [预训练](#预训练)
- [双模式推理](#双模式推理)
- [验证与测试](#验证与测试)
- [评测方案](#评测方案)
- [架构变更文档](#架构变更文档)
- [路线图](#路线图)
- [关键参考](#关键参考)

## 架构设计

### 融合架构总览

模型融合 DeepSeek 与 Kimi K3 两条技术路线的核心组件：

- **KDA (Kimi Delta Attention)**: 线性注意力，chunkwise delta rule，固定循环状态矩阵，O(N) 复杂度。18 层
- **MLA (Multi-head Latent Attention)**: 门控、KV 潜在压缩，作为周期性全局注意力。6 层
- **LatentMoE**: 半宽投影稀疏 FFN（8 路由专家 Top-2 + 1 共享专家，d_latent=d_model/2）
- **Block Attention Residuals**: 跨块深度注意力，让浅层特征直达深层
- **NoPE**: 无显式位置编码（位置信息由 KDA 递归衰减提供）

KDA:MLA = 3:1 混合，每 4 层为一个宏循环（3 KDA + 1 MLA），共 24 层。

```
Token Embedding (96K · d=1280)
        │
   ┌────┴──────── 宏循环 × 6 (共24层) ────────┐
   │                                            │
   │   KDA 层 × 3 (20头×64, conv4)              │
   │        ↓                                   │
   │   MLA 层 × 1 (d_c=128, 全局检索)            │
   │        ↓                                   │
   │   LatentMoE FFN 层                          │
   │     ├ 共享专家 ×1 (通用知识)                │
   │     └ 路由专家 ×8 (Top-2, d_latent=640)     │
   │        ↓                                   │
   │   Block Attention Residuals (跨块深度注意力) │
   │                                            │
   └────────────────────────────────────────────┘
        │
   RMSNorm → LM Head (tied)
```

### 推荐模型配置

| 配置项 | 值 | 说明 |
|--------|------|------|
| d_model | 1,280 | 主干宽度（Embedding 扩容） |
| n_layers | 24 (18 KDA + 6 MLA) | 与 0.8B 同级模型一致 |
| KDA:MLA 比例 | 3:1 (每4层循环) | K3 官方验证比例 |
| n_heads / d_head | 20 / 64 | 随 d_model 扩容同步上调 |
| MLA d_c | 128 | 全局检索精度 |
| KDA conv_size | 4 | 短卷积核 |
| 位置编码 | NoPE (KDA衰减提供) | thinking 可开 allow_neg_eigval |
| FFN 类型 | LatentMoE: 8 路由专家 Top-2 + 1 共享 | 半宽投影 d_latent=640 |
| AttnRes 块数 | 3 (low_rank 16) | 跨块深度注意力 |
| 上下文长度 | 8,192（阶段2 可外推 32K） | thinking 模式推理链需要更长上下文 |
| vocab_size | 96,000 | 词表扩容 |
| **总参数量** | **~826M** | 与 Qwen3.5-0.8B 同级 |
| **每 token 激活参数** | **~473M (57%)** | 稀疏化收益 |

### LatentMoE 稳定性设计

- **路由 z-loss** (coeff=0.001): 抑制路由 logits 无界增长
- **路由温度退火** (1.2→0.6): 训练早期探索，后期收敛专家分工
- **Quantile Balancing** (每100步): 周期性校准 expert_bias 负载均衡
- **专家 dropout** (0.05): 训练态随机丢弃选中专家，提升鲁棒性
- **RMSNorm 聚合**: Top-k 专家输出经 RMSNorm 加权合并，避免幅值漂移
- **无辅助损失 bias 负载均衡**: 可学习 selection bias 调节 Top-k 选择（DeepSeek-V3 风格）

### 双模式推理

原生支持 thinking / non-thinking 两种推理模式（架构级差异）：

| 架构维度 | thinking 思考模式 | non-thinking 非思考模式 |
|----------|---------------------|----------------------------|
| 专家路由 | Top-2 + 共享专家 | Top-1 + 共享专家（省 1/3 算力） |
| 路由温度 | 0.6（低，更集中） | 1.0（高，快速选择） |
| KDA 记忆 | allow_neg_eigval=true（长程记忆全开） | allow_neg_eigval=false（递归更新更快） |
| 采样温度 | 0.6 | 1.0 |
| 特殊 token | `<think>` / `</think>` / `<answer>` | 无推理标记，直接输出 |

## 项目结构

```
Minimind/
├── model_08b/                          # 0.8B MoE 模型代码（v5.0 单线架构）
│   ├── __init__.py
│   ├── configuration_minimind.py      # MinimindConfig 配置类
│   ├── modeling_minimind.py           # 模型实现（KDA+MLA+AttnRes+LatentMoE）
│   ├── config.json                     # v5.0 架构配置
│   ├── tokenizer.json / vocab.json / merges.txt  # 96K BPE tokenizer
│   ├── tokenizer_config.json
│   └── ARCHITECTURE_CHANGES.md        # v4.0→v5.0 架构变更说明
│
├── scripts/
│   ├── run_pretrain_08b.sh             # 0.8B MoE 阶段1 预训练脚本
│   ├── run_pretrain_stage2.sh          # 阶段2 能力增强训练
│   ├── run_pretrain.sh                 # （历史 0.5B 脚本）
│   ├── serve_teacher.sh                # Qwen3.6-27B 教师模型 vLLM 部署
│   ├── verify_model.py                 # 模型架构验证脚本
│   ├── process_pretrain_data.py        # 预训练数据清洗流水线
│   └── ds_zero2_muonclip.json          # DeepSpeed ZeRO-2 + MuonClip 配置
│
├── download_data.py                    # 数据下载与处理统一工具
├── minimind-05b-plan/
│   └── minimind-05b-plan.html          # 项目方案书 v5.0（规范源）
│
├── requirements.txt                    # 训练环境依赖
└── requirements-infer.txt              # 教师模型推理环境依赖
```

## 环境配置

项目采用**双 conda 环境分离**架构，解决 vLLM 与 torch 版本冲突：

| 环境 | 用途 | 关键依赖 | torch 版本 |
|------|------|----------|------------|
| `minimind-train` | 预训练 / SFT / RL | ms-swift 4.2.3 + verl 0.8.0 + DeepSpeed 0.18.9 + FLA 0.5.2 | 2.8.0 |
| `minimind-infer` | Qwen3.6-27B 教师模型推理 | vLLM ≥ 0.19.0 | 自动解析（≥2.9） |

> **关键约束**: Qwen3.6-27B 采用 Qwen3Next 混合架构，要求 vLLM ≥ 0.19.0（需 torch ≥ 2.9），与训练环境冲突。因此教师模型通过独立 vLLM 服务以 HTTP API 形式提供，训练环境通过 `http://localhost:8000/v1/chat/completions` 调用。

## 安装步骤

### 环境 A: 训练环境

```bash
# Python 3.10 + torch 2.8.0 + CUDA 12.8
conda create -n minimind-train python=3.10 -y
conda activate minimind-train

pip install torch==2.8.0 torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cu128

pip install flash-attn==2.8.3.post1 --no-build-isolation
pip install -r requirements.txt
```

核心版本（ms-swift 官方兼容表验证）：

| 依赖 | 版本 | 说明 |
|------|------|------|
| transformers | 4.57.6 | 生态实测版 |
| flash-attn | 2.8.3.post1 | 需 `--no-build-isolation` |
| fla | 0.5.2 | KDA 线性注意力实现（`fla.ops.kda`） |
| ms-swift | 4.2.3 | 预训练 + SFT（内置 MuonClip 插件） |
| verl | 0.8.0 | 后训练: GRPO + MOPD |
| deepspeed | 0.18.9 | torch 2.8 轨道实测版（ZeRO-2 + EP） |

### 环境 B: 教师模型推理环境

```bash
conda create -n minimind-infer python=3.10 -y
conda activate minimind-infer
pip install -r requirements-infer.txt
```

### 硬件需求

- **8× A100 80GB**（共 640GB 显存）
  - 6 卡用于学生模型训练（预训练/SFT/RL）
  - 2 卡常驻 Qwen3.6-27B 教师模型（TP=2，~54GB）
- **磁盘**: ≥800GB（数据存储 + checkpoint）

显存估算（0.8B MoE, bf16, MuonClip 优化器）：

| 训练模式 | 模型状态 | 激活值 | 总显存 | 适用 GPU |
|----------|----------|--------|--------|----------|
| 全参数 (bf16) | 9.9 GB | ~6 GB | ~16 GB | 单卡 A100 80GB |
| ZeRO-1 / DP=8 | ~2 GB/卡 | ~1 GB | ~3 GB/卡 | 8卡 A100 |
| LoRA (bf16) | ~1.5 GB | ~3.5 GB | ~5 GB | RTX 3090 (24GB) |

## 数据准备

### 数据来源（220B tokens，两阶段课程学习）

| 数据集 | 来源 | Tokens | 阶段 |
|--------|------|--------|------|
| swift/chinese-c4 | ModelScope streaming | 45B | 1 |
| chinese-fineweb-edu-v2 | ModelScope | 35B | 1+2 |
| FineWeb-Edu (sample-100BT) | HF Mirror | 40B | 1 |
| OpenSeek-Pretrain-10B | ModelScope | 12B | 1 |
| Wikipedia zh+en | HF Mirror | 8B | 1+2 |
| 多语言语料 (mC4/CC100) | HF Mirror | 10B | 1 |
| python-edu + Stack-Edu | HF Mirror | 10B | 1 |
| cosmopedia-v2 | HF Mirror | 25B | 2 |
| 数学 (NuminaMath/OpenMath) | HF Mirror | 10B | 2 |
| CoT 推理（教师合成） | Qwen3.6-27B | 15B | 2 |
| 长上下文重采样 | 上述重采样 | 10B | 2 |

### 使用 download_data.py 统一工具

```bash
# 测试流式加载连通性
python download_data.py stream --preview 5

# 下载首选子集到本地（含三重过滤 + MinHash 去重）
python download_data.py download --only chinese-c4 fineweb-edu

# 生成 ms-swift 训练配置和命令
python download_data.py config

# 可选: Qwen3.6-27B LLM 精筛（需教师模型 vLLM 服务）
python download_data.py clean --api http://localhost:8000/v1 --threshold 6.0
```

三重过滤流程：长度过滤（100-50000 字符）→ 规则过滤（重复行/特殊符号）→ MinHash LSH 去重（阈值 0.8）。多语言子集额外执行 fastText 语言识别过滤。

### 使用 process_pretrain_data.py 高级清洗

```bash
# 前置: 先启动教师模型服务
bash scripts/serve_teacher.sh 2 8000

# 全量处理（六阶段: 加载→语言过滤→启发式→LLM 打分→MinHash→安全过滤）
python scripts/process_pretrain_data.py \
    --vllm-url http://localhost:8000/v1 \
    --input-dir /path/to/downloads \
    --output-dir /path/to/processed \
    --qwen-min-score 3

# 小样本测试
python scripts/process_pretrain_data.py --max-per-file 500 --dry-run
```

## 预训练

### 阶段 1: 基础语言能力（~160B tokens / ~40,000 steps）

```bash
bash scripts/run_pretrain_08b.sh
```

关键训练参数（v5.0）：

| 参数 | 值 | 说明 |
|------|------|------|
| seq_len | 4,096 | 阶段 1 |
| batch_size (tokens) | 4M (4×32×8×4096) | 平滑路由负载 |
| peak LR | 1.2e-4 | MoE 对 LR 敏感，较 Dense 0.8B 下调 20% |
| min LR | 1.2e-5 | cosine_with_min_lr |
| warmup ratio | 0.5% | 长训练周期 |
| 优化器 | MuonClip | Muon (hidden) + AuxAdam (embed/norm/bias), adam_lr=1.2e-4 |
| 并行策略 | DP=8（专家复制） | 阶段 2 转 EP=2 × DP=4 |
| 梯度检查点 | 开启 | 激活值显存降至 √n |
| 专家路由策略 | z-loss=0.001 + 温度退火(1.2→0.6) + Quantile Balancing(每100步) + 专家 dropout 0.05 | 模型代码内置 |

### 阶段 2: 能力增强 + 双模式（~60B tokens / ~15,000 steps）

```bash
STAGE1_CKPT=/path/to/stage1-checkpoint \
bash scripts/run_pretrain_stage2.sh
```

阶段 2 新增合成教科书、数学、代码、教师合成 CoT（