#!/bin/bash
#==============================================================
# Minimind 0.8B MoE 预训练脚本 (v5.0 单线架构, 对标 Qwen3.5-0.8B)
#
# 模型: model_08b (LatentMoE, hidden=1280, 24层, 18 KDA + 6 MLA, ~826M/~473M激活)
#   - 8 路由专家 Top-2 + 1 共享专家, d_latent=640 (半宽投影)
#   - 路由 z-loss + 路由温度退火 + Quantile Balancing + 专家 dropout
#
# 阶段 1: 基础语言能力 (~160B tokens / ~40,000 steps)
# 阶段 2: 能力增强 + 双模式 (~60B tokens / ~15,000 steps)
#   数据: chinese-c4 + fineweb-edu + chinese-fineweb-edu + openseek
#   训练类型: tuner_type=full (全参数训练)
#   优化器: DeepSpeed ZeRO-2 原生 MuonClip + AuxAdam
#   硬件: 8× A100 80GB (wg-4-9)
#
# 吞吐量估算 (v5.0 修订):
#   全局 batch = 4 × 32 × 8 = 1024 seqs × 4096 = 4.19M tokens/step (阶段1)
#   0.8B MoE 激活参数 ~473M, 预计 ~150-200 steps/min (8卡)
#   55,000 steps ≈ 19 小时墙钟 (220B tokens)
#   (可选加速: 先跑 5% 冒烟验证 loss 曲线再全量)
#==============================================================

# ===== 环境设置 =====
source /nfs-12/liujunyi/miniforge3/etc/profile.d/conda.sh
conda activate mm_train

# ===== 路径配置 =====
MODEL_DIR=${MODEL_DIR:-/nfs-12/liujunyi/Minimind/model_08b}
DATA_DIR=${DATA_DIR:-/nfs-12/liujunyi/Minimind/data/pretrain_data/pretrain_data}
OUTPUT_DIR=${OUTPUT_DIR:-/nfs-12/liujunyi/Minimind/output/pretrain_08b_stage1}
DS_CONFIG=/nfs-12/liujunyi/Minimind/scripts/ds_zero2_muonclip.json
# v5.0: 220B tokens / 4M tokens-per-step ≈ 55,000 steps (阶段1: 40K + 阶段2: 15K)
MAX_STEPS=${MAX_STEPS:-40000}
DATASET_SAMPLE=${DATASET_SAMPLE:-}
SAVE_STEPS=${SAVE_STEPS:-2000}
SAVE_TOTAL_LIMIT=${SAVE_TOTAL_LIMIT:-3}
RESUME_FROM_CHECKPOINT=${RESUME_FROM_CHECKPOINT:-}

# ===== 环境变量 =====
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export NPROC_PER_NODE=${NPROC_PER_NODE:-8}
export HF_ENDPOINT=https://hf-mirror.com
export SWANLAB_LOG_DIR=/nfs-12/liujunyi/Minimind/logs/swanlab
export SWANLAB_API_KEY=${SWANLAB_API_KEY:-XGdUa86OmsTjJew8ql8hn}
export TRITON_CACHE_DIR=/dev/shm/triton
export MINIMIND_DEBUG_FINITE=${MINIMIND_DEBUG_FINITE:-1}

mkdir -p "$OUTPUT_DIR" "$SWANLAB_LOG_DIR"

EXTRA_ARGS=()
[[ -n "$MAX_STEPS" ]] && EXTRA_ARGS+=(--max_steps "$MAX_STEPS")
[[ -n "$DATASET_SAMPLE" ]] && EXTRA_ARGS+=(--dataset_sample "$DATASET_SAMPLE")
[[ -n "$RESUME_FROM_CHECKPOINT" ]] && EXTRA_ARGS+=(--resume_from_checkpoint "$RESUME_FROM_CHECKPOINT")

# ===== 训练参数 (v5.0 0.8B MoE 对标方案) =====
#   per_device_train_batch_size=4 × gradient_accumulation_steps=32 × 8 GPUs = 1024 全局 batch
#   seq_len=4096, 1024 × 4096 ≈ 4.19M tokens/step (满足规范"全局 batch 4M tokens")
#   学习率: peak 1.2e-4 → min 1.2e-5 (cosine_with_min_lr, min_lr_rate=0.1)
#     v5.0 修订: d_model 1024→1280, MoE 对 LR 更敏感, 按 ~1/sqrt(N) 从 1.5e-4 下调至 1.2e-4
#   warmup: 0.5%, weight_decay: 0.1, momentum: 0.95
#   Muon: hidden matrices; AuxAdam: embedding/lm_head/norm/bias (adam_lr 与 peak LR 同步 1.2e-4)
#   QK-Clip 保持禁用 (ZeRO-2 下跨 rank 未同步), 以 max_grad_norm + QK-Norm 路线兜底
#   专家路由策略 (模型代码内置): z-loss=0.001 + 路由温度退火(1.2→0.6, 训练回调驱动)
#     + Quantile Balancing(每100步) + 专家 dropout 0.05 + 共享专家固定激活

swift pt \
  --model "$MODEL_DIR" \
  --dataset "$DATA_DIR/chinese-c4.jsonl" "$DATA_DIR/fineweb-edu.jsonl" "$DATA_DIR/chinese-fineweb-edu.jsonl" "$DATA_DIR/openseek.jsonl" \
  --streaming false \
  --tuner_type full \
  --no_check_model \
  --attn_impl flash_attention_2 \
  --packing true \
  --packing_length 4096 \
  --max_length 4096 \
  --torch_dtype bfloat16 \
  --gradient_checkpointing true \
  --optimizer muonclip \
  --optim_args "momentum=0.95,weight_decay=0.1,qk_clip_enabled=false,adam_lr=1.2e-4" \
  --per_device_train_batch_size ${PER_DEVICE_TRAIN_BATCH_SIZE:-4} \
  --gradient_accumulation_steps ${GRADIENT_ACCUMULATION_STEPS:-32} \
  --learning_rate 1.2e-4 \
  --lr_scheduler_type cosine_with_min_lr \
  --lr_scheduler_kwargs '{"min_lr_rate":0.1}' \
  --warmup_ratio 0.005 \
  --weight_decay 0.1 \
  --max_grad_norm 1.0 \
  --num_train_epochs 1 \
  --deepspeed "$DS_CONFIG" \
  --save_strategy steps \
  --save_steps "$SAVE_STEPS" \
  --save_total_limit "$SAVE_TOTAL_LIMIT" \
  --save_safetensors true \
  --logging_steps 10 \
  --report_to swanlab \
  --swanlab_project minimind \
  --swanlab_exp_name pretrain_08b_moe_stage1 \
  --dataset_num_proc 16 \
  --packing_num_proc 16 \
  --load_from_cache_file true \
  --dataloader_num_workers 8 \
  --output_dir "$OUTPUT_DIR" \
  --ddp_find_unused_parameters false \
  --disable_tqdm false \
  --logging_nan_inf_filter false \
  --seed 42 \
  "${EXTRA_ARGS[@]}"
