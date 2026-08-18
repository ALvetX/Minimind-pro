#!/bin/bash
#==============================================================
# Minimind 0.5B 预训练脚本
# 阶段 2: 能力增强（真实 token 数以首次 packing 日志为准）
#   数据: chinese-fineweb-edu (中文教育) + cosmopedia (数学/合成教科书)
#         + python-edu-annotations (代码评分 prompt)
#   训练类型: full (全参数训练)
#   优化器: DeepSpeed ZeRO-2 原生 Muon + AuxAdam
#   硬件: 8× A100 80GB (wg-4-9)
#   基座: 阶段 1 产出的全参数权重 (须先用 run_pretrain.sh 重跑 stage1)
#==============================================================

# ===== 环境设置 =====
source /nfs-12/liujunyi/miniforge3/etc/profile.d/conda.sh
conda activate mm_train

# ===== 路径配置 =====
# STAGE1_CKPT 必须显式传入，防止误用已损坏或过期 checkpoint。
: "${STAGE1_CKPT:?请设置健康的 stage1 checkpoint，例如 STAGE1_CKPT=/path/checkpoint-N bash run_pretrain_stage2.sh}"
DATA_DIR=${DATA_DIR:-/nfs-12/liujunyi/Minimind/data/pretrain_data/pretrain_data}
OUTPUT_DIR=${OUTPUT_DIR:-/nfs-12/liujunyi/Minimind/output/pretrain_stage2}
DS_CONFIG=/nfs-12/liujunyi/Minimind/scripts/ds_zero2_muonclip.json
MAX_STEPS=${MAX_STEPS:-}
DATASET_SAMPLE=${DATASET_SAMPLE:-}

# ===== 环境变量 =====
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export NPROC_PER_NODE=${NPROC_PER_NODE:-8}
export HF_ENDPOINT=https://hf-mirror.com
export SWANLAB_LOG_DIR=/nfs-12/liujunyi/Minimind/logs/swanlab
export SWANLAB_API_KEY=${SWANLAB_API_KEY:-}
export TRITON_CACHE_DIR=/dev/shm/triton

test -f "$STAGE1_CKPT/model.safetensors" || { echo "缺少 $STAGE1_CKPT/model.safetensors"; exit 1; }
test ! -f "$STAGE1_CKPT/adapter_model.safetensors" || { echo "拒绝 LoRA checkpoint: $STAGE1_CKPT"; exit 1; }
mkdir -p "$OUTPUT_DIR" "$SWANLAB_LOG_DIR"

EXTRA_ARGS=()
[[ -n "$MAX_STEPS" ]] && EXTRA_ARGS+=(--max_steps "$MAX_STEPS")
[[ -n "$DATASET_SAMPLE" ]] && EXTRA_ARGS+=(--dataset_sample "$DATASET_SAMPLE")

# ===== 训练参数 (方案 minimind-05b-plan.html 阶段2) =====
#   seq_len 4096 → 8192 (扩展上下文)
#   peak LR 2e-4 → 5e-5, min LR 2e-5 → 5e-6 (cosine_with_min_lr, min_lr_rate=0.1)
#   warmup 2% → 1%
#   batch 2M tokens: per_device=1 × grad_accum=32 × 8 GPUs × 8192 = 2,097,152 ≈ 2M tokens/step
#   microbatch=1：stage1 在 4096/microbatch=4 已达约 75GiB，避免 8192 OOM
#   Muon: hidden matrices; AuxAdam: embedding/lm_head/norm/bias
#   QK-Clip 已禁用：原实现未跨 data-parallel ranks 同步，ZeRO-2 下不安全

swift pt \
  --model "$STAGE1_CKPT" \
  --dataset "$DATA_DIR/chinese-fineweb-edu.jsonl" "$DATA_DIR/cosmopedia.jsonl" "$DATA_DIR/python-edu-annotations.jsonl" \
  --streaming false \
  --tuner_type full \
  --no_check_model \
  --attn_impl flash_attention_2 \
  --packing true \
  --packing_length 8192 \
  --max_length 8192 \
  --torch_dtype bfloat16 \
  --gradient_checkpointing true \
  --optimizer muonclip \
  --optim_args "momentum=0.95,weight_decay=0.1,qk_clip_enabled=false,adam_lr=5e-5" \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 32 \
  --learning_rate 5e-5 \
  --lr_scheduler_type cosine_with_min_lr \
  --lr_scheduler_kwargs '{"min_lr_rate":0.1}' \
  --warmup_ratio 0.01 \
  --weight_decay 0.1 \
  --max_grad_norm 0.5 \
  --num_train_epochs 3 \
  --deepspeed "$DS_CONFIG" \
  --save_strategy steps \
  --save_steps 250 \
  --save_total_limit 4 \
  --save_safetensors true \
  --logging_steps 10 \
  --report_to swanlab \
  --swanlab_project minimind \
  --swanlab_exp_name pretrain_stage2 \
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
