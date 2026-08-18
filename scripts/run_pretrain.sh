#!/bin/bash
#==============================================================
# Minimind 0.5B 预训练脚本
# 阶段 1: 基础语言能力 (~2.54B tokens)
#   数据: chinese-c4 (中文网页) + fineweb-edu (英文教育)
#   训练类型: tuner_type=full (全参数训练, 非 LoRA)
#   优化器: DeepSpeed ZeRO-2 原生 Muon + AuxAdam
#   硬件: 8× A100 80GB (wg-4-9)
#==============================================================

# ===== 环境设置 =====
source /nfs-12/liujunyi/miniforge3/etc/profile.d/conda.sh
conda activate mm_train

# ===== 路径配置 =====
MODEL_DIR=${MODEL_DIR:-/nfs-12/liujunyi/Minimind/model}
DATA_DIR=${DATA_DIR:-/nfs-12/liujunyi/Minimind/data/pretrain_data/pretrain_data}
OUTPUT_DIR=${OUTPUT_DIR:-/nfs-12/liujunyi/Minimind/output/pretrain_stage1}
DS_CONFIG=/nfs-12/liujunyi/Minimind/scripts/ds_zero2_muonclip.json
MAX_STEPS=${MAX_STEPS:-2429}
DATASET_SAMPLE=${DATASET_SAMPLE:-}
SAVE_STEPS=${SAVE_STEPS:-500}
SAVE_TOTAL_LIMIT=${SAVE_TOTAL_LIMIT:-2}
RESUME_FROM_CHECKPOINT=${RESUME_FROM_CHECKPOINT:-}

# ===== 环境变量 =====
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export NPROC_PER_NODE=${NPROC_PER_NODE:-8}
export HF_ENDPOINT=https://hf-mirror.com
export SWANLAB_LOG_DIR=/nfs-12/liujunyi/Minimind/logs/swanlab
export SWANLAB_API_KEY=${SWANLAB_API_KEY:-XGdUa86OmsTjJew8ql8hn}
export TRITON_CACHE_DIR=/dev/shm/triton

# #region debug-point D:finite-debug-env
export MINIMIND_DEBUG_FINITE=${MINIMIND_DEBUG_FINITE:-1}
if [[ "$MINIMIND_DEBUG_FINITE" == "1" ]]; then
  source /nfs-12/liujunyi/Minimind/.dbg/muon-stage1-nan.env
  export DEBUG_SERVER_URL DEBUG_SESSION_ID
  export MINIMIND_DEBUG_RUN_ID=${MINIMIND_DEBUG_RUN_ID:-pre-fix}
fi
# #endregion

mkdir -p "$OUTPUT_DIR" "$SWANLAB_LOG_DIR"

EXTRA_ARGS=()
[[ -n "$MAX_STEPS" ]] && EXTRA_ARGS+=(--max_steps "$MAX_STEPS")
[[ -n "$DATASET_SAMPLE" ]] && EXTRA_ARGS+=(--dataset_sample "$DATASET_SAMPLE")
[[ -n "$RESUME_FROM_CHECKPOINT" ]] && EXTRA_ARGS+=(--resume_from_checkpoint "$RESUME_FROM_CHECKPOINT")

# ===== 训练参数 (方案 minimind-05b-plan.html 阶段1) =====
#   per_device_train_batch_size=4 × gradient_accumulation_steps=8 × 8 GPUs = 256 全局 batch
#   seq_len=4096, 256 × 4096 ≈ 1M tokens/step
#   学习率: peak 2e-4 → min 2e-5 (cosine_with_min_lr, min_lr_rate=0.1)
#   warmup: 2%, weight_decay: 0.1, momentum: 0.95
#   Muon: hidden matrices; AuxAdam: embedding/lm_head/norm/bias
#   QK-Clip 已禁用：原实现未跨 data-parallel ranks 同步，ZeRO-2 下不安全

swift pt \
  --model "$MODEL_DIR" \
  --dataset "$DATA_DIR/chinese-c4.jsonl" "$DATA_DIR/fineweb-edu.jsonl" \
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
  --optim_args "momentum=0.95,weight_decay=0.1,qk_clip_enabled=false,adam_lr=2e-4" \
  --per_device_train_batch_size ${PER_DEVICE_TRAIN_BATCH_SIZE:-1} \
  --gradient_accumulation_steps ${GRADIENT_ACCUMULATION_STEPS:-32} \
  --learning_rate 2e-4 \
  --lr_scheduler_type cosine_with_min_lr \
  --lr_scheduler_kwargs '{"min_lr_rate":0.1}' \
  --warmup_ratio 0.02 \
  --weight_decay 0.1 \
  --max_grad_norm 0.5 \
  --num_train_epochs 1 \
  --deepspeed "$DS_CONFIG" \
  --save_strategy steps \
  --save_steps "$SAVE_STEPS" \
  --save_total_limit "$SAVE_TOTAL_LIMIT" \
  --save_safetensors true \
  --logging_steps 10 \
  --report_to swanlab \
  --swanlab_project minimind \
  --swanlab_exp_name pretrain_stage1 \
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
