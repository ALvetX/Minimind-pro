#!/bin/bash
# ============================================================
# Minimind 0.5B - Qwen3.6-27B 教师模型 vLLM 部署脚本
# 参考 minimind-05b-plan.html: 数据清洗 / 后训练教师
# 环境: mm_infer (vllm 0.26.0, torch 2.11.0, transformers 5.14.1)
# ============================================================
# 用法:
#   bash serve_teacher.sh              # 默认 TP=2, GPU 0,1, 端口 8000
#   bash serve_teacher.sh 4 8001      # TP=4, 端口 8001
#   TP=2 GPU_IDS=2,3 PORT=8002 bash serve_teacher.sh
# ============================================================

set -euo pipefail

# ---------- 可配置参数 ----------
TP=${TP:-${1:-2}}                      # tensor-parallel size
GPU_IDS=${GPU_IDS:-0,1}               # 使用的 GPU 索引 (TP=2 默认前两卡)
PORT=${PORT:-${2:-8000}}               # 服务端口
MODEL_PATH=${MODEL_PATH:-/nfs-12/liujunyi/Minimind/data/models/Qwen/Qwen3___6-27B}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-8192}  # 打分只需短输入，限制长度省显存
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.90}     # 显存利用率 (A100 80GB 充裕)
DTYPE=${DTYPE:-bfloat16}
LOG_DIR=${LOG_DIR:-/nfs-12/liujunyi/Minimind/logs}

# ---------- 激活环境 ----------
source /nfs-12/liujunyi/miniforge3/etc/profile.d/conda.sh
conda activate mm_infer

# 解决系统 libstdc++.so.6 版本过低 (缺 CXXABI_1.3.15) 导致 sqlite3 加载失败
# 优先使用 conda 环境自带的 libstdc++
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

# 解决 vLLM 多进程 spawn 问题
export VLLM_WORKER_MULTIPROC_METHOD=spawn
# 关闭 torch compile (与 mm_infer 的 torch 2.11 兼容性更好)
export VLLM_USE_V1=${VLLM_USE_V1:-1}
export HF_HUB_OFFLINE=1

mkdir -p "$LOG_DIR"

# ---------- 校验 GPU 数量与 TP 一致 ----------
N_GPUS=$(echo "$GPU_IDS" | tr ',' '\n' | wc -l)
if [ "$N_GPUS" -ne "$TP" ]; then
    echo "[ERROR] GPU_IDS ($GPU_IDS -> $N_GPUS 卡) 与 TP=$TP 不一致"
    exit 1
fi

echo "============================================================"
echo " Qwen3.6-27B vLLM 教师服务"
echo "   Model:        $MODEL_PATH"
echo "   TP:           $TP  (GPUs: $GPU_IDS)"
echo "   Max model len:$MAX_MODEL_LEN"
echo "   GPU mem util: $GPU_MEM_UTIL"
echo "   Port:         $PORT"
echo "   Conda env:    mm_infer ($(python -c 'import vllm;print(vllm.__version__)'))"
echo "============================================================"

# ---------- 启动 vLLM 服务 ----------
# 关键参数说明:
#   --language-model-only   Qwen3.6-27B 是多模态模型，仅加载语言模型部分
#   --enforce-eager          关闭 torch.compile (避免 torch 2.11 兼容问题)
#   --enable-prefix-caching  打分 prompt 前缀高度重复，启用前缀缓存加速
#   --disable-log-stats      减少日志噪音
CUDA_VISIBLE_DEVICES="$GPU_IDS" \
exec vllm serve "$MODEL_PATH" \
    --tensor-parallel-size "$TP" \
    --language-model-only \
    --max-model-len "$MAX_MODEL_LEN" \
    --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --dtype "$DTYPE" \
    --enforce-eager \
    --enable-prefix-caching \
    --disable-uvicorn-access-log \
    --max-log-len 0 \
    --host 0.0.0.0 \
    --port "$PORT" \
    --trust-remote-code
