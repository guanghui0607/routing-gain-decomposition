#!/bin/bash
# usage: serve.sh <tag> <model_dir_basename> <port> <cuda_devices> <tp> <max_model_len> [extra vllm args...]
# Starts one vLLM OpenAI server for T1 (PLAN.md). Logs to /opt/dlami/nvme/t1/serve_<tag>.log
TAG=$1; MD=$2; PORT=$3; GPUS=$4; TP=$5; MML=$6; shift 6
N=/opt/dlami/nvme; mkdir -p $N/t1; L=$N/t1/serve_${LOGTAG:-$TAG}.log
# safety: no unattended reboots (account PatchWeekly already applied; see MODEL_SETTINGS.md)
echo 'Unattended-Upgrade::Automatic-Reboot "false";' > /etc/apt/apt.conf.d/99-no-auto-reboot 2>/dev/null
systemctl disable --now unattended-upgrades apt-daily.timer apt-daily-upgrade.timer >/dev/null 2>&1
export HF_HOME=$N/hfcache CUDA_VISIBLE_DEVICES=$GPUS VLLM_LOGGING_LEVEL=INFO PATH=$N/vllm_venv/bin:/usr/local/cuda/bin:$PATH
# DeepGEMM JIT needs nvcc >= 12.9 (box has 12.8): use vLLM non-DeepGEMM FP8 block kernels
export VLLM_USE_DEEP_GEMM=${VLLM_USE_DEEP_GEMM:-0}
echo "START $(date -u +%FT%TZ) tag=$TAG model=$MD port=$PORT gpus=$GPUS tp=$TP max_model_len=$MML extra=$*" > $L
cd $N/t1
setsid nohup $N/vllm_venv/bin/vllm serve $N/models/$MD --served-model-name $TAG --host 127.0.0.1 --port $PORT \
  --tensor-parallel-size $TP --max-model-len $MML --generation-config vllm --gpu-memory-utilization 0.92 \
  --max-num-seqs 256 "$@" >> $L 2>&1 < /dev/null &
echo "PID $!" >> $L
