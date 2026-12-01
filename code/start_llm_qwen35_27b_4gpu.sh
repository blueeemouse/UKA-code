#!/usr/bin/env bash
set -euo pipefail

source /home/lhz/code/LLM-KnowledgeArena/.venv-qwen35-vllm/bin/activate

MODEL_DIR=/raid5/zhiyangli/model/Qwen3.5-27B
GPU_IDS="${GPU_IDS:-1,2,3,4}"
PORT="${PORT:-8013}"
CUDA_HOME="${CUDA_HOME:-/home/lhz/code/LLM-KnowledgeArena/.venv-qwen35-vllm/lib/python3.11/site-packages/nvidia/cu13}"
export CUDA_HOME
export PATH="${CUDA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib:${LD_LIBRARY_PATH:-}"

CUDA_VISIBLE_DEVICES="${GPU_IDS}" python -m vllm.entrypoints.openai.api_server \
    --model "${MODEL_DIR}" \
    --served-model-name qwen35-27b \
    --tensor-parallel-size 4 \
    --max-model-len 32768 \
    --gpu-memory-utilization 0.90 \
    --reasoning-parser qwen3 \
    --language-model-only \
    --port "${PORT}" \
    --host 0.0.0.0
