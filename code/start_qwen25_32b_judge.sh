#!/usr/bin/env bash
set -euo pipefail

# Qwen2.5-32B judge server
# GPU 3,5,6,7; vLLM from .venv-local-llm; OpenAI-compatible API on port 8014.

cd "$(dirname "$(readlink -f "$0")")"

export CUDA_VISIBLE_DEVICES="1,2,3,4"

exec /home/lhz/code/LLM-KnowledgeArena/.venv-local-llm/bin/python \
  -m vllm.entrypoints.openai.api_server \
  --model /raid5/zhiyangli/model/Qwen2.5-32B-Instruct \
  --served-model-name qwen25-32b-judge \
  --tensor-parallel-size 4 \
  --max-model-len 16384 \
  --max-num-seqs 8 \
  --gpu-memory-utilization 0.85 \
  --port 8014 \
  --host 0.0.0.0
