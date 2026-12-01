#!/usr/bin/env bash
set -euo pipefail

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}" \
  /home/lhz/code/LLM-KnowledgeArena/.venv-local-llm/bin/python \
  -m vllm.entrypoints.openai.api_server \
  --model /raid5/lhz/models/Memory-R2 \
  --host 0.0.0.0 \
  --port "${PORT:-8015}"
