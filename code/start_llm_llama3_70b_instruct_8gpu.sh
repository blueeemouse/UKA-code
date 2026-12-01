#!/usr/bin/env bash
set -euo pipefail

# Eight-GPU tensor-parallel serving for Meta-Llama-3-70B-Instruct.
# Llama 3 70B has 64 attention heads and 8 KV heads, both divisible by TP=8.
# The instruction checkpoint supplies its own tokenizer chat template.
source /home/lhz/code/LLM-KnowledgeArena/.venv-local-llm/bin/activate

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python -m vllm.entrypoints.openai.api_server \
    --model /raid5/zhiyangli/model/Meta-Llama-3-70B-Instruct \
    --host 0.0.0.0 \
    --port 8010 \
    --tensor-parallel-size 8 \
    --max-model-len 8192
