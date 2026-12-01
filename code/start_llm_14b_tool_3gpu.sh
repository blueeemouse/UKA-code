#!/usr/bin/env bash

source /home/lhz/code/LLM-KnowledgeArena/.venv-local-llm/bin/activate

export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1

CUDA_VISIBLE_DEVICES=4,6,7 python -m vllm.entrypoints.openai.api_server \
    --model /raid5/zhiyangli/model/Qwen2.5-14B-Instruct \
    --tensor-parallel-size 3 \
    --max-model-len 65536 \
    --port 8009 \
    --host 0.0.0.0 \
    --enable-auto-tool-choice \
    --tool-call-parser hermes
