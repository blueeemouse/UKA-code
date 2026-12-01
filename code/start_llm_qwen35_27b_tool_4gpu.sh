#!/usr/bin/env bash
set -euo pipefail

# Qwen3.5-27B OpenAI-compatible server for Letta/MemGPT agent-loop and
# Mem0-G native tool-call extraction.
# Compared with start_llm_qwen35_27b_4gpu.sh, this adds the Qwen3.5
# tool-call parser and enables automatic tool-choice handling.

source /home/lhz/code/LLM-KnowledgeArena/.venv-qwen35-vllm/bin/activate

MODEL_DIR=/raid5/zhiyangli/model/Qwen3.5-27B
GPU_IDS="${GPU_IDS:-3,5,6,7}"
PORT="${PORT:-8013}"
CUDA_HOME="${CUDA_HOME:-/home/lhz/code/LLM-KnowledgeArena/.venv-qwen35-vllm/lib/python3.11/site-packages/nvidia/cu13}"
export CUDA_HOME
export PATH="${CUDA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib:${LD_LIBRARY_PATH:-}"

# Keep the short API name for normal clients and expose the local path so
# Letta can load the exact tokenizer for its hard-eviction accounting.
CUDA_VISIBLE_DEVICES="${GPU_IDS}" python -m vllm.entrypoints.openai.api_server \
    --model "${MODEL_DIR}" \
    --served-model-name qwen35-27b "${MODEL_DIR}" \
    --tensor-parallel-size 4 \
    --max-model-len 32768 \
    --gpu-memory-utilization 0.90 \
    --reasoning-parser qwen3 \
    --language-model-only \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_coder \
    --default-chat-template-kwargs '{"enable_thinking": false}' \
    --port "${PORT}" \
    --host 0.0.0.0
