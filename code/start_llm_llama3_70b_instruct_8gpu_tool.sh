#!/usr/bin/env bash
set -euo pipefail

# Eight-GPU Llama 3 70B-Instruct server for native OpenAI tool calling.
#
# mem0_g uses OpenAI `tools` / `tool_choice` for entity and relation
# extraction.  Llama needs its JSON tool parser *and* a tool-aware chat
# template; its checkpoint-provided template does not render tool schemas.
#
# Note: vLLM officially documents this parser/template for Llama 3.1+.
# Meta-Llama-3-70B-Instruct shares the relevant special-token format, but run
# a small mem0_g tool-call smoke test before using it for a full benchmark.

source /home/lhz/code/LLM-KnowledgeArena/.venv-local-llm/bin/activate

exec env CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
    python -m vllm.entrypoints.openai.api_server \
    --model /raid5/zhiyangli/model/Meta-Llama-3-70B-Instruct \
    --host 0.0.0.0 \
    --port 8010 \
    --tensor-parallel-size 8 \
    --max-model-len 8192 \
    --enable-auto-tool-choice \
    --tool-call-parser llama3_json \
    --chat-template /home/lhz/code/LLM-KnowledgeArena/configs/chat_templates/llama3_tool_json.jinja
