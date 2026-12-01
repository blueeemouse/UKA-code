#!/usr/bin/env bash
set -euo pipefail

cd /home/lhz/code/LLM-KnowledgeArena
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1

RESULTS=/raid5/zhiyangli/LLM-KnowledgeArena-Results
PYTHON=.venv-letta/bin/python
URL=http://127.0.0.1:8013/v1
MODEL=qwen35-27b
MEMORY_MODEL=/raid5/zhiyangli/model/Qwen3.5-27B
TOKENIZER=/raid5/zhiyangli/model/Qwen3.5-27B
RUN_TAG="$(date +%Y%m%d-%H%M%S)"

curl -fsS "${URL}/models" >/dev/null
curl -fsS http://127.0.0.1:8283/v1/health >/dev/null
curl -fsS http://127.0.0.1:7999/health >/dev/null
echo "MEMGPT_QWEN35_MODEL_READY=1"
echo "MEMGPT_LETTA_8283_READY=1"
echo "MEMGPT_EMBEDDING_7999_READY=1"
echo "MEMGPT_ANSWER_MODE=agent_loop"

run_conversation() {
  local dataset="$1" config="$2" runner="$3"
  "${PYTHON}" -u "${runner}" \
    --config "${config}" --output-dir "${RESULTS}" \
    --answer-mode agent_loop \
    --memory-llm-model "${MEMORY_MODEL}" --memory-llm-base-url "${URL}" \
    --llm-model "${MODEL}" --llm-base-url "${URL}" \
    --run-id "memgpt_agentloop__${dataset}__${MODEL}__8013__${RUN_TAG}"
}

run_docqa() {
  local dataset="$1" config="$2"
  shift 2
  "${PYTHON}" -u scripts/run_document_qa_memory.py \
    --config "${config}" --output-dir "${RESULTS}" \
    --llm-model "${MODEL}" --llm-base-url "${URL}" \
    --memory-llm-model "${MEMORY_MODEL}" --memory-llm-base-url "${URL}" \
    --ingest-tokenizer-model "${TOKENIZER}" \
    --answer-tokenizer-model "${TOKENIZER}" \
    --disable-thinking \
    --run-id "memgpt_agentloop__${dataset}__${MODEL}__8013__${RUN_TAG}" "$@"
}

echo "MEMGPT_QWEN35_QUEUE_START=$(date -Is)"
run_conversation locomo configs/experiments/memgpt_agentloop_locomo_qwen35_27b.yaml scripts/run_memgpt_letta_locomo.py
run_conversation mab_lme configs/experiments/memgpt_agentloop_mab_lme_qwen35_27b.yaml scripts/run_memgpt_letta_longmemeval.py
run_docqa 2wikimultihopqa-dev configs/experiments/memgpt_agentloop_2wiki_qwen35_27b.yaml
run_docqa hotpotqa configs/experiments/memgpt_agentloop_hotpotqa_qwen35_27b.yaml
run_docqa graphrag_bench_medical configs/experiments/memgpt_agentloop_graphrag_bench_medical_qwen35_27b.yaml --scope subset
run_docqa graphrag_bench_novel configs/experiments/memgpt_agentloop_graphrag_bench_novel_qwen35_27b.yaml --scope subset
run_docqa nq_rear configs/experiments/memgpt_agentloop_nq_rear_qwen35_27b.yaml --scope shared --n-samples 1000
run_docqa msrs_story configs/experiments/memgpt_agentloop_msrs_story_qwen35_27b.yaml --scope shared --n-samples 260
echo "MEMGPT_QWEN35_QUEUE_EXIT=0"
