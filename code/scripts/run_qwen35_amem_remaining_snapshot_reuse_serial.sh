#!/usr/bin/env bash
set -euo pipefail

# Fixed 7B A-MEM state + Qwen3.5-27B answers.  The one 8013 server is used
# serially, preventing answer requests from competing with one another.
cd /home/lhz/code/LLM-KnowledgeArena
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1

RESULTS=/raid5/zhiyangli/LLM-KnowledgeArena-Results
PYTHON=.venv-amem/bin/python
URL=http://127.0.0.1:8013/v1
MODEL=qwen35-27b
TOKENIZER=/raid5/zhiyangli/model/Qwen3.5-27B
RUN_TAG="${1:-$(date +%Y%m%d-%H%M%S)}"

curl -fsS "${URL}/models" >/dev/null
echo "AMEM_QWEN35_REMAINING_SNAPSHOT_MODEL_READY=1"

run_memory() {
  local dataset="$1" config="$2" runner="$3"
  "${PYTHON}" -u "${runner}" --config "${config}" --output-dir "${RESULTS}" \
    --llm-model "${MODEL}" --llm-base-url "${URL}" \
    --memory-llm-model "${MODEL}" --memory-llm-base-url "${URL}" \
    --disable-thinking \
    --run-id "amem__${dataset}__${MODEL}__baseline-7b-snapshot-load__8013__${RUN_TAG}"
}

run_docqa() {
  local dataset="$1" config="$2"
  "${PYTHON}" -u scripts/run_document_qa_memory.py --config "${config}" --output-dir "${RESULTS}" \
    --llm-model "${MODEL}" --llm-base-url "${URL}" \
    --memory-llm-model "${MODEL}" --memory-llm-base-url "${URL}" \
    --ingest-tokenizer-model "${TOKENIZER}" --answer-tokenizer-model "${TOKENIZER}" \
    --disable-thinking \
    --run-id "amem_docqa__${dataset}__${MODEL}__baseline-7b-snapshot-load__8013__${RUN_TAG}"
}

run_memory locomo configs/experiments/amem_locomo_qwen35_27b_snapshot_load.yaml scripts/run_amem_locomo.py
run_memory mab_lme configs/experiments/amem_mab_lme_qwen35_27b_snapshot_load.yaml scripts/run_amem_longmemeval.py
run_docqa hotpotqa configs/experiments/amem_docqa_hotpotqa_qwen35_27b_snapshot_load.yaml
run_docqa 2wikimultihopqa-dev configs/experiments/amem_docqa_twowikimultihopqa_qwen35_27b_snapshot_load.yaml
echo "AMEM_QWEN35_REMAINING_SNAPSHOT_QUEUE_EXIT=0"
