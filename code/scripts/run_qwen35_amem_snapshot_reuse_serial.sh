#!/usr/bin/env bash
set -euo pipefail

cd /home/lhz/code/LLM-KnowledgeArena
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1

RESULTS=/raid5/zhiyangli/LLM-KnowledgeArena-Results
PYTHON=.venv-amem/bin/python
URL=http://127.0.0.1:8013/v1
MODEL=qwen35-27b
TOKENIZER=/raid5/zhiyangli/model/Qwen3.5-27B
RUN_TAG="$(date +%Y%m%d-%H%M%S)"

curl -fsS "${URL}/models" >/dev/null
echo "AMEM_QWEN35_SNAPSHOT_REUSE_MODEL_READY=1"

run_docqa() {
  local dataset="$1" config="$2"
  shift 2
  "${PYTHON}" -u scripts/run_document_qa_memory.py \
    --config "${config}" --output-dir "${RESULTS}" \
    --llm-model "${MODEL}" --llm-base-url "${URL}" \
    --memory-llm-model "${MODEL}" --memory-llm-base-url "${URL}" \
    --ingest-tokenizer-model "${TOKENIZER}" \
    --answer-tokenizer-model "${TOKENIZER}" \
    --disable-thinking \
    --run-id "amem_docqa__${dataset}__${MODEL}__baseline-7b-snapshot-load__8013__${RUN_TAG}" "$@"
}

run_docqa graphrag_bench_medical configs/experiments/amem_docqa_graphrag_bench_medical_qwen35_27b_snapshot_load.yaml --scope subset
run_docqa graphrag_bench_novel configs/experiments/amem_docqa_graphrag_bench_novel_qwen35_27b_snapshot_load.yaml --scope subset
run_docqa nq_rear configs/experiments/amem_docqa_nq_rear_qwen35_27b_snapshot_load.yaml --scope shared --n-samples 1000
run_docqa msrs_story configs/experiments/amem_docqa_msrs_story_qwen35_27b_snapshot_load.yaml --scope shared --n-samples 260
echo "AMEM_QWEN35_SNAPSHOT_REUSE_QUEUE_EXIT=0"
