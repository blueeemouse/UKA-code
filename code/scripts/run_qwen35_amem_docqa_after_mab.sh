#!/usr/bin/env bash
set -euo pipefail

cd /home/lhz/code/LLM-KnowledgeArena

WAIT_PID="${1:?usage: $0 CURRENT_MAB_SHELL_PID}"
RESULTS=/raid5/zhiyangli/LLM-KnowledgeArena-Results
PYTHON=.venv-amem/bin/python
URL=http://localhost:8013/v1
TOKENIZER=/raid5/zhiyangli/model/Qwen3.5-27B
MAB_RID=amem__mab_lme__qwen35-27b__amemenv__8013__seed42__top10__rerun-20260930
RUN_TAG="$(date +%Y%m%d-%H%M%S)"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4}"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1

echo "AMEM_DOCQA_WAIT_PID=${WAIT_PID}"
while kill -0 "${WAIT_PID}" 2>/dev/null; do
  sleep 30
done
sleep 5

MAB_METRICS="${RESULTS}/metrics/${MAB_RID}.json"
MAB_PREDICTIONS="${RESULTS}/predictions/${MAB_RID}.jsonl"
if ! test -f "${MAB_METRICS}" || ! jq -e '.prepare_errors == 0' "${MAB_METRICS}" >/dev/null; then
  echo "AMEM_DOCQA_ABORTED_MAB_NOT_SUCCESSFUL=1"
  exit 1
fi
if jq -e 'select(.error != null)' "${MAB_PREDICTIONS}" | head -1 | rg -q .; then
  echo "AMEM_DOCQA_ABORTED_MAB_HAS_PREDICTION_ERRORS=1"
  exit 1
fi
echo "AMEM_DOCQA_MAB_SUCCESS=1"

run_docqa() {
  local dataset="$1"
  local config="$2"
  shift 2
  "${PYTHON}" -u scripts/run_document_qa_memory.py \
    --config "${config}" \
    --output-dir "${RESULTS}" \
    --llm-model qwen35-27b --llm-base-url "${URL}" \
    --memory-llm-model qwen35-27b --memory-llm-base-url "${URL}" \
    --ingest-tokenizer-model "${TOKENIZER}" \
    --answer-tokenizer-model "${TOKENIZER}" \
    --disable-thinking \
    --run-id "amem_docqa__${dataset}__qwen35-27b__amemenv__8013__seed42__top5__after-mab-${RUN_TAG}" \
    "$@"
}

run_docqa 2wikimultihopqa-dev configs/experiments/amem_docqa_twowikimultihopqa.yaml
run_docqa hotpotqa configs/experiments/amem_docqa_hotpotqa.yaml
run_docqa graphrag_bench_medical configs/experiments/amem_docqa_graphrag_bench_medical.yaml --scope subset
run_docqa graphrag_bench_novel configs/experiments/amem_docqa_graphrag_bench_novel.yaml --scope subset
run_docqa nq_rear configs/experiments/amem_docqa_nq_rear.yaml --n-samples 1000 --scope shared
run_docqa msrs_story configs/experiments/amem_docqa_msrs_story.yaml --n-samples 260 --scope shared

echo "AMEM_DOCQA_AFTER_MAB_EXIT=0"
