#!/usr/bin/env bash
set -euo pipefail

cd /home/lhz/code/LLM-KnowledgeArena

WAIT_PID="${1:?usage: $0 CURRENT_SERIAL_PID}"
RESULTS=/raid5/zhiyangli/LLM-KnowledgeArena-Results
PYTHON=.venv-amem/bin/python
URL=http://localhost:8013/v1
TOKENIZER=/raid5/zhiyangli/model/Qwen3.5-27B
RUN_TAG="$(date +%Y%m%d-%H%M%S)"
CURRENT_LOG=/tmp/memorybank-qwen35-serial-20260925.log

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4}"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1

echo "FOLLOWUP_WAIT_PID=${WAIT_PID}"
while kill -0 "${WAIT_PID}" 2>/dev/null; do
  sleep 30
done
sleep 5
if ! rg -q 'SERIAL_QUEUE_EXIT=0' "${CURRENT_LOG}"; then
  echo "FOLLOWUP_ABORTED_PREVIOUS_QUEUE_DID_NOT_REPORT_SUCCESS=1"
  exit 1
fi
echo "FOLLOWUP_PREVIOUS_QUEUE_FINISHED=1"

run_memorybank_locomo() {
  "${PYTHON}" -u scripts/run_memorybank_locomo.py \
    --config configs/experiments/memorybank_locomo_qwen35_27b.yaml \
    --output-dir "${RESULTS}" \
    --llm-model qwen35-27b \
    --llm-base-url "${URL}" \
    --memory-llm-model qwen35-27b \
    --memory-llm-base-url "${URL}" \
    --run-id "memorybank__locomo__qwen35-27b__amemenv__8013__seed42__top10__${RUN_TAG}"
}

run_memorybank_mab() {
  "${PYTHON}" -u scripts/run_memorybank_longmemeval.py \
    --config configs/experiments/memorybank_mab_lme_qwen35_27b.yaml \
    --output-dir "${RESULTS}" \
    --llm-model qwen35-27b \
    --llm-base-url "${URL}" \
    --memory-llm-model qwen35-27b \
    --memory-llm-base-url "${URL}" \
    --run-id "memorybank__mab_lme__qwen35-27b__amemenv__8013__seed42__top10__${RUN_TAG}"
}

run_memochat_locomo() {
  "${PYTHON}" -u scripts/run_memochat_locomo.py \
    --config configs/experiments/memochat_locomo.yaml \
    --output-dir "${RESULTS}" \
    --llm-model qwen35-27b --llm-base-url "${URL}" \
    --memory-llm-model qwen35-27b --memory-llm-base-url "${URL}" \
    --disable-thinking \
    --run-id "memochat__locomo__qwen35-27b__amemenv__8013__seed42__top10__${RUN_TAG}"
}

run_memochat_mab() {
  "${PYTHON}" -u scripts/run_memochat_longmemeval.py \
    --config configs/experiments/memochat_mab_lme.yaml \
    --output-dir "${RESULTS}" \
    --llm-model qwen35-27b --llm-base-url "${URL}" \
    --memory-llm-model qwen35-27b --memory-llm-base-url "${URL}" \
    --disable-thinking \
    --run-id "memochat__mab_lme__qwen35-27b__amemenv__8013__seed42__top10__${RUN_TAG}"
}

run_amem_locomo() {
  "${PYTHON}" -u scripts/run_amem_locomo.py \
    --config configs/experiments/amem_locomo.yaml \
    --output-dir "${RESULTS}" \
    --llm-model qwen35-27b --llm-base-url "${URL}" \
    --memory-llm-model qwen35-27b --memory-llm-base-url "${URL}" \
    --disable-thinking \
    --run-id "amem__locomo__qwen35-27b__amemenv__8013__seed42__top10__${RUN_TAG}"
}

run_amem_mab() {
  "${PYTHON}" -u scripts/run_amem_longmemeval.py \
    --config configs/experiments/amem_mab_lme.yaml \
    --output-dir "${RESULTS}" \
    --llm-model qwen35-27b --llm-base-url "${URL}" \
    --memory-llm-model qwen35-27b --memory-llm-base-url "${URL}" \
    --disable-thinking \
    --run-id "amem__mab_lme__qwen35-27b__amemenv__8013__seed42__top10__${RUN_TAG}"
}

run_docqa() {
  local method="$1"
  local dataset="$2"
  local config="$3"
  shift 3
  "${PYTHON}" -u scripts/run_document_qa_memory.py \
    --config "${config}" \
    --output-dir "${RESULTS}" \
    --llm-model qwen35-27b --llm-base-url "${URL}" \
    --memory-llm-model qwen35-27b --memory-llm-base-url "${URL}" \
    --ingest-tokenizer-model "${TOKENIZER}" \
    --answer-tokenizer-model "${TOKENIZER}" \
    --disable-thinking \
    --run-id "${method}__${dataset}__qwen35-27b__amemenv__8013__seed42__top5__${RUN_TAG}" \
    "$@"
}

# MemoryBank conversation benchmarks first, using the A-MEM environment.
run_memorybank_locomo
run_memorybank_mab

# MemoChat: LOCOMO, MAB-LME, then the six document-QA benchmarks.
run_memochat_locomo
run_memochat_mab
run_docqa memochat_docqa 2wikimultihopqa-dev configs/experiments/memochat_docqa_twowikimultihopqa.yaml
run_docqa memochat_docqa hotpotqa configs/experiments/memochat_docqa_hotpotqa.yaml
run_docqa memochat_docqa graphrag_bench_medical configs/experiments/memochat_docqa_graphrag_bench_medical.yaml --scope subset
run_docqa memochat_docqa graphrag_bench_novel configs/experiments/memochat_docqa_graphrag_bench_novel.yaml --scope subset
run_docqa memochat_docqa nq_rear configs/experiments/memochat_docqa_nq_rear.yaml --n-samples 1000 --scope shared
run_docqa memochat_docqa msrs_story configs/experiments/memochat_docqa_msrs_story.yaml --n-samples 260 --scope shared

# A-MEM: the same eight benchmarks and the same 27B/no-thinking settings.
run_amem_locomo
run_amem_mab
run_docqa amem_docqa 2wikimultihopqa-dev configs/experiments/amem_docqa_twowikimultihopqa.yaml
run_docqa amem_docqa hotpotqa configs/experiments/amem_docqa_hotpotqa.yaml
run_docqa amem_docqa graphrag_bench_medical configs/experiments/amem_docqa_graphrag_bench_medical.yaml --scope subset
run_docqa amem_docqa graphrag_bench_novel configs/experiments/amem_docqa_graphrag_bench_novel.yaml --scope subset
run_docqa amem_docqa nq_rear configs/experiments/amem_docqa_nq_rear.yaml --n-samples 1000 --scope shared
run_docqa amem_docqa msrs_story configs/experiments/amem_docqa_msrs_story.yaml --n-samples 260 --scope shared

echo "FOLLOWUP_QUEUE_EXIT=0"
