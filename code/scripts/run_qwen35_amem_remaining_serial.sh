#!/usr/bin/env bash
set -euo pipefail

cd /home/lhz/code/LLM-KnowledgeArena

RESULTS=/raid5/zhiyangli/LLM-KnowledgeArena-Results
PYTHON=.venv-amem/bin/python
URL=http://localhost:8013/v1
TOKENIZER=/raid5/zhiyangli/model/Qwen3.5-27B
RUN_TAG="$(date +%Y%m%d-%H%M%S)"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4}"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1

curl -fsS "${URL}/models" >/dev/null
echo "AMEM_RERUN_MODEL_READY=1"

run_amem_locomo_mab() {
  "${PYTHON}" -u scripts/run_amem_longmemeval.py \
    --config configs/experiments/amem_mab_lme.yaml \
    --output-dir "${RESULTS}" \
    --llm-model qwen35-27b --llm-base-url "${URL}" \
    --memory-llm-model qwen35-27b --memory-llm-base-url "${URL}" \
    --disable-thinking \
    --run-id "amem__mab_lme__qwen35-27b__amemenv__8013__seed42__top10__rerun-${RUN_TAG}"
}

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
    --run-id "amem_docqa__${dataset}__qwen35-27b__amemenv__8013__seed42__top5__rerun-${RUN_TAG}" \
    "$@"
}

# MAB-LME had four samples fail after the model endpoint was stopped.
run_amem_locomo_mab

# 2Wiki and Hotpot previously produced only endpoint-failure errors.
run_docqa 2wikimultihopqa-dev configs/experiments/amem_docqa_twowikimultihopqa.yaml
run_docqa hotpotqa configs/experiments/amem_docqa_hotpotqa.yaml

# The remaining four A-MEM DocQA benchmarks had not completed.
run_docqa graphrag_bench_medical configs/experiments/amem_docqa_graphrag_bench_medical.yaml --scope subset
run_docqa graphrag_bench_novel configs/experiments/amem_docqa_graphrag_bench_novel.yaml --scope subset
run_docqa nq_rear configs/experiments/amem_docqa_nq_rear.yaml --n-samples 1000 --scope shared
run_docqa msrs_story configs/experiments/amem_docqa_msrs_story.yaml --n-samples 260 --scope shared

echo "AMEM_RERUN_QUEUE_EXIT=0"
