#!/usr/bin/env bash

set -u

ROOT=/home/lhz/code/LLM-KnowledgeArena
RESULTS=/raid5/zhiyangli/LLM-KnowledgeArena-Results
PYTHON="$ROOT/.venv-amem/bin/python"
LLM_BASE_URL=http://127.0.0.1:8008/v1
RUN_DATE=20261009

export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1

run_one() {
  local dataset="$1"
  local config="$2"
  local run_id="$3"

  echo "[amem-no-link-temporal] START ${dataset} ${run_id}"
  "$PYTHON" -u "$ROOT/scripts/run_document_qa_memory.py" \
    --config "$ROOT/$config" \
    --output-dir "$RESULTS" \
    --run-id "$run_id" \
    --llm-base-url "$LLM_BASE_URL" \
    --memory-llm-base-url "$LLM_BASE_URL"
  local status=$?
  if [ "$status" -eq 0 ]; then
    echo "[amem-no-link-temporal] DONE ${dataset}"
  else
    echo "[amem-no-link-temporal] FAILED ${dataset} status=${status}"
  fi
  return "$status"
}

failed=0
run_one hotpotqa \
  configs/experiments/amem_no_link_temporal_docqa_hotpotqa.yaml \
  amem_no_link_temporal_docqa__hotpotqa__qwen25-7b__llm8008__seed42__top5__${RUN_DATE} || failed=1
run_one 2wikimultihopqa \
  configs/experiments/amem_no_link_temporal_docqa_twowikimultihopqa.yaml \
  amem_no_link_temporal_docqa__2wikimultihopqa-dev__qwen25-7b__llm8008__seed42__top5__${RUN_DATE} || failed=1
run_one graphrag_bench_medical \
  configs/experiments/amem_no_link_temporal_docqa_graphrag_bench_medical.yaml \
  amem_no_link_temporal_docqa__graphrag_bench_medical__qwen25-7b__llm8008__seed42__top5__${RUN_DATE} || failed=1
run_one graphrag_bench_novel \
  configs/experiments/amem_no_link_temporal_docqa_graphrag_bench_novel.yaml \
  amem_no_link_temporal_docqa__graphrag_bench_novel__qwen25-7b__llm8008__seed42__top5__${RUN_DATE} || failed=1
run_one msrs_story \
  configs/experiments/amem_no_link_temporal_docqa_msrs_story.yaml \
  amem_no_link_temporal_docqa__msrs_story__qwen25-7b__llm8008__seed42__top5__${RUN_DATE} || failed=1
run_one nq_rear \
  configs/experiments/amem_no_link_temporal_docqa_nq_rear.yaml \
  amem_no_link_temporal_docqa__nq_rear__qwen25-7b__llm8008__seed42__top5__${RUN_DATE} || failed=1

exit "$failed"
