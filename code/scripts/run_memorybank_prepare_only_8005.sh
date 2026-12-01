#!/usr/bin/env bash
set -euo pipefail

# Prepare-only accounting runs for MemoryBank on the currently available 7B
# endpoint.  No answer generation, predictions, or QA traces are produced.
ROOT="/home/lhz/code/LLM-KnowledgeArena"
RESULTS="/raid5/zhiyangli/LLM-KnowledgeArena-Results"
PYTHON="${ROOT}/.venv-mem0/bin/python"
MODEL="/raid5/zhiyangli/model/Qwen2.5-7B-Instruct"
URL="http://127.0.0.1:8005/v1"
STAMP="20261111"

run_prepare() {
  local config="$1"
  local run_id="$2"
  "${PYTHON}" -u "${ROOT}/scripts/run_document_qa_memory.py" \
    --config "${ROOT}/${config}" \
    --prepare-only \
    --output-dir "${RESULTS}" \
    --run-id "${run_id}" \
    --llm-base-url "${URL}" \
    --memory-llm-base-url "${URL}" \
    --memory-llm-model "${MODEL}"
}

# Shared-corpus NQ is the serial bottleneck, so start it first.
run_prepare configs/experiments/memorybank_docqa_nq_rear.yaml \
  "memorybank_docqa__nq_rear__qwen25-7b__prepare-only__8005__${STAMP}"
run_prepare configs/experiments/memorybank_docqa_graphrag_bench_novel.yaml \
  "memorybank_docqa__graphrag_bench_novel__qwen25-7b__prepare-only__8005__${STAMP}"
run_prepare configs/experiments/memorybank_docqa_hotpotqa.yaml \
  "memorybank_docqa__hotpotqa__qwen25-7b__prepare-only__8005__${STAMP}"
run_prepare configs/experiments/memorybank_docqa_twowikimultihopqa.yaml \
  "memorybank_docqa__2wikimultihopqa-dev__qwen25-7b__prepare-only__8005__${STAMP}"
run_prepare configs/experiments/memorybank_docqa_graphrag_bench_medical.yaml \
  "memorybank_docqa__graphrag_bench_medical__qwen25-7b__prepare-only__8005__${STAMP}"
run_prepare configs/experiments/memorybank_docqa_msrs_story.yaml \
  "memorybank_docqa__msrs_story__qwen25-7b__prepare-only__8005__${STAMP}"
