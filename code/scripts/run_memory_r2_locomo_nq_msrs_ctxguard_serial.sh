#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/lhz/code/LLM-KnowledgeArena
OUTPUT_DIR=/raid5/zhiyangli/LLM-KnowledgeArena-Results
BASE_URL=http://localhost:8015/v1
PYTHON="${ROOT}/.venv/bin/python"

cd "${ROOT}"
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

"${PYTHON}" -u scripts/run_memory_r2_locomo.py \
  --config configs/experiments/memory_r2_locomo.yaml \
  --llm-base-url "${BASE_URL}" \
  --manager-llm-base-url "${BASE_URL}" \
  --output-dir "${OUTPUT_DIR}" \
  --run-id memory_r2__locomo__memory-r2-7b__full__seed42__top10__ctxexact20261022

"${PYTHON}" -u scripts/run_document_qa_memory.py \
  --config configs/experiments/memory_r2_docqa_nq_rear.yaml \
  --llm-base-url "${BASE_URL}" \
  --manager-llm-base-url "${BASE_URL}" \
  --output-dir "${OUTPUT_DIR}" \
  --run-id memory_r2_docqa__nq_rear__memory-r2-7b__n1000__seed42__top5__ctxexact20261022

"${PYTHON}" -u scripts/run_document_qa_memory.py \
  --config configs/experiments/memory_r2_docqa_msrs_story.yaml \
  --llm-base-url "${BASE_URL}" \
  --manager-llm-base-url "${BASE_URL}" \
  --output-dir "${OUTPUT_DIR}" \
  --run-id memory_r2_docqa__msrs_story__memory-r2-7b__full__seed42__top5__ctxexact20261022
