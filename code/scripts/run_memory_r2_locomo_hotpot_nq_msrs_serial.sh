#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/lhz/code/LLM-KnowledgeArena
OUTPUT_DIR=/raid5/zhiyangli/LLM-KnowledgeArena-Results
PYTHON="${ROOT}/.venv/bin/python"

cd "${ROOT}"
export PYTHONUNBUFFERED=1
# The vLLM server is on physical GPU 1; keep the in-process embedding model on GPU 0.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

"${PYTHON}" -u scripts/run_memory_r2_locomo.py \
  --config configs/experiments/memory_r2_locomo.yaml \
  --output-dir "${OUTPUT_DIR}" \
  --run-id memory_r2__locomo__memory-r2-7b__full__seed42__top10__ctxunit20261022

"${PYTHON}" -u scripts/run_document_qa_memory.py \
  --config configs/experiments/memory_r2_docqa_hotpotqa.yaml \
  --output-dir "${OUTPUT_DIR}" \
  --run-id memory_r2_docqa__hotpotqa__memory-r2-7b__n1000__seed42__top5__ctxunit20261022

"${PYTHON}" -u scripts/run_document_qa_memory.py \
  --config configs/experiments/memory_r2_docqa_nq_rear.yaml \
  --output-dir "${OUTPUT_DIR}" \
  --run-id memory_r2_docqa__nq_rear__memory-r2-7b__n1000__seed42__top5__ctxunit20261022

"${PYTHON}" -u scripts/run_document_qa_memory.py \
  --config configs/experiments/memory_r2_docqa_msrs_story.yaml \
  --output-dir "${OUTPUT_DIR}" \
  --run-id memory_r2_docqa__msrs_story__memory-r2-7b__full__seed42__top5__ctxunit20261022
