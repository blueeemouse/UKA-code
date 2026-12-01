#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/lhz/code/LLM-KnowledgeArena
OUTPUT_DIR=/raid5/zhiyangli/LLM-KnowledgeArena-Results
BASE_URL=http://localhost:8010/v1
PYTHON="${ROOT}/.venv/bin/python"
RUN_TAG="${RUN_TAG:-ctxunit20261022}"

cd "${ROOT}"
export PYTHONUNBUFFERED=1
# Keep the in-process embedding model on GPU 0. This queue uses port 8010 and
# runs independently from the other serial queue on port 8015.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

"${PYTHON}" -u scripts/run_memory_r2_mab_lme.py \
  --config configs/experiments/memory_r2_mab_lme.yaml \
  --llm-base-url "${BASE_URL}" \
  --manager-llm-base-url "${BASE_URL}" \
  --output-dir "${OUTPUT_DIR}" \
  --run-id "memory_r2__mab_lme__memory-r2-7b__full__seed42__top10__${RUN_TAG}"

"${PYTHON}" -u scripts/run_document_qa_memory.py \
  --config configs/experiments/memory_r2_docqa_graphrag_bench_medical.yaml \
  --llm-base-url "${BASE_URL}" \
  --manager-llm-base-url "${BASE_URL}" \
  --output-dir "${OUTPUT_DIR}" \
  --run-id "memory_r2_docqa__graphrag_bench_medical__memory-r2-7b__n1000__seed42__top5__${RUN_TAG}"

"${PYTHON}" -u scripts/run_document_qa_memory.py \
  --config configs/experiments/memory_r2_docqa_graphrag_bench_novel.yaml \
  --llm-base-url "${BASE_URL}" \
  --manager-llm-base-url "${BASE_URL}" \
  --output-dir "${OUTPUT_DIR}" \
  --run-id "memory_r2_docqa__graphrag_bench_novel__memory-r2-7b__n1000__seed42__top5__${RUN_TAG}"

"${PYTHON}" -u scripts/run_document_qa_memory.py \
  --config configs/experiments/memory_r2_docqa_twowikimultihopqa.yaml \
  --llm-base-url "${BASE_URL}" \
  --manager-llm-base-url "${BASE_URL}" \
  --output-dir "${OUTPUT_DIR}" \
  --run-id "memory_r2_docqa__twowikimultihopqa__memory-r2-7b__n1000__seed42__top5__${RUN_TAG}"
