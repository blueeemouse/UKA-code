#!/usr/bin/env bash
# Second formal Memory-R2 cache-build queue: conversation-memory benchmarks.
set -euo pipefail

ROOT=/home/lhz/code/LLM-KnowledgeArena
OUTPUT_DIR=/raid5/zhiyangli/LLM-KnowledgeArena-Results
CACHE_ROOT="${OUTPUT_DIR}/cache/memory-r2"
PYTHON="${ROOT}/.venv/bin/python"
RUN_TAG="${RUN_TAG:-formal_cachebuild_v1}"
ANSWER_MODEL=/raid5/lhz/models/Memory-R2-answer-agent
ANSWER_BASE_URL=http://localhost:8009/v1
MANAGER_MODEL=/raid5/lhz/models/Memory-R2
MANAGER_BASE_URL=http://localhost:8008/v1

cd "${ROOT}"
export PYTHONUNBUFFERED=1
# Run the in-process MiniLM embedder on GPU 7; manager and answer requests use
# the separately served vLLM endpoints above.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-7}"
mkdir -p "${OUTPUT_DIR}/logs" "${CACHE_ROOT}"

"${PYTHON}" -u scripts/run_memory_r2_locomo.py \
  --config configs/experiments/memory_r2_locomo.yaml \
  --output-dir "${OUTPUT_DIR}" \
  --run-id "memory_r2__locomo__answer-agent__full__seed42__top10__${RUN_TAG}" \
  --llm-model "${ANSWER_MODEL}" \
  --llm-base-url "${ANSWER_BASE_URL}" \
  --manager-llm-model "${MANAGER_MODEL}" \
  --manager-llm-base-url "${MANAGER_BASE_URL}" \
  --memory-snapshot-mode save \
  --memory-snapshot-dir "${CACHE_ROOT}/locomo" \
  2>&1 | tee "${OUTPUT_DIR}/logs/memory_r2__locomo__answer-agent__full__seed42__top10__${RUN_TAG}.console.log"

"${PYTHON}" -u scripts/run_memory_r2_mab_lme.py \
  --config configs/experiments/memory_r2_mab_lme.yaml \
  --output-dir "${OUTPUT_DIR}" \
  --run-id "memory_r2__mab_lme__answer-agent__full__seed42__top10__${RUN_TAG}" \
  --llm-model "${ANSWER_MODEL}" \
  --llm-base-url "${ANSWER_BASE_URL}" \
  --manager-llm-model "${MANAGER_MODEL}" \
  --manager-llm-base-url "${MANAGER_BASE_URL}" \
  --memory-snapshot-mode save \
  --memory-snapshot-dir "${CACHE_ROOT}/mab-lme" \
  2>&1 | tee "${OUTPUT_DIR}/logs/memory_r2__mab_lme__answer-agent__full__seed42__top10__${RUN_TAG}.console.log"
