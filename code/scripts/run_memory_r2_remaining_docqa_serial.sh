#!/usr/bin/env bash
# Remaining formal Memory-R2 DocQA cache-build queue.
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
# Keep the in-process MiniLM embedder on GPU 7; vLLM serves the agents on 8008/8009.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-7}"
mkdir -p "${OUTPUT_DIR}/logs" "${CACHE_ROOT}"

run_docqa() {
  local benchmark="$1"
  local config="$2"
  local run_id="memory_r2_docqa__${benchmark}__answer-agent__n1000__seed42__top5__${RUN_TAG}"

  "${PYTHON}" -u scripts/run_document_qa_memory.py \
    --config "${config}" \
    --output-dir "${OUTPUT_DIR}" \
    --run-id "${run_id}" \
    --llm-model "${ANSWER_MODEL}" \
    --llm-base-url "${ANSWER_BASE_URL}" \
    --manager-llm-model "${MANAGER_MODEL}" \
    --manager-llm-base-url "${MANAGER_BASE_URL}" \
    --memory-snapshot-mode save \
    --memory-snapshot-dir "${CACHE_ROOT}/${benchmark}" \
    2>&1 | tee "${OUTPUT_DIR}/logs/${run_id}.console.log"
}

run_docqa hotpotqa configs/experiments/memory_r2_docqa_hotpotqa.yaml
run_docqa nq-rear configs/experiments/memory_r2_docqa_nq_rear.yaml
run_docqa twowikimultihopqa configs/experiments/memory_r2_docqa_twowikimultihopqa.yaml
