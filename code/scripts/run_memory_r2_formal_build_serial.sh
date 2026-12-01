#!/usr/bin/env bash
# First-pass Memory-R2 cache build queue. Runs serially because both stages
# share the two served vLLM models.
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
# The served agents use their configured endpoints; place the local MiniLM
# embedding model in the runner process on GPU 7.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-7}"
mkdir -p "${OUTPUT_DIR}/logs" "${CACHE_ROOT}"

run_docqa() {
  local benchmark="$1"
  local config="$2"
  local run_id="memory_r2_docqa__${benchmark}__answer-agent__n1000__seed42__top5__${RUN_TAG}"
  local cache_dir="${CACHE_ROOT}/${benchmark}"

  "${PYTHON}" -u scripts/run_document_qa_memory.py \
    --config "${config}" \
    --output-dir "${OUTPUT_DIR}" \
    --run-id "${run_id}" \
    --llm-model "${ANSWER_MODEL}" \
    --llm-base-url "${ANSWER_BASE_URL}" \
    --manager-llm-model "${MANAGER_MODEL}" \
    --manager-llm-base-url "${MANAGER_BASE_URL}" \
    --memory-snapshot-mode save \
    --memory-snapshot-dir "${cache_dir}" \
    2>&1 | tee "${OUTPUT_DIR}/logs/${run_id}.console.log"
}

run_docqa graphrag-medical configs/experiments/memory_r2_docqa_graphrag_bench_medical.yaml
run_docqa msrs-story configs/experiments/memory_r2_docqa_msrs_story.yaml
run_docqa graphrag-novel configs/experiments/memory_r2_docqa_graphrag_bench_novel.yaml
