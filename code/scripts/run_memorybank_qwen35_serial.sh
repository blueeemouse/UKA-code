#!/usr/bin/env bash
set -euo pipefail

cd /home/lhz/code/LLM-KnowledgeArena

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4}"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1

RESULTS=/raid5/zhiyangli/LLM-KnowledgeArena-Results
PYTHON_MB=.venv-mem0/bin/python
PYTHON_DOCQA=.venv-amem/bin/python
LLM_URL=http://localhost:8013/v1

run_mab_lme() {
  "$PYTHON_MB" -u scripts/run_memorybank_longmemeval.py \
    --config configs/experiments/memorybank_mab_lme_qwen35_27b.yaml \
    --output-dir "$RESULTS" \
    --llm-base-url "$LLM_URL" \
    --memory-llm-base-url "$LLM_URL"
}

run_docqa() {
  "$PYTHON_DOCQA" -u scripts/run_document_qa_memory.py \
    --config "$1" \
    --output-dir "$RESULTS" \
    --llm-base-url "$LLM_URL" \
    --memory-llm-base-url "$LLM_URL" \
    "${@:2}"
}

# Keep the historical order and dataset-specific scope/sample settings.
run_mab_lme
run_docqa configs/experiments/memorybank_docqa_twowikimultihopqa_qwen35_27b.yaml
run_docqa configs/experiments/memorybank_docqa_hotpotqa_qwen35_27b.yaml
run_docqa configs/experiments/memorybank_docqa_graphrag_bench_medical_qwen35_27b.yaml --scope subset
run_docqa configs/experiments/memorybank_docqa_graphrag_bench_novel_qwen35_27b.yaml --scope subset
run_docqa configs/experiments/memorybank_docqa_nq_rear_qwen35_27b.yaml --n-samples 1000 --scope shared
run_docqa configs/experiments/memorybank_docqa_msrs_story_qwen35_27b.yaml --n-samples 260 --scope shared

echo "SERIAL_QUEUE_EXIT=0"
