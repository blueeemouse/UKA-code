#!/usr/bin/env bash
set -euo pipefail

cd /home/lhz/code/LLM-KnowledgeArena

export CUDA_VISIBLE_DEVICES=''
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1

OUTPUT_DIR=/raid5/zhiyangli/LLM-KnowledgeArena-Results

run_logged() {
  local log_path="$1"
  shift
  "$@" >"$log_path" 2>&1
}

run_logged /tmp/search-r1-mab-lme-20260918.log \
  .venv/bin/python -u scripts/run_search_r1_memory.py \
  --config configs/experiments/search_r1_mab_lme.yaml \
  --llm-base-url http://127.0.0.1:8007/v1 \
  --output-dir "$OUTPUT_DIR" \
  --run-id search_r1__mab_lme__qwen25-7b-it-v0.3__n300__seed42__top3__20260918

run_logged /tmp/search-r1-2wiki-20260918.log \
  .venv/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/search_r1_docqa_2wikimultihopqa.yaml \
  --llm-base-url http://127.0.0.1:8007/v1 \
  --output-dir "$OUTPUT_DIR" \
  --run-id search_r1__2wikimultihopqa-dev__qwen25-7b-it-v0.3__n1000__seed42__top3__20260918

run_logged /tmp/search-r1-nq-rear-20260918.log \
  .venv/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/search_r1_docqa_nq_rear.yaml \
  --llm-base-url http://127.0.0.1:8007/v1 \
  --scope shared \
  --output-dir "$OUTPUT_DIR" \
  --run-id search_r1__nq_rear__qwen25-7b-it-v0.3__n1000__seed42__top3__20260918

echo "Completed Search-R1 serial run: MAB-LME -> 2Wiki -> NQ-REAR"
