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
  "$@" 2>&1 | tee "$log_path"
}

run_logged /tmp/search-r1-msrs-story-20260919.log \
  .venv/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/search_r1_docqa_msrs_story.yaml \
  --llm-base-url http://127.0.0.1:8007/v1 \
  --output-dir "$OUTPUT_DIR" \
  --run-id search_r1__msrs_story__qwen25-7b-it-v0.3__gen2048__n260__seed42__top3__20260919

run_logged /tmp/search-r1-hotpotqa-20260919.log \
  .venv/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/search_r1_docqa_hotpotqa.yaml \
  --llm-base-url http://127.0.0.1:8007/v1 \
  --output-dir "$OUTPUT_DIR" \
  --run-id search_r1__hotpotqa__qwen25-7b-it-v0.3__n1000__seed42__top3__20260919

echo "Completed Search-R1 serial run: MSRS-Story -> HotpotQA"
echo "The tmux session is being kept open. Use Ctrl-D or exit when you are done."
exec bash
