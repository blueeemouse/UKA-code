#!/usr/bin/env bash
set -euo pipefail

cd /home/lhz/code/LLM-KnowledgeArena

export CUDA_VISIBLE_DEVICES=''
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1

OUTPUT_DIR=/raid5/zhiyangli/LLM-KnowledgeArena-Results
LLM_BASE_URL=http://127.0.0.1:8007/v1

run_logged() {
  local log_path="$1"
  shift
  echo "[$(date -Is)] START $log_path"
  "$@" 2>&1 | tee "$log_path"
  echo "[$(date -Is)] DONE $log_path"
}

# All four runs are diagnostics. The existing 500-token main results remain
# untouched and use different run IDs.
run_logged /tmp/search-r1-mab-lme-obs2048-20260919.log \
  .venv/bin/python -u scripts/run_search_r1_memory.py \
  --config configs/experiments/search_r1_mab_lme_obs2048.yaml \
  --llm-base-url "$LLM_BASE_URL" \
  --output-dir "$OUTPUT_DIR" \
  --run-id search_r1__mab_lme__qwen25-7b-it-v0.3__obs2048__n300__seed42__top3__20260919

run_logged /tmp/search-r1-graphrag-medical-obs2048-20260919.log \
  .venv/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/search_r1_docqa_graphrag_bench_medical_obs2048.yaml \
  --llm-base-url "$LLM_BASE_URL" \
  --output-dir "$OUTPUT_DIR" \
  --run-id search_r1__graphrag_bench_medical__qwen25-7b-it-v0.3__obs2048__n1000__seed42__top3__20260919

run_logged /tmp/search-r1-graphrag-novel-obs2048-20260919.log \
  .venv/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/search_r1_docqa_graphrag_bench_novel_obs2048.yaml \
  --llm-base-url "$LLM_BASE_URL" \
  --output-dir "$OUTPUT_DIR" \
  --run-id search_r1__graphrag_bench_novel__qwen25-7b-it-v0.3__obs2048__n1000__seed42__top3__20260919

run_logged /tmp/search-r1-msrs-story-obs2048-20260919.log \
  .venv/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/search_r1_docqa_msrs_story_obs2048.yaml \
  --llm-base-url "$LLM_BASE_URL" \
  --output-dir "$OUTPUT_DIR" \
  --run-id search_r1__msrs_story__qwen25-7b-it-v0.3__obs2048__gen2048__n260__seed42__top3__20260919

echo "Completed Search-R1 observation diagnostic runs: MAB-LME -> GraphRAG Medical -> GraphRAG Novel -> MSRS-Story"
echo "The tmux session is being kept open."
exec bash
