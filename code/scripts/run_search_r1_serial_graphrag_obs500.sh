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

# Main-comparison setting: keep Search-R1's official 500-token observation
# budget and explicitly use the shared-corpus lifecycle for both GraphRAG-Bench
# subsets. The previous per-sample/obs2048 runs remain diagnostic artifacts.
run_logged /tmp/search-r1-graphrag-medical-obs500-20260920.log \
  .venv/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/search_r1_docqa_graphrag_bench_medical_obs500.yaml \
  --scope shared \
  --llm-base-url "$LLM_BASE_URL" \
  --output-dir "$OUTPUT_DIR" \
  --run-id search_r1__graphrag_bench_medical__qwen25-7b-it-v0.3__obs500__shared__n1000__seed42__top3__20260920

run_logged /tmp/search-r1-graphrag-novel-obs500-20260920.log \
  .venv/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/search_r1_docqa_graphrag_bench_novel_obs500.yaml \
  --scope shared \
  --llm-base-url "$LLM_BASE_URL" \
  --output-dir "$OUTPUT_DIR" \
  --run-id search_r1__graphrag_bench_novel__qwen25-7b-it-v0.3__obs500__shared__n1000__seed42__top3__20260920

echo "Completed Search-R1 GraphRAG-Bench obs500 shared-corpus runs: Medical -> Novel"
echo "The tmux session is being kept open."
exec bash
