#!/usr/bin/env bash
set -euo pipefail

cd /home/lhz/code/LLM-KnowledgeArena

export CUDA_VISIBLE_DEVICES=7
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export PYTHON_BIN=/home/lhz/code/LLM-KnowledgeArena/.venv-eval/bin/python

OUTPUT_DIR=/raid5/zhiyangli/LLM-KnowledgeArena-Results
SIMPLIFY_BASE_URL=http://127.0.0.1:8010/v1
SIMPLIFY_MODEL=/raid5/zhiyangli/model/Qwen2.5-7B-Instruct

run_eval() {
  local log_path="$1"
  local benchmark="$2"
  local predictions="$3"
  echo "[$(date -Is)] START $benchmark"
  /home/lhz/code/LLM-KnowledgeArena/scripts/eval_memory_predictions.sh \
    --benchmark "$benchmark" \
    --predictions "$predictions" \
    --output-dir "$OUTPUT_DIR" \
    --simplify \
    --simplify-base-url "$SIMPLIFY_BASE_URL" \
    --simplify-model "$SIMPLIFY_MODEL" 2>&1 | tee "$log_path"
  echo "[$(date -Is)] DONE $benchmark"
}

run_eval \
  /tmp/search-r1-eval-locomo-8010-20260920.log \
  locomo \
  "$OUTPUT_DIR/predictions/search_r1__locomo__qwen25-7b-it-v0.3__cat1-4__full__20260918-r2.jsonl"

run_eval \
  /tmp/search-r1-eval-mab-lme-8010-20260920.log \
  mab_lme \
  "$OUTPUT_DIR/predictions/search_r1__mab_lme__qwen25-7b-it-v0.3__n300__seed42__top3__20260918.jsonl"

echo "Completed Search-R1 LOCOMO and MAB-LME simplification evaluation on 8010."
echo "The tmux session is being kept open."
exec bash
