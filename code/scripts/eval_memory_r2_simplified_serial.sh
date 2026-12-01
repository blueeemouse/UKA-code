#!/usr/bin/env bash
# Post-hoc lexical evaluation with Qwen2.5-7B-Instruct answer simplification.
set -euo pipefail

ROOT=/home/lhz/code/LLM-KnowledgeArena
RESULTS=/raid5/zhiyangli/LLM-KnowledgeArena-Results
PYTHON="${ROOT}/.venv-eval/bin/python"
SIMPLIFY_URL=http://localhost:8009/v1
SIMPLIFY_MODEL=/raid5/zhiyangli/model/Qwen2.5-7B-Instruct

cd "${ROOT}"
export PYTHONUNBUFFERED=1
export NLTK_DATA="${RESULTS}/resources/nltk_data"

run_eval() {
  local benchmark="$1"
  local run_id="$2"
  "${PYTHON}" -u scripts/eval_memory_predictions.py \
    --benchmark "${benchmark}" \
    --predictions "${RESULTS}/predictions/${run_id}.jsonl" \
    --output-dir "${RESULTS}" \
    --no-semantic \
    --simplify \
    --simplify-base-url "${SIMPLIFY_URL}" \
    --simplify-model "${SIMPLIFY_MODEL}" \
    2>&1 | tee "${RESULTS}/logs/${run_id}.simplified_eval_8009.log"
}

run_eval locomo memory_r2__locomo__answer-agent__full__seed42__top10__formal_cachebuild_v1
run_eval mab_lme memory_r2__mab_lme__answer-agent__full__seed42__top10__formal_cachebuild_v1
