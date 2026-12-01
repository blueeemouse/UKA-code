#!/usr/bin/env bash
# Resume only the Mem0 prepare-only tasks that were incomplete after the
# 2026-11-14 server power loss. New run IDs keep the interrupted Novel runtime
# separate from this retry.
set -uo pipefail

ROOT="/home/lhz/code/LLM-KnowledgeArena"
RESULTS="/raid5/zhiyangli/LLM-KnowledgeArena-Results"
STAMP="20261116_restart1"
LOG_DIR="/tmp/mem0_prepare_only_8005_20261116"
mkdir -p "$LOG_DIR"
cd "$ROOT"
export CUDA_VISIBLE_DEVICES=6 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1

FAILED=()
run_one() {
  local name="$1"; shift
  echo "===== START $name $(date -Is) ====="
  "$@" 2>&1 | tee "$LOG_DIR/${name}.log"
  local rc=${PIPESTATUS[0]}
  echo "===== END $name rc=$rc $(date -Is) ====="
  if (( rc != 0 )); then FAILED+=("$name:$rc"); fi
}

DOCQA=scripts/run_document_qa_memory.py
API=(--output-dir "$RESULTS" --llm-base-url http://localhost:8005/v1 --memory-llm-base-url http://localhost:8005/v1 --prepare-only)

run_one mem0_graphrag_novel .venv-mem0/bin/python -u "$DOCQA" --config configs/experiments/mem0_docqa_graphrag_bench_novel.yaml --n-samples 1000 --scope subset "${API[@]}" --run-id "mem0_docqa__graphrag_bench_novel__qwen25-7b__prepare-only__${STAMP}"
run_one mem0_locomo .venv-mem0/bin/python -u scripts/run_mem0_locomo.py --config configs/experiments/mem0_locomo.yaml --output-dir "$RESULTS" --run-id "mem0__locomo__qwen25-7b__prepare-only__${STAMP}" --llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct --llm-base-url http://localhost:8005/v1 --memory-llm-base-url http://localhost:8005/v1 --prepare-only
run_one mem0_mab_lme .venv-mem0/bin/python -u scripts/run_mem0_longmemeval.py --config configs/experiments/mem0_mab_lme.yaml --output-dir "$RESULTS" --run-id "mem0__mab_lme__qwen25-7b__prepare-only__${STAMP}" --llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct --llm-base-url http://localhost:8005/v1 --memory-llm-base-url http://localhost:8005/v1 --prepare-only

printf 'FAILED_RUNS=%s\n' "${FAILED[*]:-none}"
