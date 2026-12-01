#!/usr/bin/env bash
set -euo pipefail

RESULTS_ROOT=/raid5/zhiyangli/LLM-KnowledgeArena-Results
PREDICTIONS_ROOT="$RESULTS_ROOT/predictions"
NLTK_DATA="$RESULTS_ROOT/resources/nltk_data"
export NLTK_DATA

mkdir -p "$RESULTS_ROOT/logs"
exec > >(tee -a "$RESULTS_ROOT/logs/simplify-ts-v1-8006.log") 2>&1

run_one() {
    local benchmark="$1"
    local stem="$2"
    echo "[start] $benchmark $stem"
    CUDA_VISIBLE_DEVICES="" \
    TRANSFORMERS_OFFLINE=1 \
    HF_HUB_OFFLINE=1 \
    PYTHONUNBUFFERED=1 \
    .venv/bin/python -u scripts/eval_memory_predictions.py \
        --benchmark "$benchmark" \
        --predictions "$PREDICTIONS_ROOT/$stem.jsonl" \
        --output-dir "$RESULTS_ROOT" \
        --semantic-model /raid5/zhiyangli/model/all-MiniLM-L6-v2 \
        --no-semantic \
        --simplify \
        --simplify-base-url http://127.0.0.1:8006/v1 \
        --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
    echo "[done] $benchmark $stem"
}

run_one locomo naive_rag__locomo__qwen25-7b__ctx-ts-v1__20260917-single-gpu
run_one locomo rerank_rag__locomo__qwen25-7b__ctx-ts-v1__20260917-single-gpu
run_one locomo subquery_rag__locomo__qwen25-7b__ctx-ts-v1__20260917-single-gpu
run_one locomo adaptive_rag__locomo__qwen25-7b__ctx-ts-v1__20260917-single-gpu
run_one locomo ircot__locomo__qwen25-7b__ctx-ts-v1__20260917-single-gpu
run_one locomo rat__locomo__qwen25-7b__ctx-ts-v1__20260917-single-gpu
run_one locomo raptor__locomo__qwen25-7b__ctx-ts-v1__20260917-single-gpu
run_one locomo graphrag_ms__locomo__qwen25-7b__ctx-ts-v1__20260918-embed8017

run_one mab_lme naive_rag__mab_lme__qwen25-7b__ctx-ts-v1__20260917-single-gpu
run_one mab_lme rerank_rag__mab_lme__qwen25-7b__ctx-ts-v1__20260917-single-gpu
run_one mab_lme subquery_rag__mab_lme__qwen25-7b__ctx-ts-v1__20260917-single-gpu
run_one mab_lme adaptive_rag__mab_lme__qwen25-7b__ctx-ts-v1__20260917-single-gpu
run_one mab_lme ircot__mab_lme__qwen25-7b__ctx-ts-v1__20260917-single-gpu
run_one mab_lme rat__mab_lme__qwen25-7b__ctx-ts-v1__20260917-single-gpu
run_one mab_lme raptor__mab_lme__qwen25-7b__ctx-ts-v1__20260917-single-gpu
run_one mab_lme graphrag_ms__mab_lme__qwen25-7b__ctx-ts-v1__20260918-embed8017

echo "[all-done]"
