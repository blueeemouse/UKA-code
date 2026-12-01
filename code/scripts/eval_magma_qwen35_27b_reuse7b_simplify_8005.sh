#!/usr/bin/env bash
set -euo pipefail

cd /home/lhz/code/LLM-KnowledgeArena
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=''

RESULTS=/raid5/zhiyangli/LLM-KnowledgeArena-Results
URL=http://127.0.0.1:8005/v1
MODEL=/raid5/zhiyangli/model/Qwen2.5-7B-Instruct
LOCOMO=magma__locomo__qwen35-27b__reuse-7b-async-20261119
MAB=magma__mab_lme__qwen35-27b__reuse-7b-async-20261119

curl -fsS "${URL}/models" >/dev/null

bash scripts/eval_memory_predictions.sh \
  --benchmark locomo --categories 1,2,3,4 \
  --predictions "${RESULTS}/predictions/${LOCOMO}.jsonl" \
  --output-dir "${RESULTS}" --simplify \
  --simplify-base-url "${URL}" --simplify-model "${MODEL}" &&
bash scripts/eval_memory_predictions.sh \
  --benchmark mab_lme \
  --predictions "${RESULTS}/predictions/${MAB}.jsonl" \
  --output-dir "${RESULTS}" --simplify \
  --simplify-base-url "${URL}" --simplify-model "${MODEL}"
