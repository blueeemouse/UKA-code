#!/usr/bin/env bash
set -euo pipefail

cd /home/lhz/code/LLM-KnowledgeArena
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=''

RESULTS=/raid5/zhiyangli/LLM-KnowledgeArena-Results
URL=http://127.0.0.1:8005/v1
MODEL=/raid5/zhiyangli/model/Qwen2.5-7B-Instruct

curl -fsS "${URL}/models" >/dev/null

echo "=== START LoCoMo fixed-top-m simplified evaluation $(date -Is) ==="
bash scripts/eval_memory_predictions.sh \
  --benchmark locomo --categories 1,2,3,4 \
  --predictions "${RESULTS}/predictions/memorybank_fixed_top_m__locomo__qwen25-7b-instruct__snapshot_load_8005_20261120.jsonl" \
  --output-dir "${RESULTS}" --simplify --no-semantic \
  --simplify-base-url "${URL}" --simplify-model "${MODEL}"
echo "=== END LoCoMo fixed-top-m simplified evaluation $(date -Is) ==="

echo "=== START MAB-LME fixed-top-m simplified evaluation $(date -Is) ==="
bash scripts/eval_memory_predictions.sh \
  --benchmark mab_lme \
  --predictions "${RESULTS}/predictions/memorybank_fixed_top_m__mab_lme__qwen25-7b-instruct__snapshot_load_8005_20261120.jsonl" \
  --output-dir "${RESULTS}" --simplify --no-semantic \
  --simplify-base-url "${URL}" --simplify-model "${MODEL}"
echo "=== END MAB-LME fixed-top-m simplified evaluation $(date -Is) ==="
