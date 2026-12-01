#!/usr/bin/env bash
set -euo pipefail

# Standard existing simplified EM/F1 evaluation for the two conversation
# benchmarks. This is intentionally not the post-hoc LLM-judge pipeline.
cd /home/lhz/code/LLM-KnowledgeArena
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=''

RESULTS=/raid5/zhiyangli/LLM-KnowledgeArena-Results
URL=http://127.0.0.1:8008/v1
MODEL=/raid5/zhiyangli/model/Qwen2.5-7B-Instruct
LOCOMO=amem__locomo__qwen35-27b__baseline-7b-snapshot-load__8013__20261008-remaining-7b-snapshot-load
MAB=amem__mab_lme__qwen35-27b__baseline-7b-snapshot-load__8013__20261008-remaining-7b-snapshot-load

curl -fsS "${URL}/models" >/dev/null
echo "AMEM_7B_SIMPLIFY_MODEL_READY=1"

bash scripts/eval_memory_predictions.sh \
  --benchmark locomo --categories 1,2,3,4 \
  --predictions "${RESULTS}/predictions/${LOCOMO}.jsonl" \
  --output-dir "${RESULTS}" --simplify \
  --simplify-base-url "${URL}" --simplify-model "${MODEL}"

bash scripts/eval_memory_predictions.sh \
  --benchmark mab_lme \
  --predictions "${RESULTS}/predictions/${MAB}.jsonl" \
  --output-dir "${RESULTS}" --simplify \
  --simplify-base-url "${URL}" --simplify-model "${MODEL}"

echo "AMEM_7B_SIMPLIFY_QUEUE_EXIT=0"
