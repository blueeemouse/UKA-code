#!/usr/bin/env bash
# Run the final Mem0-G 27B inference, then simplify the two completed memory benchmarks.
set -euo pipefail

cd /home/lhz/code/LLM-KnowledgeArena
export CUDA_VISIBLE_DEVICES=4 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false

ROOT=/raid5/zhiyangli/LLM-KnowledgeArena-Results
LLM_27B=http://127.0.0.1:8013/v1
SIMPLIFIER=http://127.0.0.1:8010/v1
SIMPLIFIER_MODEL=/raid5/zhiyangli/model/Qwen2.5-7B-Instruct
GRAPH_STATE="$ROOT/graph_states/mem0_g__2wikimultihopqa-dev__qwen25-7b__graph-parallel-8010-8011__20261012-v3.json"
RUN_ID=mem0_g_docqa__2wikimultihopqa-dev__qwen35-27b__reuse-7bgraph-27bvector__8013__20261013

.venv-mem0_g/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/mem0_g_docqa_twowikimultihopqa_qwen35_27b_reuse_7717.yaml \
  --n-samples 1000 --scope sample --output-dir "$ROOT" --run-id "$RUN_ID" \
  --llm-base-url "$LLM_27B" --memory-llm-base-url "$LLM_27B" \
  --disable-thinking --load-graph-state "$GRAPH_STATE"

CUDA_VISIBLE_DEVICES='' bash scripts/eval_memory_predictions.sh \
  --benchmark locomo \
  --predictions "$ROOT/predictions/mem0_g__locomo__qwen35-27b__reuse-7bgraph-27bvector__8013__20261011.jsonl" \
  --output-dir "$ROOT" --simplify \
  --simplify-base-url "$SIMPLIFIER" --simplify-model "$SIMPLIFIER_MODEL"

CUDA_VISIBLE_DEVICES='' bash scripts/eval_memory_predictions.sh \
  --benchmark mab_lme \
  --predictions "$ROOT/predictions/mem0_g__mab_lme__qwen35-27b__reuse-7bgraph-27bvector__8013__20261011.jsonl" \
  --output-dir "$ROOT" --simplify \
  --simplify-base-url "$SIMPLIFIER" --simplify-model "$SIMPLIFIER_MODEL"
