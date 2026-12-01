#!/usr/bin/env bash
# Qwen3.5-27B answer-only Mem0-G queue: reuse 7B Neo4j graphs and 27B Mem0 vectors.
set -euo pipefail

cd /home/lhz/code/LLM-KnowledgeArena
export CUDA_VISIBLE_DEVICES=4 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false

ROOT=/raid5/zhiyangli/LLM-KnowledgeArena-Results
LLM=http://127.0.0.1:8013/v1
PY=.venv-mem0_g/bin/python

$PY -u scripts/run_mem0_g_locomo.py \
  --config configs/experiments/mem0_g_locomo_qwen35_27b_reuse.yaml \
  --output-dir "$ROOT" --run-id mem0_g__locomo__qwen35-27b__reuse-7bgraph-27bvector__8013__20261011 \
  --llm-base-url "$LLM" --memory-llm-base-url "$LLM" \
  --load-graph-state /raid5/lhz/neo4j/mem0g/locomo/qwen25-7b-8012/graph_state.json \
  --allow-partial-graph-state

$PY -u scripts/run_mem0_g_longmemeval.py \
  --config configs/experiments/mem0_g_mab_lme_qwen35_27b_reuse.yaml \
  --output-dir "$ROOT" --run-id mem0_g__mab_lme__qwen35-27b__reuse-7bgraph-27bvector__8013__20261011 \
  --llm-base-url "$LLM" --memory-llm-base-url "$LLM" \
  --load-graph-state /raid5/lhz/neo4j/mem0g/mab_lme/qwen25-7b-parallel-8007-8012/graph_state_reuse_partial_all.json \
  --allow-partial-graph-state

$PY -u scripts/run_document_qa_memory.py --config configs/experiments/mem0_g_docqa_hotpotqa_qwen35_27b_reuse.yaml --n-samples 1000 --scope sample --output-dir "$ROOT" --run-id mem0_g_docqa__hotpotqa__qwen35-27b__reuse-7bgraph-27bvector__8013__20261011 --llm-base-url "$LLM" --memory-llm-base-url "$LLM" --disable-thinking --load-graph-state /raid5/zhiyangli/LLM-KnowledgeArena-Results/graph_states/mem0_g_docqa_neo4j__hotpotqa__qwen25-7b__n1000__8012__isolated_gpu7_v2.json
$PY -u scripts/run_document_qa_memory.py --config configs/experiments/mem0_g_docqa_twowikimultihopqa_qwen35_27b_reuse.yaml --n-samples 1000 --scope sample --output-dir "$ROOT" --run-id mem0_g_docqa__2wikimultihopqa-dev__qwen35-27b__reuse-7bgraph-27bvector__8013__20261011 --llm-base-url "$LLM" --memory-llm-base-url "$LLM" --disable-thinking --load-graph-state /raid5/zhiyangli/LLM-KnowledgeArena-Results/graph_states/mem0_g_docqa_neo4j__2wikimultihopqa-dev__qwen25-7b__n1000__8012__isolated_gpu7_v2.json
$PY -u scripts/run_document_qa_memory.py --config configs/experiments/mem0_g_docqa_nq_rear_qwen35_27b_reuse.yaml --n-samples 1000 --scope shared --output-dir "$ROOT" --run-id mem0_g_docqa__nq_rear__qwen35-27b__reuse-7bgraph-27bvector__8013__20261011 --llm-base-url "$LLM" --memory-llm-base-url "$LLM" --disable-thinking --load-graph-state /raid5/lhz/neo4j/mem0g/nq-rear/qwen25-7b-8007/graph_state.json --allow-partial-graph-state
$PY -u scripts/run_document_qa_memory.py --config configs/experiments/mem0_g_docqa_msrs_story_qwen35_27b_reuse.yaml --n-samples 260 --scope shared --output-dir "$ROOT" --run-id mem0_g_docqa__msrs_story__qwen35-27b__reuse-7bgraph-27bvector__8013__20261011 --llm-base-url "$LLM" --memory-llm-base-url "$LLM" --disable-thinking --load-graph-state /raid5/lhz/neo4j/mem0g/msrs-story/qwen25-7b-8007/graph_state.json
$PY -u scripts/run_document_qa_memory.py --config configs/experiments/mem0_g_docqa_graphrag_bench_medical_qwen35_27b_reuse.yaml --n-samples 1000 --scope subset --output-dir "$ROOT" --run-id mem0_g_docqa__graphrag_bench_medical__qwen35-27b__reuse-7bgraph-27bvector__8013__20261011 --llm-base-url "$LLM" --memory-llm-base-url "$LLM" --disable-thinking --load-graph-state /raid5/zhiyangli/LLM-KnowledgeArena-Results/graph_states/mem0_g_docqa_neo4j__graphrag_bench_medical__qwen25-7b__n1000__8011__isolated_20260918.json
$PY -u scripts/run_document_qa_memory.py --config configs/experiments/mem0_g_docqa_graphrag_bench_novel_qwen35_27b_reuse.yaml --n-samples 1000 --scope subset --output-dir "$ROOT" --run-id mem0_g_docqa__graphrag_bench_novel__qwen35-27b__reuse-7bgraph-27bvector__8013__20261011 --llm-base-url "$LLM" --memory-llm-base-url "$LLM" --disable-thinking --load-graph-state /raid5/zhiyangli/LLM-KnowledgeArena-Results/graph_states/mem0_g_docqa_neo4j__graphrag_bench_novel__qwen25-7b__n1000__8011__isolated_20260919.json
