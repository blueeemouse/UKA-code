#!/usr/bin/env bash
set -euo pipefail

cd /home/lhz/code/LLM-KnowledgeArena
PY=/raid5/lhz/venvs/LLM-KnowledgeArena/.venv-amem/bin/python
RESULTS=/raid5/zhiyangli/LLM-KnowledgeArena-Results

# MAGMA's local MiniLM query encoder is CPU-only in .venv-amem today. If this
# environment gains CUDA support, constrain its embedding work to GPU 0.
export CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1

"$PY" scripts/run_document_qa_memory.py \
  --config configs/experiments/magma_docqa_hotpotqa_qwen35_27b_reuse7b_async.yaml \
  --output-dir "$RESULTS" \
  --run-id magma_docqa__hotpotqa__qwen35-27b__reuse-7b-async-20261119

"$PY" scripts/run_document_qa_memory.py \
  --config configs/experiments/magma_docqa_nq_rear_qwen35_27b_reuse7b_async.yaml \
  --output-dir "$RESULTS" \
  --run-id magma_docqa__nq_rear__qwen35-27b__reuse-7b-async-20261119

"$PY" scripts/run_document_qa_memory.py \
  --config configs/experiments/magma_docqa_twowikimultihopqa_qwen35_27b_reuse7b_async.yaml \
  --output-dir "$RESULTS" \
  --run-id magma_docqa__twowikimultihopqa__qwen35-27b__reuse-7b-async-20261119

"$PY" scripts/run_document_qa_memory.py \
  --config configs/experiments/magma_docqa_graphrag_bench_medical_qwen35_27b_reuse7b_async.yaml \
  --output-dir "$RESULTS" \
  --run-id magma_docqa__graphrag_bench_medical__qwen35-27b__reuse-7b-async-20261119

"$PY" scripts/run_document_qa_memory.py \
  --config configs/experiments/magma_docqa_graphrag_bench_novel_qwen35_27b_reuse7b_async.yaml \
  --output-dir "$RESULTS" \
  --run-id magma_docqa__graphrag_bench_novel__qwen35-27b__reuse-7b-async-20261119

"$PY" scripts/run_document_qa_memory.py \
  --config configs/experiments/magma_docqa_msrs_story_qwen35_27b_reuse7b_async.yaml \
  --output-dir "$RESULTS" \
  --run-id magma_docqa__msrs_story__qwen35-27b__reuse-7b-async-20261119

"$PY" scripts/run_magma_locomo.py \
  --config configs/experiments/magma_locomo_qwen35_27b_reuse7b_async.yaml \
  --output-dir "$RESULTS" \
  --run-id magma__locomo__qwen35-27b__reuse-7b-async-20261119

"$PY" scripts/run_magma_mab_lme.py \
  --config configs/experiments/magma_mab_lme_qwen35_27b_reuse7b_async.yaml \
  --output-dir "$RESULTS" \
  --run-id magma__mab_lme__qwen35-27b__reuse-7b-async-20261119
