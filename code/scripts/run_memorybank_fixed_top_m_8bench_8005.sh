#!/usr/bin/env bash
# Serial fixed-top-m comparison across the eight MB-SR benchmarks.
# All runs load the existing MB-SR prepare artifacts; no prepare rebuilds.

set -u
cd /home/lhz/code/LLM-KnowledgeArena
export PYTHONPATH=src
export CUDA_VISIBLE_DEVICES=4

RESULT_ROOT=/raid5/zhiyangli/LLM-KnowledgeArena-Results
LLM_URL=http://127.0.0.1:8005/v1
PYTHON_BIN=.venv-mem0/bin/python
overall_status=0

run_docqa() {
  local benchmark="$1" config="$2" artifact_dir="$3" run_id="$4"
  echo "=== START ${benchmark} $(date -Is) ==="
  "$PYTHON_BIN" scripts/run_document_qa_memory.py \
    --config "$config" \
    --llm-base-url "$LLM_URL" \
    --memory-llm-base-url "$LLM_URL" \
    --memory-snapshot-mode load \
    --memory-snapshot-dir "$artifact_dir" \
    --run-id "$run_id"
  local status=$?
  echo "=== END ${benchmark}: exit=${status} $(date -Is) ==="
  if [ "$status" -ne 0 ]; then overall_status=1; fi
}

run_memory() {
  local benchmark="$1" script="$2" config="$3" artifact_dir="$4" run_id="$5"
  echo "=== START ${benchmark} $(date -Is) ==="
  "$PYTHON_BIN" "$script" \
    --config "$config" \
    --llm-base-url "$LLM_URL" \
    --memory-llm-base-url "$LLM_URL" \
    --memory-snapshot-mode load \
    --memory-snapshot-dir "$artifact_dir" \
    --run-id "$run_id"
  local status=$?
  echo "=== END ${benchmark}: exit=${status} $(date -Is) ==="
  if [ "$status" -ne 0 ]; then overall_status=1; fi
}

run_memory "LoCoMo" scripts/run_memorybank_fixed_top_m_locomo.py \
  configs/experiments/memorybank_fixed_top_m_locomo.yaml \
  "$RESULT_ROOT/artifacts/memorybank_score_pruning/locomo" \
  "memorybank_fixed_top_m__locomo__qwen25-7b-instruct__snapshot_load_8005_20261120"

run_docqa "NQ-REAR" configs/experiments/memorybank_docqa_fixed_top_m_nq_rear.yaml \
  "$RESULT_ROOT/artifacts/memorybank_score_pruning/nq_rear" \
  "memorybank_docqa_fixed_top_m__nq_rear__qwen25-7b-instruct__snapshot_load_8005_20261120"
run_docqa "HotpotQA" configs/experiments/memorybank_docqa_fixed_top_m_hotpotqa.yaml \
  "$RESULT_ROOT/artifacts/memorybank_score_pruning/hotpotqa" \
  "memorybank_docqa_fixed_top_m__hotpotqa__qwen25-7b-instruct__snapshot_load_8005_20261120"
run_docqa "2WikiMultihopQA-dev" configs/experiments/memorybank_docqa_fixed_top_m_twowikimultihopqa.yaml \
  "$RESULT_ROOT/artifacts/memorybank_score_pruning/2wikimultihopqa-dev" \
  "memorybank_docqa_fixed_top_m__2wikimultihopqa-dev__qwen25-7b-instruct__snapshot_load_8005_20261120"
run_docqa "GraphRAG-Bench Medical" configs/experiments/memorybank_docqa_fixed_top_m_graphrag_bench_medical.yaml \
  "$RESULT_ROOT/artifacts/memorybank_score_pruning/graphrag_bench_medical" \
  "memorybank_docqa_fixed_top_m__graphrag_bench_medical__qwen25-7b-instruct__snapshot_load_8005_20261120"
run_docqa "GraphRAG-Bench Novel" configs/experiments/memorybank_docqa_fixed_top_m_graphrag_bench_novel.yaml \
  "$RESULT_ROOT/artifacts/memorybank_score_pruning/graphrag_bench_novel" \
  "memorybank_docqa_fixed_top_m__graphrag_bench_novel__qwen25-7b-instruct__snapshot_load_8005_20261120"
run_docqa "MSRS-Story" configs/experiments/memorybank_docqa_fixed_top_m_msrs_story.yaml \
  "$RESULT_ROOT/artifacts/memorybank_score_pruning/msrs_story" \
  "memorybank_docqa_fixed_top_m__msrs_story__qwen25-7b-instruct__snapshot_load_8005_20261120"
run_memory "MAB-LME" scripts/run_memorybank_fixed_top_m_longmemeval.py \
  configs/experiments/memorybank_fixed_top_m_mab_lme.yaml \
  "$RESULT_ROOT/artifacts/memorybank_score_pruning/mab_lme" \
  "memorybank_fixed_top_m__mab_lme__qwen25-7b-instruct__snapshot_load_8005_20261120"

echo "=== ALL FIXED-TOP-M RUNS COMPLETE: exit=${overall_status} $(date -Is) ==="
exit "$overall_status"
