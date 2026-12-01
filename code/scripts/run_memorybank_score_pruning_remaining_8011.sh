#!/usr/bin/env bash
# Run the remaining MB-SR benchmarks serially so their answer-stage latency
# measurements do not contend for the same local vLLM server.  Select the
# server with MB_SR_LLM_PORT (defaults to 8011).

set -u

cd /home/lhz/code/LLM-KnowledgeArena
export PYTHONPATH=src
export CUDA_VISIBLE_DEVICES=4

RESULT_ROOT=/raid5/zhiyangli/LLM-KnowledgeArena-Results
LLM_PORT="${MB_SR_LLM_PORT:-8011}"
LLM_URL="http://127.0.0.1:${LLM_PORT}/v1"
PYTHON_BIN=.venv-mem0/bin/python
overall_status=0

run_docqa() {
  local benchmark="$1"
  local config="$2"
  local artifact_dir="$3"
  local run_id="$4"
  echo "=== START ${benchmark} ==="
  "$PYTHON_BIN" scripts/run_document_qa_memory.py \
    --config "$config" \
    --llm-base-url "$LLM_URL" \
    --memory-llm-base-url "$LLM_URL" \
    --memory-snapshot-mode save \
    --memory-snapshot-dir "$artifact_dir" \
    --run-id "$run_id"
  local status=$?
  echo "=== END ${benchmark}: exit=${status} ==="
  if [ "$status" -ne 0 ]; then
    overall_status=1
  fi
}

run_longmemeval() {
  echo "=== START MAB-LME ==="
  "$PYTHON_BIN" scripts/run_memorybank_score_pruning_longmemeval.py \
    --config configs/experiments/memorybank_score_pruning_mab_lme.yaml \
    --llm-base-url "$LLM_URL" \
    --memory-llm-base-url "$LLM_URL" \
    --memory-snapshot-mode save \
    --memory-snapshot-dir "$RESULT_ROOT/artifacts/memorybank_score_pruning/mab_lme" \
    --run-id "memorybank_score_pruning__mab_lme__qwen25-7b-instruct__top10_rho85_save_${LLM_PORT}_20261010"
  local status=$?
  echo "=== END MAB-LME: exit=${status} ==="
  if [ "$status" -ne 0 ]; then
    overall_status=1
  fi
}

run_docqa \
  2WikiMultihopQA-dev \
  configs/experiments/memorybank_score_pruning_docqa_twowikimultihopqa.yaml \
  "$RESULT_ROOT/artifacts/memorybank_score_pruning/2wikimultihopqa-dev" \
  "memorybank_score_pruning_docqa__2wikimultihopqa-dev__qwen25-7b-instruct__top5_rho85_save_${LLM_PORT}_20261010"
run_docqa \
  GraphRAG-Bench-Medical \
  configs/experiments/memorybank_score_pruning_docqa_graphrag_bench_medical.yaml \
  "$RESULT_ROOT/artifacts/memorybank_score_pruning/graphrag_bench_medical" \
  "memorybank_score_pruning_docqa__graphrag_bench_medical__qwen25-7b-instruct__top5_rho85_save_${LLM_PORT}_20261010"
run_docqa \
  GraphRAG-Bench-Novel \
  configs/experiments/memorybank_score_pruning_docqa_graphrag_bench_novel.yaml \
  "$RESULT_ROOT/artifacts/memorybank_score_pruning/graphrag_bench_novel" \
  "memorybank_score_pruning_docqa__graphrag_bench_novel__qwen25-7b-instruct__top5_rho85_save_${LLM_PORT}_20261010"
run_docqa \
  MSRS-Story \
  configs/experiments/memorybank_score_pruning_docqa_msrs_story.yaml \
  "$RESULT_ROOT/artifacts/memorybank_score_pruning/msrs_story" \
  "memorybank_score_pruning_docqa__msrs_story__qwen25-7b-instruct__top5_rho85_save_${LLM_PORT}_20261010"
run_longmemeval

echo "=== ALL REMAINING MB-SR RUNS COMPLETE: exit=${overall_status} ==="
exit "$overall_status"
