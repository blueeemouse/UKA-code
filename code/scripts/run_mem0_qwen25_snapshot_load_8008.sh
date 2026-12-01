#!/usr/bin/env bash
set -euo pipefail

cd /home/lhz/code/LLM-KnowledgeArena
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results
PY=.venv-mem0/bin/python
MODEL=/raid5/zhiyangli/model/Qwen2.5-7B-Instruct
BASE=http://localhost:8008/v1

run_load() {
  local config=$1
  local n_samples=$2
  local scope=$3
  local run_id=$4
  "$PY" -u scripts/run_document_qa_memory.py \
    --config "$config" \
    --n-samples "$n_samples" \
    --scope "$scope" \
    --output-dir "$R" \
    --run-id "$run_id" \
    --llm-base-url "$BASE" \
    --llm-model "$MODEL" \
    --memory-llm-base-url "$BASE" \
    --memory-llm-model "$MODEL" \
    --disable-thinking
}

run_load configs/experiments/mem0_docqa_nq_rear_qwen35_27b_snapshot_load.yaml \
  1000 shared mem0_docqa__nq_rear__qwen25-7b__snapshot-load__8008__20261005
run_load configs/experiments/mem0_docqa_msrs_story_qwen35_27b_snapshot_load.yaml \
  260 shared mem0_docqa__msrs_story__qwen25-7b__snapshot-load__8008__20261005
run_load configs/experiments/mem0_docqa_graphrag_bench_medical_qwen35_27b_snapshot_load.yaml \
  1000 subset mem0_docqa__graphrag_bench_medical__qwen25-7b__snapshot-load__8008__20261005
run_load configs/experiments/mem0_docqa_graphrag_bench_novel_qwen35_27b_snapshot_load.yaml \
  1000 subset mem0_docqa__graphrag_bench_novel__qwen25-7b__snapshot-load__8008__20261005

echo MEM0_QWEN25_SNAPSHOT_LOAD_DONE
