#!/usr/bin/env bash
set -euo pipefail

cd /home/lhz/code/LLM-KnowledgeArena

wait_pid="${1:?usage: $0 CURRENT_GRAPHRAG_JUDGE_PID}"
while kill -0 "$wait_pid" 2>/dev/null; do
  sleep 30
done

base_url="http://127.0.0.1:8014/v1"
model="qwen25-32b-judge"
output_root="results/llm_judge/post_graphrag_unified_qwen25_32b_20260929"
artifact_root="/raid5/zhiyangli/LLM-KnowledgeArena-Results"
methods='Naive RAG,Adaptive-RAG,SubQuery RAG,ReasonRAG,DRAG,RAPTOR,Rerank RAG,GraphRAG,InstructRAG-ICL,Search-R1,RAT,StepSearch,Mem0,Mem0_g,MemGPT,MemoChat,Zep,MemoryBank,MemoryOS,A-Mem'

run_artifact_suite() {
  local benchmark="$1"
  local index="$2"
  local out_dir="$3"
  .venv/bin/python scripts/run_llm_judge_suite.py \
    --artifact-index "$index" \
    --benchmark "$benchmark" \
    --methods "$methods" \
    --judge-protocol unified_llm_score \
    --base-url "$base_url" \
    --model "$model" \
    --output-dir "$out_dir" \
    --workers 4 \
    --timeout 180 \
    --retries 2 \
    --max-tokens 512 \
    --resume
}

echo "Current GraphRAG-Bench judge exited; starting NQ-REAR" >&2
run_artifact_suite \
  nq_rear \
  "$artifact_root/nq_rear_7b_artifacts.md" \
  "$output_root/nq_rear"

echo "NQ-REAR finished; starting MSRS-Story" >&2
run_artifact_suite \
  msrs_story \
  "$artifact_root/msrs_story_7b_artifacts.md" \
  "$output_root/msrs_story"

echo "MSRS-Story finished; building simplified LoCoMo/MAB manifest" >&2
.venv/bin/python scripts/build_simplified_llm_judge_manifest.py \
  --output "$output_root/simplified_manifest.json"

echo "Starting LoCoMo and MAB-LME on existing simplified predictions" >&2
.venv/bin/python scripts/run_llm_judge_suite.py \
  --manifest "$output_root/simplified_manifest.json" \
  --benchmark locomo,mab_lme \
  --base-url "$base_url" \
  --model "$model" \
  --output-dir "$output_root/simplified" \
  --workers 4 \
  --timeout 180 \
  --retries 2 \
  --max-tokens 512 \
  --resume

echo "Post-GraphRAG unified judge queue finished" >&2
