#!/usr/bin/env bash
set -u

ROOT="/home/lhz/code/LLM-KnowledgeArena"
OUT="/raid5/zhiyangli/benchmark/MemoryAgentBench/results/mab-lme-speed-8007"
DATA="/raid5/zhiyangli/benchmark/MemoryAgentBench/data/longmemeval_s.jsonl"
MODEL="/raid5/zhiyangli/model/Qwen2.5-7B-Instruct"
EMBED="/raid5/zhiyangli/model/all-MiniLM-L6-v2"
BASE_URL="http://localhost:8007/v1"
TIMEOUT_SECONDS="${MAB_METHOD_TIMEOUT:-3600}"

mkdir -p "$OUT/logs"
cd "$ROOT"

run_one() {
    local method="$1"
    local venv="$2"
    echo "===== START ${method} $(date -Is) =====" | tee "$OUT/logs/${method}.log"
    timeout --signal=TERM "$TIMEOUT_SECONDS" \
        "$venv/bin/python" scripts/run_memoryagentbench_lme_speed_smoke.py \
        --method "$method" \
        --data-path "$DATA" \
        --context-index 0 \
        --llm-model "$MODEL" \
        --llm-base-url "$BASE_URL" \
        --embed-model "$EMBED" \
        --output-dir "$OUT/runtime" \
        2>&1 | tee -a "$OUT/logs/${method}.log"
    local status=${PIPESTATUS[0]}
    echo "===== END ${method} status=${status} $(date -Is) =====" | tee -a "$OUT/logs/${method}.log"
}

# Deliberately serial: all methods use the same local 7B endpoint on port 8007.
run_one mem0 .venv-mem0
run_one mem0_g .venv-mem0_g
run_one amem .venv-amem
run_one raptor .venv-raptor

echo "===== ALL METHODS FINISHED $(date -Is) ====="
