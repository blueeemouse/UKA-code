#!/usr/bin/env bash
# Serial prepare-only token/latency collection for missing MemoryOS and Mem0
# benchmarks. MemoryOS uses its documented .venv-amem CPU embedding setup;
# Mem0 uses .venv-mem0 with local embeddings bound to GPU6.
set -uo pipefail

ROOT="/home/lhz/code/LLM-KnowledgeArena"
RESULTS="/raid5/zhiyangli/LLM-KnowledgeArena-Results"
STAMP="20261113_8005_prepare_only"
LOG_DIR="/tmp/memoryos_mem0_prepare_only_8005"
mkdir -p "$LOG_DIR"
cd "$ROOT"
export CUDA_VISIBLE_DEVICES=""
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1

FAILED=()
run_one() {
  local name="$1"; shift
  echo "===== START $name $(date -Is) ====="
  "$@" 2>&1 | tee "$LOG_DIR/${name}.log"
  local rc=${PIPESTATUS[0]}
  echo "===== END $name rc=$rc $(date -Is) ====="
  if (( rc != 0 )); then FAILED+=("$name:$rc"); fi
}

DOCQA=(scripts/run_document_qa_memory.py)
API=(--output-dir "$RESULTS" --llm-base-url http://localhost:8005/v1 --memory-llm-base-url http://localhost:8005/v1 --prepare-only)

if [[ "${SKIP_MEMORYOS_MEDICAL:-0}" != "1" ]]; then
  run_one memoryos_graphrag_medical .venv-amem/bin/python -u "${DOCQA[@]}" --config configs/experiments/memoryos_docqa_graphrag_bench_medical.yaml --n-samples 1000 --scope subset "${API[@]}" --run-id "memoryos_docqa__graphrag_bench_medical__qwen25-7b__prepare-only__${STAMP}"
fi
run_one memoryos_graphrag_novel .venv-amem/bin/python -u "${DOCQA[@]}" --config configs/experiments/memoryos_docqa_graphrag_bench_novel.yaml --n-samples 1000 --scope subset "${API[@]}" --run-id "memoryos_docqa__graphrag_bench_novel__qwen25-7b__prepare-only__${STAMP}"
run_one memoryos_locomo .venv-amem/bin/python -u scripts/run_memoryos_locomo.py --config configs/experiments/memoryos_locomo.yaml --output-dir "$RESULTS" --run-id "memoryos__locomo__qwen25-7b__prepare-only__${STAMP}" --llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct --llm-base-url http://localhost:8005/v1 --memory-llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct --memory-llm-base-url http://localhost:8005/v1 --prepare-only
run_one memoryos_mab_lme .venv-amem/bin/python -u scripts/run_memoryos_longmemeval.py --config configs/experiments/memoryos_mab_lme.yaml --output-dir "$RESULTS" --run-id "memoryos__mab_lme__qwen25-7b__prepare-only__${STAMP}" --llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct --llm-base-url http://localhost:8005/v1 --memory-llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct --memory-llm-base-url http://localhost:8005/v1 --prepare-only

run_one mem0_hotpotqa env CUDA_VISIBLE_DEVICES=6 .venv-mem0/bin/python -u "${DOCQA[@]}" --config configs/experiments/mem0_docqa_hotpotqa.yaml --n-samples 1000 --scope sample "${API[@]}" --run-id "mem0_docqa__hotpotqa__qwen25-7b__prepare-only__${STAMP}"
run_one mem0_2wiki env CUDA_VISIBLE_DEVICES=6 .venv-mem0/bin/python -u "${DOCQA[@]}" --config configs/experiments/mem0_docqa_twowikimultihopqa.yaml --n-samples 1000 --scope sample "${API[@]}" --run-id "mem0_docqa__2wikimultihopqa-dev__qwen25-7b__prepare-only__${STAMP}"
run_one mem0_graphrag_medical env CUDA_VISIBLE_DEVICES=6 .venv-mem0/bin/python -u "${DOCQA[@]}" --config configs/experiments/mem0_docqa_graphrag_bench_medical.yaml --n-samples 1000 --scope subset "${API[@]}" --run-id "mem0_docqa__graphrag_bench_medical__qwen25-7b__prepare-only__${STAMP}"
run_one mem0_graphrag_novel env CUDA_VISIBLE_DEVICES=6 .venv-mem0/bin/python -u "${DOCQA[@]}" --config configs/experiments/mem0_docqa_graphrag_bench_novel.yaml --n-samples 1000 --scope subset "${API[@]}" --run-id "mem0_docqa__graphrag_bench_novel__qwen25-7b__prepare-only__${STAMP}"
run_one mem0_locomo env CUDA_VISIBLE_DEVICES=6 .venv-mem0/bin/python -u scripts/run_mem0_locomo.py --config configs/experiments/mem0_locomo.yaml --output-dir "$RESULTS" --run-id "mem0__locomo__qwen25-7b__prepare-only__${STAMP}" --llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct --llm-base-url http://localhost:8005/v1 --memory-llm-base-url http://localhost:8005/v1 --prepare-only
run_one mem0_mab_lme env CUDA_VISIBLE_DEVICES=6 .venv-mem0/bin/python -u scripts/run_mem0_longmemeval.py --config configs/experiments/mem0_mab_lme.yaml --output-dir "$RESULTS" --run-id "mem0__mab_lme__qwen25-7b__prepare-only__${STAMP}" --llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct --llm-base-url http://localhost:8005/v1 --memory-llm-base-url http://localhost:8005/v1 --prepare-only

printf 'FAILED_RUNS=%s\n' "${FAILED[*]:-none}"
