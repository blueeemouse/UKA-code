#!/usr/bin/env bash
set -euo pipefail

# Five independent 7B A-MEM prepare-only workers.  Each gets one of the five
# MAB-LME conversations plus a disjoint 200-sample range from each DocQA set.
# Artifact names are sample/fingerprint based, so workers safely share each
# dataset's snapshot directory.
cd /home/lhz/code/LLM-KnowledgeArena
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1

RESULTS=/raid5/zhiyangli/LLM-KnowledgeArena-Results
PYTHON=.venv-amem/bin/python
MODEL=/raid5/zhiyangli/model/Qwen2.5-7B-Instruct
PORTS=(8006 8007 8008 8009 8012)
RUN_TAG="${1:-$(date +%Y%m%d-%H%M%S)}"

run_worker() {
  local worker="$1" port="$2" start=$((worker * 200)) end=$(((worker + 1) * 200))
  local url="http://127.0.0.1:${port}/v1"
  local prefix="amem_snapshot_build__qwen25-7b__${RUN_TAG}__worker${worker}__port${port}"

  curl -fsS "${url}/models" >/dev/null
  echo "AMEM_ARTIFACT_WORKER_READY worker=${worker} port=${port} range=[${start},${end})"

  "${PYTHON}" -u scripts/run_amem_longmemeval.py \
    --config configs/experiments/amem_snapshot_build_mab_lme_7b_baseline.yaml \
    --output-dir "${RESULTS}" --prepare-only \
    --sample-start "${worker}" --sample-end "$((worker + 1))" \
    --llm-model "${MODEL}" --llm-base-url "${url}" \
    --memory-llm-model "${MODEL}" --memory-llm-base-url "${url}" \
    --disable-thinking --run-id "${prefix}__mab_lme"

  "${PYTHON}" -u scripts/run_document_qa_memory.py \
    --config configs/experiments/amem_docqa_snapshot_build_hotpotqa_7b_baseline.yaml \
    --output-dir "${RESULTS}" --prepare-only \
    --sample-start "${start}" --sample-end "${end}" \
    --llm-model "${MODEL}" --llm-base-url "${url}" \
    --memory-llm-model "${MODEL}" --memory-llm-base-url "${url}" \
    --disable-thinking --run-id "${prefix}__hotpotqa"

  "${PYTHON}" -u scripts/run_document_qa_memory.py \
    --config configs/experiments/amem_docqa_snapshot_build_twowikimultihopqa_7b_baseline.yaml \
    --output-dir "${RESULTS}" --prepare-only \
    --sample-start "${start}" --sample-end "${end}" \
    --llm-model "${MODEL}" --llm-base-url "${url}" \
    --memory-llm-model "${MODEL}" --memory-llm-base-url "${url}" \
    --disable-thinking --run-id "${prefix}__twowikimultihopqa"

  echo "AMEM_ARTIFACT_WORKER_EXIT=0 worker=${worker} port=${port}"
}

for worker in "${!PORTS[@]}"; do
  port="${PORTS[$worker]}"
  run_worker "${worker}" "${port}" >"/tmp/amem-7b-artifact-build-${RUN_TAG}-port${port}.log" 2>&1 &
done

wait
echo "AMEM_ARTIFACT_BUILD_PARALLEL_EXIT=0 tag=${RUN_TAG}"
