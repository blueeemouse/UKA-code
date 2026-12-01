#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-smoke}"
EMBED_GPU="${EMBED_GPU-4}"
CONFIG=configs/experiments/memorybank_locomo_qwen35_27b.yaml
BASE_URL=http://localhost:8013/v1

case "${MODE}" in
    smoke)
        RUN_ID=memorybank__locomo__qwen35-27b__smoke
        EXTRA_ARGS=(--n-samples 1 --run-id "${RUN_ID}")
        ;;
    full)
        EXTRA_ARGS=()
        ;;
    *)
        echo "Usage: $0 [smoke|full]" >&2
        exit 2
        ;;
esac

# GPU 4 is reserved for MiniLM embeddings in the current 3,5,6,7 server layout.
# Set EMBED_GPU= to force CPU embeddings on a four-GPU machine.
CUDA_VISIBLE_DEVICES="${EMBED_GPU}" .venv-mem0/bin/python -u \
    scripts/run_memorybank_locomo.py \
    --config "${CONFIG}" \
    --llm-base-url "${BASE_URL}" \
    --memory-llm-base-url "${BASE_URL}" \
    "${EXTRA_ARGS[@]}"
