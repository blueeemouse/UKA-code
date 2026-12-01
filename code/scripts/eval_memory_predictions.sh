#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [ -z "${CUDA_VISIBLE_DEVICES+x}" ]; then
  export CUDA_VISIBLE_DEVICES=0
fi
export NLTK_DATA="${NLTK_DATA:-/raid5/zhiyangli/LLM-KnowledgeArena-Results/resources/nltk_data}"
export HF_HOME="${HF_HOME:-/raid5/zhiyangli/model/huggingface-cache}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-/raid5/zhiyangli/model/huggingface-cache/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-/raid5/zhiyangli/model/huggingface-cache/transformers}"

PYTHON_BIN="${PYTHON_BIN:-${ROOT_DIR}/.venv-eval/bin/python}"

exec "${PYTHON_BIN}" "${ROOT_DIR}/scripts/eval_memory_predictions.py" "$@"
