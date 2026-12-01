#!/usr/bin/env bash
set -euo pipefail

ROOT="/raid5/zhiyangli/LLM-KnowledgeArena"
OUT="/raid5/zhiyangli/LLM-KnowledgeArena-Results"
LOG_DIR="/tmp/qwen14b_frames_2wiki_20260721"
PY="/raid5/zhiyangli/anaconda3/envs/adaptiverag/bin/python"
GPH_PY="/raid5/zhiyangli/anaconda3/envs/graphrag/bin/python"
MODEL="/raid5/zhiyangli/model/Qwen2.5-14B-Instruct"
BASE_URL="http://127.0.0.1:8010/v1"
EMBED_URL="http://127.0.0.1:8003/v1"
DATE_TAG="20260721"
FRAMES_ROOT="/raid5/zhiyangli/benchmark/frames-benchmark"
FRAMES_CACHE="${FRAMES_ROOT}/wiki_articles.local_qa_parquet.jsonl"
TWOWIKI_ROOT="/raid5/zhiyangli/benchmark/2WikiMultihopQA"
RETRIEVER_DEVICE="cpu"

mkdir -p "$LOG_DIR"
cd "$ROOT"

run_eval() {
  local run_id="$1"
  shift
  local metric="$OUT/metrics/${run_id}.json"
  local log="$LOG_DIR/${run_id}.log"
  if [[ -s "$metric" ]]; then
    echo "[$(date -Is)] SKIP existing $run_id"
    return 0
  fi
  echo "[$(date -Is)] START $run_id"
  "$@" >"$log" 2>&1
  echo "[$(date -Is)] DONE  $run_id"
}

run_frames_dense_agentic() {
  run_eval "naive_rag__frames_localwiki__qwen25-14b-instruct__n172__top5__8010__${DATE_TAG}" \
    "$PY" -m scripts.run_frames_bench \
      --method naive_rag --n -1 --skip-missing-articles \
      --root "$FRAMES_ROOT" --frames-article-cache "$FRAMES_CACHE" \
      --top-k 5 --device "$RETRIEVER_DEVICE" \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "naive_rag__frames_localwiki__qwen25-14b-instruct__n172__top5__8010__${DATE_TAG}" --no-traces

  run_eval "rerank_rag__frames_localwiki__qwen25-14b-instruct__n172__top10to5__8010__${DATE_TAG}" \
    "$PY" -m scripts.run_frames_bench \
      --method rerank_rag --n -1 --skip-missing-articles \
      --root "$FRAMES_ROOT" --frames-article-cache "$FRAMES_CACHE" \
      --retrieve-top-k 10 --rerank-top-k 5 --device "$RETRIEVER_DEVICE" --rerank-device "$RETRIEVER_DEVICE" \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "rerank_rag__frames_localwiki__qwen25-14b-instruct__n172__top10to5__8010__${DATE_TAG}" --no-traces

  run_eval "subquery_rag__frames_localwiki__qwen25-14b-instruct__n172__top5__8010__${DATE_TAG}" \
    "$PY" -m scripts.run_frames_bench \
      --method subquery_rag --n -1 --skip-missing-articles \
      --root "$FRAMES_ROOT" --frames-article-cache "$FRAMES_CACHE" \
      --top-k 5 --device "$RETRIEVER_DEVICE" \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "subquery_rag__frames_localwiki__qwen25-14b-instruct__n172__top5__8010__${DATE_TAG}" --no-traces

  run_eval "adaptive_rag__frames_localwiki__qwen25-14b-instruct__n172__top5_steps2__8010__${DATE_TAG}" \
    "$PY" -m scripts.run_frames_bench \
      --method adaptive_rag --n -1 --skip-missing-articles \
      --root "$FRAMES_ROOT" --frames-article-cache "$FRAMES_CACHE" \
      --top-k 5 --multi-step-max-steps 2 --device "$RETRIEVER_DEVICE" \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "adaptive_rag__frames_localwiki__qwen25-14b-instruct__n172__top5_steps2__8010__${DATE_TAG}" --no-traces

  run_eval "react__frames_localwiki__qwen25-14b-instruct__n172__steps6__8010__${DATE_TAG}" \
    "$PY" -m scripts.run_frames_bench \
      --method react --n -1 --skip-missing-articles \
      --root "$FRAMES_ROOT" --frames-article-cache "$FRAMES_CACHE" \
      --react-max-steps 6 \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "react__frames_localwiki__qwen25-14b-instruct__n172__steps6__8010__${DATE_TAG}" --no-traces

  run_eval "ircot__frames_localwiki__qwen25-14b-instruct__n172__top5_steps4_fixed__8010__${DATE_TAG}" \
    "$PY" -m scripts.run_frames_bench \
      --method ircot --n -1 --skip-missing-articles \
      --root "$FRAMES_ROOT" --frames-article-cache "$FRAMES_CACHE" \
      --top-k 5 --ircot-max-steps 4 --device "$RETRIEVER_DEVICE" \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "ircot__frames_localwiki__qwen25-14b-instruct__n172__top5_steps4_fixed__8010__${DATE_TAG}" --no-traces

  run_eval "rat__frames_localwiki__qwen25-14b-instruct__n172__top5_steps4__8010__${DATE_TAG}" \
    "$PY" -m scripts.run_frames_bench \
      --method rat --n -1 --skip-missing-articles \
      --root "$FRAMES_ROOT" --frames-article-cache "$FRAMES_CACHE" \
      --top-k 5 --rat-max-steps 4 --device "$RETRIEVER_DEVICE" \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "rat__frames_localwiki__qwen25-14b-instruct__n172__top5_steps4__8010__${DATE_TAG}" --no-traces
}

run_2wiki_dense_agentic() {
  for method in naive_rag rerank_rag subquery_rag adaptive_rag react ircot rat; do
    local cfg="top5"
    local extra=()
    if [[ "$method" == "rerank_rag" ]]; then
      cfg="top10to5"
      extra=(--retrieve-top-k 10 --rerank-top-k 5 --rerank-device "$RETRIEVER_DEVICE")
    elif [[ "$method" == "adaptive_rag" ]]; then
      cfg="top5_steps2"
      extra=(--multi-step-max-steps 2)
    elif [[ "$method" == "react" ]]; then
      cfg="steps6"
      extra=(--react-max-steps 6)
    elif [[ "$method" == "ircot" ]]; then
      cfg="top5_steps4_fixed"
      extra=(--ircot-max-steps 4)
    elif [[ "$method" == "rat" ]]; then
      cfg="top5_steps4"
      extra=(--rat-max-steps 4)
    fi
    run_eval "${method}__2wikimultihopqa-dev__qwen25-14b-instruct__n1000__${cfg}__8010__${DATE_TAG}" \
      "$PY" -m scripts.run_graphrag_bench \
        --subset 2wikimultihopqa --two-wiki-root "$TWOWIKI_ROOT" --split dev \
        --method "$method" --n 1000 --top-k 5 --device "$RETRIEVER_DEVICE" \
        --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
        "${extra[@]}" \
        --run-id "${method}__2wikimultihopqa-dev__qwen25-14b-instruct__n1000__${cfg}__8010__${DATE_TAG}" --no-traces
  done
}

run_frames_graph_methods() {
  run_eval "raptor__frames_localwiki__qwen25-14b-instruct__n172__top5_pre8_leaf__8010__${DATE_TAG}" \
    "$PY" -m scripts.run_raptor_eval \
      --dataset frames --n -1 --skip-missing-articles \
      --frames-root "$FRAMES_ROOT" --frames-article-cache "$FRAMES_CACHE" \
      --preselect-top-docs 8 --top-k 5 --answer-max-tokens 128 --leaf-only --device "$RETRIEVER_DEVICE" \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "raptor__frames_localwiki__qwen25-14b-instruct__n172__top5_pre8_leaf__8010__${DATE_TAG}" --no-traces

  run_eval "graphrag_hybrid__frames_localwiki__qwen25-14b-instruct__n172__fast_skipreports__8010__${DATE_TAG}" \
    "$GPH_PY" -m scripts.run_graphrag_eval \
      --dataset frames --n -1 --skip-missing-articles \
      --frames-root "$FRAMES_ROOT" --frames-article-cache "$FRAMES_CACHE" \
      --query-method hybrid --index-method fast --skip-community-reports \
      --chunk-size 600 --chunk-overlap 80 --llm-max-tokens 128 \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" \
      --embed-base-url "$EMBED_URL" \
      --workspace-dir "$ROOT/workspaces/graphrag_qwen14b" \
      --output-dir "$OUT" \
      --run-id "graphrag_hybrid__frames_localwiki__qwen25-14b-instruct__n172__fast_skipreports__8010__${DATE_TAG}" \
      --start-embedding-server --embedding-server-port 8003 --no-sync-ms-input --no-traces
}

run_2wiki_graph_methods() {
  run_eval "raptor__2wikimultihopqa-dev__qwen25-14b-instruct__n1000__top5_pre8_leaf__8010__${DATE_TAG}" \
    "$PY" -m scripts.run_raptor_eval \
      --dataset 2wikimultihopqa --two-wiki-root "$TWOWIKI_ROOT" --split dev --n 1000 \
      --preselect-top-docs 8 --top-k 5 --answer-max-tokens 192 --leaf-only --device "$RETRIEVER_DEVICE" \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "raptor__2wikimultihopqa-dev__qwen25-14b-instruct__n1000__top5_pre8_leaf__8010__${DATE_TAG}" --no-traces

  run_eval "graphrag_hybrid__2wikimultihopqa-dev__qwen25-14b-instruct__n1000__fast_skipreports__8010__${DATE_TAG}" \
    "$GPH_PY" -m scripts.run_graphrag_eval \
      --dataset 2wikimultihopqa --two-wiki-root "$TWOWIKI_ROOT" --split dev --n 1000 \
      --query-method hybrid --index-method fast --skip-community-reports \
      --chunk-size 600 --chunk-overlap 80 --llm-max-tokens 192 \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" \
      --embed-base-url "$EMBED_URL" \
      --workspace-dir "$ROOT/workspaces/graphrag_qwen14b" \
      --output-dir "$OUT" \
      --run-id "graphrag_hybrid__2wikimultihopqa-dev__qwen25-14b-instruct__n1000__fast_skipreports__8010__${DATE_TAG}" \
      --start-embedding-server --embedding-server-port 8003 --no-sync-ms-input --no-traces
}

run_frames_dense_agentic
run_frames_graph_methods
run_2wiki_dense_agentic
run_2wiki_graph_methods

echo "[$(date -Is)] ALL DONE"
