#!/usr/bin/env bash
set -euo pipefail

ROOT="/raid5/zhiyangli/LLM-KnowledgeArena"
OUT="/raid5/zhiyangli/LLM-KnowledgeArena-Results"
LOG_DIR="/tmp/llama70b_eval_20260808"
PY="/raid5/zhiyangli/anaconda3/envs/adaptiverag/bin/python"
GPH_PY="/raid5/zhiyangli/anaconda3/envs/graphrag/bin/python"
MODEL="/raid5/zhiyangli/model/Meta-Llama-3-70B-Instruct"
MODEL_SLUG="meta-llama-3-70b-instruct"
BASE_URL="http://127.0.0.1:8010/v1"
EMBED_URL="http://127.0.0.1:8003/v1"
DATE_TAG="20260808"
RETRIEVER_DEVICE="cpu"

FRAMES_ROOT="/raid5/zhiyangli/benchmark/frames-benchmark"
FRAMES_CACHE="${FRAMES_ROOT}/wiki_articles.local_qa_parquet.jsonl"
TWOWIKI_ROOT="/raid5/zhiyangli/benchmark/2WikiMultihopQA"
HOTPOT_PARQUET="/raid5/zhiyangli/benchmark/HotpotQA/distractor/validation-00000-of-00001.parquet"
TRIVIA_PARQUET="/raid5/zhiyangli/benchmark/trivia_qa/rc/validation-00000-of-00004.parquet"

mkdir -p "$LOG_DIR"
cd "$ROOT"

endpoint_model_json="$(curl -s "${BASE_URL}/models" || true)"
if [[ "$endpoint_model_json" != *"Meta-Llama-3-70B-Instruct"* ]]; then
  echo "ERROR: ${BASE_URL}/models is not serving Meta-Llama-3-70B-Instruct."
  echo "Observed: ${endpoint_model_json}"
  exit 2
fi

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

run_short_dataset() {
  local dataset="$1"
  local suffix="$2"
  local parquet="$3"
  local ds_arg="$4"

  run_eval "naive_rag__${suffix}__${MODEL_SLUG}__n1000__top5__8010__${DATE_TAG}" \
    "$PY" -m "scripts.run_naive_rag_${dataset}" \
      --parquet "$parquet" --n 1000 --top-k 5 --device "$RETRIEVER_DEVICE" \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "naive_rag__${suffix}__${MODEL_SLUG}__n1000__top5__8010__${DATE_TAG}" --no-traces

  run_eval "rerank_rag__${suffix}__${MODEL_SLUG}__n1000__top10to5__8010__${DATE_TAG}" \
    "$PY" -m "scripts.run_rerank_rag_${dataset}" \
      --parquet "$parquet" --n 1000 --retrieve-top-k 10 --rerank-top-k 5 \
      --device "$RETRIEVER_DEVICE" --rerank-device "$RETRIEVER_DEVICE" \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "rerank_rag__${suffix}__${MODEL_SLUG}__n1000__top10to5__8010__${DATE_TAG}" --no-traces

  run_eval "subquery_rag__${suffix}__${MODEL_SLUG}__n1000__top5__8010__${DATE_TAG}" \
    "$PY" -m "scripts.run_subquery_rag_${dataset}" \
      --parquet "$parquet" --n 1000 --top-k 5 --device "$RETRIEVER_DEVICE" \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "subquery_rag__${suffix}__${MODEL_SLUG}__n1000__top5__8010__${DATE_TAG}" --no-traces

  run_eval "adaptive_rag__${suffix}__${MODEL_SLUG}__n1000__top5_steps2__8010__${DATE_TAG}" \
    "$PY" -m "scripts.run_adaptive_rag_${dataset}" \
      --parquet "$parquet" --n 1000 --top-k 5 --device "$RETRIEVER_DEVICE" \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "adaptive_rag__${suffix}__${MODEL_SLUG}__n1000__top5_steps2__8010__${DATE_TAG}" --no-traces

  run_eval "raptor__${suffix}__${MODEL_SLUG}__n1000__top5_pre8_leaf__8010__${DATE_TAG}" \
    "$PY" -m scripts.run_raptor_eval \
      --dataset "$ds_arg" --parquet "$parquet" --n 1000 \
      --preselect-top-docs 8 --top-k 5 --answer-max-tokens 192 --leaf-only --device "$RETRIEVER_DEVICE" \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "raptor__${suffix}__${MODEL_SLUG}__n1000__top5_pre8_leaf__8010__${DATE_TAG}" --no-traces

  run_eval "graphrag_hybrid__${suffix}__${MODEL_SLUG}__n1000__fast_skipreports__8010__${DATE_TAG}" \
    "$GPH_PY" -m scripts.run_graphrag_eval \
      --dataset "$ds_arg" --parquet "$parquet" --n 1000 \
      --query-method hybrid --index-method fast --skip-community-reports \
      --chunk-size 600 --chunk-overlap 80 --llm-max-tokens 192 \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" \
      --embed-base-url "$EMBED_URL" \
      --workspace-dir "$ROOT/workspaces/graphrag_llama70b" \
      --output-dir "$OUT" \
      --run-id "graphrag_hybrid__${suffix}__${MODEL_SLUG}__n1000__fast_skipreports__8010__${DATE_TAG}" \
      --start-embedding-server --embedding-server-port 8003 --embed-device cpu --no-sync-ms-input --no-traces

  run_eval "react__${suffix}__${MODEL_SLUG}__n1000__steps6__8010__${DATE_TAG}" \
    "$PY" -m "scripts.run_react_${dataset}" \
      --parquet "$parquet" --n 1000 --max-steps 6 \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "react__${suffix}__${MODEL_SLUG}__n1000__steps6__8010__${DATE_TAG}" --no-traces

  run_eval "ircot__${suffix}__${MODEL_SLUG}__n1000__top6_steps4_fixed__8010__${DATE_TAG}" \
    "$PY" -m "scripts.run_ircot_${dataset}" \
      --parquet "$parquet" --n 1000 --top-k 6 --max-steps 4 --device "$RETRIEVER_DEVICE" \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "ircot__${suffix}__${MODEL_SLUG}__n1000__top6_steps4_fixed__8010__${DATE_TAG}" --no-traces

  run_eval "rat__${suffix}__${MODEL_SLUG}__n1000__top3_steps4__8010__${DATE_TAG}" \
    "$PY" -m "scripts.run_rat_${dataset}" \
      --parquet "$parquet" --n 1000 --top-k 3 --max-steps 4 --device "$RETRIEVER_DEVICE" \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "rat__${suffix}__${MODEL_SLUG}__n1000__top3_steps4__8010__${DATE_TAG}" --no-traces
}

run_graphrag_bench_dense_agentic() {
  local subset="$1"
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
      cfg="steps3"
      extra=(--react-max-steps 3)
    elif [[ "$method" == "ircot" ]]; then
      cfg="top5_steps2_fixed"
      extra=(--ircot-max-steps 2)
    elif [[ "$method" == "rat" ]]; then
      cfg="top5_steps2"
      extra=(--rat-max-steps 2)
    fi
    run_eval "${method}__graphrag-bench-${subset}__${MODEL_SLUG}__n1000__${cfg}__8010__${DATE_TAG}" \
      "$PY" -m scripts.run_graphrag_bench \
        --subset "$subset" --method "$method" --n 1000 --top-k 5 --device "$RETRIEVER_DEVICE" \
        --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
        "${extra[@]}" \
        --run-id "${method}__graphrag-bench-${subset}__${MODEL_SLUG}__n1000__${cfg}__8010__${DATE_TAG}" --no-traces
  done
}

run_graphrag_bench_graph_methods() {
  local subset="$1"
  run_eval "raptor__graphrag-bench-${subset}__${MODEL_SLUG}__n1000__top5_pre8_leaf__8010__${DATE_TAG}" \
    "$PY" -m scripts.run_raptor_eval \
      --dataset "graphrag-bench-${subset}" --n 1000 \
      --preselect-top-docs 8 --top-k 5 --answer-max-tokens 192 --leaf-only --device "$RETRIEVER_DEVICE" \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "raptor__graphrag-bench-${subset}__${MODEL_SLUG}__n1000__top5_pre8_leaf__8010__${DATE_TAG}" --no-traces

  run_eval "graphrag_hybrid__graphrag-bench-${subset}__${MODEL_SLUG}__n1000__fast_skipreports__8010__${DATE_TAG}" \
    "$GPH_PY" -m scripts.run_graphrag_eval \
      --dataset "graphrag-bench-${subset}" --n 1000 \
      --query-method hybrid --index-method fast --skip-community-reports \
      --chunk-size 600 --chunk-overlap 80 --llm-max-tokens 192 \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" \
      --embed-base-url "$EMBED_URL" \
      --workspace-dir "$ROOT/workspaces/graphrag_llama70b" \
      --output-dir "$OUT" \
      --run-id "graphrag_hybrid__graphrag-bench-${subset}__${MODEL_SLUG}__n1000__fast_skipreports__8010__${DATE_TAG}" \
      --start-embedding-server --embedding-server-port 8003 --embed-device cpu --no-sync-ms-input --no-traces
}

run_frames_dense_agentic() {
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
    run_eval "${method}__frames_localwiki__${MODEL_SLUG}__n172__${cfg}__8010__${DATE_TAG}" \
      "$PY" -m scripts.run_frames_bench \
        --method "$method" --n -1 --skip-missing-articles \
        --root "$FRAMES_ROOT" --frames-article-cache "$FRAMES_CACHE" \
        --top-k 5 --device "$RETRIEVER_DEVICE" \
        --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
        "${extra[@]}" \
        --run-id "${method}__frames_localwiki__${MODEL_SLUG}__n172__${cfg}__8010__${DATE_TAG}" --no-traces
  done
}

run_frames_graph_methods() {
  run_eval "raptor__frames_localwiki__${MODEL_SLUG}__n172__top5_pre8_leaf__8010__${DATE_TAG}" \
    "$PY" -m scripts.run_raptor_eval \
      --dataset frames --n -1 --skip-missing-articles \
      --frames-root "$FRAMES_ROOT" --frames-article-cache "$FRAMES_CACHE" \
      --preselect-top-docs 8 --top-k 5 --answer-max-tokens 128 --leaf-only --device "$RETRIEVER_DEVICE" \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "raptor__frames_localwiki__${MODEL_SLUG}__n172__top5_pre8_leaf__8010__${DATE_TAG}" --no-traces

  run_eval "graphrag_hybrid__frames_localwiki__${MODEL_SLUG}__n172__fast_skipreports__8010__${DATE_TAG}" \
    "$GPH_PY" -m scripts.run_graphrag_eval \
      --dataset frames --n -1 --skip-missing-articles \
      --frames-root "$FRAMES_ROOT" --frames-article-cache "$FRAMES_CACHE" \
      --query-method hybrid --index-method fast --skip-community-reports \
      --chunk-size 600 --chunk-overlap 80 --llm-max-tokens 128 \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" \
      --embed-base-url "$EMBED_URL" \
      --workspace-dir "$ROOT/workspaces/graphrag_llama70b" \
      --output-dir "$OUT" \
      --run-id "graphrag_hybrid__frames_localwiki__${MODEL_SLUG}__n172__fast_skipreports__8010__${DATE_TAG}" \
      --start-embedding-server --embedding-server-port 8003 --embed-device cpu --no-sync-ms-input --no-traces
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
    run_eval "${method}__2wikimultihopqa-dev__${MODEL_SLUG}__n1000__${cfg}__8010__${DATE_TAG}" \
      "$PY" -m scripts.run_graphrag_bench \
        --subset 2wikimultihopqa --two-wiki-root "$TWOWIKI_ROOT" --split dev \
        --method "$method" --n 1000 --top-k 5 --device "$RETRIEVER_DEVICE" \
        --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
        "${extra[@]}" \
        --run-id "${method}__2wikimultihopqa-dev__${MODEL_SLUG}__n1000__${cfg}__8010__${DATE_TAG}" --no-traces
  done
}

run_2wiki_graph_methods() {
  run_eval "raptor__2wikimultihopqa-dev__${MODEL_SLUG}__n1000__top5_pre8_leaf__8010__${DATE_TAG}" \
    "$PY" -m scripts.run_raptor_eval \
      --dataset 2wikimultihopqa --two-wiki-root "$TWOWIKI_ROOT" --split dev --n 1000 \
      --preselect-top-docs 8 --top-k 5 --answer-max-tokens 192 --leaf-only --device "$RETRIEVER_DEVICE" \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "raptor__2wikimultihopqa-dev__${MODEL_SLUG}__n1000__top5_pre8_leaf__8010__${DATE_TAG}" --no-traces

  run_eval "graphrag_hybrid__2wikimultihopqa-dev__${MODEL_SLUG}__n1000__fast_skipreports__8010__${DATE_TAG}" \
    "$GPH_PY" -m scripts.run_graphrag_eval \
      --dataset 2wikimultihopqa --two-wiki-root "$TWOWIKI_ROOT" --split dev --n 1000 \
      --query-method hybrid --index-method fast --skip-community-reports \
      --chunk-size 600 --chunk-overlap 80 --llm-max-tokens 192 \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" \
      --embed-base-url "$EMBED_URL" \
      --workspace-dir "$ROOT/workspaces/graphrag_llama70b" \
      --output-dir "$OUT" \
      --run-id "graphrag_hybrid__2wikimultihopqa-dev__${MODEL_SLUG}__n1000__fast_skipreports__8010__${DATE_TAG}" \
      --start-embedding-server --embedding-server-port 8003 --embed-device cpu --no-sync-ms-input --no-traces
}

run_short_dataset "hotpotqa" "hotpotqa-distractor" "$HOTPOT_PARQUET" "hotpotqa"
run_short_dataset "triviaqa" "triviaqa" "$TRIVIA_PARQUET" "triviaqa"

for subset in medical novel; do
  run_graphrag_bench_dense_agentic "$subset"
  run_graphrag_bench_graph_methods "$subset"
done

run_frames_dense_agentic
run_frames_graph_methods
run_2wiki_dense_agentic
run_2wiki_graph_methods

echo "[$(date -Is)] ALL DONE"
