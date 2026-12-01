#!/usr/bin/env bash
set -euo pipefail

ROOT="/raid5/zhiyangli/LLM-KnowledgeArena"
OUT="/raid5/zhiyangli/LLM-KnowledgeArena-Results"
LOG_DIR="/tmp/qwen14b_full_eval_20260623"
PY="/raid5/zhiyangli/anaconda3/envs/adaptiverag/bin/python"
GPH_PY="/raid5/zhiyangli/anaconda3/envs/graphrag/bin/python"
MODEL="/raid5/zhiyangli/model/Qwen2.5-14B-Instruct"
BASE_URL="http://localhost:8004/v1"
EMBED_URL="http://localhost:8003/v1"
DATE_TAG="20260623"
RETRIEVER_DEVICE="cuda:0"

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

run_short_dataset() {
  local dataset="$1"
  local suffix="$2"
  local parquet="$3"
  local ds_arg="$4"

  run_eval "naive_rag__${suffix}__qwen25-14b-instruct__n1000__top5__8004__${DATE_TAG}" \
    "$PY" -m "scripts.run_naive_rag_${dataset}" \
      --parquet "$parquet" --n 1000 --top-k 5 --device "$RETRIEVER_DEVICE" \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "naive_rag__${suffix}__qwen25-14b-instruct__n1000__top5__8004__${DATE_TAG}" --no-traces

  run_eval "rerank_rag__${suffix}__qwen25-14b-instruct__n1000__top10to5__8004__${DATE_TAG}" \
    "$PY" -m "scripts.run_rerank_rag_${dataset}" \
      --parquet "$parquet" --n 1000 --retrieve-top-k 10 --rerank-top-k 5 \
      --device "$RETRIEVER_DEVICE" --rerank-device "$RETRIEVER_DEVICE" \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "rerank_rag__${suffix}__qwen25-14b-instruct__n1000__top10to5__8004__${DATE_TAG}" --no-traces

  run_eval "subquery_rag__${suffix}__qwen25-14b-instruct__n1000__top5__8004__${DATE_TAG}" \
    "$PY" -m "scripts.run_subquery_rag_${dataset}" \
      --parquet "$parquet" --n 1000 --top-k 5 --device "$RETRIEVER_DEVICE" \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "subquery_rag__${suffix}__qwen25-14b-instruct__n1000__top5__8004__${DATE_TAG}" --no-traces

  run_eval "adaptive_rag__${suffix}__qwen25-14b-instruct__n1000__top5__iterative_multistep__8004__${DATE_TAG}" \
    "$PY" -m "scripts.run_adaptive_rag_${dataset}" \
      --parquet "$parquet" --n 1000 --top-k 5 --device "$RETRIEVER_DEVICE" \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "adaptive_rag__${suffix}__qwen25-14b-instruct__n1000__top5__iterative_multistep__8004__${DATE_TAG}" --no-traces

  run_eval "raptor__${suffix}__qwen25-14b-instruct__n1000__top5_leaf_gpu0__8004__${DATE_TAG}" \
    "$PY" -m scripts.run_raptor_eval \
      --dataset "$ds_arg" --parquet "$parquet" --n 1000 --top-k 5 --leaf-only --device "$RETRIEVER_DEVICE" \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "raptor__${suffix}__qwen25-14b-instruct__n1000__top5_leaf_gpu0__8004__${DATE_TAG}" --no-traces

  run_eval "graphrag_hybrid__${ds_arg}__qwen25-14b-instruct__n1000__fast_skipreports__8004__${DATE_TAG}" \
    "$GPH_PY" -m scripts.run_graphrag_eval \
      --dataset "$ds_arg" --parquet "$parquet" --n 1000 \
      --query-method hybrid --index-method fast --skip-community-reports \
      --chunk-size 600 --chunk-overlap 80 --llm-max-tokens 128 \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" \
      --embed-base-url "$EMBED_URL" \
      --workspace-dir "$ROOT/workspaces/graphrag_qwen14b" \
      --output-dir "$OUT" \
      --run-id "graphrag_hybrid__${ds_arg}__qwen25-14b-instruct__n1000__fast_skipreports__8004__${DATE_TAG}" --no-traces

  run_eval "react__${suffix}__qwen25-14b-instruct__n1000__steps6__8004__${DATE_TAG}" \
    "$PY" -m "scripts.run_react_${dataset}" \
      --parquet "$parquet" --n 1000 --max-steps 6 \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "react__${suffix}__qwen25-14b-instruct__n1000__steps6__8004__${DATE_TAG}" --no-traces

  run_eval "ircot__${suffix}__qwen25-14b-instruct__n1000__top6__steps4__8004__${DATE_TAG}" \
    "$PY" -m "scripts.run_ircot_${dataset}" \
      --parquet "$parquet" --n 1000 --top-k 6 --max-steps 4 --device "$RETRIEVER_DEVICE" \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "ircot__${suffix}__qwen25-14b-instruct__n1000__top6__steps4__8004__${DATE_TAG}" --no-traces

  run_eval "rat__${suffix}__qwen25-14b-instruct__n1000__top3_steps4__8004__${DATE_TAG}" \
    "$PY" -m "scripts.run_rat_${dataset}" \
      --parquet "$parquet" --n 1000 --top-k 3 --max-steps 4 --device "$RETRIEVER_DEVICE" \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "rat__${suffix}__qwen25-14b-instruct__n1000__top3_steps4__8004__${DATE_TAG}" --no-traces
}

run_graphrag_bench_dense() {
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
      cfg="top5_steps2"
      extra=(--ircot-max-steps 2)
    elif [[ "$method" == "rat" ]]; then
      cfg="top5_steps2"
      extra=(--rat-max-steps 2)
    fi
    run_eval "${method}__graphrag-bench-${subset}__qwen25-14b-instruct__n1000__${cfg}__8004__${DATE_TAG}" \
      "$PY" -m scripts.run_graphrag_bench \
        --subset "$subset" --method "$method" --n 1000 --device "$RETRIEVER_DEVICE" \
        --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
        "${extra[@]}" \
        --run-id "${method}__graphrag-bench-${subset}__qwen25-14b-instruct__n1000__${cfg}__8004__${DATE_TAG}" --no-traces
  done
}

run_graphrag_bench_graph_methods() {
  local subset="$1"
  run_eval "raptor__graphrag-bench-${subset}__qwen25-14b-instruct__n1000__top5_pre8_leaf__8004__${DATE_TAG}" \
    "$PY" -m scripts.run_raptor_eval \
      --dataset "graphrag-bench-${subset}" --n 1000 --preselect-top-docs 8 --top-k 5 \
      --answer-max-tokens 192 --leaf-only --device cpu \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "raptor__graphrag-bench-${subset}__qwen25-14b-instruct__n1000__top5_pre8_leaf__8004__${DATE_TAG}" --no-traces

  run_eval "graphrag_hybrid__graphrag-bench-${subset}__qwen25-14b-instruct__n1000__fast_skipreports__8004__${DATE_TAG}" \
    "$GPH_PY" -m scripts.run_graphrag_eval \
      --dataset "graphrag-bench-${subset}" --n 1000 \
      --query-method hybrid --index-method fast --skip-community-reports \
      --chunk-size 600 --chunk-overlap 80 --llm-max-tokens 192 \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" \
      --embed-base-url "$EMBED_URL" \
      --workspace-dir "$ROOT/workspaces/graphrag_qwen14b" \
      --output-dir "$OUT" \
      --run-id "graphrag_hybrid__graphrag-bench-${subset}__qwen25-14b-instruct__n1000__fast_skipreports__8004__${DATE_TAG}" \
      --no-sync-ms-input --no-traces
}

run_short_dataset \
  "hotpotqa" \
  "hotpotqa-distractor" \
  "/raid5/zhiyangli/benchmark/HotpotQA/distractor/validation-00000-of-00001.parquet" \
  "hotpotqa"

run_short_dataset \
  "triviaqa" \
  "triviaqa" \
  "/raid5/zhiyangli/benchmark/trivia_qa/rc/validation-00000-of-00004.parquet" \
  "triviaqa"

for subset in medical novel; do
  run_graphrag_bench_dense "$subset"
  run_graphrag_bench_graph_methods "$subset"
done

echo "[$(date -Is)] ALL DONE"
