#!/usr/bin/env bash
set -euo pipefail

cd /home/lhz/code/LLM-KnowledgeArena
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1

R=/raid5/zhiyangli/LLM-KnowledgeArena-Results
MODEL=qwen35-27b
TOKENIZER=/raid5/zhiyangli/model/Qwen3.5-27B
LLM=http://127.0.0.1:8013/v1
EMB=http://127.0.0.1:8020/v1
STAMP=20261003
START_FROM=${START_FROM:-locomo}
RUN_ENABLED=0

should_run() {
  if [[ "$RUN_ENABLED" == 1 || "$1" == "$START_FROM" ]]; then
    RUN_ENABLED=1
    return 0
  fi
  return 1
}

run_locomo() {
  .venv-zep/bin/python -u scripts/run_zep_locomo.py \
    --config configs/experiments/zep_locomo_graph_parallel_8008_8012.yaml \
    --output-dir "$R" \
    --run-id "zep__locomo__${MODEL}__8013__graph-reuse__${STAMP}" \
    --llm-model "$MODEL" --tokenizer-model "$TOKENIZER" --llm-base-url "$LLM" --embedding-base-url "$EMB" \
    --neo4j-uri bolt://127.0.0.1:7743 --disable-thinking \
    --load-graph-state /raid5/lhz/neo4j/zep/locomo/qwen25-7b-parallel-8008-8012/graph_state.json
}

run_mab() {
  .venv-zep/bin/python -u scripts/run_zep_longmemeval.py \
    --config configs/experiments/zep_mab_lme_graph_parallel_3port.yaml \
    --output-dir "$R" \
    --run-id "zep__mab_lme__${MODEL}__8013__graph-reuse__${STAMP}" \
    --llm-model "$MODEL" --tokenizer-model "$TOKENIZER" --llm-base-url "$LLM" --embedding-base-url "$EMB" \
    --neo4j-uri bolt://127.0.0.1:7744 --disable-thinking \
    --load-graph-state /raid5/lhz/neo4j/zep/mab_lme/qwen25-7b-parallel-8006-8009-8012/graph_state.json
}

run_docqa() {
  local dataset="$1" config="$2" scope="$3" state="$4" uri="$5"
  .venv-zep/bin/python -u scripts/run_zep_document_qa.py \
    --config "$config" --scope "$scope" --output-dir "$R" \
    --run-id "zep_docqa__${dataset}__${MODEL}__8013__graph-reuse__${STAMP}" \
    --llm-model "$MODEL" --tokenizer-model "$TOKENIZER" --llm-base-url "$LLM" --embedding-base-url "$EMB" \
    --neo4j-uri "$uri" --disable-thinking --load-graph-state "$state"
}

echo "ZEP27_GRAPH_REUSE_QUEUE_START=$(date -Is)"
if should_run locomo; then run_locomo; fi
if should_run mab; then run_mab; fi
if should_run 2wiki; then
  run_docqa 2wikimultihopqa-dev configs/experiments/zep_docqa_twowikimultihopqa.yaml sample \
    /raid5/lhz/neo4j/zep/2wikimultihopqa/qwen25-7b/run-8009-20260911/graph_state.json bolt://127.0.0.1:7827
fi
if should_run hotpot; then
  run_docqa hotpotqa configs/experiments/zep_docqa_hotpotqa.yaml sample \
    /raid5/lhz/neo4j/zep/hotpotqa/qwen25-7b/graph-v3-8006/graph_state.json bolt://127.0.0.1:7725
fi
if should_run medical; then
  run_docqa graphrag_bench_medical configs/experiments/zep_docqa_graphrag_bench_medical.yaml subset \
    /raid5/lhz/neo4j/zep/graphrag-bench/medical/qwen25-7b-20260912/state/graph_state.json bolt://127.0.0.1:7804
fi
if should_run novel; then
  run_docqa graphrag_bench_novel configs/experiments/zep_docqa_graphrag_bench_novel.yaml subset \
    /raid5/lhz/neo4j/zep/graphrag-bench/novel/qwen25-7b-20260912/state/graph_state.json bolt://127.0.0.1:7805
fi
if should_run nq; then
  run_docqa nq_rear configs/experiments/zep_docqa_nq_rear.yaml shared \
    /raid5/lhz/neo4j/zep/nq-rear/qwen25-7b-8006-20260913/state/graph_state.json bolt://127.0.0.1:7728
fi
if should_run msrs; then
  run_docqa msrs_story configs/experiments/zep_docqa_msrs_story.yaml shared \
    /raid5/lhz/neo4j/zep/msrs-story/qwen25-7b-8006-20260913/state/graph_state.json bolt://127.0.0.1:7729
fi
echo "ZEP27_GRAPH_REUSE_QUEUE_EXIT=0"
