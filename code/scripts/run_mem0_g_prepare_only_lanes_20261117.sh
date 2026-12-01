#!/usr/bin/env bash
set -Eeuo pipefail

cd /home/lhz/code/LLM-KnowledgeArena

LANE="${1:?usage: $0 lane_a|lane_b|lane_c}"
RESULTS=/raid5/zhiyangli/LLM-KnowledgeArena-Results
NEO4J_ROOT=/raid5/lhz/neo4j/mem0g-prepare-only-20261117
LOG_ROOT="$RESULTS/logs/mem0_g_prepare_only_20261117"
PASSWORD=neo4jneo4j

mkdir -p "$LOG_ROOT"
exec > >(tee -a "$LOG_ROOT/${LANE}.log") 2>&1

start_neo4j() {
  local bench="$1" bolt_port="$2" http_port="$3"
  local name="neo4j-mem0g-prep-${bench}-lane2-20261117"
  local root="$NEO4J_ROOT/${bench}_lane2"
  if docker inspect "$name" >/dev/null 2>&1; then
    echo "Refusing to reuse existing container $name" >&2
    return 1
  fi
  mkdir -p "$root/data" "$root/logs" "$root/plugins"
  docker run -d --name "$name" \
    -p "${bolt_port}:7687" -p "${http_port}:7474" \
    -v "$root/data:/data" -v "$root/logs:/logs" -v "$root/plugins:/plugins" \
    -e "NEO4J_AUTH=neo4j/${PASSWORD}" \
    -e NEO4J_dbms_transaction_timeout=300s \
    -e NEO4J_db_transaction_timeout=300s \
    -e 'NEO4J_PLUGINS=["apoc"]' neo4j:5
  local ready=0
  for _ in $(seq 1 90); do
    if docker exec "$name" cypher-shell -u neo4j -p "$PASSWORD" 'RETURN 1' >/dev/null 2>&1; then
      ready=1
      break
    fi
    sleep 2
  done
  if [[ "$ready" != 1 ]]; then
    echo "Neo4j did not become ready: $name" >&2
    return 1
  fi
  echo "Fresh Neo4j ready: $name bolt://localhost:${bolt_port} data=$root/data"
}

stop_neo4j() {
  local bench="$1"
  docker stop "neo4j-mem0g-prep-${bench}-lane2-20261117" >/dev/null
  echo "Stopped and retained Neo4j data for $bench"
}

run_docqa() {
  local bench="$1" port="$2" bolt="$3" config="$4" n="$5" scope="$6"
  local run_id="mem0_g_docqa__${bench}__qwen25-7b__prepare-only__${port}__20261117"
  echo "START $bench $(date -Is) endpoint=$port run_id=$run_id"
  CUDA_VISIBLE_DEVICES=0 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 \
    .venv-mem0_g/bin/python -u scripts/run_document_qa_memory.py \
      --config "$config" --n-samples "$n" --scope "$scope" \
      --output-dir "$RESULTS" --run-id "$run_id" \
      --llm-base-url "http://localhost:${port}/v1" \
      --memory-llm-base-url "http://localhost:${port}/v1" \
      --neo4j-url "bolt://localhost:${bolt}" --prepare-only \
      >"$LOG_ROOT/${bench}_lane2.log" 2>&1
  echo "DONE $bench $(date -Is)"
}

run_conversation() {
  local bench="$1" port="$2" bolt="$3" config="$4" runner="$5"
  local run_id="mem0_g__${bench}__qwen25-7b__prepare-only__${port}__20261117"
  echo "START $bench $(date -Is) endpoint=$port run_id=$run_id"
  CUDA_VISIBLE_DEVICES=0 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 \
    .venv-mem0_g/bin/python -u "$runner" --config "$config" \
      --output-dir "$RESULTS" --run-id "$run_id" \
      --llm-base-url "http://localhost:${port}/v1" \
      --memory-llm-base-url "http://localhost:${port}/v1" --prepare-only \
      >"$LOG_ROOT/${bench}_lane2.log" 2>&1
  echo "DONE $bench $(date -Is)"
}

case "$LANE" in
  lane_a)
    start_neo4j graphrag_novel 7701 7501
    run_docqa graphrag_bench_novel 8006 7701 configs/experiments/mem0_g_docqa_graphrag_bench_novel_8011.yaml 1000 subset
    stop_neo4j graphrag_novel
    start_neo4j twowiki 7704 7504
    run_docqa 2wikimultihopqa 8006 7704 configs/experiments/mem0_g_docqa_neo4j_twowikimultihopqa.yaml 1000 sample
    stop_neo4j twowiki
    ;;
  lane_b)
    start_neo4j graphrag_medical 7700 7500
    run_docqa graphrag_bench_medical 8007 7700 configs/experiments/mem0_g_docqa_graphrag_bench_medical_8011.yaml 1000 subset
    stop_neo4j graphrag_medical
    start_neo4j mab_lme_lane2 7694 7494
    run_conversation mab_lme 8007 7694 configs/experiments/mem0_g_neo4j_mab_lme_rerun.yaml scripts/run_mem0_g_longmemeval.py
    stop_neo4j mab_lme_lane2
    start_neo4j locomo_lane2 7693 7493
    run_conversation locomo 8007 7693 configs/experiments/mem0_g_neo4j_locomo_rerun.yaml scripts/run_mem0_g_locomo.py
    stop_neo4j locomo_lane2
    ;;
  lane_c)
    start_neo4j msrs_story 7703 7503
    run_docqa msrs_story 8008 7703 configs/experiments/mem0_g_docqa_msrs_story_8007.yaml 260 shared
    stop_neo4j msrs_story
    start_neo4j hotpotqa_lane2 7705 7505
    run_docqa hotpotqa 8008 7705 configs/experiments/mem0_g_docqa_neo4j_hotpotqa.yaml 1000 sample
    stop_neo4j hotpotqa_lane2
    ;;
  *)
    echo "Unknown lane: $LANE" >&2
    exit 2
    ;;
esac

echo "${LANE} finished $(date -Is)"
