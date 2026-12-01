#!/usr/bin/env bash
set -Eeuo pipefail

cd /home/lhz/code/LLM-KnowledgeArena

RESULTS=/raid5/zhiyangli/LLM-KnowledgeArena-Results
ROOT=/raid5/lhz/neo4j/mem0g-prepare-only-20261117/nq_rear
CONTAINER=neo4j-mem0g-prep-nq_rear-20261117
RUN_ID=mem0_g_docqa__nq_rear__qwen25-7b__prepare-only__8005__20261117
LOG="$RESULTS/logs/mem0_g_prepare_only_20261117/nq_rear.log"

mkdir -p "$ROOT/data" "$ROOT/logs" "$ROOT/plugins" "$(dirname "$LOG")"
exec > >(tee -a "$LOG") 2>&1

if docker inspect "$CONTAINER" >/dev/null 2>&1; then
  echo "Refusing to reuse existing container $CONTAINER" >&2
  exit 1
fi

docker run -d --name "$CONTAINER" \
  -p 7702:7687 -p 7502:7474 \
  -v "$ROOT/data:/data" -v "$ROOT/logs:/logs" -v "$ROOT/plugins:/plugins" \
  -e NEO4J_AUTH=neo4j/neo4jneo4j \
  -e NEO4J_dbms_transaction_timeout=300s \
  -e NEO4J_db_transaction_timeout=300s \
  -e 'NEO4J_PLUGINS=["apoc"]' neo4j:5

ready=0
for _ in $(seq 1 90); do
  if docker exec "$CONTAINER" cypher-shell -u neo4j -p neo4jneo4j 'RETURN 1' >/dev/null 2>&1; then
    ready=1
    break
  fi
  sleep 2
done
if [[ "$ready" != 1 ]]; then
  echo "Neo4j did not become ready: $CONTAINER" >&2
  exit 1
fi
echo "Fresh Neo4j ready at bolt://localhost:7702; data=$ROOT/data"

export CUDA_VISIBLE_DEVICES=0 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
.venv-mem0_g/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/mem0_g_docqa_nq_rear_8007.yaml \
  --n-samples 1000 --scope shared \
  --output-dir "$RESULTS" --run-id "$RUN_ID" \
  --llm-base-url http://localhost:8005/v1 \
  --memory-llm-base-url http://localhost:8005/v1 \
  --neo4j-url bolt://localhost:7702 \
  --prepare-only
