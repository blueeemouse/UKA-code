# I09 — Zep / No Temporal-Versioning

> This document defines the **current I09**. It replaces the earlier
> guarded-invalidation proposal (`zep_guarded_invalidation`), which is a
> different intervention and must not be pooled or reported as this variant.

## Question

Does Graphiti's structured event-time grounding and fact-version lifecycle
improve answers over an otherwise matched graph memory that still detects
semantic conflicts but does not make facts temporally valid or invalid?

## Intervention

`zep_i09_no_temporal_versioning` is an independent subclass and runner policy.
It retains entity and relation extraction, embeddings, duplicate resolution,
the LLM's `contradicted_facts` candidate selection, retrieval configuration,
and answer model. It changes only the structured temporal/version path:

- every episode receives the fixed UTC sentinel `1970-01-01T00:00:00+00:00`,
  because Graphiti requires `EpisodicNode.valid_at`;
- immediately after Graphiti edge extraction, `valid_at`, `invalid_at`, and
  `reference_time` are cleared from each extracted fact edge;
- Graphiti's fallback `_extract_edge_timestamps()` call is disabled, so it
  cannot restore those fields from text or the sentinel;
- the reader receives no edge time/lifecycle label. A no-temporal system
  prompt explicitly prevents it from treating storage order as recency.

`created_at` remains an internal database audit timestamp. It is neither an
event-time feature nor presented to retrieval or the answer model.

## Why semantic conflict detection remains

Graphiti's LLM still selects `contradicted_facts` in
`resolve_extracted_edge()`. The native lifecycle mutation requires comparable
edge validity times: old-edge invalidation is written only when
`old.valid_at < new.valid_at`. Since I09 clears both values, candidate
selection remains observable but cannot write `invalid_at` or `expired_at`.
Thus old and new conflicting facts can coexist and be retrieved.

Literal dates and temporal language in a speaker's original text are retained:
removing them would alter the factual input and confound language-level time
understanding with Graphiti's structured temporal mechanism.

## Verification requirements

Use a fresh graph and a two-turn conflict. Native Zep must persist a prior edge
with `invalid_at`/`expired_at`; I09 must retain both fact edges with all three
structured temporal edge fields null. Record candidate counts, suppressed
timestamp-extraction calls, cleared-field counts, returned edge ranks, reader
contexts, and current-state versus historical answers.

## 2026-09-24 real Neo4j smoke

An isolated Neo4j 5 instance on Bolt `7750` was exercised with the local
Qwen2.5-7B service on `8006` and the embedding service on `7994`. Both groups
used the same four-turn `same_relation_update` sample and completed four
questions without errors.

- **No-temporal I09** stored four fact edges. Every edge had
  `valid_at=NULL`, `invalid_at=NULL`, and `expired_at=NULL`; every required
  episode `valid_at` was the sentinel `1970-01-01T00:00:00Z`. Its audit
  recorded four edge-extraction calls, four suppressed fallback timestamp
  calls, and eight cleared extracted fields.
- **Native paired group** stored temporal versions: for example, the original
  `LIVES_IN: Alice lives in New York` edge had
  `invalid_at=2023-01-02T10:00:00Z` and a non-null `expired_at`. Native also
  created additional temporally expired historical edges, demonstrating that
  the contrast is not a renderer-only intervention.

Artifacts are retained under `/tmp/zep-i09-no-temporal-smoke-8006` and
`/tmp/zep-i09-native-smoke-8006`; the isolated database container is
`neo4j-zep-i09-no-temporal-smoke-8006`.

## Formal LoCoMo five-way run (2026-09-24)

The formal I09 run is conversation-sharded across five endpoints. Each worker
ingests and answers a disjoint two-sample shard in a separate process, using a
dedicated GPU4 embedding API and a dedicated Neo4j Community container. No
Graphiti database, embedding queue, worker artifact directory, or sample group
is shared between workers.

| Worker | LLM | Embedding API (GPU4) | Neo4j Bolt | Persistent graph directory |
|---|---:|---:|---:|---|
| 1 | 8006 | 8026 | 7752 | `/raid5/lhz/neo4j/zep-i09-no-temporal-locomo-8006/data/` |
| 2 | 8008 | 8027 | 7753 | `/raid5/lhz/neo4j/zep-i09-no-temporal-locomo-8008/data/` |
| 3 | 8009 | 8028 | 7754 | `/raid5/lhz/neo4j/zep-i09-no-temporal-locomo-8009/data/` |
| 4 | 8010 | 8029 | 7755 | `/raid5/lhz/neo4j/zep-i09-no-temporal-locomo-8010/data/` |
| 5 | 8012 | 8030 | 7756 | `/raid5/lhz/neo4j/zep-i09-no-temporal-locomo-8012/data/` |

The controller is [`scripts/run_zep_locomo_i09_parallel.py`](../../scripts/run_zep_locomo_i09_parallel.py).
It round-robins the ten LoCoMo conversation samples into five shards, invokes
the ordinary sequential-per-turn I09 runner once per shard, and merges the
five predictions, traces, metadata, and maintenance streams only after every
worker exits successfully. The merged run ID is
`zep_i09_no_temporal_versioning__locomo__fiveway__8006-8008-8009-8010-8012__20260924`.

### Dedicated Neo4j startup

Each persistent instance has its own mounted data and log directories. The
following is the 8006 worker; substitute the matching port suffix and Bolt/HTTP
ports from the table for the other four workers.

```bash
mkdir -p /raid5/lhz/neo4j/zep-i09-no-temporal-locomo-8006/{data,logs}
docker run -d --name neo4j-zep-i09-no-temporal-locomo-8006-p5 \
  -p 7752:7687 -p 7552:7474 \
  -e NEO4J_AUTH=neo4j/neo4jneo4j \
  -v /raid5/lhz/neo4j/zep-i09-no-temporal-locomo-8006/data:/data \
  -v /raid5/lhz/neo4j/zep-i09-no-temporal-locomo-8006/logs:/logs neo4j:5
```

The mounted `data/` directories are the graph source of truth and are retained
after the run. Reuse requires restarting the matching container against its
same mount and preserving the corresponding worker mapping in the controller
manifest; shards must not be mixed with one another.

### Dedicated embedding APIs on GPU4

Each worker receives a separate MiniLM server. `CUDA_VISIBLE_DEVICES=4` makes
physical GPU4 visible as `cuda:0` to that process. The 8006 worker command is:

```bash
CUDA_VISIBLE_DEVICES=4 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 \
PYTHONUNBUFFERED=1 .venv-zep/bin/python -u scripts/serve_openai_embeddings.py \
  --model /raid5/zhiyangli/model/all-MiniLM-L6-v2 \
  --host 127.0.0.1 --port 8026 --device cuda:0
```

The other workers use ports `8027`, `8028`, `8029`, and `8030`. Logs are
`/raid5/zhiyangli/LLM-KnowledgeArena-Results/logs/zep_i09_embedding_<port>.log`.

### Controller launch and live monitoring

```bash
tmux new-session -d -s zep-i09-no-temporal-locomo-p5 -n run \
  'cd /home/lhz/code/LLM-KnowledgeArena && exec env PYTHONUNBUFFERED=1 \
  TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 .venv-zep/bin/python -u \
  scripts/run_zep_locomo_i09_parallel.py \
  --config configs/experiments/zep_i09_no_temporal_versioning_locomo.yaml \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id zep_i09_no_temporal_versioning__locomo__fiveway__8006-8008-8009-8010-8012__20260924 \
  --llm-urls http://127.0.0.1:8006/v1,http://127.0.0.1:8008/v1,http://127.0.0.1:8009/v1,http://127.0.0.1:8010/v1,http://127.0.0.1:8012/v1 \
  --embedding-urls http://127.0.0.1:8026/v1,http://127.0.0.1:8027/v1,http://127.0.0.1:8028/v1,http://127.0.0.1:8029/v1,http://127.0.0.1:8030/v1 \
  --neo4j-uris bolt://127.0.0.1:7752,bolt://127.0.0.1:7753,bolt://127.0.0.1:7754,bolt://127.0.0.1:7755,bolt://127.0.0.1:7756 \
  > /raid5/zhiyangli/LLM-KnowledgeArena-Results/logs/zep_i09_no_temporal_versioning__locomo__fiveway__8006-8008-8009-8010-8012__20260924.log 2>&1'
```

The session contains a `progress` window (per-worker completed sample and
prediction counts) and `worker-1` through `worker-5` windows (live worker
logs). Attach with:

```bash
tmux attach -t zep-i09-no-temporal-locomo-p5
```

Per-worker raw artifacts and the controller manifest are under:

```text
/raid5/zhiyangli/LLM-KnowledgeArena-Results/parallel/
  zep_i09_no_temporal_versioning__locomo__fiveway__8006-8008-8009-8010-8012__20260924/
```

On successful completion, merged artifacts are written to the standard shared
locations with the run ID above:
`predictions/`, `traces/`, `metadata/`, and `maintenance/`.

### Completed run artifacts

The five-way run completed successfully. All five workers completed their two
assigned conversations with zero episode-ingestion errors; the merged output
contains 1,540 C1--C4 predictions and 1,540 traces across all ten LoCoMo
conversations. The merged artifacts are:

```text
/raid5/zhiyangli/LLM-KnowledgeArena-Results/
  predictions/zep_i09_no_temporal_versioning__locomo__fiveway__8006-8008-8009-8010-8012__20260924.jsonl
  traces/zep_i09_no_temporal_versioning__locomo__fiveway__8006-8008-8009-8010-8012__20260924.jsonl
  metadata/zep_i09_no_temporal_versioning__locomo__fiveway__8006-8008-8009-8010-8012__20260924.jsonl
  maintenance/zep_i09_no_temporal_versioning__locomo__fiveway__8006-8008-8009-8010-8012__20260924.jsonl
  parallel/zep_i09_no_temporal_versioning__locomo__fiveway__8006-8008-8009-8010-8012__20260924/manifest.json
```

`maintenance/` is intentionally empty: this I09 has no guarded-invalidation
candidate gate. The manifest records the exact sample-to-worker, LLM,
embedding, and Neo4j mapping needed to reuse each persisted graph shard.

### Simplified LoCoMo evaluation on 8006

After the graph run, evaluate the merged prediction stream using the shared
Qwen2.5-7B simplifier on `8006`. This evaluation is separate from graph
ingestion and does not modify any of the five persisted graph databases.

```bash
CUDA_VISIBLE_DEVICES='' TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 \
PYTHONUNBUFFERED=1 bash scripts/eval_memory_predictions.sh \
  --benchmark locomo --categories 1,2,3,4 \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/zep_i09_no_temporal_versioning__locomo__fiveway__8006-8008-8009-8010-8012__20260924.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --simplify --simplify-base-url http://localhost:8006/v1 \
  --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

## MAB-LME five-way run (2026-09-24, in progress)

MAB-LME has exactly five context samples (`memoryagentbench_longmemeval_s_17`
through `_21`).  The formal I09 run assigns one sample to each worker.  The
LLM and per-worker GPU4 embedding APIs are reused from the LoCoMo run, but the
five Neo4j databases are newly created; no LoCoMo or older MAB graph is read.

| Worker | LLM | Embedding | Neo4j Bolt | Persistent graph data |
|---|---:|---:|---:|---|
| 1 | 8006 | 8026 | 7762 | `/raid5/lhz/neo4j/zep-i09-no-temporal-mab-lme-8006/data/` |
| 2 | 8008 | 8027 | 7763 | `/raid5/lhz/neo4j/zep-i09-no-temporal-mab-lme-8008/data/` |
| 3 | 8009 | 8028 | 7764 | `/raid5/lhz/neo4j/zep-i09-no-temporal-mab-lme-8009/data/` |
| 4 | 8010 | 8029 | 7765 | `/raid5/lhz/neo4j/zep-i09-no-temporal-mab-lme-8010/data/` |
| 5 | 8012 | 8030 | 7766 | `/raid5/lhz/neo4j/zep-i09-no-temporal-mab-lme-8012/data/` |

Each directory also has a sibling `logs/` mount.  The persistent `data/`
directories are the reusable graph source of truth; subsequent reuse must
restart the matching container with the same mount and retain the sample to
worker mapping from the manifest.

New experiment assets:

- Config: `configs/experiments/zep_i09_no_temporal_versioning_mab_lme.yaml`
- Five-way controller: `scripts/run_zep_mab_lme_i09_parallel.py`
- Run ID: `zep_i09_no_temporal_versioning__mab_lme__fiveway__8006-8008-8009-8010-8012__20260924`
- Live session: `tmux attach -t zep-i09-no-temporal-mab-lme-p5` (`progress`,
  `worker1` through `worker5` windows)

The controller command is:

```bash
.venv-zep/bin/python -u scripts/run_zep_mab_lme_i09_parallel.py \
  --config configs/experiments/zep_i09_no_temporal_versioning_mab_lme.yaml \
  --llm-urls http://localhost:8006/v1,http://localhost:8008/v1,http://localhost:8009/v1,http://localhost:8010/v1,http://localhost:8012/v1 \
  --embedding-urls http://localhost:8026/v1,http://localhost:8027/v1,http://localhost:8028/v1,http://localhost:8029/v1,http://localhost:8030/v1 \
  --neo4j-uris bolt://localhost:7762,bolt://localhost:7763,bolt://localhost:7764,bolt://localhost:7765,bolt://localhost:7766 \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id zep_i09_no_temporal_versioning__mab_lme__fiveway__8006-8008-8009-8010-8012__20260924
```

Raw worker artifacts and the completion manifest are written under
`/raid5/zhiyangli/LLM-KnowledgeArena-Results/parallel/<run-id>/`; after all
workers succeed, the controller merges predictions, traces, metadata and
maintenance JSONL files into the normal shared result directories.

### MAB-LME simplified evaluation on 8007

The completed run has five metadata records with zero episode errors and 300
merged predictions/traces.  Simplification runs separately on port 8007 and
does not modify the persistent graph databases:

```bash
CUDA_VISIBLE_DEVICES='' TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 \
PYTHONUNBUFFERED=1 bash scripts/eval_memory_predictions.sh \
  --benchmark mab_lme \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/zep_i09_no_temporal_versioning__mab_lme__fiveway__8006-8008-8009-8010-8012__20260924.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --simplify --simplify-base-url http://localhost:8007/v1 \
  --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

Live evaluation session: `tmux attach -t zep-i09-no-temporal-mab-lme-simplify-8007`.
Its persistent log is
`/raid5/zhiyangli/LLM-KnowledgeArena-Results/logs/zep_i09_no_temporal_versioning__mab_lme__fiveway__simplify-8007__20260924.log`.
