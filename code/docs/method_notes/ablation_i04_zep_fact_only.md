# I04: Zep Fact-Only

## Status

Implemented as separate reader branches for the conversational Zep runner and
the Zep Document-QA runner, including the shared-corpus `subset/shared` path.
The existing Zep readers remain unchanged. The global Document-QA runner now
receives the same Fact-Only renderer instead of silently falling back to
`search_ctx`.

## Research question

Given the same Graphiti knowledge snapshot and the same complete retrieval
result, do entity summaries and source episodes add answer-critical evidence
beyond retrieved temporal facts?

## Intervention

I04 reuses a completed Zep/Graphiti graph and performs the same
`graphiti.search_` call as the baseline: same question, group ID, search
configuration, retrieval limit, reranker, result order, answer model, answer
prompt template, fact ordering, and output-token limit.

Only reader-context assembly changes:

| Retrieved result type | Baseline reader | I04 reader |
| --- | --- | --- |
| Edges / facts | included | included, unchanged |
| Edge temporal fields (`valid_at`, `invalid_at`, `expired_at`) | included | included, unchanged |
| Nodes / entity summaries | included when returned | excluded |
| Episodes / source conversations | included when returned | excluded |
| Communities / community summaries | included when returned | excluded |

I04 does not issue an additional fact search to use context freed by the
removed records. It is therefore a context-source ablation, not an equal-token
representation comparison.

## Current code boundary

The LoCoMo main runner uses
`scripts/run_zep_locomo.py` and
`src/ragbench/methods/memory/_run_zep_async.py`. Its question loop calls
`graphiti.search_`, then `search_ctx(results)`, which currently renders edges,
nodes, episodes, and communities. The configured LoCoMo baseline has
`skip_community: true`; nevertheless, nodes and episodes are available to the
reader when returned. The synchronous `ZepMemoryMethod` in `zep.py` is a
different path. HotpotQA uses
`scripts/run_zep_document_qa.py` and
`src/ragbench/methods/memory/zep_document_qa.py`; its I04 branch now injects the
same Fact-Only renderer while preserving the Document-QA prompt and its
two-edge context budget.

## Planned implementation boundary

The dedicated `ZepFactOnlyContextRenderer` in
`src/ragbench/methods/memory/zep_fact_only.py` is injected into either shared
runner. It shares baseline ingestion and search helpers but owns answer-context
rendering, while complete retrieval results remain in the trace without feeding
non-fact records to the answer model.

The baseline `search_ctx()` behavior must not be changed. If a shared formatter
is introduced, its default must reproduce current baseline output byte-for-byte
for a fixed result object; I04 must select the explicit `facts_only` mode.

## Fixed-snapshot requirement

For a paired result, ingest once, save the completed Graphiti graph state, and
run both baseline and I04 with `--load-graph-state` against the same group IDs.
Loading must skip episode ingestion, extraction, repair, and community build.
The two conditions should use the same question order and deterministic model
settings. A graph-state manifest alone is not evidence that retrieval was the
same; traces must retain the returned record identifiers.

The current Qwen2.5-7B LoCoMo service uses Neo4j Bolt `localhost:7742` for the
older partial graph; the complete 8008/8012 graph uses `localhost:7743`. The
formal I04 runs use the dedicated embedding endpoint `localhost:8016/v1`.
This endpoint alignment
does not authorize an unpaired re-ingest into the shared graph.

## Required trace fields

- graph-state manifest path, identity/hash, group ID, and whether it was reused;
- `reader_context_mode: facts_only`;
- all returned edge/node/episode/community IDs, ranks, and reranker scores;
- reader-visible edge IDs and excluded IDs by type;
- exact rendered fact context or a content hash, plus reader-context token count;
- answer prompt/completion token counts and search/answer latency; and
- counts both before rendering and after rendering.

## Verification before a scored run

1. A mocked search result containing one item of each type must produce an I04
   prompt containing only the edge text and its temporal fields.
2. The I04 and baseline paths must pass identical arguments to `search_`.
3. On a loaded small graph, the retrieved record IDs/order must match between
   paired runs; any mismatch must be reported rather than attributed to context
   removal.
4. The baseline prompt must remain unchanged by the addition of I04.

## Interpretation

Report answer quality together with the reduction in reader prompt tokens and
latency. Any performance difference estimates the value of non-fact context in
this retrieval-and-reader pipeline; it does not show that facts are intrinsically
an equal-cost replacement for summaries or episodes.

## Formal graph-reuse runs prepared

The complete graph manifests have been verified against the benchmark loaders:

| Dataset | I04 experiment | Graph state | Graph endpoint | Coverage |
| --- | --- | --- | --- | --- |
| LoCoMo | `configs/experiments/zep_i04_fact_only_locomo_8008.yaml` | `/raid5/lhz/neo4j/zep/locomo/qwen25-7b-parallel-8008-8012/graph_state.json` | `bolt://localhost:7743` | 10/10 conversations |
| HotpotQA | `configs/experiments/zep_i04_docqa_fact_only_hotpotqa_8008.yaml` | `/raid5/lhz/neo4j/zep/hotpotqa/qwen25-7b/graph-v3-8006/graph_state.json` | `bolt://127.0.0.1:7725` | 1000/1000 samples |

Both formal configurations use Qwen2.5-7B-Instruct at 8008 for the answer
stage and the same MiniLM embedding model through the dedicated 8016 service.
The HotpotQA graph was
originally extracted with the 8006 LLM; reusing it is intentional, while the
baseline and I04 answer runs must both use 8008 for a paired reader comparison.

The existing baseline result is reused for comparison; no new baseline run is
required. Only the two I04 variant runs below are started.

正式运行时不重新构建 graph，而是在 tmux 中直接加载上述 graph state。实际启动
命令如下（工作目录为仓库根目录）：

```bash
cd /home/lhz/code/LLM-KnowledgeArena
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1

tmux new-session -d -s i04-locomo-8008 \
  'cd /home/lhz/code/LLM-KnowledgeArena && \
   export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 && \
   .venv-zep/bin/python -u scripts/run_zep_locomo.py \
     --config configs/experiments/zep_i04_fact_only_locomo_8008.yaml \
     --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
     --run-id zep_i04_fact_only__locomo__qwen25-7b__8008__graph-reuse-rerun \
     --load-graph-state \
     /raid5/lhz/neo4j/zep/locomo/qwen25-7b-parallel-8008-8012/graph_state.json \
     2>&1 | tee /tmp/i04-locomo-8008-rerun.log'

tmux new-session -d -s i04-hotpot-8008 \
  'cd /home/lhz/code/LLM-KnowledgeArena && \
   export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 && \
   .venv-zep/bin/python -u scripts/run_zep_document_qa.py \
     --config configs/experiments/zep_i04_docqa_fact_only_hotpotqa_8008.yaml \
     --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
     --run-id zep_i04_docqa_fact_only__hotpotqa__qwen25-7b__8008__graph-reuse-rerun \
     --llm-base-url http://127.0.0.1:8008/v1 \
     --neo4j-uri bolt://127.0.0.1:7725 \
     --load-graph-state \
     /raid5/lhz/neo4j/zep/hotpotqa/qwen25-7b/graph-v3-8006/graph_state.json \
     2>&1 | tee /tmp/i04-hotpot-8008-rerun.log'
```

The corresponding tmux sessions are `i04-locomo-8008` and
`i04-hotpot-8008`; logs are written to `/tmp/i04-locomo-8008-rerun.log` and
`/tmp/i04-hotpot-8008-rerun.log`. The answer model endpoint is 8008, while the
dedicated embedding service is `http://localhost:8016/v1` on GPU4. These
commands are load-only: `add_episode_call_count` and preparation LLM calls
should be zero. The baseline comparison should use the same graph state, 8008
answer endpoint, embedding endpoint, dataset sample set, and run order.

## Follow-up reader condition: edges plus episodes

The follow-up condition removes only entity summaries. It keeps retrieved
temporal facts and source episodes, while still excluding communities. This is
implemented by the shared `_ZepContextRenderer` in
`src/ragbench/methods/memory/zep_fact_only.py`, with the named
`ZepNoEntitySummaryContextRenderer` wrapper. The existing
`ZepFactOnlyContextRenderer` remains unchanged and continues to mean facts
only; no graph or search implementation is duplicated.

The new method/config names are `zep_no_entity_summary` and
`zep_docqa_no_entity_summary`. The conversational LoCoMo reader keeps the
baseline five-edge limit and all returned episodes. Document-QA keeps its
existing two-edge/one-episode context budget. Both variants preserve returned
record IDs in traces and add episode visible/excluded IDs.

### Smoke verification (2026-09-28)

| Path | Answer API | Embedding API | Graph state | Result |
| --- | --- | --- | --- | --- |
| LoCoMo | 8008 | 8016 (GPU4) | `locomo/qwen25-7b-parallel-8008-8012/graph_state.json` | 152/152, 0 errors |
| HotpotQA | 8010 | 8014 (GPU4) | `hotpotqa/qwen25-7b/graph-v3-8006/graph_state.json` | 1/1, 0 errors |

Both smoke traces had `reader_context_mode=no_entity_summary`, contained an
`[Episodes]` section, and contained no `[Nodes]` section.

### Formal graph-reuse runs (2026-09-28)

Both formal runs used `--load-graph-state`; metadata records show
`graph_reused=true`, `add_episode_call_count=0`, and zero preparation LLM
calls. The graph services were the existing Neo4j instances on Bolt `7743`
(LoCoMo) and `7725` (HotpotQA); only the query embedding APIs were started on
GPU4.

| Dataset | Run ID | Questions | Errors | Result |
| --- | --- | ---: | ---: | --- |
| LoCoMo C1--C4 | `zep_i04_no_entity_summary__locomo__qwen25-7b__8008__graph-reuse` | 1540 | 0 | simplified EM 0.1662, F1 0.3558 |
| HotpotQA | `zep_i04_docqa_no_entity_summary__hotpotqa__qwen25-7b__8010__graph-reuse` | 1000 | 0 | EM 0.372, F1 0.48717 |

Artifacts are stored under
`/raid5/zhiyangli/LLM-KnowledgeArena-Results/` in the corresponding
`predictions/`, `traces/`, `metadata/`, and `metrics/` files. The formal
trace audit found 1540/1540 LoCoMo and 1000/1000 HotpotQA prompts with the
new reader mode, episode context present in every prompt, and no node section.

LoCoMo simplified evaluation used
`scripts/eval_memory_predictions.sh --benchmark locomo --categories 1,2,3,4
--no-semantic --simplify --simplify-base-url http://127.0.0.1:8008/v1`.
The detailed report is
`reports/zep_i04_no_entity_summary__locomo__qwen25-7b__8008__graph-reuse.memory_eval.json`.
