# I08–I09：Memory maintenance ablations (historical Zep plan)

> The MemoryOS I10 section formerly in this file is retired. The active I10
> definition is the official legacy Mem0 maintenance experiment in
> [`ablation_i10_mem0_legacy_maintenance.md`](ablation_i10_mem0_legacy_maintenance.md).
> Do not use the historical MemoryOS section below for current I10 runs.

## Scope and alignment

This document records the historical implementation plan for the two Zep
memory-maintenance instances. Zep must use the same sample order, model endpoints,
answer prompts, retrieval limits, and trace schema as their reported baselines.
For Zep, ingestion is explicitly **one episode per turn** through
`_run_zep_async.py`; the bulk Graphiti API is not used for these ablations.
This is also the path used by the reported Zep conversation-memory runs: the
formal scripts do not call the synchronous `ZepMemoryMethod` adapter, so the
baseline config's legacy `use_bulk: true` does not switch the actual async
ingest path. I08/I09 set `use_bulk: false` as an explicit guard for the hook
runner. A loaded/reused graph skips `add_episode` entirely and therefore cannot
exercise either maintenance intervention; both variants require fresh ingest.

The current Graphiti revision is `9f2b63d6`. The current MemoryOS runtime has
LFU eviction only for the mid-term `sessions` collection. The knowledge base,
assistant knowledge, profiles, and page details are not globally capacity
bounded. Therefore I10 is described as a mid-term-session retention ablation,
not as a claim about bounded total MemoryOS storage.

## I08 — Zep / No-Invalidation

Implementation status: implemented as a runner-level hook in
`zep_no_invalidation.py`; the paired LoCoMo configuration is
`configs/experiments/zep_i08_no_invalidation_locomo.yaml`.

### Question

Does keeping a contradicted historical edge active help or hurt answers when
new information conflicts with it?

### Intervention

Keep Graphiti's normal extraction, node resolution, duplicate resolution,
timestamps, new-edge creation, and episode associations. Suppress only the
conflict-resolution output that would write old candidate edges into
`invalidated_edges`. The new fact is still inserted. Explicit temporal fields
extracted from the new episode remain unchanged.

This is deliberately narrower than removing all temporal handling: I08 tests
the persistence of old conflicting facts, not the removal of timestamps or
retrieval-time temporal evidence.

### What “invalidation” means in this implementation

Native Graphiti does not delete a contradicted edge at this point. Its
conflict resolver sets the old edge's `invalid_at` and `expired_at` fields and
returns that edge in the invalidation list. The default `search_()` call used
by this project does not pass temporal `SearchFilters`, so an invalidated edge
can still be returned. The adapter then renders the fields as `(Valid until:
...)` or `(Expired at: ...)` in reader context. Thus native invalidation is a
soft lifecycle annotation plus a maintenance signal, not hard deletion or
automatic retrieval exclusion.

This is also the behavior of the two reference Zep implementations used for
method alignment:

- Memory-in-the-LLM-Era calls
  `graphiti.search_(question, group_ids=[namespace])` without a
  `search_filter` ([reference `zep/main.py:373-375`](/raid5/lhz/code/Memory-in-the-LLM-Era/code/Method/zep/main.py:373)); its edge formatter exposes
  `invalid_at`/`expired_at` ([reference `zep/main.py:109-124`](/raid5/lhz/code/Memory-in-the-LLM-Era/code/Method/zep/main.py:109)).
- MemoryData's local Zep calls
  `graphiti.search_(retrieval_query, group_ids=[namespace])` without a
  `SearchFilters` object ([reference `zep_local/main.py:973-975`](/raid5/lhz/code/all_mem/MemoryData/methods/zep_local/main.py:973)); its formatter likewise exposes those fields ([reference `zep_local/main.py:179-192`](/raid5/lhz/code/all_mem/MemoryData/methods/zep_local/main.py:179)).

Therefore I08 is not a post-retrieval string deletion and not an
active-only-retrieval variant. It prevents the current conflict-resolution
operation from adding the invalidation metadata to the old edge. The old edge
may still be retrieved, but it will not carry the newly generated invalidation
declaration. Existing timestamps or invalidation written by another operation
are outside this intervention. Downstream effects on later maintenance and
reader answers are part of the policy's measured effect.

### Runtime hook design

The first implementation should avoid editing the vendored Graphiti source.
`graphiti_core.graphiti` imports `resolve_extracted_edges` as a module-level
symbol. Before constructing `Graphiti`, the I08 runner can install a
process-local async wrapper around that imported symbol:

```text
original_result = await original_resolve_extracted_edges(...)
resolved_edges, invalidated_edges, new_edges = original_result
record the IDs/counts of invalidated_edges for the audit trace
return resolved_edges, [], new_edges
```

The wrapper must be installed on `graphiti_core.graphiti.resolve_extracted_edges`
(the symbol actually called by both the sequential and bulk Graphiti methods),
not only on `edge_operations.resolve_extracted_edges`. I08 runs only the
sequential path, but the hook should fail loudly if the Graphiti commit changes
the symbol or its signature. The runner must also assert `use_bulk` is not
being used.

The hook is sufficient for the normal chronological conflict case because the
old candidate is only persisted through the returned `invalidated_edges` list.
If a test shows that a Graphiti version mutates and persists candidate objects
through another path, stop and add the smallest explicit policy seam in the
vendored code; do not silently call the result a no-op ablation.

### Required trace fields

- `maintenance_policy: no_invalidation`;
- Graphiti commit and runner path;
- per-call `candidate_invalidated_edge_ids`, `suppressed_edge_ids`, and counts;
- new/resolved edge IDs, `valid_at`, `invalid_at`, and `expired_at`;
- total suppressed invalidations, ingestion latency, and extraction token use.

### Verification

Use a two-turn synthetic conversation with the same subject and property but
different values. The baseline must persist an old edge with an invalidation
timestamp; I08 must retain the old edge and add the new edge. A non-conflicting
two-turn case must be byte-for-byte equivalent in graph records and answer
prompt. Run this test before any benchmark data.

### Smoke and formal-run command

The 8010 synthetic conflict smoke has already exercised the real Neo4j path.
Its metadata records `maintenance_policy: no_invalidation`, two hook calls,
and `suppressed_invalidation_count: 1`; the retrieved old edge has no newly
added `Valid until`/`Expired at` marker:

```text
/tmp/zep-i08-neo4j-smoke/no_invalidation/metadata/
  zep_no_invalidation_neo4j_smoke_20260923.jsonl
```

The formal LoCoMo run uses an isolated Neo4j instance so it cannot reuse a
baseline graph. The exact detached command is:

```bash
tmux new-session -d -s zep-i08-locomo-8010 -n run \
  'cd /home/lhz/code/LLM-KnowledgeArena && \
   PYTHONUNBUFFERED=1 .venv-zep/bin/python -u scripts/run_zep_locomo.py \
   --config configs/experiments/zep_i08_no_invalidation_locomo.yaml \
   --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
   --run-id zep_i08_no_invalidation__locomo__qwen25-7b__8010__20260923 \
   --llm-base-url http://localhost:8010/v1 \
   --embedding-base-url http://localhost:7994/v1 \
   --neo4j-uri bolt://localhost:7745 \
   > /raid5/zhiyangli/LLM-KnowledgeArena-Results/logs/\
zep_i08_no_invalidation__locomo__qwen25-7b__8010__20260923.log 2>&1'
```

The run has a second read-only `monitor` window that tails this log. The
metadata/prediction files remain empty until the first complete sample
finishes; the process is nevertheless active during ingestion.

The first MAB-LME I08 attempt used Qwen2.5-7B at 8006, embedding 7996, and a
fresh Neo4j instance at 7746:

```bash
tmux new-session -d -s zep-i08-mab-lme-8006 -n run \
  'cd /home/lhz/code/LLM-KnowledgeArena && \
   PYTHONUNBUFFERED=1 .venv-zep/bin/python -u scripts/run_zep_longmemeval.py \
   --config configs/experiments/zep_i08_no_invalidation_mab_lme.yaml \
   --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
   --run-id zep_i08_no_invalidation__mab_lme__qwen25-7b__8006__20260923 \
   --llm-base-url http://localhost:8006/v1 \
   --embedding-base-url http://localhost:7996/v1 \
   --neo4j-uri bolt://localhost:7746 \
   > /raid5/zhiyangli/LLM-KnowledgeArena-Results/logs/\
zep_i08_no_invalidation__mab_lme__qwen25-7b__8006__20260923.log 2>&1'
```

This session also has a read-only `monitor` window for the live log.

The first MAB-LME attempt above is **invalid**: the paired embedding process on
7996 was shut down during ingestion, producing thousands of per-episode
`Connection error` skips and no prediction/metadata records.  It is not used
for scoring.  A second attempt with a temporary embedding service on 8020 was
also stopped and is invalid.  The current clean rerun uses LLM 8007, the
persistent baseline embedding endpoint on 7994, and a fresh Neo4j instance on
7749.  Port choices are recorded in the command, not encoded in the config
filename:

```bash
tmux new-session -d -s zep-i08-mab-lme-8007-7994 -n run \
  'cd /home/lhz/code/LLM-KnowledgeArena && \
   PYTHONUNBUFFERED=1 .venv-zep/bin/python -u scripts/run_zep_longmemeval.py \
   --config configs/experiments/zep_i08_no_invalidation_mab_lme.yaml \
   --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
   --run-id zep_i08_no_invalidation__mab_lme__qwen25-7b__8007-7994__20260923 \
   --llm-base-url http://localhost:8007/v1 \
   --embedding-base-url http://localhost:7994/v1 \
   --neo4j-uri bolt://localhost:7749 \
   > /raid5/zhiyangli/LLM-KnowledgeArena-Results/logs/\
zep_i08_no_invalidation__mab_lme__qwen25-7b__8007-7994__20260923.log 2>&1'
```

Neo4j is `neo4j-zep-i08-mab-lme-8007-7994`.

### I08 LoCoMo simplified evaluation

The completed LoCoMo prediction file is simplified with the shared Qwen2.5-
7B evaluator on port 8008.  As in the other LoCoMo reports, categories 1--4
are selected explicitly for the comparable answer metrics:

```bash
CUDA_VISIBLE_DEVICES='' TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 \
PYTHONUNBUFFERED=1 bash scripts/eval_memory_predictions.sh \
  --benchmark locomo \
  --categories 1,2,3,4 \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/\
zep_i08_no_invalidation__locomo__qwen25-7b__8010__20260923.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --simplify \
  --simplify-base-url http://localhost:8008/v1 \
  --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

The evaluation is run in tmux session `zep-i08-locomo-simplify-8008`; its log
is `zep_i08_no_invalidation__locomo__qwen25-7b__8010__simplify-8008__20260924.log`.
The resulting report is
`zep_i08_no_invalidation__locomo__qwen25-7b__8010__20260923.memory_eval.json`;
the C1--C4 simplified aggregate has `n=1540`, lexical F1 `0.367718`, exact
match `0.168831`, ROUGE-L F1 `0.390223`, BERT F1 `0.449254`, and semantic
similarity `0.744787`.

### I08 MAB-LME simplified evaluation

The completed 300-question MAB-LME prediction file was simplified with the
shared Qwen2.5-7B evaluator on port 8007:

```bash
CUDA_VISIBLE_DEVICES='' TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 \
PYTHONUNBUFFERED=1 bash scripts/eval_memory_predictions.sh \
  --benchmark mab_lme \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/\
zep_i08_no_invalidation__mab_lme__qwen25-7b__8007-7994__20260923.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --simplify \
  --simplify-base-url http://localhost:8007/v1 \
  --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

The simplified aggregate has EM `0.216667`, lexical F1 `0.397028`, ROUGE-L
F1 `0.386152`, BERT F1 `0.506390`, and semantic similarity `0.732108`. The
evaluation ran in tmux session `zep-i08-mab-lme-simplify-8007`; the report is
`zep_i08_no_invalidation__mab_lme__qwen25-7b__8007-7994__20260923.memory_eval.{json,md}`.

## I09 — Zep / Guarded-Invalidation

Implementation status: a runner-level hook exists in
`zep_guarded_invalidation.py`; the paired LoCoMo configuration is
`configs/experiments/zep_i09_guarded_invalidation_locomo.yaml`. It is **not
benchmark-ready yet**: first verify that native invalidation changes retrieved
evidence or reader answers on the target streams. The current hook records
deterministic guard decisions, per-candidate audit records, and gate overhead,
but that is not evidence that "误失效" occurs. The persisted graph and
reader-level effects still require the planned smoke.

I09 keeps native invalidation enabled, but checks each candidate before writing
the invalidation. The guard accepts only when the subject/entity identity,
predicate or attribute slot, and temporal ordering are compatible with a true
replacement. It must not require the object value to be identical: changing
“Alice lives in New York” to “Alice lives in Boston” is precisely a conflict
that can have different object entities.

The guard rejects invalidation when entity identity is uncertain, the property
does not match, either effective time is missing, or the new event is not later
than the old event. The planned guard is deterministic and adds no LLM calls;
its CPU time should still be recorded as maintenance overhead.

The I09 hook point must be lower-level than the I08 hook. In the current
Graphiti revision, `resolve_extracted_edge()` selects contradiction candidates
and then calls `resolve_edge_contradictions(resolved_edge,
invalidation_candidates)`. The latter performs the first mutation of an old
edge (`edge.invalid_at = ...`, followed by `edge.expired_at = ...`). Therefore
the runtime hook should temporarily wrap
`graphiti_core.utils.maintenance.edge_operations.resolve_edge_contradictions`:

```text
guarded_candidates = []
for candidate in invalidation_candidates:
    decision, reason = guard(resolved_edge, candidate)
    record decision/reason/edge IDs
    if decision:
        guarded_candidates.append(candidate)
return original_resolve_edge_contradictions(resolved_edge, guarded_candidates)
```

Patching `edge_operations.resolve_edge_contradictions` is sufficient because
`resolve_extracted_edge()` resolves that name through the edge-operations
module globals. The hook must be installed before Graphiti ingestion and
restored in `finally`; it must fail loudly if the target signature changes.
Unlike I08's high-level wrapper, this placement guarantees rejected candidates
are never mutated even temporarily. It also covers the same function when
Graphiti's bulk path is accidentally used, although the I09 benchmark runner
must remain the sequential per-turn path.

The guard should be deterministic and rule-based, so I09 does not add an
uncontrolled LLM judge to the method. Check the following in order:

1. Entity identity: source UUID and group must be present and equal. A
   different target UUID is allowed when the relation slot is the same; this
   preserves legitimate updates such as New York → Boston.
2. Property/relation identity: normalized `edge.name` must match. If both
   edges carry structured `attributes`, their attribute-key sets must overlap;
   disjoint slots are rejected. An empty attribute map is not evidence of a
   mismatch.
3. Time interval: both `candidate.valid_at` and `resolved_edge.valid_at` must
   exist, and the new valid time must be strictly later. Reject an already
   ended candidate, a non-later update, or an interval that is explicitly
   incompatible with the new edge. Native Graphiti's own temporal checks still
   run after this pre-filter.

The hook records accepted and rejected candidates and their reason. It must not
change retrieval, answer prompting, duplicate resolution, timestamp
extraction, or the native temporal operation for accepted candidates.

### I09 primary design decision: rule-based post-candidate gate

The native Graphiti path already contains two different decisions that should
not be conflated:

1. an LLM extracts edges and selects `contradicted_facts` from the retrieved
   candidates; and
2. the deterministic `resolve_edge_contradictions()` function decides whether
   to write `invalid_at` / `expired_at` using the candidate list and temporal
   conditions.

The native contradiction prompt already instructs the LLM to distinguish an
updated property from an independent event. I09 therefore does **not** add a
second semantic LLM judge in its primary implementation. It reuses the native
`contradicted_facts` decision and adds a deterministic gate immediately before
the lifecycle mutation. This keeps the intervention attributable to guarded
maintenance, adds no extraction or answer-model calls, and avoids a potentially
large per-candidate latency multiplier.

This is an operational definition of I09, not a claim that the native LLM
semantic decision is always correct. The independent-event distinction is
measured through a separate mechanism smoke set. A future semantic-gate
variant, if needed, must be named separately and report its additional calls,
tokens, latency, model, and prompt version.

### I09 rule-based implementation plan

The rule implementation should proceed in four layers:

1. **Candidate boundary.** Leave Graphiti extraction, hybrid candidate search,
   and `contradicted_facts` selection unchanged. The gate sees exactly the
   `invalidation_candidates` that native Graphiti is about to pass to
   `resolve_edge_contradictions()`.
2. **Identity and property checks.** Require the same non-empty group and
   source entity, the same normalized relation name, and compatible attribute
   slots. A changed target is allowed only as a replacement within the same
   relation slot; target equality is not required because updates such as
   New York → Boston are valid. The current implementation logs target changes
   explicitly, but does not infer relation cardinality or independently prove
   that every target change is a replacement.
3. **Interval checks.** Treat validity as a half-open interval
   `[valid_at, invalid_at)`. Require both `valid_at` values, require the new
   event to be later, reject non-overlapping intervals, and reject malformed
   intervals where `invalid_at <= valid_at`. The malformed-interval check is a
   validity check for each edge's own interval; it is not itself the
   old/new-interval overlap check. With open-ended intervals represented by
   `+infinity`, overlap is defined as
   `max(old.valid_at, new.valid_at) < min(old.end, new.end)`.
   `expired_at` is a write-time lifecycle marker and is not itself an evidence
   field for acceptance.
4. **Mutation and audit.** Pass only accepted candidates to the native
   resolver. Record candidate IDs, accepted/rejected decisions, rejection
   reasons, old/new endpoints, relation names, interval fields, target-change
   status, and the number of resolver calls with at least one accepted
   candidate. Verify the persisted graph after ingestion; hook decisions alone
   are not proof of mutation.

The rule gate must fail closed for missing identity or time evidence. It must
not use benchmark answers or other gold labels. The native path that may mark
the newly resolved edge as expired because a later candidate exists is outside
this gate and must be reported separately; I09 protects old-candidate
invalidation only.

### I09 audit record layout

The audit must distinguish three stages rather than treating every decision as
an LLM decision:

1. **Native candidate stage:** Graphiti's LLM sees a candidate pool and returns
   `contradicted_facts`. The low-level I09 hook only sees the candidates that
   survived this selection; it does not by itself expose candidates that the
   LLM considered but did not select. If full provenance is needed, the
   candidate-pool IDs/facts and the returned contradiction indices must be
   recorded at `resolve_extracted_edge()`.
2. **I09 gate stage:** For every candidate entering the gate, record the
   resolved-edge ID, candidate-edge ID, identity/property checks, target-change
   status, old/new interval fields, `decision`, and `reason`.
3. **Mutation/persistence stage:** Record the IDs returned by the native
   resolver separately from the edge states observed in the database after
   ingestion. An accepted gate decision means only that the candidate was
   allowed to enter native invalidation; it is not by itself proof that the
   edge was persisted as invalidated.

Store sample-level summaries in the existing `metadata/{run_id}.jsonl`, for
example `candidate_count`, `accepted_count`, `rejected_count`,
`rejection_reasons`, resolver-call counts, and the path to detailed records.
Store candidate-level records in a separate
`maintenance/{run_id}.jsonl` stream so that detailed maintenance decisions do
not inflate query-level traces or sample-level metadata. The detailed record
should contain fields such as:

```json
{
  "record_type": "guard_decision",
  "sample_id": "...",
  "resolved_edge_id": "...",
  "candidate_edge_id": "...",
  "source_same": true,
  "group_same": true,
  "relation_same": true,
  "target_changed": true,
  "attribute_compatible": true,
  "old_valid_at": "...",
  "old_invalid_at": null,
  "new_valid_at": "...",
  "new_invalid_at": null,
  "decision": "accepted",
  "reason": "accepted"
}
```

The rejection histogram is implemented using the existing counter mechanism.
Reasons are mutually interpretable and checked in a fixed order, including
`source_entity_mismatch`, `target_entity_missing`, `group_mismatch`,
`relation_mismatch`, `attribute_slot_mismatch`, `missing_valid_time`,
`malformed_old_interval`, `malformed_new_interval`, `new_event_not_later`,
`non_overlapping_interval`, `candidate_already_invalid`, and `accepted`.

### Semantic-LLM cost boundary

No additional LLM calls are part of primary I09, so the expected incremental
LLM-call count is zero. The CPU cost of the gate and its wall-clock overhead
must still be measured.

For planning a future semantic-gate variant, let `N_a` be the number of
candidates accepted by the cheap structural/time rules, and `N_g` the number
of resolved edges with at least one such candidate. A per-candidate judge would
add approximately `N_a` calls; a batched per-edge judge would add
approximately `N_g` calls. A dry-run should collect both counters before any
semantic judge is considered. This avoids committing to an expensive design
without measuring the actual candidate rate.

### Rule-based I09 verification sequence

Before a formal benchmark, complete the following in order:

1. Unit-test identity, relation, attribute, valid-time, interval-overlap,
   malformed-interval, duplicate, and target-change cases.
2. Call the real native resolver on constructed edges and confirm that native,
   I08, and I09 differ only in the intended old-edge mutation.
3. Run a fresh-graph end-to-end smoke containing an explicit replacement and
   an independent multi-event history. Compare persisted edges, retrieved
   ranks, rendered prompts, current questions, and historical questions.
4. Estimate the candidate-rate and rule acceptance-rate. If I09 rejects every
   candidate, it is functionally converging to I08; if it accepts every native
   candidate, the gate is not operationally selective.

### 2026-09-23 real Neo4j smoke

The first live smoke used a fresh Neo4j 5.26.27 instance on Bolt `7747`, the
Qwen2.5-7B extraction/answer service on `8007`, and the embedding service on
`7999`. It used the sequential runner and the same I09 hook as the benchmark
path. The reusable driver is `scripts/smoke_zep_i09_neo4j.py`; artifacts were
written under `/tmp/zep-i09-neo4j-smoke-8007*`.

Two isolated sample group IDs were exercised. With the natural update

```
I live in New York.
Actually, I moved to Boston.
```

Graphiti extracted different relation names (`LIVES_IN` and `MOVES_TO`), so
I09 observed 9 candidates and rejected all 9, primarily for
`relation_mismatch`. This is a useful boundary case: it shows that I09 does
not equate semantically related relation names, and it did not provide an
accepted old-edge invalidation in this scenario.

With the same-relation update

```
I live in New York.
I now live in Boston.
```

I09 observed 7 candidates, accepted 1 and rejected 6. The accepted candidate
was the old `LIVES_IN: Alice lives in New York` edge. The persisted Neo4j state
showed `invalid_at=2023-01-02T10:00:00Z` and a non-null `expired_at` on that old
edge, while `LIVES_IN: Alice now lives in Boston` remained active. This
confirms the real candidate-to-hook-to-persistence path. The four diagnostic
questions returned Boston, New York, Paris, and London, with zero ingestion or
answer errors; these are mechanism-smoke outputs, not benchmark accuracy.

The smoke also showed that Graphiti can create other historical edges with
`invalid_at`/`expired_at` through its native resolved-edge expiration path.
That path is outside the I09 old-candidate gate and must remain separately
reported. Neo4j emitted initial missing-property/index warnings while the
fresh schema was being populated; no Graphiti episode or LLM call failed.

For the explicit-move sample, a native-policy run on a separate group provided
the paired graph-level contrast. Native Graphiti persisted `invalid_at` on both
`LIVES_IN: Alice lives in New York` and `MOVES_TO: Alice moved to Boston`, while
I09 preserved both because the candidate relation names did not match the new
resolved relation in the relevant calls. I09 therefore prevented the later
`VISITED: Alice visited London in 2023` observation from invalidating the
`MOVES_TO: Boston` edge, which is a plausible false-invalidation reduction.
The preservation of `LIVES_IN: New York` is more ambiguous: a move can be
interpreted as a semantic update even when Graphiti emits `MOVES_TO` rather than
`LIVES_IN`. This is an intentional conservative-boundary case, not proof that
the relation-name rule is universally correct. The paired native artifacts are
under `/tmp/zep-native-neo4j-smoke-8007`.

### I09 validity gate: what Graphiti actually does

In the current Graphiti revision, invalidation is a persisted edge attribute,
not deletion. `search_()` accepts an optional `SearchFilters`, but when the
caller omits it Graphiti passes an empty `SearchFilters()`
([`graphiti.py:1603-1625`](../../third_party/graphiti/graphiti_core/graphiti.py:1603)).
Temporal filters are therefore added only when explicitly populated
([`search_filters.py:55-65`](../../third_party/graphiti/graphiti_core/search/search_filters.py:55),
[`search_filters.py:149-209`](../../third_party/graphiti/graphiti_core/search/search_filters.py:149)).
The edge search query selects `expired_at`, `valid_at`, and `invalid_at` and
returns the edge ([`search_utils.py:245-256`](../../third_party/graphiti/graphiti_core/search/search_utils.py:245)); it does not implicitly
exclude an invalidated edge. The benchmark adapter calls `search_()` without a
temporal filter ([`_run_zep_async.py:424-435`](../../src/ragbench/methods/memory/_run_zep_async.py:424)).

The adapter then renders these fields into reader context as `(Expired at: …)`
and `(Valid until: …)` ([`_run_zep_async.py:174-184`](../../src/ragbench/methods/memory/_run_zep_async.py:174)). Thus the currently plausible harm channels are: an old edge remains in
the candidate/top-k set, and its temporal label can change how the answer
model interprets it. This is not the same as proving that the answer changes;
the reranker and reader must be measured.

Before scoring I09, run a small paired diagnostic with the exact production
search configuration:

1. Ingest a known conflict plus an independent historical event. Log every
   returned edge UUID, rank/score, fact, and temporal fields for native Zep,
   I08, and the guarded hook.
2. Ask both current-state and historical questions. Save the rendered prompt
   and answer, not only the final score. A diagnostic copy with temporal labels
   removed may isolate the label channel; it is not an I09 method.
3. Define a false invalidation at the edge/timeline level (the old event is
   still true for its historical interval or is an independent episode),
   independently of the benchmark gold answer. Report candidate survival,
   top-k displacement, answer changes, and reader/ingestion overhead.

If native and guarded runs return the same evidence and produce the same
answers, the requested I09 claim is unsupported and the instance should be
dropped or redefined. If only the temporal label changes answers, describe the
result as reader sensitivity to invalidation labels, not retrieval forgetting.
The primary rule-based I09 does not independently re-judge “explicit
correction versus an independent experience”; it inherits the native
`contradicted_facts` decision and guards the subsequent mutation. This is an
intentional cost and attribution boundary. The mechanism smoke must therefore
test whether the inherited candidate decision plus the deterministic gate is
adequate. If it is not, add a separately named semantic-gate variant rather
than silently changing the primary I09 definition.

## RETIRED I10 — MemoryOS / Recency-Retention (do not use)

Implementation status: preliminary implementation complete; formal benchmark
comparison is not yet started.

### Question

Under a fixed mid-term capacity, does preserving recently written sessions
protect current information while LFU preserves important historical
information?

### Current implementation audit

In the current adapter, the only hard capacity branch is
`_MemoryOSRuntime._insert_pages()`: `mid_term_capacity` limits the number of
mid-term `sessions`, and the native victim is selected by
`min(access_frequency, key=access_frequency.get)`. Short-term capacity causes
STM→MTM migration rather than dropping a message. `knowledge_base`,
`assistant_knowledge`, profiles, and pages inside retained sessions are not
globally capacity-bounded.

The benchmark calls `prepare_sample()` over the complete event stream before
answering questions. Consequently, session `access_frequency` is normally
zero when ingestion-time eviction occurs; the current LFU selector then falls
back to deterministic dictionary insertion order. This must be reported as a
property of the current adapter (`native-LFU under cold ingest`), not silently
described as heat-aware retention. I10 must not add query accesses during
ingestion to make LFU look stronger.

### Code-level equivalence judgment

The code-level conclusion is **conditional equivalence, not definitional
equivalence**. I10 changes only the victim selector at the existing
`mid_term_capacity` branch. Under the current offline `prepare-then-answer`
lifecycle, however, all query accesses happen after ingestion, so native LFU
usually sees zero access counts and becomes insertion-order eviction. If every
mid-term session is created once and is never written again after a newer
session is created, the recency write order is also insertion order; the two
policies then select the same victim at every capacity event. A difference is
possible when topic grouping writes additional pages into an older session
after a newer session already exists, or when the workload explicitly
interleaves retrieval and ingestion. Therefore code inspection predicts a
likely no-op for cold-ingest streams, but does not establish universal
equivalence.

The initial implementation adds an explicit `retention_policy` switch with
`lfu` as the baseline default and `recency` for I10. I10 uses a monotonic
`last_write_sequence`, rather than the second-resolution wall-clock timestamp,
and applies the selector only after the existing session-count capacity is
exceeded. It does not change topic grouping, STM migration, summaries, heat
updates, profile/knowledge extraction, or retrieval. The runtime records each
victim and surviving session IDs so the equivalence prediction can be tested
directly.

### Empirical decision rule after implementation

Run baseline and I10 with the same event stream, capacity `K`, model settings,
random seed, and fresh memory state. First compare the complete eviction
traces: number of evictions, victim session sequence, write sequence, access
count, heat, and source IDs. Only if the victim sequences diverge should answer
retrieval and EM/F1 differences be interpreted as an effect of retention
policy. If the victim sequences are identical, report I10 as empirically
equivalent (a no-op) for that workload and capacity, rather than claiming that
recency retention has been validated or falsified.

### Intervention

Refactor only the existing capacity branch in `_insert_pages()` into a
selectable victim policy:

- baseline: current LFU policy using `access_frequency`;
- I10: evict the session with the oldest write key. The implementation should
  add a monotonic `last_write_sequence` to each session, incremented whenever
  `_insert_pages()` creates a session or appends pages to an existing session.
  The victim key is `(last_write_sequence, session.id)`, so equal write times
  use the stable session ID.

Session merging, page linking, heat computation, profile updates, knowledge
extraction, and answer retrieval remain unchanged. `last_write` must be
updated on both new-session insertion and a write that merges pages into an
existing session; it must not be confused with query access time.

Do not replace `H_segment`, `_refresh_session_heat()`, `_update_profile()`,
STM capacity, topic grouping, page thresholds, or retrieval ordering. The
variant changes only the victim selector after `len(self.sessions)` exceeds
`mid_term_capacity`.

Because the published configuration uses `mid_term_capacity: 2000`, both
conditions in the I10 stress experiment must use the same smaller capacity
`K`. Choose `K` in a pilot sweep (for example 3, 5, and 10) and freeze the
smallest value that produces non-trivial evictions in both policies. This is a
common capacity condition, not an extra advantage given only to I10.

The pilot must also verify that the event stream creates multiple distinct
mid-term sessions; a large number of turns alone is insufficient because topic
similarity may merge them. If no common `K` produces repeated evictions without
changing other MemoryOS behavior, mark I10 as coupled to the adapter's topic
grouping and do not claim an isolated retention-policy comparison.

There is a second non-degeneracy check: at least one older session must receive
a later write after a newer session has been created. Otherwise native LFU's
cold-ingest insertion-order tie and recency retention evict the same session,
making I10 a no-op. If the real streams never create such a divergence, report
that the requested intervention is not identifiable in this adapter rather
than presenting equal behavior as evidence for or against recency retention.

This is a decision gate, not merely a reporting detail. Under the current
prepare-then-answer pipeline, an I10 run that produces the same victim at every
capacity event as native LFU is not a valid FIFO-vs-recency experiment and
should not be scored as a meaningful Instance. First profile the native and
recency victim sequences on the intended event streams and candidate `K`
values. Proceed with formal scoring only if there are repeated, non-trivial
divergences. Otherwise keep the preliminary selector implementation for
diagnostic use, but report I10 as not identifiable in the current adapter and
select a different MemoryOS intervention or an explicitly interleaved workload
protocol for a substantive comparison.

### Initial 8010 pre-implementation profiling probe (2026-09-23)

A six-event synthetic stream with `K=2` and the real MemoryOS runtime/8010
endpoint produced three native session evictions. The shadow recency victim
was identical at all three events, and no older session was revisited after a
newer session was created. Two short A→B→A→C probes were also run; one merged
into a single topic session and the other produced only two sessions, so
neither triggered a recency-vs-native decision split. These probes are not
benchmark results, but they confirm that a small capacity alone does not make
I10 identifiable. A real-stream victim profiler is required before formal
scoring.

The preliminary implementation also has a deterministic local selector smoke
test in `tests/unit/test_methods/test_memoryos_i10.py`. It confirms both
branches: with cold insertion only, LFU and recency select the same victims;
after an older session is written again, the two policies select different
victims. This is a selector-level smoke test, not a benchmark result.

### Required trace fields

- `retention_policy: lfu` or `recency`;
- capacity `K` and current session count;
- every eviction victim, `last_write`, access count, heat, and source IDs;
- surviving session IDs after each eviction;
- whether the victim contained gold supporting evidence for a later question;
- preparation time, memory LLM calls/tokens, and answer retrieval statistics.

Report current-fact and historical-fact questions separately. Since long-term
knowledge and profiles remain unbounded, report session-retention metrics and
avoid interpreting the result as a total-memory garbage-collection result.

## Paired-run protocol

For each instance, run the baseline and variant with identical input order and
fresh isolated state. For Zep, record the complete graph state and edge IDs;
do not compare runs that were ingested through different Graphiti paths. For
MemoryOS, keep `K`, all model settings, and answer order fixed. Aggregate both
answer quality and maintenance behavior: retained evidence, lost evidence,
invalidations/evictions, latency, and all available preparation and answer
tokens.
