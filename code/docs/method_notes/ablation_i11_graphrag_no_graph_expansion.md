# I11: GraphRAG No-Graph-Expansion

## Status

Prototype implemented as a separate Local-query context-builder path; the
formal I11 implementation and scored run are pending GraphRAG main-branch
alignment. The current prototype uses deterministic lexical direct ranking over
existing parquet records and must not be treated as the final experimental
condition.

## Formal implementation prerequisite: align GraphRAG with main

The current worktree is older than the repository's main GraphRAG implementation.
I11 must not be finalized or scored on the old adapter first. The GraphRAG
baseline and the I11 branch must be aligned to the main implementation, then
the direct-vector retrieval intervention should be added on top of that aligned
baseline.

Recorded repository state:

| Item | Current value |
|---|---|
| Current branch | `memory-benchmarks-schema` |
| Current branch HEAD | `abc8c7c4` |
| Main HEAD | `e45327a3` |
| Common ancestor | `9bfb7b7` |
| Main-only commits since fork | 17 |
| Current-branch-only commits since fork | 240 |

Main-side GraphRAG updates that must be reviewed and ported or reused include:

```text
435c8ca4  update graphrag
5de5fc7f  update code
e6bd8f3d  update code
11d2a6ea  update graphrag
53036766  update graphrag
```

The alignment review must explicitly cover:

| Aspect | Main implementation | Current adapter | Alignment requirement |
|---|---|---|---|
| Main entry points | `scripts/run_graphrag_eval.py`, `scripts/run_graphrag_local_reference.py` | `configs/methods/graphrag_ms.yaml` → `MicrosoftGraphRAG` | reproduce the main baseline behavior inside the experiment path |
| Architecture | independent GraphRAG benchmark runners | unified `RAGMethod` / memory pipeline | preserve unified trace/artifact output while matching main query/index semantics |
| Query default | hybrid by default; custom source-document + GraphRAG context assembly; local/global/basic also available | local by default; official Local API plus a separate legacy hybrid path | choose and document the aligned main query mode before I11 |
| Index defaults | `standard`, community reports enabled, `sync_ms_input=true` | `standard`, community reports skipped, `sync_ms_input=false` | align index construction and input synchronization; do not compare old and main indexes |
| Workspace layout | older `workspaces/graphrag` layout | result-dir dataset/model/run/sample layout | define a reproducible reuse mapping from aligned baseline workspaces |
| Accounting | standalone predictions/metrics | unified traces plus `GraphRAGUsageMeter` | retain unified artifacts and include main-equivalent prepare/query accounting |

The main alignment task must produce an explicit compatibility note containing:

1. the selected main runner/query mode and its effective defaults;
2. the aligned index fingerprint and workspace path for each benchmark;
3. confirmation that community reports, `sync_ms_input`, prompts, context
   budgets, and answer limits match the selected main baseline;
4. a mapping from main predictions/metrics to the unified result artifacts; and
5. a smoke comparison on a fixed sample showing that aligned baseline answers,
   context sections, record IDs, and token/latency accounting are reproducible.

Only after this checklist is complete should the I11 direct-vector indexes,
`top-k'` policy, and extra-cost instrumentation be implemented and scored.

## Research question

Once the GraphRAG index has been constructed, does graph-associated candidate
discovery retrieve more useful complete evidence than direct question-to-record
retrieval over the same indexed record types?

## Baseline behavior verified in the current adapter

The main configuration uses `query_method: local`. The adapter invokes the
installed Microsoft GraphRAG Local engine through
`scripts/graphrag_local_query.py`. Its Local context builder first maps the
question to entity seeds using entity-description embeddings, then uses those
seeds to obtain incident relationships, entity-associated text units, and
entity-associated community reports before fitting context to source-specific
token budgets.

This is local graph-associated expansion, not a general unrestricted multi-hop
traversal. I11 must describe and evaluate the mechanism actually used here;
it must not claim to disable arbitrary-depth graph search.

## Intervention

I11 reuses the same completed workspace and all existing index artifacts:

- entities and their descriptions;
- relationships and their descriptions;
- text units;
- community reports when present;
- original document/source links; and
- answer prompt, answer model, answer-token limit, context sections, and
  source-specific token budgets.

It retains the baseline entity-seed query retrieval. It replaces only the
seed-to-associated-record candidate-discovery routes:

| Record type | Baseline Local discovery | I11 discovery |
| --- | --- | --- |
| Entity seeds | direct query-to-entity vector search | unchanged |
| Relationships | incident to selected entities | direct query-to-relationship retrieval |
| Text units | referenced by selected entities | direct query-to-text-unit retrieval |
| Community reports | communities of selected entities | direct query-to-report retrieval |

After records have been selected, source links may label or display provenance.
They must not be followed to discover additional candidates in I11.

### Claims/covariates and graph-associated links

The current GraphRAG Local profile has `extract_claims.enabled: false`, and the
LOCOMO/MAB-LME traces contain an empty `claims` context section. I11 therefore
does not build a direct index for claims/covariates or treat them as an active
record type. The empty `claims` key is retained only for baseline trace-schema
compatibility. If a future profile enables claims, it must be specified as a
separate direct-retrieval record type rather than silently reusing entity links.

Community reports remain in the reused index and are not rebuilt or deleted.
However, `entity.community_ids` is a graph-associated lookup: community
membership is produced by clustering the entity/relationship graph, and using
those IDs at query time would let the graph choose report candidates. I11 does
not use `entity.community_ids` for candidate discovery; it directly retrieves
community-report records against the question. The report text and provenance
links may be shown after selection, but are not followed for further expansion.

Likewise, `entity.text_unit_ids` is an explicit indexed association between an
entity node and a source text unit. It is not necessarily a graph edge in the
entity-relationship graph, but it is still a graph/index-associated candidate
discovery route. I11 does not use it to select source text units; it directly
retrieves text-unit records against the question. `text_unit_ids` and
`document_id` may remain as provenance fields after a text unit has been
selected.

## Direct-index rule and cost

The current index already provides the entity-description vector store and
usually text-unit embeddings. It does not provide one shared direct-retrieval
index for relationship descriptions and community reports. If I11 creates such
an index from existing parquet records, it must not alter record text or add
new corpus material. Index-build wall time, embedding calls/tokens when
available, storage location, record counts, embedding model, and fingerprint
must be recorded as I11-only preparation cost.

## Candidate and budget fairness

The official Local builder has explicit entity and relationship limits but
primarily token-budget-based fitting for text units and reports. Before a
scored run, inspect baseline traces on a fixed pilot set and define an explicit
per-type candidate cap shared by both conditions. Retain the same
`max_context_tokens`, local/text-unit/community budget proportions, final
answer-token cap, and prompt format. Report actual candidate counts and
underfill; do not fill unused I11 slots by following graph links or by adding a
new record type.

## Implementation boundary

The dedicated `_NoGraphExpansionContextBuilder` is constructed in
`scripts/graphrag_local_query.py`, where the official Local engine is assembled.
The `no_graph_expansion: true` method configuration selects it while retaining
the official Local answer engine, prompt, tokenizer, entity-seed lookup, and
context budgets. It directly ranks relationships, text units, and community
reports against the question and renders them in the native Local context
sections. No entity endpoints, `text_unit_ids`, or `community_ids` are followed
for candidate discovery.

The method configuration is
`configs/methods/graphrag_ms_i11_no_graph_expansion.yaml`. Index reuse is
controlled by `index_workspace_root` and `index_run_id` in `GraphRAGConfig`, so a
formal run can load the repaired baseline workspace without re-indexing.
An example LoCoMo graph-reuse experiment is provided in
`configs/experiments/graphrag_ms_i11_locomo.yaml`.

Do not implement I11 through the adapter's legacy `hybrid` branch: the main
baseline is `local`, and changing to `hybrid` would alter both the query engine
and answer flow. Do not modify the baseline `LocalSearchMixedContext` in place.

## Required trace fields

- workspace/index fingerprint and whether the pre-existing GraphRAG index was reused;
- retrieval mode and direct-record-index fingerprint/cost, if created;
- entity seed IDs, ranks, and scores;
- candidates and in-context record IDs, scores, and counts by record type;
- a discovery-route label for every candidate (`entity_seed`, `graph_associated`,
  or `direct_record`);
- candidate-cap and token-budget configuration, actual token use, and underfill;
- rendered-context hash and source-document IDs used only for provenance; and
- inference token/latency metrics separately from I11 direct-index preparation.

## Verification before a scored run

1. Both conditions must load identical GraphRAG parquet artifacts and prompts.
2. Entity seed IDs/ranks must match for a fixed question.
3. An instrumentation test must fail if I11 candidate discovery reads entity
   `text_unit_ids`, relationship endpoints, or entity `community_ids`.
4. Context headers, section budgets, answer prompt, and output limit must match
   the baseline; only selected record IDs may differ.
5. A trace audit must distinguish a provenance link used after selection from a
   link used to discover a candidate.

## Interpretation

This compares graph-associated local candidate discovery with direct access to
the same indexed record types. It does not estimate the cost or quality of
constructing the graph, because I11 deliberately reuses the completed graph
index.

## 中文实施要求（正式版本）

I11 的实验目的，是比较“实体 seed 后沿 GraphRAG 关联结构找候选”和“直接对
已有知识记录做向量检索”哪一种更有效。正式版本不得只关闭 relationship
邻接，而应同时替换以下三条候选发现路径：

```text
entity → relationship adjacency       关闭
entity → text_unit_ids                 关闭
entity → community_ids                 关闭
```

替换为：

```text
question → relationship vector index
question → text-unit vector index
question → community-report vector index
```

实体 seed 本身仍使用原 GraphRAG 的 entity-description 向量检索，不改变 seed
检索模型、参数和排序。

### I11 专用向量索引

原 GraphRAG 正常建 index 时主要提供 entity description 的向量索引，不能假定
relationships、text units 和 community reports 已经存在可直接查询的统一向量
索引。因此 I11 需要在加载完成 graph workspace 后增加一个 ablation-only 的
direct-index 阶段：

1. 加载已有 GraphRAG workspace 和 parquet 记录；
2. 不重新抽取实体或关系，不重新生成摘要，不重新构建 community，不删除原 graph；
3. 使用与 baseline 相同的 embedding model/endpoint，对已有的
   `relationships.parquet`、`text_units.parquet` 和 `community_reports.parquet`
   建立 I11 direct vector indexes；
4. 不改变任何记录正文；
5. 查询时使用同一个 question embedding，分别访问三类 direct index，按预先固定
   的 `top-k'` 返回候选；
6. 选中的记录继续使用 GraphRAG 原来的 `Entities/Relationships/Reports/Sources`
   context 格式、section budget、prompt、answer model 和最终 token 上限。

可以使用一个带有 `record_type` 字段的统一索引，也可以使用三个分类型索引；无论
采用哪种实现，都必须能分别报告三类候选的数量、实际进入 context 的数量和
underfill。索引只用于候选发现，不允许通过选中记录的 source、target、
`text_unit_ids`、`community_ids` 或 `document_id` 再执行关系扩展。上述字段在
记录已经选中后只能用于展示或 provenance。

### top-k' 和公平性

I11 必须显式定义 direct retrieval 的 `top-k'`，不能让不同记录类型隐式使用
不同或无限的候选量。建议先从 LOCOMO 和 MAB-LME 的 baseline trace 统计候选规模，
再在正式跑分前固定参数。当前 baseline 的实际 in-context 数量约为：

| 数据集 | Entities | Relationships | Reports | Sources |
|---|---:|---:|---:|---:|
| LOCOMO 平均 | 18.49 | 35.83 | 2.86 | 8.99 |
| MAB-LME 平均 | 13.18 | 33.37 | 2.55 | 8.55 |
| 两者观测最大值 | 20 | 93 | 5 | 10 |

平均值可以用于描述典型上下文规模，但不宜直接作为硬上限，否则可能把长尾问题
的证据误判为“图扩展有用”。正式参数应至少覆盖 baseline 的高分位或观测最大值，
例如先采用：

```yaml
direct_top_k_relationships: 100
direct_top_k_text_units: 10
direct_top_k_reports: 5
```

最终仍使用与 baseline 相同的 token budget 做 context fitting。候选记录不足时
必须记录 underfill，不能用 graph link 补足，也不能引入新语料。

### I11 新增成本记录

I11 的新增成本必须和 answer inference 分开记录：

- direct index 构建 latency；
- 每类记录数量；
- embedding 调用数及 embedding token/usage（如果服务提供）；
- 索引存储大小；
- embedding 模型、endpoint 和 index fingerprint；
- 每题 question embedding latency；
- 三类向量检索 latency；
- 每类 `top-k'`、返回数量、进入 context 数量和 underfill；
- answer 阶段原有 prompt/completion token 与 latency。

这样可以区分“直接检索效果变化”和“为直接检索新增索引/查询成本”。
