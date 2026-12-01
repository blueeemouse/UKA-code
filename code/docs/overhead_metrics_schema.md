# Trace 与开销 Metrics 约定

本文记录各方法实验结果中 trace、prepare metadata 和 metrics 的公共开销字段。
目标是保证不同方法可以直接比较准备阶段和推理阶段的主要开销；方法内部的
检索、规划或 graph 统计可以通过扩展字段保留，但不应替代公共字段。

## 1. 开销的两个阶段

每个实验 run 分为两个阶段：

- **prepare**：建立或加载方法所需的 memory、index、graph 或其它状态。
- **inference**：对每个 query 执行检索并生成答案。

`prepare_latency` 和 `inference_latency` 都使用 wall-clock latency。LLM 调用的
累计 latency 仅用于辅助分析；如果存在并行调用，其累计值可以大于阶段的
wall-clock latency。

## 2. 单条 Trace 的公共字段

每个成功完成的 query 应写入一条 trace，至少包含：

```json
{
  "sample_id": "...",
  "qid": "...",
  "token_usage": {
    "prompt_tokens": 123,
    "completion_tokens": 45
  },
  "latency_ms": 678.9
}
```

字段语义：

- `token_usage.prompt_tokens`：该 query 推理阶段归因到本次 query 的所有 LLM
  输入 token，包括方法内部检索、重写或规划 LLM。
- `token_usage.completion_tokens`：对应的所有 LLM 输出 token。
- `latency_ms`：从进入方法的 query answer 流程到返回结果的端到端 wall-clock
  latency，包含检索、graph search 和最终 answer LLM。

Trace 中通常还保留 `retrieved_docs`、`prompt`、`raw_completion` 和 `extra`。
其中 `extra` 只承载方法特有的诊断字段，例如 Mem0-G 的
`graph_search_latency_ms`、`query_llm_*`，或 Zep 的 edge/node/community 数量。
runner 的公共汇总不能依赖这些扩展字段。

## 3. Prepare metadata

每次 prepare 写入一条 metadata record，公共字段为：

```json
{
  "prepare_latency_ms": 1000.0,
  "prepare_token_usage_available": true,
  "prepare_token_usage_source": "...",
  "prepare_llm_call_count": 10,
  "prepare_llm_latency_ms": 800.0,
  "prepare_llm_prompt_tokens": 10000,
  "prepare_llm_completion_tokens": 3000,
  "prepare_llm_total_tokens": 13000
}
```

`prepare_latency_ms` 是单条 prepare record 的耗时。对于标准 benchmark runner，
最终汇报的 prepare wall-clock 以 runner 侧计时为准，并汇总为
`prepare_latency_total_ms` / `prepare_latency_avg_ms`。

方法可以追加拆分字段，例如 Mem0-G 的：

```text
prepare_vector_llm_*
prepare_graph_llm_*
```

这些字段用于分析 vector 和 graph 的构建开销，不替代聚合后的
`prepare_*` 主指标。`graph_state_mode=load` 时，graph 的加载时间计入
`prepare_latency_ms`，但加载后的 graph 查询 LLM 调用属于 inference，不能计入
prepare token。

## 4. Run-level Metrics

所有 document-QA 和 memory benchmark runner 的主要汇报字段为：

```json
{
  "prepare_latency_total_ms": 1000.0,
  "prepare_latency_avg_ms": 1000.0,
  "prepare_prompt_tokens_total": 10000,
  "prepare_completion_tokens_total": 3000,
  "prepare_total_tokens": 13000,

  "inference_latency_total_ms": 5000.0,
  "inference_latency_avg_ms": 500.0,
  "inference_prompt_tokens_total": 4000,
  "inference_completion_tokens_total": 500,
  "inference_total_tokens": 4500
}
```

其中：

- `prepare_*` 是所有 prepare record 的汇总。
- `inference_*` 是所有成功生成的 query trace 的汇总。
- `*_total_tokens` 等于 prompt 和 completion 两项之和。
- `inference_latency_avg_ms` 是跨方法比较时使用的平均 query latency。

其它推荐保留的 run-level 状态字段包括：

```text
run_id
n_samples / n_questions
n_errors
wall_clock_s
prepare_records
prepare_errors
prepare_token_usage_available
qa
```

`prepare_llm_call_count_total` 和 `prepare_llm_latency_total_ms` 可以作为辅助
统计保留。它们不能替代 `prepare_latency_total_ms`，尤其是在 vector/graph
调用并行时。

如果某个方法的 prepare 阶段确定不调用 LLM（例如只做 chunking、embedding、
BM25/dense index 或 cross-encoder index），方法应显式写入：

```text
prepare_token_usage_available: true
prepare_token_usage_source: not_applicable
prepare_llm_call_count: 0
prepare_llm_latency_ms: 0.0
prepare_llm_prompt_tokens: 0
prepare_llm_completion_tokens: 0
prepare_llm_total_tokens: 0
```

这表示“prepare 阶段没有 LLM，因此 token 确定为零”。它与
`prepare_token_usage_available: false` 不同；后者表示方法本应可能有 LLM
调用，但当前没有可用的 token accounting。

## 5. 方法扩展字段

方法可以在 `Trace.extra`、prepare metadata 或 metrics 中保存额外信息，但应
遵守以下原则：

1. 扩展字段使用明确的前缀或方法命名空间。
2. 不重复写入同一语义的公共字段。
3. runner 的主汇总只读取公共字段。
4. 如果一个字段只存在于某个方法，应在方法文档中说明其语义和计时范围。

例如：

- Mem0-G：`graph_search_latency_ms`、`query_llm_*`、`prepare_vector_llm_*`。
- Zep：edge/node/community 数量、community build latency 等。

## 6. Graph state 实验

Mem0-G 的 Neo4j graph state manifest 只是 graph 的位置、覆盖范围和完成状态
记录，Neo4j 本身仍是 graph 数据的 source of truth。构图实验应：

1. 使用 `--save-graph-state PATH` 构建 graph。
2. 等 benchmark 完成后，根据 metadata 判断 graph 是否完整。
3. 只有 `status=complete` 的 manifest 才用于后续 `--load-graph-state PATH`。
4. 构图 run 的 metadata 和 metrics 同时作为 prepare 开销记录保存。

后续 load-graph 实验中，graph 的加载耗时仍属于 prepare latency；实际 query
期间的 graph 检索和 graph 检索 LLM token 属于 inference。
