# 实验设计差异记录

本文档记录各记忆方法在框架实现中的设计差异，这些差异可能影响跨方法对比的公平性。后续如有方法参数调整或重新对齐，应在此记录。

## 1. 检索范围：per-speaker vs 全局

| 方法 | answer 阶段检索次数 | 检索范围 | 有效 top_k |
|------|-------------------|---------|-----------|
| mem0 | 2 次 | `user_id=speaker_a` + `user_id=speaker_b` | 2 × `top_k`（默认 20） |
| mem0_g | 2 次 | `user_id=speaker_a` + `user_id=speaker_b` | 2 × `top_k`（默认 20）+ graph relations |
| memorybank | 1 次 | 全局 flat list | 1 × `top_k`（默认 10） |
| zep | 1 次 | `group_id=sample_id` | ~10 edges + 10 nodes + 5 episodes + 3 communities |
| letta (`retrieval_prompt`) | 1 次 | 全局 archival memory | 1 × `top_k`（默认 10） |
| letta (`agent_loop`) | 隐式 | Agent 内部决定 | 不在 Trace 中暴露 |
| a_mem | 1 次 | 全局 A-MEM memory notes | 1 × `top_k` root notes（默认 10）；可选 link expansion |

**原因**：mem0 的 user-level 隔离强制分 speaker 检索；其他方法将所有记忆存为 flat list，一次检索即可。

**对齐参考**：Memory-in-the-LLM-Era 论文的 mem0 实现同样分 speaker 检索 (`retrieve_k=10`)；memorybank/zep/letta 同样全局检索。当前行为与论文一致。

**待办**：将来可按 `top_k / 2` 对齐（mem0 系列改为 5，全局系列保持 10），使有效检索量一致。

## 2. Ingestion 阶段 LLM 调用

| 方法 | `infer` / extraction | 额外 LLM 调用 |
|------|---------------------|--------------|
| mem0 | `infer=True` 时每条 message 调用 LLM 提取记忆 | 无 |
| mem0_g | `infer=True` 时同上 | 图 entity extraction + relation establishment（各 1 次 tool-call per batch） |
| memorybank | 无需 `infer`，直接用 LLM 生成 session summary + personality | 每 session 调用 LLM summarization + 每 conversation 调用 personality extraction |
| zep | 无 | Zep 内部维护 graph 结构 |
| letta | 无 | Letta agent loop 内部自行决定 |
| a_mem | `add_note()` 创建 `MemoryNote` 并抽取 context/keywords/tags | 写入时会检索近邻并调用 LLM 判断是否 evolve/update/link |

**影响**：`infer=True` 时 mem0 每条 message 调一次 LLM；`infer=False` 时跳过，直接用原始文本作为记忆内容。正式实验应统一使用 `infer=True`。

## 3. 图存储后端

| 方法 | 图存储 | 持久性 | 检索方式 |
|------|--------|--------|---------|
| mem0_g | Kuzu `:memory:` | 进程结束后释放 | BM25 匹配实体名 → Cypher 查询关联路径 |
| zep | Graphiti（内部） | Zep 服务管理 | Graphiti 搜索引擎，支持边/节点/社区检索 |

**注意**：mem0_g 的 Kuzu 图是 in-memory 且每个 sample 独立，不跨 sample 共享。zep 的 Graphiti 是 Zep 服务内部持久化图。

## 4. Answer 阶段 prompt

各方法的 answer prompt 结构不同，直接影响 LLM 对检索结果的使用方式：

- **mem0 / mem0_g**: 分 speaker_a/speaker_b 列出记忆，mem0_g 额外列出 graph relations
- **memorybank**: 统一 `{context_str}` 包含所有检索到的记忆 doc
- **letta (`retrieval_prompt`)**: 统一排列检索到的 passage
- **zep**: 包含边-节点-社区-剧集四部分
- **a_mem**: 默认参考 Memory-in-the-LLM-Era，只使用 top-k root memory notes；可选参考 MemoryData 展开 `links`

**注意**：prompt 差异不属于"公平性"问题，而是方法特性。比较时需关注的是各方法是否能有效利用其检索到的信息回答。

## 5. 评估指标口径

参考 `docs/benchmark_notes/longmemeval.md`：
- 所有方法使用同一套评估 pipeline（`src/ragbench/metrics/`）
- Answer 需先经 `answer_simplify.py` 归一化
- 语义相似度使用 `Qwen3-Embedding-0.6B` 做 cosine + BERTScore `bert_f1`
- LOCOMO 额外计算分类别 accuracy

## 6. Smoke 测试与运行中报错检查

Smoke 测试用于在正式跑全量前确认链路通顺，但**1-2 个 sample 覆盖不了模型输出的不稳定性**（如 tool-call 字段缺失、JSON 解析失败等）。建议：

- **最少 5-10 个 sample**，覆盖不同数据特征（不同对话长度、不同 speaker 构成）
- 运行中持续观察 stderr/日志，记录三类报错：
  - `ERROR` — 可能影响结果完整性
  - `UPDATE skipped` / `Error in ...` — 模型输出不稳定但被代码兜住的警告
  - `WARNING` — 可忽略的兼容性提示
- 正式运行后也**不能只看 final summary**（wall_clock_s / accuracy），必须检查中间是否有 `ERROR` 级别的报错导致大批量数据被跳过。可 grep 全量日志确认：

  ```bash
  grep -E "ERROR|Traceback" /raid5/zhiyangli/LLM-KnowledgeArena-Results/logs/<run_id>*.log
  ```

- LOCOMO 有 200+ QA per sample，**少量报错可接受**（<5%）；LongMemEval 每 sample 仅 1 个 QA，报错意味着该 sample 失效。


这个开tool-call的，建议使用llm之前先check一下它支不支持tool-call。最好是，我们需要的时候才开，不需要的时候不开

## 7. A-MEM 接入约定

A-MEM 第一版默认使用 dense retriever、turn-level ingestion，并在 answer 阶段只使用 top-k root retrieved notes。MemoryData 的 link expansion 行为作为可选配置保留，详细约定见 `docs/method_notes/amem.md`。
