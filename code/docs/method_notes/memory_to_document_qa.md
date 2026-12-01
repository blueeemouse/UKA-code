# 将 Memory 方法迁移到 Document-QA / RAG benchmark

本文记录将面向多轮对话的 memory 方法迁移到检索式 QA benchmark 的统一约定。它是后续新增
`*_docqa` 变体的设计与复现入口；不替代各方法自己的实现笔记。

当前已实现的首批变体为 `mem0_docqa` 与 `amem_docqa`，覆盖 HotpotQA、TriviaQA，且已预留
2WikiMultihopQA loader。GraphRAG-Bench、FRAMES、MultiHopRAG 等共享全局语料的 benchmark 不应直接
复用本页的“每题独立语料”运行器，见第 3 节。

## 1. 目标与边界

目标是在不改变既有 memory-benchmark（LoCoMo、MAB-LME 等）行为与历史复现路径的前提下，评估 memory
机制在“问题 + 文档语料”上的表现。

- 每个适配都创建新的类、method YAML、experiment YAML 与 run id，例如 `mem0_docqa`；不得修改原
  `mem0` / `amem` 的 conversation adapter。
- 适配可以使用方法官方暴露的配置或 per-call hook；除非必须修复 upstream bug，否则不修改
  `third_party/` 源码。
- QA 的 answer prompt、answer temperature、answer token 上限与 main 分支同类 RAG 设置对齐；方法内部
  的 summarization / memory-consolidation 超参数仍保留该方法自身的设计。
- 适配必须保持输入来源和实际送入 answer LLM 的内容可追溯。

### 参数基线的模型一致性

复现实验中，参数的首要参考对象必须是**同一 answer / memory LLM 模型**下该方法已有的有效配置，而不是
“最近一次能运行的配置”。不同模型的 context window、chat template、输出预留和 tool-call 行为可能不同，尤其
不能把为 Llama-3-70B-Instruct（8K window）设置的 input budget、`max_tokens` 或截断阈值直接迁移到
Qwen-2.5-7B/14B（32K window）实验，反之亦然。

- 先继承同模型的已验证方法参数；
- 仅因 Document-QA task shape 必须变化的项（如 `top_k=5`、document ingestion guard）单独注明来源与理由；
- 若没有同模型基线，必须在方法笔记和 experiment YAML 中明确标注该参数是模型专属的新设定，并先 smoke；
- 模型专属的窗口/预算参数应放在对应的 experiment YAML，不应写入可被其它模型复用的通用 method YAML。

这意味着 Document-QA variant 是一个明确命名的新实验条件，而不是悄悄改变 memory 方法的原始定义。

## 2. 数据模型与生命周期

框架统一将题目加载为：

```text
Sample(qid, question, answers, context_docs, supporting_doc_ids, metadata)
```

对 **每题拥有局部语料** 的 benchmark，推荐生命周期为：

```text
一题的 context_docs
  → prepare_sample：建一个仅属于该 qid 的 memory runtime，并逐篇 ingest
  → answer：用 question 检索该 runtime，生成单个答案
  → reset / close：下一题不得继承上一题的 memory
```

`qid` 是隔离边界，不是现实世界中的 user identity。若 upstream API 强制需要 `user_id` 或 namespace，使用
`{qid}::documents` 等明确的局部命名空间；不得伪造跨题用户历史。

### 文档粒度

优先沿用 main 分支 RAG loader 的 paragraph / document 粒度：

- HotpotQA：一个 title + paragraph 为一个 `Document`；
- TriviaQA：一条 search-result description 为一个 `Document`，最多 10 条；
- 2WikiMultihopQA：一条 title + paragraph 为一个 `Document`。

不要把文档编造为多 speaker 对话、用户偏好或带虚构时间戳的事件。需要 turn API 的方法可以在新 adapter
中转成中性的 `role=document` note，但原始内容和 source metadata 必须保留。

### 局部语料与全局语料不能混用

GraphRAG-Bench、MultiHopRAG 等的一个 domain 共享全局 corpus。它们需要单独的 global-corpus runner：

```text
全局 corpus ingest 一次 → 多个 query 检索同一 runtime
```

不能把整个 global corpus 对每个问题重新 ingest，也不能把本页的 per-question 隔离策略照搬过去。FRAMES
还需要先确认 local-wiki coverage 与正式过滤协议后再接入。

## 3. Answer protocol：与 main RAG 对齐

Document-QA variants 应使用 main 分支 Naive RAG 的 answer 约定：

- `top_k=5`；
- `temperature=0.0`；
- `max_tokens=128`；
- system prompt：只依据给定 context 回答；实体、日期、数字、短语只返回 answer span；context 不足时仅基于
  context 作 best guess；
- user prompt：`Context: ... / Question: ... / Answer:`。

适配可将 memory 检索到的 notes/facts 放入该 `Context`，但应尽量恢复原始 title、source id 或 source-id group。
这使最终 answer 条件与 main 的 RAG 方法可比，同时不要求不同方法的内部 ingestion prompt 相同。

### 当前正式数据 protocol（HotpotQA / TriviaQA / 2WikiMultihopQA）

当前主表 RAG artifacts 统一评测各 validation split 的**前 1,000 条**，DocQA 必须使用相同的确定性
`head(1000)` 子集，且 run ID 写为 `n1000`。对应配置固定在
`configs/datasets/hotpotqa.yaml`、`configs/datasets/triviaqa.yaml` 与
`configs/datasets/twowikimultihopqa.yaml`；`null` 表示全量，不能用于正式 DocQA run。

- HotpotQA：`/raid5/zhiyangli/benchmark/HotpotQA/distractor/validation-00000-of-00001.parquet`，使用 distractor
  validation split；每题把一个 title 对应的一组句子拼为一个 paragraph `Document`。
- TriviaQA：`/raid5/zhiyangli/benchmark/trivia_qa/rc/validation-00000-of-00004.parquet`，使用 RC validation split；
  每题最多保留原始前 10 条 search-result description，跳过原本为空的 description。
- 2WikiMultihopQA：`/raid5/zhiyangli/benchmark/2WikiMultihopQA/dev.parquet`，使用 development split 的
  确定性前 1,000 条；每题保留自己的十篇 Wikipedia paragraph。test split 的答案为空，不能用于本地 EM/F1
  评测。

三者都是“每题局部语料”，没有跨题共享 corpus。其他方法的 `top_k` 可以不同，但数据路径、行顺序、`head(1000)`
与 TriviaQA 的 10 条上限必须保持一致。

## 4. Ingestion 语义审计

迁移每个方法前，先回答下列问题：

1. 上游 `add` API 接收什么（文本、chat messages、turn、episode、note）？
2. 它的 extraction / summary / update prompt 是否显式假设 user、assistant、speaker、preference、timestamp
   或 conversation？
3. 是否有官方 config / per-call instruction hook 能说明本次输入是 reference document？
4. 能否在 adapter 中解决，而不改 third-party 源码？

共享的是 **Document-QA ingestion policy**，不是强行共享一段 prompt：

- 输入是下游 factual QA 的 reference source；
- 仅保留原文明确支持的、自包含且可检索的事实；
- 保留实体、日期、数值、关系与限定条件；
- 避免“用户说/对话中提到”的归因式记忆；
- 不臆测未出现的偏好、意图或事实。

各方法需将这套 policy 映射为其兼容的接口：

| 情况 | 处理 |
|---|---|
| 上游 prompt 已是 generic content/note analysis | 不修改 upstream prompt；保留标题与来源即可。 |
| 上游 prompt 有 conversation/profile 假设且支持 custom instruction | 在 **新 DocQA variant** 的官方 hook 传入兼容的补充指令。避免用“这不是对话”与 system prompt 对抗，而写“本次 new-message content 是用于 factual QA 的 reference source”。 |
| 只有固定且不兼容的 upstream prompt | 优先新增独立兼容变体或 adapter-side pre/post processing；确实无法解决时才考虑 fork，并明确报告为非原始 upstream 路径。 |
| 方法没有 LLM ingestion | 不需要 injection prompt。 |

对 Mem0：`Memory.add(str)` 会在 upstream 中转成 `[{"role": "user", "content": str}]`。这是 Mem0 API
本身的 conversation-memory 语义，而非框架的通用包装。DocQA variant 应优先使用其公开的
`Memory.add(..., prompt=...)` custom-instruction hook。当前 `document_qa_factual_source_v1` policy 将输入定义为
downstream factual QA 的 reference source，要求保留显式、原子、自包含的事实，避免 user/speaker attribution
与无根据的 preference/intent inference。它只作用于 `mem0_docqa`，不改变 conversation-memory Mem0。

对 A-MEM：其 analysis prompt 接收 generic `Content for analysis` 并输出 keywords/context/tags，不要求
speaker 或 preference。因此当前 DocQA variant 不应为“统一”而改动 A-MEM third-party prompt。

## 5. 输入长度与截断

memory ingestion 常把 document 与自身 extraction prompt、历史 memory、JSON 输出预算一起送入 LLM。即使 embedding
模型能处理某篇文本，也不能推断 memory ingestion 不会超 context window。

新 DocQA config 可设置：

```yaml
ingest_document_token_budget: 28000
ingest_tokenizer_model: /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

该 budget 使用实际 target tokenizer，只对 framework 渲染后的 `Title + Source + Body` 计数；它不是对 upstream
私有 prompt 的虚假精确估计。若发生截断，trace 必须记录：source id、原 token 数、发送 token 数和计数范围。
对更短 context-window 模型，按模型与 upstream 输出预留重新设定，不要复用 28K。

## 6. Trace、结果与数据边界

每题 trace 至少保留：

- answer 前真正检索到的 memory notes/facts；
- source id / title / source-id group；
- `memory_add_call_count`、检索条数、prepare/search/answer latency；
- ingestion token budget 与截断记录；
- 最终 answer prompt 与 raw completion。

不必为每一次 `add()` 重复落盘整段原文或全部 extraction response；但若需要深入诊断，可为少量 smoke 增加
受控 debug artifact，正式 run 不应无界膨胀。

TriviaQA RC 中个别样本原始 `search_results.title` 与 `description` 均为空数组。它们的 `context_docs=[]`、
`memory_add_call_count=0`、`n_retrieved=0` 是数据条件，不是 loader failure；main 分支 loader 使用同样的字段。
不要只为 memory 方法添加额外语料，否则会破坏横向可比性。

## 7. 实现与验证清单

1. 新建 `*_document_qa.py`，不要修改 conversation adapter。
2. 新建 `configs/methods/<method>_docqa.yaml` 与 benchmark-specific experiment YAML。
3. 若 parquet loader 需要依赖，锁定版本并使用 `uv pip install --no-deps`，保留环境 freeze；不要让新依赖升级旧包。
   当前 HotpotQA / TriviaQA / 2Wiki 使用 `pyarrow==22.0.0`，冻结清单为
   `envs/mem0-docqa-freeze.txt`、`envs/amem-docqa-freeze.txt`。
4. loader smoke：检查 sample 数、文档粒度、空 context、answer aliases。
5. method smoke：至少覆盖有文档、无文档、较长文档三类，并检查 answer、retrieval、source provenance、截断。
6. 用标准结果目录写 predictions/traces/metrics；run id 包含新 method name、dataset name 和实际样本数（如
   `n1000`）。
7. 在正式实验前确认 answer protocol 与 main 一致，并确认该 benchmark 是 per-question 还是 global corpus。
8. 将方法特有的 upstream prompt/role 假设、外部服务与已知限制记入对应方法笔记。

## 8. 当前实现状态

| 方法 | DocQA adapter | upstream ingestion 结论 | 正式结果状态 |
|---|---|---|---|
| Mem0 | `Mem0DocumentQAMethod` | `add(str)` 的 user-message 语义通过官方 `prompt=` hook 使用 `document_qa_factual_source_v1` 做 reference-document 适配。 | 2026-08-17 的初跑使用旧 `top_k=10` 与旧 answer prompt，仅作诊断，不作最终横向比较；新 policy 需 smoke 后正式重跑。 |
| Mem0-G | `Mem0GDocumentQAMethod` | 单题单 namespace、逐 source 写入；普通 `add(prompt=...)` 不会进入其 vector path，因此新 runtime 通过顶层 `custom_instructions` 设置文档事实抽取 policy，并通过 `graph_store.custom_prompt` 约束关系抽取。 | Kuzu 与独占 Neo4j smoke 已通过；正式结果使用独占 Neo4j。 |
| A-MEM | `AMemDocumentQAMethod` | generic content analysis，无需改 third-party prompt。 | 先前误跑全量队列已中断；应以对齐后的 `n1000`、`top_k=5` / main QA prompt 重跑。 |

相关实现：

- `src/ragbench/methods/memory/document_qa.py`
- `src/ragbench/methods/memory/mem0_document_qa.py`
- `src/ragbench/methods/memory/amem_document_qa.py`
- `src/ragbench/pipelines/run_document_qa_benchmark.py`
- `scripts/run_document_qa_memory.py`
