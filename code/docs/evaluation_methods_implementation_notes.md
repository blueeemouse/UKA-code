# LLM-KnowledgeArena 评测方法实现说明

本文档基于当前仓库中 `/raid5/zhiyangli/LLM-KnowledgeArena/scripts` 及其调用的 `src/ragbench` 代码整理。重点说明每种评测方法在本项目中的真实实现方式，并标出与论文原始方法或常见官方实现不一致的地方。

> 说明：这里描述的是当前代码实现，不是方法论文的理想化流程。很多改动是为了在统一 benchmark、统一本地 evidence pool、统一本地 vLLM endpoint 下公平比较。

## 1. 总体评测框架

### 1.1 主要入口脚本

当前评测入口大致分三类：

| 类型 | 脚本 | 覆盖方法 |
|---|---|---|
| 单数据集单方法 runner | `scripts/run_naive_rag_*.py`, `scripts/run_rerank_rag_*.py`, `scripts/run_subquery_rag_*.py`, `scripts/run_adaptive_rag_*.py`, `scripts/run_react_*.py`, `scripts/run_ircot_*.py`, `scripts/run_rat_*.py` | HotpotQA、TriviaQA、NQ 上的 dense/process/agentic 方法 |
| 统一 benchmark runner | `scripts/run_graphrag_bench.py`, `scripts/run_frames_bench.py` | Naive RAG、Rerank RAG、SubQuery RAG、Adaptive-RAG、ReAct、IRCoT、RAT |
| 结构化方法 runner | `scripts/run_raptor_eval.py`, `scripts/run_graphrag_eval.py` | RAPTOR、GraphRAG |
| 批量调度脚本 | `scripts/run_llama70b_eval_20260808.sh`, `scripts/run_qwen14b_full_eval_20260623.sh`, `scripts/run_qwen14b_frames_2wiki_20260721.sh` | 调用上述 runner 批量跑模型/数据集/方法 |
| 辅助脚本 | `scripts/score_llm_as_judge_results.py`, `scripts/serve_openai_embeddings.py`, `scripts/run_frames_eval.py` | judge 打分、OpenAI-compatible embedding 服务、FRAMES zero-shot link-only baseline |

核心方法类在：

- `src/ragbench/methods/classic/naive_rag.py`
- `src/ragbench/methods/process/rerank_rag.py`
- `src/ragbench/methods/process/subquery_rag.py`
- `src/ragbench/methods/process/adaptive_rag.py`
- `src/ragbench/methods/process/ircot.py`
- `src/ragbench/methods/process/rat.py`
- `src/ragbench/methods/agentic/react.py`

RAPTOR 和 GraphRAG 不在 `src/ragbench/methods` 内直接实现，而是分别由独立脚本包装外部实现或官方包：

- RAPTOR: `scripts/run_raptor_eval.py` 调用 `/raid5/zhiyangli/CompareMethod/raptor`
- GraphRAG: `scripts/run_graphrag_eval.py` 调用 Microsoft GraphRAG CLI 建图，同时在 `hybrid` 查询时使用脚本内自定义查询逻辑

### 1.2 统一 pipeline

大多数方法通过 `src/ragbench/pipelines/run_method.py` 执行统一评测：

1. 为每个 `Sample` 调用 `method.prepare_sample(sample)`。
2. 调用 `method.answer(query)` 得到预测答案和 trace。
3. 使用 HotpotQA/SQuAD 风格 normalization 计算 EM/F1。
4. 可选调用同一个本地 LLM 做 LLM-as-Judge。
5. 写出：
   - `predictions/<run_id>.jsonl`
   - `traces/<run_id>.jsonl`
   - `metrics/<run_id>.json`

**重点差异：评测框架默认逐样本执行。**

很多论文中的 RAG 方法默认是全局 corpus 检索；本项目为了支持 HotpotQA distractor、2Wiki、FRAMES 等带局部 evidence 的 benchmark，经常在每条样本上临时构建小型索引，或者在 shared-corpus 数据集上只索引本地 benchmark corpus。这会显著改变检索空间、噪声规模和召回难度。

### 1.3 共同数据/证据设置

不同数据集的 evidence pool 来自 loader：

| 数据集 | loader | evidence 来源 |
|---|---|---|
| HotpotQA distractor | `load_hotpotqa` | 每题自带 10 个 paragraph，包括 supporting + distractor |
| TriviaQA | `load_triviaqa` | parquet 中 `search_results.description`，默认最多 10 条 |
| Natural Questions | `load_natural_questions` | 本地 JSONL 中 HTML/paragraph context |
| GraphRAG-Bench | `load_graphrag_bench` | medical/novel 子集的 shared corpus chunk |
| FRAMES | `load_frames` | Wikipedia links 对应的本地 article cache；可 `--skip-missing-articles` |
| 2WikiMultihopQA | `load_2wiki_multihop` | 每题 parquet `context` 字段中的本地候选段落 |
| MultiHopRAG | `load_multihoprag` | shared news corpus `corpus.json` |
| Bamboogle | `load_bamboogle` | 无外部 corpus，使用 question-only context |

**重点差异：Bamboogle 在本项目中不是完整 RAG 检索实验。**

Bamboogle loader 明确写入 `"No external evidence document is provided..."`，只给问题文本作为 context。这是为了保持 pipeline 可跑，不能等同于论文或真实开放域检索设置。

### 1.4 共同检索器和生成器

Dense retriever:

- 文件：`src/ragbench/retrievers/dense.py`
- 使用 `sentence_transformers.SentenceTransformer`
- 默认 embedding model: `/raid5/zhiyangli/model/all-MiniLM-L6-v2`
- normalize embedding 后用 numpy dot product 做 cosine similarity
- 不使用 FAISS；每次 `index_documents()` 直接替换内存矩阵

Reranker:

- 文件：`src/ragbench/retrievers/reranker.py`
- 使用 `sentence_transformers.CrossEncoder`
- 默认 reranker: `/raid5/zhiyangli/model/bge-reranker-v2-m3`

LLM:

- 文件：`src/ragbench/llm/local_vllm.py`
- 调 OpenAI-compatible `/v1/chat/completions`
- 默认 `temperature=0.0`
- 支持 local vLLM，如 Qwen2.5 或 Meta-Llama-3-70B-Instruct

**重点差异：所有 LLM prompt 都是项目内重新写的 benchmark prompt。**

这些 prompt 为了统一短答案 EM/F1，通常要求“return only short answer span”。这和很多论文里的自由生成、chain-of-thought 输出、web QA demo prompt 不完全一致。

## 2. Naive RAG

### 2.1 代码位置

- 方法类：`src/ragbench/methods/classic/naive_rag.py`
- 单独 runner：
  - `scripts/run_naive_rag_hotpotqa.py`
  - `scripts/run_naive_rag_triviaqa.py`
  - `scripts/run_naive_rag_nq.py`
- 统一 runner：
  - `scripts/run_graphrag_bench.py`
  - `scripts/run_frames_bench.py`

### 2.2 实现流程

1. `prepare_sample(sample)` 把 `sample.context_docs` 切成 chunk。
2. 默认 `chunk_mode="paragraph"`，即一个输入 document/paragraph 就是一个 chunk。
3. 可选 `chunk_mode="sentence"`，会按 metadata 中的 `sentences` 切句。
4. 用 `DenseRetriever.index_documents(chunks)` 建当前样本的内存索引。
5. 查询时使用原始问题做 dense retrieval，取 `top_k`，默认 5。
6. 把 retrieved docs 格式化为：
   ```text
   [1] Title: ...
   ...
   ```
7. 调本地 LLM 生成短答案。
8. 记录 retrieved docs、prompt、raw completion、token usage、latency。

### 2.3 与论文/标准 RAG 的差异

**重点差异：不是全局开放域 RAG。**

标准 RAG 通常在大规模外部 corpus 上建全局索引；这里 HotpotQA/TriviaQA/2Wiki 等大量运行是每题局部 context 上检索。对 HotpotQA distractor 来说，检索空间只有 10 个 paragraph；对 TriviaQA 来说，只有本地 search result descriptions。

**重点差异：不使用 FAISS 或向量数据库。**

本实现用 numpy 矩阵计算 cosine similarity。优点是依赖少、适合小 evidence pool；缺点是不能代表大规模 retrieval latency 或 indexing behavior。

**重点差异：prompt 强制短答案。**

默认 system prompt 强调如果答案是实体、日期、数字、短语，就只返回 span。这是为了 EM/F1 可比，不是所有 RAG 论文中的默认生成方式。

## 3. Rerank RAG

### 3.1 代码位置

- 方法类：`src/ragbench/methods/process/rerank_rag.py`
- reranker wrapper：`src/ragbench/retrievers/reranker.py`
- runner：
  - `scripts/run_rerank_rag_hotpotqa.py`
  - `scripts/run_rerank_rag_triviaqa.py`
  - `scripts/run_rerank_rag_nq.py`
  - `scripts/run_graphrag_bench.py`
  - `scripts/run_frames_bench.py`

### 3.2 实现流程

1. 和 Naive RAG 一样先对 `sample.context_docs` 建 dense index。
2. 第一阶段 dense retrieval 取 `retrieve_top_k`，默认 10。
3. 第二阶段用 BGE cross-encoder reranker 对 `(query, document_text)` 打分。
4. 保留 `rerank_top_k`，默认 5。
5. 把 rerank 后的 docs 拼进 prompt，调用 LLM 生成短答案。
6. trace 额外记录：
   - `rerank_latency_ms`
   - `candidates_before_rerank`
   - `candidates_after_rerank`

### 3.3 与论文/标准两阶段检索的差异

**重点差异：第一阶段候选集很小。**

很多 rerank pipeline 面向 BM25/dense top-100/top-1000，然后 cross-encoder 重排。本项目默认是 top10 -> top5，主要为了控制本地评测成本。

**重点差异：reranker 固定为本地 BGE reranker。**

论文或系统可能使用 monoT5、ColBERT、Cohere reranker、LLM reranker 等；这里统一使用 `/raid5/zhiyangli/model/bge-reranker-v2-m3`。

**重点差异：重排对象是当前 evidence pool 的 chunk，不是网页、passage collection 或全局 Wikipedia。**

这会让 rerank 的收益更像“在小候选池里排序”，不是完整搜索系统中的 reranking。

## 4. SubQuery RAG

### 4.1 代码位置

- 方法类：`src/ragbench/methods/process/subquery_rag.py`
- runner：
  - `scripts/run_subquery_rag_hotpotqa.py`
  - `scripts/run_subquery_rag_triviaqa.py`
  - `scripts/run_subquery_rag_nq.py`
  - `scripts/run_graphrag_bench.py`
  - `scripts/run_frames_bench.py`

### 4.2 实现流程

1. 对当前样本或 shared corpus 建 dense index。
2. 调 LLM 将原始问题分解为 2-4 个 self-contained sub-questions。
3. 解析 LLM 输出：
   - 优先解析 JSON array。
   - 失败则按行解析。
   - 再失败则 fallback 到原问题。
4. 对每个 sub-query 分别 dense retrieval，默认每个取 top5。
5. 合并所有检索结果：
   - 按 `doc_id` 去重。
   - 如果同一 doc 多次出现，保留最高 score。
   - 按 score 排序。
   - 最终保留 `rerank_top_k` 或 `top_k`。
6. 拼接合并后的 context，调用 LLM 生成最终答案。

### 4.3 与论文/常见 query decomposition 的差异

**重点差异：没有 sequential dependency。**

该实现是并行 sub-query retrieval：先一次性生成 sub-queries，再分别检索，再合并。它不是“先回答第一个子问题，再用中间答案生成下一个查询”的严格多跳链式检索。

**重点差异：没有训练 decomposition model。**

分解完全由当前评测 LLM zero-shot 生成；没有使用专门训练的 question decomposer。

**重点差异：没有对子问题答案做显式中间监督或验证。**

代码只使用 sub-queries 找 evidence，不生成/验证每个 sub-answer；最终答案直接由合并 context 生成。

## 5. Adaptive-RAG

### 5.1 代码位置

- 方法类：`src/ragbench/methods/process/adaptive_rag.py`
- runner：
  - `scripts/run_adaptive_rag_hotpotqa.py`
  - `scripts/run_adaptive_rag_triviaqa.py`
  - `scripts/run_graphrag_bench.py`
  - `scripts/run_frames_bench.py`

### 5.2 实现流程

Adaptive-RAG 先做问题复杂度分类，再路由到不同策略：

1. 调 LLM 分类问题复杂度：
   - `simple`: 不检索，直接回答。
   - `moderate`: 单轮 dense retrieval。
   - `complex`: 多轮 iterative retrieval。
2. `simple` 路径：
   - 直接用 no-retrieval prompt 回答。
3. `moderate` 路径：
   - 原问题 dense retrieval top-k。
   - context + question 生成答案。
4. `complex` 路径：
   - 第一步用原问题检索。
   - 从当前 context 中生成一个 evidence sentence。
   - 用 evidence sentence 和原问题规划下一个 retrieval query。
   - 重复最多 `multi_step_max_steps` 次。
   - 合并每轮检索结果，去重。
   - 最终用合并 context 生成答案。

默认配置：

- `top_k=5`
- `multi_step_max_steps=2`
- `temperature=0.0`
- `classify_temperature=0.0`
- `decompose_temperature=0.0`

### 5.3 与 Adaptive-RAG 论文的差异

**重点差异：论文中的 classifier 被替换成 LLM prompt classifier。**

代码注释明确写了“simplified from the original T5 classifier”。论文 Adaptive-RAG 使用训练/微调的复杂度 classifier；本项目用当前 LLM 通过 prompt 输出 `simple/moderate/complex`。

**重点差异：complex 路径更接近 IRCoT-style iterative retrieval。**

代码注释也说明 multi-step 部分“follows the reference Adaptive-RAG/IRCoT style more closely than parallel sub-query retrieval”。它不是论文原版所有 retriever/reader 策略的完整复现，而是项目内可比的三路策略实现。

**重点差异：分类、检索规划、答案生成共用同一个本地 LLM endpoint。**

论文中 classifier、retriever、reader 可能是不同模型或模块；这里为了统一和简化，LLM 同时负责分类、生成 evidence、规划下一步查询和最终回答。

**重点差异：多步上限较小。**

批量脚本中 GraphRAG-Bench 常用 `--multi-step-max-steps 2`；FRAMES/2Wiki/Llama 70B 也多为 2。这个限制控制成本，但可能低于复杂多跳问题需要的推理深度。

## 6. ReAct

### 6.1 代码位置

- 方法类：`src/ragbench/methods/agentic/react.py`
- runner：
  - `scripts/run_react_hotpotqa.py`
  - `scripts/run_react_triviaqa.py`
  - `scripts/run_graphrag_bench.py`
  - `scripts/run_frames_bench.py`

### 6.2 实现流程

ReAct 方法包括一个本地 evidence environment：

1. `prepare_sample(sample)` 将 `sample.context_docs` 放入 `LocalEvidenceEnv`。
2. LLM 根据 few-shot prompt 输出 `Thought` 和 action。
3. 支持三种 action：
   - `Search[query]`
   - `Lookup[keyword]`
   - `Finish[answer]`
4. `Search` 的实现是本地 lexical scoring：
   - query 和 title 完全匹配加分。
   - query 是 title 子串加分。
   - query 是 document text 子串加分。
   - query token 与 doc token overlap 加分。
5. `Lookup` 在当前 document 内查找包含 keyword 的下一个句子。
6. 如果 LLM 输出无法 parse action，会追加 repair prompt 要求输出合法 action。
7. 如果达到 max steps 仍未 `Finish`，会用当前 observations 做 final fallback answer。

默认配置：

- HotpotQA/TriviaQA/FRAMES/2Wiki 常用 `max_steps=6`
- GraphRAG-Bench 常用 `max_steps=3`
- 每步最大生成 token 默认 128
- observation 最多 900 characters

### 6.3 与 ReAct 论文/HotpotQA demo 的差异

**重点差异：Search/Lookup 不是 Wikipedia API。**

ReAct 原始 HotpotQA demo 使用 Wikipedia search/lookup 工具；本项目的 `Search` 只在当前样本的本地 documents 中做 lexical search。没有网络、没有 Wikipedia 全站搜索、没有 page disambiguation。

**重点差异：没有 dense retriever。**

ReAct 在本实现中不使用 embedding model；Search 是手写的 token overlap/title match scorer。所以它和 Naive/Rerank 的检索能力不是同一种检索器。

**重点差异：prompt examples 固定且较短。**

代码内置 3 个 ReAct few-shot examples。它们服务于 HotpotQA 风格问题，但对于 GraphRAG-Bench 长答案或 FRAMES 复杂问题并不一定匹配。

**重点差异：有工程化 repair 和 fallback。**

原论文关注 Thought/Action/Observation loop；这里额外加入 parse failure repair prompt 和 final fallback answer，避免无效 action 直接导致空预测。

## 7. IRCoT

### 7.1 代码位置

- 方法类：`src/ragbench/methods/process/ircot.py`
- runner：
  - `scripts/run_ircot_hotpotqa.py`
  - `scripts/run_ircot_triviaqa.py`
  - `scripts/run_graphrag_bench.py`
  - `scripts/run_frames_bench.py`

### 7.2 实现流程

IRCoT 当前实现：

1. 初始化 retrieval query 为原问题。
2. 每一步：
   - 用当前 retrieval query 做 dense retrieval，默认 top-k。
   - 将新文档合并进 accumulated retrieved docs，按 doc_id 去重。
   - 用 accumulated context + reasoning so far 生成一个短 factual reasoning sentence。
   - 将 reasoning sentence 加入 reasoning_steps。
   - 下一轮 retrieval query = 原问题 + 累积 reasoning。
3. 最多执行 `max_steps` 步。
4. 最后用 accumulated context + reasoning 生成最终短答案。

默认/常用配置：

- HotpotQA/TriviaQA: `top_k=6`, `max_steps=4`, `max_context_docs=15`
- GraphRAG-Bench: `top_k=5`, `max_steps=2`
- FRAMES/2Wiki: `top_k=5`, `max_steps=4`

### 7.3 与 IRCoT 论文/官方代码的差异

**重点差异：检索源被限制为本地 evidence pool。**

论文/官方 IRCoT 通常结合 BM25/DPR 等在外部 corpus 或 Wikipedia 上进行 iterative retrieval。本项目只在每题 context 或 benchmark shared corpus 中检索。

**重点差异：中间 CoT prompt 被改写，禁止提前输出 final answer。**

代码中的 `COT_SYSTEM` 和 `COT_TEMPLATE` 明确要求“Generate one short factual reasoning sentence”并且“Do not give the final answer during intermediate reasoning”。这是因为历史 run 中出现过模型第一步直接输出 final answer 或 `Not provided`，导致没有真正执行多轮检索。

**重点差异：没有原版 IRCoT 的完整 demonstration/retriever 设置。**

本实现保留 retrieve -> CoT sentence -> retrieve 的控制流，但没有复刻论文中的全部 few-shot prompt、BM25 配置、Wikipedia corpus 或中间答案抽取策略。

**重点差异：固定步数上限和 context 上限。**

`max_steps`、`max_context_docs` 是工程参数；GraphRAG-Bench 为省成本常用 2 步，可能不足以代表论文完整迭代能力。

## 8. RAT

### 8.1 代码位置

- 方法类：`src/ragbench/methods/process/rat.py`
- runner：
  - `scripts/run_rat_hotpotqa.py`
  - `scripts/run_rat_triviaqa.py`
  - `scripts/run_graphrag_bench.py`
  - `scripts/run_frames_bench.py`

### 8.2 实现流程

RAT 当前实现保留了“draft -> query -> retrieve -> revise -> final”的控制流：

1. 用 LLM 对原问题生成一个 concise answer plan/draft，分成 `max_steps` 个短段落。
2. `_split_draft` 将 draft 按段落、列表行或句子拆成 thought units。
3. 对每个 thought unit：
   - 将当前累计 draft 交给 LLM 生成一个 retrieval query。
   - 用该 query 在本地 dense index 中检索 top-k docs。
   - 用检索 evidence 修订当前 draft。
4. 将所有检索到的 docs 去重后，拼接为 final context。
5. 用 final context + revised draft 生成最终短答案。

默认/常用配置：

- HotpotQA/TriviaQA: `top_k=3`, `max_steps=4`
- GraphRAG-Bench: `top_k=5`, `max_steps=2`
- FRAMES/2Wiki: `top_k=5`, `max_steps=4`
- draft temperature 默认 0.2，其余生成 temperature 0.0

### 8.3 与 RAT 论文的差异

**重点差异：web/search engine retrieval 被替换成本地 dense retrieval。**

RAT 原始设定通常面向检索增强思维链，利用搜索 query 获取外部 evidence。这里所有 query 都只检索样本本地 context 或 benchmark corpus。

**重点差异：draft/revision 都使用统一本地 LLM prompt。**

论文实现中可能有更细的 prompt、示例、外部搜索结果格式和 revision 策略；本项目用简化 prompt 保持与其他方法的本地 vLLM 可比。

**重点差异：final answer 被压成短答案格式。**

RAT 原本偏向逐步修正 reasoning/answer draft；本项目最终 prompt 要求实体、日期、数字等只输出 span，以服务 EM/F1。

**重点差异：检索 query 来自累计 draft，而不是严格逐句原文 thought。**

代码每步把当前累计 `answer_draft` 交给 query generator；这和一些 RAT 版本按每个 thought/句子生成检索 query 的粒度可能不同。

## 9. RAPTOR

### 9.1 代码位置

- runner：`scripts/run_raptor_eval.py`
- 外部实现：`/raid5/zhiyangli/CompareMethod/raptor`

### 9.2 实现流程

`run_raptor_eval.py` 是 wrapper，不直接实现 RAPTOR 树算法。它做的事情是：

1. 加载 benchmark samples。
2. 加载本地 sentence-transformer embedding model。
3. 构造本地 OpenAI-compatible LLM summarizer 和 QA model：
   - `LocalQwenSummarizer`
   - `LocalQwenQA`
4. 为每条样本选择 context docs：
   - 默认使用该样本全部 context。
   - 如果传入 `--preselect-top-docs N`，先用 embedding similarity 选 top-N docs。
5. 每条样本新建一个 `RetrievalAugmentation(config)`。
6. `ra.add_documents(context_text)` 建 RAPTOR tree。
7. `ra.answer_question(...)` 生成答案。
8. 写出 predictions、traces、metrics。

常用配置：

- `--top-k 5`
- `--preselect-top-docs 8`
- `--leaf-only`
- `--answer-max-tokens 128/192`
- `--summary-max-tokens 100`
- `--tree-max-tokens 150`
- `--tree-num-layers 5`

### 9.3 与 RAPTOR 论文/原实现的差异

**重点差异：常用 `leaf_only`，会弱化甚至绕过 RAPTOR 的层次摘要树。**

`--leaf-only` 会设置：

- `tr_num_layers=1`
- `tr_start_layer=0`
- `tb_num_layers=1`
- `tb_max_tokens=max(tree_max_tokens, 4096)`
- 查询时 `collapse_tree=not leaf_only`

这使运行更像“RAPTOR wrapper 下的 leaf retrieval + QA”，不是论文中完整 recursive clustering + multi-level summaries 的典型设置。

**重点差异：每条样本独立建 RAPTOR 对象和树。**

很多 RAPTOR 应用会对一个较大 corpus 构建持久化树；这里在每个 sample loop 中新建 `RetrievalAugmentation`，然后 add 当前样本 context。对 HotpotQA/2Wiki 等是局部树，对 GraphRAG-Bench 也可能配合 preselect 后建小树。

**重点差异：为了环境兼容加入 shim。**

脚本对 `umap`、`tiktoken`、`faiss` 都有 fallback stub。尤其是 `umap`：如果真正触发 clustering 且没装 `umap-learn`，会报错；常用 `leaf_only` 正是为了避开这个路径。

**重点差异：可选 preselect 改变了 RAPTOR 原始 corpus 输入。**

`--preselect-top-docs 8` 会先用 embedding similarity 对 context docs 过滤，再建 RAPTOR tree。论文原版通常不会先按问题裁剪 corpus 再建树；这是本项目控制成本、减少噪声的工程改造。

## 10. GraphRAG

### 10.1 代码位置

- runner：`scripts/run_graphrag_eval.py`
- 外部 GraphRAG CLI：运行环境中的 `graphrag`，配置指向 Microsoft GraphRAG 风格工作区
- embedding 服务：`scripts/serve_openai_embeddings.py`

### 10.2 实现流程

GraphRAG runner 分为 prepare/index/query：

1. 加载 benchmark samples。
2. `prepare_workspace` 写入 GraphRAG workspace：
   - `input/<dataset>_n<k>_external_knowledge.txt`
   - `source_documents.jsonl`
   - `qid_to_source_docs.json`
   - `settings.yaml`
   - `.env`
   - `manifest.json`
3. `settings.yaml` 配置：
   - LLM: litellm + OpenAI-compatible local endpoint
   - Embedding: OpenAI-compatible embedding endpoint
   - chunking: token chunk, 默认 `chunk_size=600`, `chunk_overlap=80`
   - vector store: LanceDB
   - entity types: organization/person/geo/event
   - graph pruning: `min_node_freq=2`, `min_node_degree=1`
4. 可选启动本地 embedding server：
   - `scripts/serve_openai_embeddings.py`
   - `/v1/models`
   - `/v1/embeddings`
5. 调用 `graphrag index --root <workspace> --method <standard|fast>` 建索引。
6. 查询：
   - `local/global/basic` 调用 GraphRAG CLI query engine。
   - `hybrid` 使用脚本内自定义 `_query_hybrid`。

批量评测主要使用：

- `--query-method hybrid`
- `--index-method fast`
- `--skip-community-reports`
- `--chunk-size 600`
- `--chunk-overlap 80`
- `--llm-max-tokens 128/192`

### 10.3 Hybrid 查询的真实实现

当前结果中大量 `graphrag_hybrid` 不是纯官方 GraphRAG query engine，而是自定义 hybrid：

1. `_select_hybrid_docs` 从当前 sample 的 `context_docs` 中选源文档：
   - 用问题 token 与 title/text token overlap 打分。
   - bridge-like 问题优先取 ranked top2，并沿 title mention 扩展 linked docs。
   - yes/no 问题会取更多 ranked docs。
2. `GraphRAGContext` 从 GraphRAG 输出的 parquet 中读取：
   - `text_units.parquet`
   - `entities.parquet`
   - `relationships.parquet`
3. 按 `Source question id` 或 selected titles 取当前问题相关 text units。
4. 从 text units 中收集 entity ids 和 relationship ids。
5. 拼接 prompt：
   - 当前问题 source documents
   - graph entities
   - graph relationships
6. 用 OpenAI-compatible LLM 直接生成答案。

### 10.4 与 GraphRAG 论文/官方 Microsoft GraphRAG 的差异

**重点差异：`hybrid` 是项目自定义查询，不是官方 GraphRAG hybrid query。**

`local/global/basic` 才调用 `graphrag.cli.query`。当前主结果使用的 `hybrid` 会自己拼 source docs + graph facts，然后直接调用 LLM。这保留了 GraphRAG 索引产出的 entities/relationships，但查询逻辑不是 Microsoft GraphRAG 官方 local/global search pipeline。

**重点差异：常用 `--skip-community-reports`。**

这会把 workflows 改为：

- load input documents
- create base text units
- create final documents
- extract graph nlp
- prune graph
- finalize graph
- create communities
- create final text units
- generate text embeddings

也就是说社区报告生成被跳过，GraphRAG 的 global search 中很重要的 community report 部分没有完整运行。

**重点差异：图抽取使用 `extract_graph_nlp` regex English。**

在 skip-community-reports 设置下，workflow 使用 `extract_graph_nlp`，配置为 `regex_english`。这和官方 GraphRAG 依赖 LLM 抽实体/关系的标准流程不同，速度更快但图语义能力更弱。

**重点差异：每个 benchmark workspace 由当前样本集合生成。**

输入文件把每个 source document 标记 `Source question id`，后续 hybrid 查询按 qid 取子图。这是为了避免跨问题泄漏、支持 per-question evidence，但和在完整 corpus 上构图再全局查询不同。

**重点差异：Graph pruning 和 Bamboogle 特判。**

默认 pruning 是 `min_node_freq=2`, `min_node_degree=1`；Bamboogle 会降到 `min_node_freq=1`, `min_node_degree=0`。这是为了避免小 corpus 上图被剪空。

## 11. FRAMES zero-shot link-only baseline

### 11.1 代码位置

- `scripts/run_frames_eval.py`

### 11.2 实现流程

该脚本不走 RAG 方法类，而是：

1. 加载 FRAMES TSV。
2. prompt 中只给问题和 Wikipedia link titles/URLs。
3. 明确提示本地 checkout 没有 article text。
4. 让 LLM 用自身知识和 link title hints 回答。
5. 计算 EM/F1 和按 reasoning type 聚合。

### 11.3 与 RAG 评测的差异

**重点差异：这不是完整 retrieval run。**

脚本说明里已经写明只使用 Wikipedia links，不提供 article text。它只能作为 zero-shot/link-hint baseline，不能和 `run_frames_bench.py --frames-article-cache ...` 的本地证据 RAG 等价比较。

## 12. LLM-as-Judge

### 12.1 代码位置

- 在线 pipeline 内部 judge：`src/ragbench/metrics/llm_as_judge.py`
- 离线批量 judge：`scripts/score_llm_as_judge_results.py`

### 12.2 实现流程

在线版本：

1. 给定 question、prediction、gold answers。
2. 要求 judge LLM 返回 JSON: `{"score": <0-1>}`。
3. 解析 JSON；失败时 fallback 到输出中的第一个数字。
4. score clamp 到 `[0, 1]`。

离线批量版本：

1. 读取已有 predictions JSONL。
2. 按 batch 构造多个 item 的 judge prompt。
3. 要求返回 `{"scores":[{"id":0,"score":0.0}]}`。
4. 写 `/judge/<run_id>.jsonl`，并更新 metrics。

### 12.3 注意事项

**重点差异：judge 通常使用同一个或同类本地 LLM。**

这不是独立人工标注，也不是官方 benchmark metric。它适合粗略衡量语义相似度，但会受 judge model 偏好、prompt 和输出解析影响。

**重点差异：GraphRAG-Bench 长答案更应该看 long-form metrics。**

GraphRAG-Bench 的 answer 经常是句子、摘要或生成式答案；EM/F1 和 LLM-as-Judge 都只是辅助。项目额外计算了 ROUGE-L、token precision、token recall、pred/gold tokens。

## 13. 指标实现

### 13.1 EM/F1

文件：`src/ragbench/metrics/em_f1.py`

实现接近 HotpotQA official evaluator：

1. 小写。
2. 去 punctuation。
3. 去冠词 `a/an/the`。
4. 压缩空白。
5. EM 比较 normalized string。
6. F1 用 normalized whitespace tokens overlap。
7. 多 gold answer 取 best score。

**重点差异：所有数据集都统一用 HotpotQA/SQuAD 风格 EM/F1。**

这对 HotpotQA/TriviaQA/2Wiki 还算自然，但对 GraphRAG-Bench、FRAMES、MultiHopRAG 这类答案形态更复杂的数据集不一定是官方最合适指标。

### 13.2 GraphRAG-Bench long-form metrics

在 `scripts/run_graphrag_bench.py`、`scripts/run_raptor_eval.py`、`scripts/run_graphrag_eval.py` 内部重复实现：

- ROUGE-L: normalized token LCS F-measure
- token precision
- token recall
- pred tokens
- gold tokens
- by question type aggregation

**重点差异：这是项目内轻量实现，不是调用官方 ROUGE package。**

它用于横向比较本项目结果，但如果论文最终要报告官方 GraphRAG-Bench 指标，需要确认官方评测脚本口径。

## 14. 批量脚本中的实际配置

### 14.1 Llama 70B 全量评测

脚本：`scripts/run_llama70b_eval_20260808.sh`

关键配置：

- LLM: `/raid5/zhiyangli/model/Meta-Llama-3-70B-Instruct`
- endpoint: `http://127.0.0.1:8010/v1`
- embedding/reranker device: CPU
- embedding endpoint: `http://127.0.0.1:8003/v1`
- result dir: `/raid5/zhiyangli/LLM-KnowledgeArena-Results`

方法参数：

| 方法 | HotpotQA/TriviaQA | GraphRAG-Bench | FRAMES/2Wiki |
|---|---|---|---|
| Naive RAG | top5 | top5 | top5 |
| Rerank RAG | top10 -> top5 | top10 -> top5 | top10 -> top5 |
| SubQuery RAG | top5 | top5 | top5 |
| Adaptive-RAG | top5, max steps 2 | top5, max steps 2 | top5, max steps 2 |
| RAPTOR | top5, preselect8, leaf_only | top5, preselect8, leaf_only | top5, preselect8, leaf_only |
| GraphRAG | hybrid, fast, skip reports | hybrid, fast, skip reports | hybrid, fast, skip reports |
| ReAct | steps6 | steps3 | steps6 |
| IRCoT | Hotpot/Trivia top6 steps4 | top5 steps2 | top5 steps4 |
| RAT | Hotpot/Trivia top3 steps4 | top5 steps2 | top5 steps4 |

**重点差异：GraphRAG 的 embedding server 用 CPU。**

脚本显式传 `--embed-device cpu`，避免 70B 占满 GPU 后 embedding server OOM。这是硬件环境适配，不是方法本身。

### 14.2 Qwen 14B 批量评测

脚本：

- `scripts/run_qwen14b_full_eval_20260623.sh`
- `scripts/run_qwen14b_frames_2wiki_20260721.sh`

主要和 Llama 70B 类似，但：

- 14B full eval 早期使用 `BASE_URL=http://localhost:8004/v1`
- frames/2wiki rerun 使用 `BASE_URL=http://127.0.0.1:8010/v1`
- 后续为了避免 GPU 显存冲突，部分 embedding/reranker 改成 CPU

## 15. 方法差异总览

| 方法 | 本项目实现保留了什么 | 与论文/官方最大不同 |
|---|---|---|
| Naive RAG | dense retrieve -> context prompt -> answer | 局部 evidence pool，不是全局 corpus；numpy cosine，不是 FAISS/向量库 |
| Rerank RAG | dense candidate -> cross-encoder rerank -> answer | candidate 很小，固定 BGE reranker，局部证据 |
| SubQuery RAG | LLM 分解 -> 多 query 检索 -> 合并 -> answer | 并行分解，不做中间子问题答案验证 |
| Adaptive-RAG | 复杂度分类 -> no/single/multi retrieval | T5 classifier 换成 LLM prompt classifier；multi-step 更像 IRCoT |
| ReAct | Thought/Action/Observation loop | Search/Lookup 是本地 lexical tool，不是 Wikipedia/API tool |
| IRCoT | retrieve -> one CoT sentence -> retrieve -> final answer | 本地 dense retrieval；prompt 被改成禁止中间直接 final answer |
| RAT | draft -> query -> retrieve -> revise -> final | web retrieval 换成本地 dense retrieval；最终压成短答案 |
| RAPTOR | 调外部 RAPTOR package，tree/retrieval/QA 由其完成 | 常用 leaf_only 和 preselect，弱化完整层次摘要树 |
| GraphRAG | 调 GraphRAG index，使用 entities/relationships | 主结果的 hybrid 查询是自定义拼 context，不是官方 hybrid query；常跳过 community reports |

## 16. 写论文/报告时建议如实说明的实现限制

1. 本项目主要比较“同一 evidence setting 下的方法变体”，不是严格复现每篇论文的原始开放域环境。
2. 多数方法使用同一 embedding model `/raid5/zhiyangli/model/all-MiniLM-L6-v2`，这有助于公平，但不一定是论文原方法的最佳 retriever。
3. ReAct、IRCoT、RAT 的外部工具被替换成本地 evidence 检索，不能直接和原论文的 web/Wikipedia tool 结果等价。
4. RAPTOR 常用 `leaf_only`，应在报告中标注为 cost-controlled RAPTOR adaptation。
5. GraphRAG `hybrid` 主结果应标注为 project-specific hybrid GraphRAG context construction，而不是 Microsoft GraphRAG official local/global query result。
6. GraphRAG-Bench 应优先报告 long-form ROUGE-L/token recall 等指标，EM/F1 只能作为辅助。
7. FRAMES 如果使用 `run_frames_eval.py`，那是 link-only zero-shot baseline；如果使用 `run_frames_bench.py` 且有 article cache，才是本地 evidence RAG。
8. Bamboogle 当前是 question-only weak-evidence setting，不应被描述为完整检索增强实验。

