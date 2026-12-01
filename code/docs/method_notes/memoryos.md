# MemoryOS

## MAB LME（7B 正式运行）

```bash
.venv-amem/bin/python scripts/run_memoryos_longmemeval.py \
    --config configs/experiments/memoryos_mab_lme.yaml
```

端口：8009。结果输出到 `/raid5/zhiyangli/LLM-KnowledgeArena-Results`，不手动指定 `run_id`。

### MAB-LME 评测

```bash
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
bash scripts/eval_memory_predictions.sh --benchmark mab_lme --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/memoryos__mab_lme__qwen2.5-7b-instruct__seed42__top10__20260728-1041.jsonl --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results --simplify --simplify-base-url http://localhost:8008/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

## 参考来源

- Memory-in-the-LLM-Era: `/home/lhz/code/Memory-in-the-LLM-Era/code/Method/memoryos/main.py`
- Memory-in-the-LLM-Era utils: `/home/lhz/code/Memory-in-the-LLM-Era/code/Method/memoryos/utils.py`
- MemoryData adapter: `/home/lhz/code/all_mem/MemoryData/methods/memoryos/memoryos_adapter.py`
- MemoryData runtime: `/home/lhz/code/all_mem/MemoryData/methods/memoryos/source/memoryos/runtime.py`
- MemoryData support: `/home/lhz/code/all_mem/MemoryData/utils/memory_runtime_support.py`
- MemoryData answer templates: `/home/lhz/code/all_mem/MemoryData/benchmark/memoryagentbench/prompts/benchmark_templates.py`

## 目标

先实现一个和两个参考仓库语义一致、但能接入本项目统一 `RAGMethod` / trace / source-id 体系的 MemoryOS 方法。

这里的策略不是照搬某一个仓库的脚本入口，而是把两边的有效部分拆开：

- 参考 Memory-in 的 prompt 和行为约束。
- 参考 MemoryData 的 runtime 分层、状态管理和 adapter 形态。
- 最终 answer 仍然走本项目统一的回答生成路径，避免 MemoryOS 单独分叉出一套答案链路。

## 对齐策略

| 方面 | 对齐对象 | 结论 | 原因 |
|---|---|---|---|
| 方法形态 | MemoryData adapter/runtime | 采用 `runtime + adapter` 的结构，而不是 Memory-in 的单文件 runner | 本项目的 memory 方法需要可复用、可持久化、可接 trace；adapter 形态更适合接入当前框架 |
| 记忆写入流程 | MemoryData runtime | 按 turn 逐条 `add_chunk()`，由 short-term overflow 驱动 mid-term / long-term 更新 | 这是 MemoryOS 的核心状态机，且 MemoryData 已经把它拆成可维护的运行时逻辑 |
| prompt 语义 | Memory-in + MemoryData | 保留 Memory-in 的任务描述风格，但内部拆分为 MemoryData 式的小 prompt | Memory-in 的脚本更接近原始展示效果，MemoryData 的拆分更适合工程实现 |
| 内部 LLM 参数 | MemoryData runtime | 默认使用确定性调用：大部分内部步骤 `temperature=0.0`，少数汇总步骤使用 `0.3`，`max_tokens` 走步骤级配置 | 这更适合 memory state 更新，避免每次写入产生不稳定漂移 |
| 最终答案生成 | 本项目统一 answer pipeline | 不直接复用 Memory-in 的 inline answer 生成 | 需要和其他方法保持同一 answer prompt / token / trace 口径 |
| source-id 处理 | 本项目现有约定 | LOCOMO 用 turn id，LongMemEval 用 session id；检索结果继续写入 `retrieved_source_id_groups` | 这样才能和现有 recall / provenance 评测一致 |

## Submodule 与 Provenance 决策

MemoryOS 第一版不引入新的 third-party submodule。

理由：

- Memory-in-the-LLM-Era 的 MemoryOS 是其项目内方法代码，不是独立包。
- MemoryData 的 MemoryOS runtime 也是 repository-adapted runtime，依赖它自己的 `utils.memory_runtime_support` 和 agent lifecycle。
- 本项目最终仍然需要接自己的 `LLMClient`、embedding、`Document`、`Trace`、source-id recall 和 config；直接 import 外部项目反而会增加适配成本。

因此本项目会原生实现一个私有 `_MemoryOSRuntime`，核心状态机和参数对齐 MemoryData runtime，但代码放在本项目 `memoryos.py` 内。

### source_ids 记录方式

MemoryData 的 MemoryOS provenance 是通过 sidecar 记录 normalized text 到 source ids 的映射：写入时记录文本，检索时用 `retrieval_queue[*].user_input` 反查 source ids。相关函数在 `/home/lhz/code/all_mem/MemoryData/utils/agent.py`：

- `_remember_locomo_source_ids_for_text(...)`
- `_lookup_locomo_source_id_groups_by_texts(...)`
- `_handle_memoryos_agent(...)`

本项目不复刻这个 text-sidecar 方案。原因是文本反查容易受格式化、重复文本、清洗差异影响。

本项目会直接在内部 record 上携带 provenance：

```text
ShortTermMessage.source_ids
PageRecord.source_ids
KnowledgeEntry.source_ids optional
```

默认流程：

```text
dataset turn/session source id
-> formatted memory chunk
-> ShortTermMessage.source_ids
-> evicted PageRecord.source_ids
-> retrieval_queue[*].source_ids
-> Document.metadata["source_ids"]
-> Trace.extra["retrieved_source_id_groups"]
```

`page_id` 仍然保留为 MemoryOS 内部 id，只负责 page 查找、前后连接和 retrieval queue 标识；它不是外部 benchmark id。

## LLM 设置规划

### 1. 写入阶段

MemoryOS 的写入阶段会拆成多个内部 LLM 调用，对应 MemoryData runtime：

- 关键词抽取：`temperature=0.0`, `max_tokens=64`
- 多主题摘要：`temperature=0.0`, `max_tokens=memoryos_llm_max_tokens`
- 助手知识抽取：`temperature=0.0`, `max_tokens=256`
- 用户画像分析：`temperature=0.0`, `max_tokens=memoryos_llm_max_tokens`
- 画像合并：`temperature=0.0`, `max_tokens=memoryos_llm_max_tokens`
- 连续性判断：`temperature=0.0`, `max_tokens=10`
- meta summary 更新：`temperature=0.3`, `max_tokens=128`

### 2. 回答阶段

回答阶段不走 Memory-in 的 `generate_system_response_with_meta()` 函数，而是把 MemoryOS 检索出来的 `combined_texts` / `retrieval_queue` 转成本项目统一的 `Document` evidence。最终回答时，这些 evidence 仍然会合并成一个上下文 prompt 交给本项目已有的 answer LLM。

原因很直接：

- 保证和 mem0 / MemoChat / A-MEM 的回答口径一致。
- 避免每个 memory 方法各自维护一套回答模板，导致方法差异里混入 answer prompt 差异。
- 让方法比较只发生在“检索和记忆构建”层，而不是回答模板层。

这里不是为了严格复现 Memory-in 的完整 runner；Memory-in 只作为方法结构和 prompt 语义参考。

## 运行环境

MemoryOS 不需要独立子模块或独立 venv。方法实现为纯 Python，不依赖外部 MemoryOS 包。
自 2026-09-14 起，MemoryOS 的所有新 benchmark run 统一使用 `.venv-mem0`；不得因为与 A-MEM、MemoChat
依赖兼容而改用 `.venv-amem`。此前使用其他环境的结果应在登记时明确标注，不能与统一环境的新结果混写。

依赖：

```text
openai, sentence_transformers, numpy, tqdm
```

上述依赖在现存的 `.venv-mem0` 中已满足。

Runner 复用 `run_amem_*.py` 的通用 helper（`_load_yaml`、`_make_run_id`、`_write_resolved_config` 等），因此新的 MemoryOS run 直接用 `.venv-mem0` 的 Python 即可；文档中更早日期的 `.venv-amem` 命令仅保留作历史记录：

```bash
.venv-amem/bin/python scripts/run_memoryos_locomo.py \
    --config configs/experiments/memoryos_locomo.yaml

.venv-amem/bin/python scripts/run_memoryos_longmemeval.py \
    --config configs/experiments/memoryos_longmemeval.yaml
```

### LOCOMO 实验命令

7B（answer 和 memory runtime 共用 `8006`）：

```bash
.venv-amem/bin/python scripts/run_memoryos_locomo.py \
  --config configs/experiments/memoryos_locomo.yaml \
  --llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct \
  --llm-base-url http://localhost:8006/v1 \
  --memory-llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct \
  --memory-llm-base-url http://localhost:8006/v1
```

14B（answer 和 memory runtime 共用 `8009`）：

```bash
.venv-amem/bin/python scripts/run_memoryos_locomo.py \
  --config configs/experiments/memoryos_locomo.yaml \
  --llm-model /raid5/zhiyangli/model/Qwen2.5-14B-Instruct \
  --llm-base-url http://localhost:8009/v1 \
  --memory-llm-model /raid5/zhiyangli/model/Qwen2.5-14B-Instruct \
  --memory-llm-base-url http://localhost:8009/v1
```

每次运行会按模型、seed、top-k 和当前时间自动生成 run id。运行完成后，使用 `scripts/eval_retrieval_recall.py` 对 trace 计算的 Recall@K 会自动优先采用 `memorydata_historical_source_id_groups`。

### LongMemEval 实验命令

7B（answer 和 memory runtime 共用 `8006`）：

```bash
.venv-amem/bin/python scripts/run_memoryos_longmemeval.py \
  --config configs/experiments/memoryos_longmemeval.yaml \
  --llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct \
  --llm-base-url http://localhost:8006/v1 \
  --memory-llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct \
  --memory-llm-base-url http://localhost:8006/v1
```

14B（answer 和 memory runtime 共用 `8009`）：

```bash
.venv-amem/bin/python scripts/run_memoryos_longmemeval.py \
  --config configs/experiments/memoryos_longmemeval.yaml \
  --llm-model /raid5/zhiyangli/model/Qwen2.5-14B-Instruct \
  --llm-base-url http://localhost:8009/v1 \
  --memory-llm-model /raid5/zhiyangli/model/Qwen2.5-14B-Instruct \
  --memory-llm-base-url http://localhost:8009/v1
```

#### 全量 LME 运行时间估计

LongMemEval 全量 500 samples，每 sample 约 500 turns。MemoryOS 对每个 turn 执行 keyword extraction / summary / profile update 等多轮 LLM 调用，单个 sample 约需 2 小时（7B）或 2.1 小时（14B）。估计全量运行约 **40 天**（7B）和 **42 天**（14B）。若需快速验证，建议加 `--n-samples 100` 先跑 sample100。

（以上估计基于 2026-07-26 实际进度：7B 运行 2 天完成 22/500 samples，14B 运行 2 天完成 23/500 samples。）

## 核心实现

### 1. runtime 组装

新增 MemoryOS 方法时，先构建一个 per-sample in-memory runtime：

- `memory_dir`：保留为 runtime 输出/后续持久化目录；第一版不做 save/load
- `model/base_url/api_key`：写入阶段 chat backend
- `embedding_model/provider/base_url/api_key/dimensions`：embedding backend
- `retrieve_num`、`short_term_capacity`、`mid_term_capacity`、`queue_capacity`、`session_top_k`
- `topic_similarity_threshold`、`heat_threshold`
- `summary_chars`、`keyword_limit`
- `segment_threshold`、`page_threshold`、`knowledge_threshold`
- `llm_max_tokens`

### 2. 核心状态机

MemoryOS 的核心循环按 MemoryData runtime 实现：

1. turn 到来时，如果 short-term 已满，先迁移最老的 short-term item。
2. 当前 turn 进入 short-term memory，保持为 direct recent context。
3. evicted turns 形成 `PageRecord`。
4. 先做连续性判断和 meta-summary 更新。
5. 再做多主题摘要，并把 page 插入/合并到 session。
6. session 热度超过阈值后，更新 user profile / private facts / assistant knowledge。
7. answer 阶段把 STM 作为 recent context 直接加入 prompt，同时检索 summary / page / knowledge / profile。

### 3. 检索输出

`retrieve()` 需要保留 MemoryData 的语义：

- `retrieval_queue`
- `long_term_knowledge`
- `user_profiles`
- `assistant_knowledge`
- `combined_texts`

本项目接入时会把检索字段转成 `Document` evidence，并附带 source-id 元信息；STM 单独作为 direct context 返回，不转换成 retrieved `Document`。

## Short-Term Memory 与 Top-K

### short-term capacity

两个参考实现默认都把 short-term memory 设成容量 1：

- Memory-in-the-LLM-Era 在 `main.py` 中使用 `ShortTermMemory(max_capacity=1)`。
- MemoryData 在 agent 初始化里默认 `memoryos_short_term_capacity=1`，传给 runtime 的 `short_term_capacity`。

这里的一个 short-term item 在 Memory-in 里是一个 processed QA pair：

```text
user_input + agent_response + timestamp
```

它可以理解为一个对话交换单元，而不是完整 session。MemoryData runtime 的 `add_chunk()` 接收的是一个文本 chunk，默认也是按一个输入 chunk 写入 short-term staging buffer。

`evict` 在这里不是删除记忆，而是 short-term 满了以后，把最老的 short-term item 移出并整理成 mid-term `PageRecord` / session。官方实现是“先迁移已满 STM，再加入新 item”，因此最新 item 仍然保留在 STM；short-term 是直接上下文，mid-term 和 long-term 才是主要可检索记忆层。

### short-term 是否进入最终回答

Memory-in 和 MemoryData 处理不同：

| 实现 | short-term 是否进最终回答 prompt | 说明 |
|---|---|---|
| Memory-in | 是 | `generate_system_response_with_meta()` 会把 `short_mem.get_all()` 格式化成 recent conversation；Memory-in runner 的 task prompt 也单独加入 `SHORT-TERM SESSION HISTORY` |
| MemoryData | 否 | `retrieve()` 返回的 `combined_texts` 只包含 user profile、assistant knowledge、long-term knowledge、historical pages，不显式包含 short-term buffer |

官方 MemoryOS 和 Memory-in 都将 short-term 作为 direct recent context，不把它当作检索结果；本项目现在采用相同语义。MemoryData adapter 的“不加入 prompt”属于其 benchmark adapter 差异，不再作为本项目的目标行为。

理由：

- STM 不通过向量检索得到，因此不占用 `top_k`，也不计入 `Trace.retrieved_docs` / `n_retrieved`。
- STM 与检索 evidence 分开标记，便于区分“直接上下文”和“检索记忆”。
- `short_term_capacity=1` 时，最新 item 保留在 STM，上一条 item 才迁移到 MTM，和官方 MemoryOS 生命周期一致。

### top-k 语义

Memory-in 没有一个统一的全局 top-k 控制所有粒度记忆。它是分层/分桶上限：

- short-term：当前 short-term buffer 全量直接加入回答 prompt，不占用检索 top-k。
- mid-term：`RetrievalAndAnswer(queue_capacity=10)` 控制最多保留 10 个 matched pages。
- mid-term session search：`search_sessions_by_summary(..., top_k=5)` 先找最多 5 个 session。
- long-term knowledge：`search_knowledge(..., top_k=10)` 最多返回 10 条 knowledge。
- user profile / assistant knowledge：按其回答函数逻辑加入，不和 pages 做全局 top-k 竞争。

所以 Memory-in 的最终上下文不是一个统一 `top_k=10` 的 evidence list，而是多个粒度分别裁剪后再拼接。

MemoryData 的做法更接近本项目此前的统一接口：

1. 先检索 mid-term pages 和 long-term knowledge。
2. 再按固定顺序组装 `combined_texts`。
3. 最后返回 `combined_texts[:top_k]`。

MemoryData 的组装顺序是：

```text
user_profiles
assistant_knowledge
long_term_knowledge
historical-memory pages
```

这意味着 MemoryData 的 top-k 是最终 evidence block 上限，但不是所有候选记忆按统一分数排序后的全局 top-k。profile / assistant knowledge / long-term knowledge 会先进入列表，historical pages 排在后面。

此前本项目默认对齐 MemoryData：

```text
top_k = 最终 Document evidence block 上限
MemoryOS runtime 先生成 combined_texts[:top_k]
本项目再把这些文本转成 Document 并交给 answer LLM
```

这个选择的已知问题是 profile / knowledge 可能占用 top-k，挤掉 historical pages。由于当前 MemoryOS 的输入/状态机参考了 Memory-in，而 answer retrieval 曾采用 MemoryData 的全局截断，这会把两套实现的上下文语义混在一起。2026-09-21 起，conversation-memory 版本切换为 Memory-in-style 的分层拼接；MemoryData-style global top-k 保留为后续 ablation，而不再作为默认行为。

当前 conversation-memory 默认语义改为：

```text
short-term context       = 独立 direct context，capacity=1
mid-term session search  = top-5 sessions
historical pages         = queue top-10
user long-term knowledge = top-10
user profile             = 独立加入
assistant knowledge      = 独立加入（严格复现本地 Memory-in main.py，暂不再做 query top-k）
final answer context     = 上述各层全部拼接，不执行统一 entries[:top_k]
```

因此这里的 `top_k=10` 不再表示最终 evidence block 总数，而是继续作为 user long-term knowledge 的检索上限；historical pages 由 `queue_capacity=10` 单独限制。这个设置可能比统一 top-k 更占用 answer context，也可能不如 Naive RAG 公平，但它首先保证了与 Memory-in retrieval / answer assembly 的实现语义一致。官方较新的 MemoryOS 源码还会对 assistant knowledge 使用独立 top-k；如需比较该变体，应作为单独配置记录。

### recall provenance 口径

MemoryData 对 MemoryOS 的 LoCoMo strict recall 主要只统计 `retrieval_queue` 中的 mid-term historical pages。它的 answer context 使用 `combined_texts[:top_k]`，但 `retrieved_source_id_groups` 是通过 `retrieval_queue[*].user_input` 文本反查得到的。因此如果 `combined_texts[:top_k]` 中包含 profile / assistant knowledge / long-term knowledge，MemoryData 的 recall metadata 不一定覆盖这些实际进入回答 prompt 的 block。

本项目保留两类 provenance，但默认 recall 评测优先对齐 MemoryData：

```text
memorydata_historical_source_id_groups
= retrieval_queue 中按检索分数排序的 historical page source ids
= MemoryData-compatible Recall@K 的输入

retrieved_source_id_groups
= 最终进入 answer prompt 的全部 Document source ids
= prompt lineage / trace 审计用途
```

`MemoryOSMemoryMethod.answer()` 从 runtime 的 `retrieval_queue` 直接写入 `memorydata_historical_source_id_groups`。这比 MemoryData 的文本 sidecar 反查更直接：historical page 在写入时已携带原始 turn/session source id。`scripts/eval_retrieval_recall.py` 检测到该字段时会优先使用它计算 Recall@K，不需要按方法名增加特殊分支；其他旧 trace 仍回退到 `retrieved_docs.metadata.source_ids`。

`retrieved_source_id_groups` 保留最终 prompt 的全部 provenance。historical page 的 source ids 是直接证据；profile、assistant knowledge、long-term knowledge 的 source ids 是派生记忆的血缘，表示生成时参考过的 pages，并不保证该 block 明确表达每一个对应 turn 的事实。因此该字段适合 trace 审计和后续的 prompt-lineage 分析，不作为 MemoryData-compatible strict recall 的输入。

### LOCOMO 运行观察：page queue 的高重合度

7B/14B LOCOMO 运行中，1540 个问题里有 1530 个问题的 10-page historical queue 完全一致；其余 10 个问题主要只在 queue 尾部发生差异。这个现象不是因为检索完全不依赖 LLM，而是由当前分数和排序链路共同造成的：

1. query 和 session summary 先做 embedding 相似度；query/session keywords 的 overlap 再加到 session score 上，见 `memoryos.py:587-614`。
2. `segment_threshold=0.1`，与 MemoryData `hybrid_memoryos.yaml:36`、runtime `runtime.py:683-685`，以及 Memory-in runner `main.py:312-316` 的设置一致。对语义相关 session 来说，embedding score 本身通常已经足以通过这个 threshold；keyword overlap 还会进一步提高 score。
3. session 通过后，所有 matched pages 被合并到全局候选，最终 page 排序只使用 page embedding cosine，见 `memoryos.py:600-614`。session score 和 keyword overlap 不再参与 page 的最终排序。
4. page embedding 来自写入时的 formatted raw turn，不是 LLM 生成的 page 文本；LLM 主要影响 session gate、summary、keywords 和 long-term knowledge 的构造。

因此，在 7B/14B 使用相同 embedding 模型、相同 query 文本和相同 page 文本时，只要高分 page 所属的 session 都通过 `0.1` gate，最终 queue 就会高度一致。当前结果中差异集中在第 5--10 名，符合这一机制。该现象是实验观察，不代表 page retrieval 完全固定。

### 已移除默认的全局 top-k 层级挤压

历史版本的 `retrieve()` 按以下顺序构造 `entries`，并统一执行 `entries[:top_k]`：

```text
user profile
assistant knowledge
long-term knowledge
historical pages
```

对应旧代码是 `memoryos.py:616-660`。STM 一直作为独立的 `short_term_context`，不进入 `entries`。MemoryData runtime 仍然使用同样的顺序和截断：`runtime.py:724-755` 组装，`runtime.py:790` 执行 `combined_texts[:top_k]`；但本项目 conversation-memory 默认不再复制该最后一步。

因此旧版在 `top_k=10`、存在 1 个 profile 且 long-term search 返回 9--10 个 unique facts 时，answer prompt 通常变成：

```text
1 user profile + 9 long-term knowledge + 0 historical pages
```

本次旧版 LOCOMO trace 的实测结果也符合这一点：7B 的 15400 个 answer-context blocks 中只有 3 个 historical pages，14B 中只有 33 个。与此同时，`retrieval_queue` 仍然保留每题 10 个 historical pages，因此旧版 MemoryData-compatible Recall@K 与最终 answer context 的直接 page evidence 之间存在结构性解耦。新默认实现会保留这些独立层的全部返回结果，最终仍可能由模型 context budget 做 token-level fitting，但不再由 block-level 的统一 top-k 提前丢弃某一层。

MemoryData runtime 仍保留 global top-k 版本，后续可以通过 ablation 比较两种 assembly；conversation-memory 默认则保持上述 Memory-in-style 分层拼接，不再让 profile/knowledge 通过统一 block 截断挤掉 historical pages。

### Runtime timestamp 与 answer metadata

MemoryData 中有两类不同 timestamp：

- `SessionRecord.last_visit_time`：作为 session recency/heat 的衰减起点；`SessionRecord.timestamp` 主要记录 session 创建/更新时间。
- `PageRecord.timestamp`：写入 page 的 timestamp；本项目传入 benchmark session time，MemoryData adapter 默认使用 synthetic timestamp。
- `KnowledgeEntry.timestamp` 和 `UserProfileRecord.last_updated`：主要作为 long-term block 的展示 metadata，见 `runtime.py:725-738`，不参与 knowledge cosine 排序。

本项目 `_add_knowledge()` 同样用 `_timestamp_now()` 设置 knowledge timestamp，见 `memoryos.py:417-421`。这对 runtime bookkeeping 本身没有问题，但如果把 `[long-term-knowledge | ts=...]` 原样放进 answer prompt，wall-clock creation time 会被模型误读为 event time。

MemoryData 的 answer agent 会在 runtime 输出后做 retrieved-context cleanup，见 `utils/agent.py:832-885`。需要注意，不能机械复制其中 `if line.startswith(metadata_prefixes): continue` 的行为，因为对单行 `[long-term-knowledge | ts=...] fact` 它会连 fact 一起丢掉。本项目的 cleanup 只移除 metadata prefix、保留 fact payload；同时保留 historical page 的 source event time，不把事件时间一并删除。

当前实现已在 `MemoryOSMemoryMethod._docs_from_retrieval()` 前对 answer evidence 做定向 cleanup：`user-profile` 移除 `updated=...`，`assistant-knowledge` / `long-term-knowledge` 移除 `ts=...`，但保留 `[Fact N]` 和事实正文；`historical-memory` 原样保留，因此数据集 event `Time:` 不会被误删。这只改变送入 answer LLM 的 Document 文本，不改变 runtime 检索、source ids 或 MemoryData-compatible `retrieval_queue` recall。

## 辅助函数规划

建议在方法实现里至少拆出这些 helper：

- `build_memoryos_runtime(...)`：初始化 runtime 和配置
- `format_memoryos_turn(...)`：统一 turn 文本、时间戳、source id 结构
- `ingest_memoryos_turns(...)`：逐 turn 写入，负责进度显示和 source map
- `normalize_memoryos_retrieval(...)`：把 runtime 返回结果转成 `Document` 列表
- `collect_memoryos_source_ids(...)`：从 retrieval queue / knowledge / profile 中抽取 provenance
- `save_memoryos_state(...)` / `load_memoryos_state(...)`：状态持久化和恢复
- `build_memoryos_trace_extra(...)`：写入 token / latency / retrieval 统计

## 需要落到代码里的文件

- `src/ragbench/methods/memory/memoryos.py`
- `configs/methods/memoryos.yaml`
- `configs/experiments/memoryos_locomo.yaml`
- `configs/experiments/memoryos_longmemeval.yaml`
- `scripts/run_memoryos_locomo.py`
- `scripts/run_memoryos_longmemeval.py`

## 实现顺序

1. 先补方法类和 config。
2. 再接 sample 级 runtime、持久化和 source-id tracking。
3. 然后补 answer/evidence 组装。
4. 最后补 trace 统计和文档里的对齐说明。

## 不采用的部分

- 不直接复用 Memory-in 的 CLI runner。
- 不把 MemoryOS 的回答模板写成独立的终局逻辑。
- 不把 Memory-in `generate_system_response_with_meta()` 那套方法专用回答函数作为默认 answer 路径。最终回答 prompt 仍然会合并检索 evidence；区别只是 prompt 模板、token/latency 统计和 trace 结构走本项目统一实现。内部写入阶段仍然使用 MemoryData runtime 中拆分好的小 prompt。

## 已知差异

以下与 MemoryData runtime 存在差异：

| 项 | MemoryData 行为 | 本项目 | 原因 |
|---|---|---|---|
| `_fit_prompt_to_budget` | ChatBackend 对每次 LLM 调用做 token 级 head+tail 截断，budget ≈ context_window − reserve − system − 32（Qwen 模型 context_window=32768，实际 budget ≈ 32K tokens） | 不截断 | LOCOMO 内部 prompt 远不到 32K，Memory-in 也没有此机制 |
| `save/load` | runtime 支持 JSON state 持久化 | 不实现 | 本项目 memory benchmark 每个 sample 调 `prepare_sample()` 重建 sample-local state，不跨 sample 复用 MemoryOS 状态 |

## 改进记录

### 2026-07-21

- **新增 `_compute_time_decay`**: 对齐 MemoryData `compute_time_decay` 和 Memory-in `compute_time_decay`。`R_recency = exp(-delta / tau)`, `tau=3600`（1小时）。在 `_search_sessions` 检索匹配 session 时更新 `session.R_recency`，使 heat scoring 中的时间衰减真正生效。`_update_profile` 重置时恢复 `R_recency = 1.0` 不变。
- **改进 `_summary`**: 对齐 MemoryData `build_summary`，改为句子边界感知截断：优先在 `. ` 句号位置截断，找不到合理句号边界时使用 `"..."` 后缀。原版直接字符截断可能从单词中间断开。`_summary` 仍作为 LLM 调用失败时的 fallback 使用。

### 2026-09-10

- **修正长期知识容量**：论文和官方 MemoryOS 都规定 User KB / Assistant Traits 使用容量为 100 的 FIFO queue；本项目新增 `long_term_knowledge_capacity`（默认 100），并将 `knowledge_base`、`assistant_knowledge` 改为 bounded `deque`。这是对 MemoryData runtime 无限 list 的方法级修正。
- **修正 `last_visit_time`**：session 检索命中、page 合并和 LPM/profile 更新后都会维护 `last_visit_time`；heat 的 `R_recency` 使用 `last_visit_time` 作为衰减起点。
- **对齐 STM 生命周期与 prompt 语义**：满 STM 在加入新 item 前先迁移，最新 item 保留在 STM；conversation/DocQA answer 都将 STM 作为独立 direct context 加入 prompt，不加入 retrieved docs、不占用 `top_k`，并在 trace 中单独记录 `n_short_term_context` 与 source ids。

### 2026-09-21

- **移除长期知识存储容量限制**：撤销 `long_term_knowledge_capacity=100` 和 bounded `deque`，将 `knowledge_base`、`assistant_knowledge` 恢复为普通 list。长期存储不再 FIFO 淘汰；各层的检索 top-k 仍然保留。此修改对齐本地 Memory-in / MemoryData reference 的长期存储行为，但有意偏离论文和官方 MemoryOS 的 100 条容量设置。
- **切换 conversation-memory 的 retrieval assembly 到 Memory-in**：保留 `short_term_capacity=1`、`mid_term_capacity=2000`、`queue_capacity=10`，新增 `session_top_k=5`；historical pages 和 user long-term knowledge 分别取各自上限，profile 与 assistant knowledge 独立加入，取消统一 `entries[:top_k]` / `combined_texts[:top_k]` 的最终 block 截断。
- **动机**：当前 MemoryOS 的写入/层级语义参考 Memory-in，而旧 answer retrieval 使用了 MemoryData 的 global top-k；两套实现的混用可能导致某一类 memory 在最终 prompt 中被整体挤掉。此次先只统一 retrieval/拼接语义，不改变 timestamp、answer temperature、answer token budget 或 STM=1，便于后续单独归因。
- **公平性说明**：Memory-in-style 分层拼接可能让最终 answer context 超过统一 `top_k=10`，因此它是 source-aligned reproduction variant，不是严格 token-budget 对齐的 RAG 比较。MemoryData-style global top-k 保留为后续 ablation。
- **Smoke 验证**：使用 8006 做结构化 assembly smoke，在 `top_k=2` 下实际返回 14 个 evidence blocks（1 profile、1 assistant knowledge、2 long-term knowledge、10 historical pages），STM 另有 1 条 direct context，确认没有再次执行全局 `entries[:top_k]`。随后使用 8009 对 MAB-LME 的 4 个 turn 做真实 ingest/answer smoke，链路无异常；由于问题对应的证据不在这 4 个截断 turn 内，得到 0 个 retrieved docs，这个结果不作为质量指标。
- **中等规模 smoke**：使用 8009 写入同一 MAB-LME context 的前 32 个 turn（约 77 秒，跨 13 个 mid-term sessions），再用 8006 回答与前段 Miami 对话对应的问题。最终返回 10 个 `historical-memory` blocks、1 条 STM，answer 正确得到 `10,000 SkyMiles`、`round-trip economy` 和 `Miami`。该 smoke 只验证链路与上下文组装，不代表 benchmark 分数。

## 结论

MemoryOS 的实现优先级上，核心不是“把某个仓库整段搬过来”，而是：

1. 用 MemoryData 的 runtime 语义保证状态机正确。
2. 用 Memory-in 的 prompt 语义保证行为接近原实现。
3. 用本项目统一的 answer / trace / source-id 体系保证 benchmark 可比。

## 代码对齐索引

### dataclass 来源

本项目 `src/ragbench/methods/memory/memoryos.py` 中的内部 dataclass 主要对齐 MemoryData runtime：

```text
/home/lhz/code/all_mem/MemoryData/methods/memoryos/source/memoryos/runtime.py:38-88
```

对应关系：

| 本项目 | MemoryData | 差异 |
|---|---|---|
| `_ShortTermMessage` | `ShortTermMessage` | 增加 `source_ids` |
| `_PageRecord` | `PageRecord` | 增加 `source_ids`；保留 `preloaded` 以贴近 MemoryData 字段结构 |
| `_SessionRecord` | `SessionRecord` | 字段基本一致 |
| `_KnowledgeEntry` | `KnowledgeEntry` | 增加 `source_ids` |
| `_UserProfileRecord` | `UserProfileRecord` | 增加 `source_ids` |

MemoryData 原代码摘录：

```python
@dataclass
class ShortTermMessage:
    message_id: str
    user_input: str
    agent_response: str
    timestamp: str

@dataclass
class PageRecord:
    page_id: str
    user_input: str
    agent_response: str
    timestamp: str
    page_embedding: list[float]
    page_keywords: list[str]
    preloaded: bool = False
    analyzed: bool = False
    pre_page: Optional[str] = None
    next_page: Optional[str] = None
    meta_info: Optional[str] = None

@dataclass
class SessionRecord:
    id: str
    summary: str
    summary_keywords: list[str]
    summary_embedding: list[float]
    details: list[PageRecord] = field(default_factory=list)
    L_interaction: int = 0
    R_recency: float = 1.0
    N_visit: int = 0
    H_segment: float = 0.0
    timestamp: str = ""
    access_count: int = 0
    last_visit_time: str = ""

@dataclass
class KnowledgeEntry:
    knowledge: str
    timestamp: str
    knowledge_embedding: list[float]

@dataclass
class UserProfileRecord:
    data: str
    last_updated: str
```

本项目增加 `source_ids` 是为了让 provenance 跟随 memory item，不复刻 MemoryData 的 text sidecar。

`preloaded` 字段说明：它在两个参考仓库中都只是被设置为 `False`（MemoryData `runtime.py:54` 声明；Memory-in `mid_term_memory.py:88,158` 和 `dynamic_update.py:141` 创建 page 时置 False），没有任何代码读取它做分支判断，属于从上游沿用下来的保留字段，功能上是惰性的。本项目保留它只是为了字段结构与参考实现一致，对方法行为无影响。

### answer prompt 来源

最终 answer prompt 对齐 MemoryData 的 benchmark answer template，而不是 Memory-in 的方法专用回答函数，也不是本项目 A-MEM/MemoChat 的 prompt。

MemoryData 的 answer prompt 选择链路（`/home/lhz/code/all_mem/MemoryData/utils/agent.py:737-756`）：

```python
memory_answer_template = (
    prompt_override
    or self.agent_config.get("memory_answer_prompt")
    or get_template(self.sub_dataset, 'memory_answer', self.agent_name)
)
llm_messages = [
    {"role": "system", "content": get_template(self.sub_dataset, 'system', self.agent_name)},
    {"role": "user", "content": memory_answer_template.format(
        memories=memories_text or "(No retrieved memories found.)",
        question=question,
    ) + "\n\nCurrent Time: " + time.strftime("%Y-%m-%d %H:%M:%S")},
]
```

`get_template(sub_dataset, 'memory_answer', agent_name)` 只按数据集取模板（`benchmark_templates.py:329-330`），与 agent_name 无关。`hybrid_memoryos.yaml` 没有设置 `memoryos_memory_answer_prompt` override，因此使用默认模板。`locomo_qa` 和 `longmemeval` 的模板文本完全相同（`benchmark_templates.py:92-101`）：

```text
The retrieved memories below are chat history between you and a user. Based on that history, answer the question as concisely as you can, using a single phrase if possible.

Retrieved memories:
{memories}

{question}

Answer:
```

system message 是全局 `SYSTEM_MESSAGE`（`benchmark_templates.py:2`）：

```text
You are a helpful assistant that can read the context and memorize it for future retrieval.
```

answer 请求参数来自 agent config（`utils/agent.py:700-708`：`request_kwargs["temperature"] = self.temperature; request_kwargs["max_tokens"] = self.max_tokens`），`hybrid_memoryos.yaml` 里 `temperature: 0.7`。本项目保留统一 answer LLM 的 `temperature: 0.0` / `answer_max_tokens: 128`，这是刻意的评测口径差异，不照搬 0.7。

Memory-in 的最终回答函数是方法专用的 `generate_system_response_with_meta()`（`main.py:78-140`），把 short-term、retrieval queue、profile、knowledge、speaker 角色和 answer instruction 一次性拼成 system+user prompt，并用 `temperature=0.7, max_tokens=2000` 调用。第一版不采用它，因为：

- 它依赖 LOCOMO 的 speaker_a/speaker_b 角色扮演，不适配 LongMemEval。
- MemoryData 的 runtime 也没有复用该函数，而是走 dataset 级 memory_answer template。
- 本项目希望 answer 模板、token/latency、trace 结构保持统一。

因此本项目 MemoryOS 默认：

| 项 | 值 | 来源 |
|---|---|---|
| `prompt_template` | MemoryData `MEMORY_ANSWER_TEMPLATES["locomo_qa"/"longmemeval"]` | `benchmark_templates.py:92-101` |
| `answer_system_prompt` | MemoryData `SYSTEM_MESSAGE` | `benchmark_templates.py:2` |
| `append_current_time` | `false` | MemoryData 在 `agent.py:753-755` 追加 wall-clock `Current Time`，但该时间不是 LOCOMO / LongMemEval 的 question time，可能误导相对时间问题；本项目保留开关但默认关闭 |
| answer `temperature` | `0.0` | 本项目统一 answer LLM 口径（非参考实现行为） |
| `answer_max_tokens` | `128` | 本项目统一 answer LLM 口径 |

`STOPWORDS` 不是 MemoryOS 论文/仓库核心参数。它来自 MemoryData `utils/memory_runtime_support.py:21-26`，用于 `extract_keywords()` 的 fallback keyword extraction。MemoryData 对应 fallback 来源是：

```text
/home/lhz/code/all_mem/MemoryData/methods/memoryos/source/memoryos/runtime.py:190-211
```

MemoryData 原逻辑：

```python
try:
    output = self._chat_generate(...)
    keywords = [item.strip() for item in output.split(",") if item.strip()]
    if keywords:
        return keywords[:3]
except Exception:
    pass
return extract_keywords(text, min(self.keyword_limit, 3))
```

MemoryData `extract_keywords()` 的完整实现是 regex tokenization、stopword filtering、`Counter.most_common(limit)`：

```python
def extract_keywords(text: str, limit: int) -> list[str]:
    tokens = re.findall(r"[A-Za-z0-9_]{3,}", text.lower())
    filtered = [token for token in tokens if token not in STOPWORDS]
    if not filtered:
        return []
    counts = Counter(filtered)
    return [token for token, _ in counts.most_common(limit)]
```

本项目没有 import MemoryData，因此 `_fallback_keywords()` 原生实现同一逻辑；不是只做 stopword removal。

### LLM prompt 来源

写入阶段的内部 prompt 对齐 MemoryData runtime，同时 MemoryData 本身来自 Memory-in 对应函数。关键对应如下：

| 本项目函数 | prompt 来源 | 参考位置 |
|---|---|---|
| `_extract_keywords` | MemoryData `_llm_extract_keywords` | `runtime.py:190-211` |
| `_multi_summary` | MemoryData `_generate_multi_summary` / Memory-in `gpt_generate_multi_summary` | `runtime.py:213-270`, `utils.py:169-196` |
| `_is_continuing` | MemoryData `_is_conversation_continuing` / Memory-in `DynamicUpdate._is_conversation_continuing` | `runtime.py:382-403`, `dynamic_update.py:13-47` |
| `_meta_info` | MemoryData `_generate_meta_info` / Memory-in `DynamicUpdate._generate_meta_info` | `runtime.py:405-430`, `dynamic_update.py:49-88` |
| `_update_profile` | MemoryData `_personality_analysis` + `_update_user_profile_from_top_segment`; Memory-in `gpt_personality_analysis` | `runtime.py:302-351`, `runtime.py:594-633`, `utils.py:300-352` |
| `_analyze_assistant_knowledge` | MemoryData `_analyze_assistant_knowledge`; Memory-in `analyze_assistant_knowledge` | `runtime.py:272-300`, `utils.py:101-155` |
| `_merge_profiles` | MemoryData `_update_profile`; Memory-in `gpt_update_profile` | `runtime.py:353-380`, `utils.py:354-403` |

Prompt 摘录：

```python
# keyword extraction
"Please extract the keywords of the conversation topic from the following dialogue, separated by commas, and do not exceed three:\n"
system="You are a keyword extraction expert. Please extract the keywords of the conversation topic."
temperature=0.0
max_tokens=64
```

```python
# multi-summary
"Please analyze the following dialogue and generate multiple subtopic summaries (if applicable), with a maximum of two themes."
"Each summary should include the subtopic name, keywords (separated by commas), and the summary text, formatted as a JSON array."
system="You are an expert in analyzing dialogue topics. No more than two topics."
temperature=0.0
max_tokens=memory_llm_max_tokens
```

```python
# continuity
"Determine if these two conversation pages are continuous (true continuation without topic shift).\nReturn ONLY \"true\" or \"false\"."
system="You are a conversation continuity detector. Return ONLY 'true' or 'false'."
temperature=0.0
max_tokens=10
```

```python
# meta summary
"Update the conversation meta-summary by incorporating the new dialogue while maintaining continuity."
system="You are a conversation meta-summary updater. Preserve relevant context and integrate the new dialogue in 1-2 sentences."
temperature=0.3
max_tokens=128
```

```python
# profile/user-data
"# Personality and User Data Analysis Task\nAnalyze the conversation and output in EXACTLY this format:"
"【User Profile】"
"【User Data】"
system="You are a personality and user data analysis engine. Extract only observable traits and data with direct evidence."
temperature=0.0
max_tokens=memory_llm_max_tokens
```

### 函数作用与来源

| 本项目函数 | 作用 | 主要参考 |
|---|---|---|
| `_dedupe` | source ids / keywords 去重保序 | 本项目 provenance 工具函数风格；MemoryData 使用 `dedupe_preserve_order` |
| `_cosine` | 对已归一化 embedding 计算 dot-product cosine | MemoryData runtime 中多处 `sum(left * right for ...)` |
| `_normalize` | L2 normalize embedding | MemoryData `normalize_embedding`; Memory-in `normalize_vector` |
| `_fallback_keywords` | LLM keyword extraction 失败时兜底 | MemoryData `memory_runtime_support.py:111-117` `extract_keywords`（regex tokenization + STOPWORDS filter + `Counter.most_common`），本项目原生等价实现 |
| `_summary` | fallback summary 截断，优先在句号边界截断 | MemoryData `build_summary`（sentence-boundary-aware）；本项目原生实现 |
| `_compute_time_decay` | session 检索时更新 `R_recency`：`exp(-delta / tau)`, `tau=3600` | MemoryData `compute_time_decay`; Memory-in `compute_time_decay` |
| `_load_json_from_output` | 从 LLM 输出中解析 JSON array/object | MemoryData `load_json_from_model_output`; 本项目原生实现 |
| `_segment_heat` | 计算 session heat | MemoryData `compute_segment_heat`, Memory-in `compute_segment_heat` |
| `_MemoryOSRuntime.__init__` | 初始化 OpenAI-compatible chat、SentenceTransformer、short/mid/long state | MemoryData `MemoryOS.__init__` |
| `_timestamp_now` | 当前 UTC timestamp | MemoryData `_timestamp_now` |
| `_next_timestamp` | 无 timestamp 时构造确定性 timestamp | MemoryData `_next_timestamp` |
| `_next_message_id` | 生成内部 message id | MemoryData `_next_message_id` |
| `_next_page_id` | 生成内部 page id | MemoryData `_next_page_id`; Memory-in `generate_id("page")` |
| `_next_session_id` | 生成内部 session id | MemoryData `_next_session_id`; Memory-in `generate_id("session")` |
| `_embed` | 文本 embedding + normalize | MemoryData `_embed_text`; Memory-in `get_embedding` + `normalize_vector` |
| `_chat` | 普通 chat completion 调用并统计 memory LLM tokens | MemoryData `ChatBackend.generate` 语义；本项目直接用 OpenAI-compatible client |
| `_extract_keywords` | LLM 抽 topic keywords，失败 fallback | MemoryData `_llm_extract_keywords` |
| `_multi_summary` | LLM 生成最多两个 subtopic summary | MemoryData `_generate_multi_summary`; Memory-in `gpt_generate_multi_summary` |
| `_get_page` | 按 page id 查 page | MemoryData `_get_page_by_id`; Memory-in `MidTermMemory.get_page_by_id` |
| `_is_continuing` | 判断相邻 page 是否话题连续 | MemoryData `_is_conversation_continuing`; Memory-in `DynamicUpdate._is_conversation_continuing` |
| `_meta_info` | 更新 conversation chain meta summary | MemoryData `_generate_meta_info`; Memory-in `DynamicUpdate._generate_meta_info` |
| `_update_connected_pages` | 沿 page 链传播新 meta_info 到所有已连接 page | MemoryData `_update_connected_pages`; Memory-in `DynamicUpdate._update_connected_pages` |
| `_insert_pages` | 将 evicted pages 合并到已有 session 或新建 session | MemoryData `_insert_pages_into_session`; Memory-in `MidTermMemory.insert_pages_into_session` |
| `_add_knowledge` | 添加 long-term / assistant knowledge，并携带 source ids | MemoryData `_add_knowledge_entry`; 本项目增加 provenance |
| `_merge_profiles` | LLM 合并新旧 user profile | MemoryData `_update_profile`; Memory-in `gpt_update_profile` |
| `_analyze_assistant_knowledge` | 从触发 profile update 的 pages 中抽取关于 assistant/speaker_b 的身份或知识事实 | MemoryData `_analyze_assistant_knowledge`; Memory-in `analyze_assistant_knowledge` |
| `_update_profile` | heat 超阈值后抽取/更新 user profile 和 long-term facts | MemoryData `_update_user_profile_from_top_segment` + `_personality_analysis`; Memory-in `update_user_profile_from_top_segment` + `gpt_personality_analysis` |
| `_evict_short_term` | short-term 满后转成 pages、做 continuity/meta/summary/session insert | MemoryData `_bulk_evict_and_update_mid_term`; Memory-in `DynamicUpdate.bulk_evict_and_update_mid_term` |
| `add_chunk` | MemoryData 风格写入入口，触发 evict 和 profile update | MemoryData `add_chunk` |
| `_search_knowledge` | 检索 long-term knowledge | MemoryData `_search_knowledge`; Memory-in `LongTermMemory.search_knowledge` |
| `_search_sessions` | 检索 mid-term sessions 和 page hits | MemoryData `_search_sessions_by_summary`; Memory-in `MidTermMemory.search_sessions_by_summary` |
| `retrieve` | 组装 profile / assistant knowledge / long-term knowledge / historical pages，并执行 top-k 截断 | MemoryData `retrieve`; Memory-in `RetrievalAndAnswer.retrieve` 只覆盖 pages + long-term knowledge |
| `memory_count` | trace 统计用 memory item 数 | 本项目 trace 统计需求 |
| `MemoryOSMemoryMethod.__init__` | 保存 config / answer LLM | 本项目 `RAGMethod` 方法类模式 |
| `_source_ids_for_turn` | LOCOMO turn-level / LongMemEval session-level source id 生成 | 本项目 A-MEM/MemoChat provenance 约定 |
| `_format_turn` | 将 benchmark turn 转成 memory chunk | 参考 A-MEM/MemoChat turn formatting；MemoryData `add_chunk(content)` 接 clean chunk |
| `prepare_sample` | sample 级初始化 runtime 并逐 turn ingest | 本项目 memory 方法 lifecycle；MemoryData `add_chunk` 写入语义 |
| `_docs_from_retrieval` | 将 MemoryOS entries 转成本项目 `Document` | 本项目 `Document` / `Trace` 结构 |
| `answer` | retrieve -> Document evidence -> 统一 answer LLM -> Trace | 本项目统一 memory benchmark answer pipeline |

## Llama 3 70B-Instruct LOCOMO（正式运行）

```bash
CUDA_VISIBLE_DEVICES='' PYTHONUNBUFFERED=1 .venv-amem/bin/python scripts/run_memoryos_locomo.py --config configs/experiments/memoryos_locomo_llama3_70b_instruct.yaml
```

## Llama 3 70B-Instruct MAB-LME（正式运行）

```bash
CUDA_VISIBLE_DEVICES='' PYTHONUNBUFFERED=1 .venv-amem/bin/python scripts/run_memoryos_longmemeval.py --config configs/experiments/memoryos_mab_lme_llama3_70b_instruct.yaml
```
## Llama 3 70B-Instruct 结果评估

对任一 70B LOCOMO 或 MAB-LME run，填写实际的 `RID` 与 `BENCHMARK`（`locomo` 或 `mab_lme`）后运行：

```bash
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; RID=<run_id>; BENCHMARK=<locomo|mab_lme>; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' bash scripts/eval_memory_predictions.sh --benchmark "$BENCHMARK" --predictions "$R/predictions/$RID.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8009/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

### 2026-08-10：已选 70B run 的 simplified 重评估

LoCoMo（C1--C4）RID：`memoryos__locomo__meta-llama-3-70b-instruct__seed42__top10__20260731-0250`；MAB-LME RID：`memoryos__mab_lme__meta-llama-3-70b-instruct__seed42__top10__20260805-0158`。用 8009 Qwen2.5-7B-Instruct 的 `--simplify` 重新评估；仅 LoCoMo 加 `--categories 1,2,3,4`。

## 2026-08-14：Qwen2.5-14B 刷新（MAB-LME + LoCoMo）

answer / memory LLM 均为 Qwen2.5-14B-Instruct @ `8007`；本地 embedding 固定 GPU 0；LoCoMo 仅 C1--C4。

```bash
CUDA_VISIBLE_DEVICES=0 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 .venv-amem/bin/python scripts/run_memoryos_longmemeval.py --config configs/experiments/memoryos_mab_lme_14b.yaml
CUDA_VISIBLE_DEVICES=0 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 .venv-amem/bin/python scripts/run_memoryos_locomo.py --config configs/experiments/memoryos_locomo_14b.yaml
```

正式 RID：MAB-LME `memoryos__mab_lme__qwen2.5-14b-instruct__seed42__top10__20260813-2033`；LoCoMo `memoryos__locomo__qwen2.5-14b-instruct__seed42__top10__20260814-0202`。

```bash
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 bash scripts/eval_memory_predictions.sh --benchmark mab_lme --predictions "$R/predictions/memoryos__mab_lme__qwen2.5-14b-instruct__seed42__top10__20260813-2033.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8009/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 bash scripts/eval_memory_predictions.sh --benchmark locomo --predictions "$R/predictions/memoryos__locomo__qwen2.5-14b-instruct__seed42__top10__20260814-0202.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8009/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

## 2026-09-11：Qwen2.5-7B 8007 串行正式运行（2Wiki → LOCOMO）

本轮使用 8007 的 Qwen2.5-7B-Instruct；answer LLM 和 MemoryOS 内部 memory LLM 都指向同一端口。
2Wiki 使用 `memoryos_docqa`，读取 dev split 前 1,000 题、每题独立 ingest 10 篇 paragraph，`top_k=5`；完成后再启动
LOCOMO 的 conversation-memory 实验，`top_k=10`。两项实验串行执行，前一个命令失败时不会启动后一个。

实际运行放在 tmux session `memoryos-2wiki-locomo-7b`，日志分别写入 `/tmp/memoryos-2wiki-7b.log` 和
`/tmp/memoryos-locomo-7b.log`：

```bash
tmux new-session -d -s memoryos-2wiki-locomo-7b
tmux send-keys -t memoryos-2wiki-locomo-7b:0 'cd /home/lhz/code/LLM-KnowledgeArena && export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 && R=/raid5/zhiyangli/LLM-KnowledgeArena-Results && set -o pipefail && .venv-amem/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/memoryos_docqa_twowikimultihopqa.yaml --output-dir "$R" --llm-base-url http://localhost:8007/v1 --memory-llm-base-url http://localhost:8007/v1 2>&1 | tee /tmp/memoryos-2wiki-7b.log && .venv-amem/bin/python -u scripts/run_memoryos_locomo.py --config configs/experiments/memoryos_locomo.yaml --output-dir "$R" --llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct --llm-base-url http://localhost:8007/v1 --memory-llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct --memory-llm-base-url http://localhost:8007/v1 2>&1 | tee /tmp/memoryos-locomo-7b.log' C-m
```

监控：

```bash
tmux list-sessions | grep memoryos-2wiki-locomo-7b
tail -f /tmp/memoryos-2wiki-7b.log
tail -f /tmp/memoryos-locomo-7b.log
```

### 2026-09-11：修订后结果与 LOCOMO simplified 评估

上面的 2Wiki run 已完成且通过完整性检查：RID 为
`memoryos_docqa__2wikimultihopqa-dev__qwen2.5-7b-instruct__n1000__seed42__top5__20260911-0038`，
1000/1000、`n_errors=0`、`ingest_errors=0`，raw EM/F1 为 37.00% / 44.28%。这是 MemoryOS
代码修订后的结果，不应与 2026-09-06 的旧实现结果混用。

LOCOMO 原始 run RID 为
`memoryos__locomo__qwen2.5-7b-instruct__seed42__top10__20260911-0425`，已完成 10/10 conversations、
1,540 questions、`ingest_errors=0`。使用 8007 的 Qwen2.5-7B-Instruct 进行 simplified 评估，类别为
LOCOMO C1--C4：

```bash
cd /home/lhz/code/LLM-KnowledgeArena
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0
bash scripts/eval_memory_predictions.sh \
  --benchmark locomo \
  --categories 1,2,3,4 \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/memoryos__locomo__qwen2.5-7b-instruct__seed42__top10__20260911-0425.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --simplify \
  --simplify-base-url http://localhost:8007/v1 \
  --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

## 2026-09-11：7B 中断任务重启（MAB-LME → MSRS-Story；8008）

服务器重启后，MAB-LME 与 MSRS-Story 在独立于 NQ-REAR/HotpotQA 的 8008 队列中串行运行。
answer LLM 和 MemoryOS 内部 LLM 都使用 Qwen2.5-7B-Instruct @ `8008`；本地 MiniLM embedding
使用 `.venv-mem0` 并绑定 `CUDA_VISIBLE_DEVICES=0`。MAB-LME 完成后才启动 MSRS-Story，显式 run ID
如下：

```bash
tmux new-session -d -s memoryos-mab-msrs-8008 -c /home/lhz/code/LLM-KnowledgeArena
tmux send-keys -t memoryos-mab-msrs-8008:0 'cd /home/lhz/code/LLM-KnowledgeArena && export CUDA_VISIBLE_DEVICES=0 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 && R=/raid5/zhiyangli/LLM-KnowledgeArena-Results && set -o pipefail && .venv-mem0/bin/python -u scripts/run_memoryos_longmemeval.py --config configs/experiments/memoryos_mab_lme.yaml --output-dir "$R" --run-id memoryos__mab_lme__qwen25-7b__full__8008__20260911 --llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct --llm-base-url http://localhost:8008/v1 --memory-llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct --memory-llm-base-url http://localhost:8008/v1 2>&1 | tee /tmp/memoryos-mab-lme-8008.log && .venv-mem0/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/memoryos_docqa_msrs_story.yaml --n-samples 260 --scope shared --output-dir "$R" --run-id memoryos_docqa__msrs_story__qwen25-7b__test260__8008__20260911 --llm-base-url http://localhost:8008/v1 --memory-llm-base-url http://localhost:8008/v1 2>&1 | tee /tmp/memoryos-msrs-story-8008.log; rc=$?; echo "SERIAL_QUEUE_EXIT=$rc"; echo "Session intentionally kept open"' C-m
```

## 2026-09-14：MemoryOS 7B 统一环境串行重跑（8009，GPU7）

为保证可复现性，本轮将 MemoryOS 的实验环境统一为 `.venv-mem0`。LoCoMo、2WikiMultihopQA-dev 和 HotpotQA
按顺序串行运行，answer LLM 与 MemoryOS 内部 memory LLM 均使用 Qwen2.5-7B-Instruct @ `8009`；通过
`CUDA_VISIBLE_DEVICES=7` 将本地 MiniLM embedding 绑定到物理 GPU7。三个 run 使用独立的显式 run ID：

- LoCoMo：`memoryos__locomo__qwen25-7b-instruct__seed42__top10__20260914-mem0env`
- 2WikiMultihopQA-dev：`memoryos_docqa__2wikimultihopqa-dev__qwen2.5-7b-instruct__n1000__seed42__top5__20260914-mem0env`
- HotpotQA：`memoryos_docqa__hotpotqa__qwen25-7b__full__8009__20260914-mem0env`

```bash
tmux new-session -d -s memoryos-locomo-2wiki-hotpot-8009-mem0 -c /home/lhz/code/LLM-KnowledgeArena
tmux send-keys -t memoryos-locomo-2wiki-hotpot-8009-mem0:0 'cd /home/lhz/code/LLM-KnowledgeArena && export CUDA_VISIBLE_DEVICES=7 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 && R=/raid5/zhiyangli/LLM-KnowledgeArena-Results && set -o pipefail && (.venv-mem0/bin/python -u scripts/run_memoryos_locomo.py --config configs/experiments/memoryos_locomo.yaml --output-dir "$R" --run-id memoryos__locomo__qwen25-7b-instruct__seed42__top10__20260914-mem0env --n-samples 10 --llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct --llm-base-url http://localhost:8009/v1 --memory-llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct --memory-llm-base-url http://localhost:8009/v1 2>&1 | tee /tmp/memoryos-locomo-8009-mem0.log && .venv-mem0/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/memoryos_docqa_twowikimultihopqa.yaml --n-samples 1000 --output-dir "$R" --run-id memoryos_docqa__2wikimultihopqa-dev__qwen2.5-7b-instruct__n1000__seed42__top5__20260914-mem0env --llm-base-url http://localhost:8009/v1 --memory-llm-base-url http://localhost:8009/v1 2>&1 | tee /tmp/memoryos-2wiki-8009-mem0.log && .venv-mem0/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/memoryos_docqa_hotpotqa.yaml --n-samples 1000 --output-dir "$R" --run-id memoryos_docqa__hotpotqa__qwen25-7b__full__8009__20260914-mem0env --llm-base-url http://localhost:8009/v1 --memory-llm-base-url http://localhost:8009/v1 2>&1 | tee /tmp/memoryos-hotpotqa-8009-mem0.log); rc=$?; echo "SERIAL_QUEUE_EXIT=$rc"; echo "Session intentionally kept open"; exec bash' C-m
```

该命令只在前一个 run 成功时启动下一个 run；任何一步失败都会停止队列并保留 tmux session。监控：

```bash
tmux attach -t memoryos-locomo-2wiki-hotpot-8009-mem0
tail -f /tmp/memoryos-locomo-8009-mem0.log
tail -f /tmp/memoryos-2wiki-8009-mem0.log
tail -f /tmp/memoryos-hotpotqa-8009-mem0.log
```

## 2026-09-14：MSRS-Story 长答案正式重跑（8006，GPU7）

本轮与 Mem0、A-MEM 串行执行，使用 `configs/datasets/msrs_story.yaml` 中的
long-form answer profile（1024 max tokens）。MemoryOS 使用 `.venv-mem0`，本地
embedding 绑定 GPU7；answer LLM 与 memory LLM 均为 no-tool-call Qwen2.5-7B
`http://localhost:8006/v1`。完整串行 queue 和监控命令见
`docs/benchmark_notes/msrs_story.md`。单独运行 MemoryOS 时：

```bash
CUDA_VISIBLE_DEVICES=7 .venv-mem0/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/memoryos_docqa_msrs_story.yaml \
  --n-samples 260 --scope shared \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id memoryos_docqa__msrs_story__qwen25-7b__longform__8006__20260914_gpu7 \
  --llm-base-url http://localhost:8006/v1 \
  --memory-llm-base-url http://localhost:8006/v1
```

## 2026-10-03：Qwen3.5-27B 八 benchmark 串行队列（8013，GPU4 embedding）

本轮使用 `.venv-mem0`，本地 `all-MiniLM-L6-v2` embedding 绑定物理 GPU4；answer LLM
和 MemoryOS 内部 memory LLM 均使用 8013 的 `qwen35-27b`，所有 run 关闭 thinking。
GPU4 只承担 embedding，8013 的 Qwen3.5-27B tensor-parallel 服务仍使用 GPU3/5/6/7。
LoCoMo runner 使用新增的 `--disable-thinking` 参数；Document-QA 显式使用
`Qwen3.5-27B` tokenizer，避免沿用 Qwen2.5 tokenizer。

已启动 session：`memoryos-qwen35-27b-8013`。队列顺序为：LoCoMo、MAB-LME、
2WikiMultihopQA-dev、HotpotQA、GraphRAG-Bench Medical、GraphRAG-Bench Novel、
NQ-REAR、MSRS-Story。所有 run 的结果目录为
`/raid5/zhiyangli/LLM-KnowledgeArena-Results`，run ID 使用
`memoryos*__qwen35-27b__8013__gpu4__20261003` 前缀。
