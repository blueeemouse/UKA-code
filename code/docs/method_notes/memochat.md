# MemoChat

## MAB LME（7B 正式运行）

```bash
.venv-amem/bin/python scripts/run_memochat_longmemeval.py \
    --config configs/experiments/memochat_mab_lme.yaml
```

端口：8010，与其它快速方法串行复用。结果输出到 `/raid5/zhiyangli/LLM-KnowledgeArena-Results`，不手动指定 `run_id`。

### MAB-LME 评测

```bash
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
bash scripts/eval_memory_predictions.sh --benchmark mab_lme --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/memochat__mab_lme__qwen2.5-7b-instruct__seed42__top10__20260728-1310.jsonl --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results --simplify --simplify-base-url http://localhost:8010/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

## 参考来源

- Memory-in-the-LLM-Era: `/home/lhz/code/Memory-in-the-LLM-Era/code/Method/memochat/main.py`
- Memory-in-the-LLM-Era prompts: `/home/lhz/code/Memory-in-the-LLM-Era/code/Method/memochat/prompts.json`（更通用的 prompt 定义）以及 `prompt_loco.json`（LOCOMO 特定变体）
- MemoryData runtime: `/home/lhz/code/all_mem/MemoryData/methods/memochat/source/memochat/runtime.py`
- MemoryData config: `/home/lhz/code/all_mem/MemoryData/config/sequential_memochat.yaml`

MemoChat 没有作为独立外部源码 submodule 接入。本项目按两个参考实现的行为原生实现，以便接入统一 `RAGMethod`、trace、token usage 和 source-id recall。

## Prompt 来源

中间 memory LLM 的 prompt 参考 Memory-in-the-LLM-Era 的 `prompts.json`（`prompt_loco.json` 为另一变体，经对比 `prompts.json` 更通用）：

- topic segmentation / summarization prompt 参考 `writing_dialogsum.system` 和 `writing_dialogsum.instruction`。
- topic selection prompt 参考 `retrieval.system` 和 `retrieval.instruction`。

同时参考 MemoryData 的 `runtime.py` 中 `PROMPTS` 字典的同源定义。

实现时保留了原始 prompt 的核心任务定义：从 `Task Conversation` 中输出 `topic/summary/start/end`，以及从 `Topic Options` 中输出用 `#` 分隔的 option ids。

### 对参考 prompt 的改动

全部对齐 Memory-in-the-LLM-Era `prompts.json` 原文，仅保留一处笔误修正：

| 原笔误 | 修正 |
|---|---|
| `'end' should be smaller than the value of 'start'` | `start should not exceed end` |

其余内容（`user and bot`、示例中的角色、prompt 步骤等）均与 Memory-in 原文一致，未添加任何时间信息提示。

最终 answer prompt 不直接复用 Memory-in 的 `chatting` 调用参数，而是沿用本项目 memory 方法统一的 answer prompt 和 answer LLM 参数，以保证和其它方法对齐。

### 格式化：source_ids 不暴露给 LLM

`_format_turn` 输出的文本格式为：

```text
{speaker}: {content} [Time: {timestamp}, ID: {turn_id}]
```

与两个参考仓库一致，**不包含 `source_ids`**。Memory-in-the-LLM-Era 使用 `"{}: {} [Time: {}, ID: {}]".format(speaker, text, session_time, dia_id)`，MemoryData 使用 `f"MemoryChunk: {content} [Time: {timestamp}, ID: {dialog_id}]"`。

`source_ids` 仅存储在 `_DialogRecord.source_ids` 字段中，供召回率评测用，对 LLM 不可见。

## 方法流程

MemoChat 将对话按 turn 顺序写入 `Recent Dialogs`。当 recent buffer 满足 summary 触发条件时，用 memory LLM 将这段对话切分并总结为 topic memories。每个 topic memory 是一个 memory item，包含 `topic`、`summary`、`dialogs` 和对应 `source_ids`。

回答时，MemoChat 将所有 topic memories 列成 options，让 memory LLM 根据 query 选择相关 topic memory。选中的 topic memory 被格式化为 evidence，再交给统一 answer LLM 生成最终答案。

## Memory Item 粒度

MemoChat 的 internal memory item 是 topic memory，而不是 `topic`、`summary`、`dialogs` 三个独立 memory item。

一个 topic memory 的结构是：

```text
topic memory:
  topic
  summary
  dialogs
  source_ids
```

`source_ids` 是该 topic memory 覆盖的 dialogs 的 source id 并集。LOCOMO 使用 turn id；LongMemEval 使用 session id 粒度。

检索输出的 `retrieved_docs` 对齐 MemoryData 的 `combined_texts` 粒度：一个 selected topic memory 会拆成 `topic-summary` 和 `topic-dialogs` 两类 evidence block。`recent-dialog` 作为额外短期 evidence block 排在最后。因此 `top_k` 统计的是 retrieved evidence block 数，而不是 selected topic memory 数。

## 参数来源

Memory-in 默认：

- `summary_trigger_chunks: 10` 来源于 `len(history["Recent Dialogs"]) >= 10`。
- `summary_word_threshold: 1024` 来源于 `MaxLen = 2048` 和 `MaxLen // 2`。这是 word count，不是字符数或 token 数。
- `keep_recent_chunks: 2` 来源于 summary 后保留最近 2 条 dialogs。
- `memory_context_window: 32768` 来源于 MemoryData `ChatBackend` 的 `_context_window`（按 `model_context_window` 设置，本项目默认 32768）和 `_fit_prompt_to_budget` 的 token-level head+tail 截断方式。中间 LLM prompt 先用真实 tokenizer 做 token count，超过 budget 时保留前 50% + 后 50% tokens，避免丢失检索 prompt 开头的 query 和结尾的 instruction。
- `tokenizer_encoding: cl100k_base` 来源于 MemoryData `sequential_memochat.yaml` 的 `tokenizer_encoding: cl100k_base`。

MemoryData 和 Memory-in 的 prompt 截断对比：

| | Memory-in | MemoryData | 本项目 |
|---|---|---|---|
| prompt 结构 | 全部拼成 system message | system + user，user content 单独截断 | 全部拼成 user prompt |
| 截断方式 | tail-only words | head+tail tokens | head+tail tokens（对齐 MemoryData） |
| 保留 query | ❌ 可能被截掉（在 prompt 开头） | ✅ 保留（head 部分） | ✅ 保留 |
| 保留 instruction | ✅ 保留（在 prompt 结尾） | ✅ 保留（tail 部分） | ✅ 保留 |

Memory-in 原版将所有内容拼成 system message 再 tail-only 截断。如果 topic options 过多（LOCOMO 常见 170+ topics），prompt 开头的 query 和 system instruction 会被截掉，LLM 只看到后面 topic options 和尾部 instruction。这在理论上会影响 retrieval 效果，但 Memory-in 论文和独立复现的结果均基于此实现。本项目采用 MemoryData 的 head+tail，是对该潜在问题的工程改进。
- `memory_llm_temperature: 0.2` 来源于 `gen_model_output(... temperature=0.2)`。
- `summary_max_tokens: 512` 来源于 `TaskTarLen["writing_dialogsum"] = 512`。
- `retrieval_max_tokens: 32` 来源于 `TaskTarLen["retrieval_dialogsum"] = 32`。

MemoryData fallback/tuning 默认：

- `top_k: 10` 对应 MemoryData `retrieve_num: 10`，是最终 evidence 上限。
- `fallback_topic_top_k: 4` 对应 `memochat_topic_top_k: 4`，只用于 fallback retrieval。
- `recent_top_k: 2` 对应 `memochat_recent_top_k: 2`，额外附加 recent buffer 中的短期 dialogs。
- `dialogs_per_topic: 2` 对应 `memochat_dialogs_per_topic: 2`，控制每个选中 topic memory 附带多少条 dialogs。
- `max_topics_per_window: 3` 对应 `memochat_max_topics_per_window: 3`，控制一次 summary 最多接受多少个 topic memory。
- `fallback_keyword_limit: 16` 对应 `memochat_keyword_limit: 16`。
- `fallback_summary_chars: 320` 对应 `memochat_summary_chars: 320`。

## 检索行为

正常路径使用 LLM topic selection：

```text
question -> topic options -> memory LLM outputs option ids -> selected topic memories
```

`top_k` 是最终 evidence block 上限，用于和其它方法的 `retrieve_k/top_k/retrieve_num=10` 对齐。

fallback 仅在 LLM topic selection 不可用、失败或没有选出 topic 时触发。fallback 参考 MemoryData，用 hashing embedding cosine 和 keyword overlap 对 `topic + summary` 打分，再取 `fallback_topic_top_k` 个 topic memory。

MemoryData 的最终 evidence 组装方式是：先按顺序追加 topic summaries、topic dialogs，再追加 recent dialogs，最后统一做 `[:top_k]` 截断。当前本项目实现保持同样语义：

```text
selected topic summaries
selected topic dialogs
recent dialogs
[:top_k]
```

一个 topic memory 的 summary block 和 dialogs block 使用相同的 `source_ids`，方便 recall 聚合；rank-sensitive 指标会按这些 block 的顺序计算。

## Prompt 截断

`_fit_memory_prompt` 来自 MemoryData `ChatBackend._fit_prompt_to_budget()`（`memory_runtime_support.py:359-376`），用于在 summary/retrieval prompt 超过 context window 时截断。策略为 **head + tail 各保留 50%，挤掉中间**：

```text
[system instruction + 前半对话]  ...截掉中间...  [后半对话 + task instruction]
```

与 MemoryData 的差异：MemoryData 额外扣除了 system message 的 token 预算，本项目未扣除（预算略宽松）。

## 推理 latency 与候选目录规模（2026-09-30）

现有 Qwen2.5-7B traces 显示，MemoChat 的查询 latency 会随语料范围显著变化。下表把 trace 中的 `search_latency_ms`（topic selection 阶段）、`llm_latency_ms`（最终 answer 调用）和端到端 `latency_ms` 分开；topic 数为 trace 的 `n_memories`，shared-corpus DocQA 中它表示共享语料的 topic 数。

| Benchmark | 平均 topic 数 | Selector/search ms | Answer LLM ms | 总 ms |
|---|---:|---:|---:|---:|
| HotpotQA | 4.9 | 89.6 | 129.4 | 219.1 |
| NQ-REAR | 3,441 | 3,340.0 | 202.6 | 3,547.0 |
| GraphRAG-Bench Medical | 643 | 3,106.2 | 323.2 | 3,437.1 |
| GraphRAG-Bench Novel | 3,340 | 3,152.4 | 368.3 | 3,526.8 |
| 2WikiMultihopQA | 4.8 | 80.4 | 168.1 | 248.6 |
| MSRS-Story | 1,206 | 3,241.1 | 1,110.4 | 4,362.1 |
| LoCoMo | 183.8 | 455.6 | 118.7 | 574.3 |
| MAB-LME | 799.2 | 2,319.6 | 281.5 | 2,601.0 |

来源为结果汇总中的 MemoChat traces：HotpotQA [T129]、NQ-REAR [T130]、Medical [T131]、Novel [T132]、2Wiki [T133]、MSRS-Story [T134]、LoCoMo [T135]、MAB-LME [T136]；字段按 trace 的 `n_memories`、`extra.search_latency_ms`、`extra.llm_latency_ms` 和 `latency_ms` 求均值，来源索引见 [SUMMARY.md](/raid5/zhiyangli/LLM-KnowledgeArena-Results/SUMMARY.md)。

这些数值是既有 runs 的描述性 trace 汇总，不是隔离服务条件下的跨方法 latency 排名。SUMMARY 的开销口径说明了运行间存在不同硬件、并发和计时范围；作正式排名前需统一计时环境。

### 已观察到的机制

- `_retrieve_context()` 的 `search_latency_ms` 计时包含 `_llm_retrieve()`；正常路径会把完整 topic 及 summary 目录组成 `Topic Options`，调用 memory LLM 选 topic，然后再调用 answer LLM。`retrieval_max_tokens=32` 限制 selector 输出长度，但不限制其输入目录长度。因此在大目录场景中，selector 的长输入/prefill 是一个可能的主要瓶颈，不能把 `search_latency_ms` 理解成纯向量检索耗时。
- HotpotQA 和 2Wiki 的 loader 为每题提供约 10 段 question-local 语料；trace 平均只有约 5 个 topic，selector 阶段相对短。NQ-REAR 使用 9,633 段 passage 的 shared corpus；GraphRAG-Bench Medical/Novel 也使用 shared corpus。对这些任务，topic 数主要受可见语料总量、chunk/window 数及 segmentation 输出影响，不应直接解释为数据集的语义复杂度。
- MemoChat DocQA 默认每 10 个 chunks 触发一次 segmentation、每个窗口最多保留 3 个 topic。对话类 LoCoMo/MAB-LME 则按各自 conversation context 的长度生成 topic，所以 topic 数反映输入上下文规模和 segmentation 结果。
- selector prompt 使用 `_fit_memory_prompt()` 做 head+tail 截断；DocQA 的 `memory_context_window` 为 28,000，故 prompt 最多约 27,904 个 tokenizer tokens（为 selector 输出和额外预算留出空间）。prompt 超出预算后，实际输入长度不再随原始 topic 数线性增长；selector prefill 还取决于 topic/summary 的平均长度。Medical 只有 643 个 topic、Novel 有 3,340 个 topic，但两者 selector latency 都约 3.1 秒，说明 topic 数不是足够的单独解释变量。
- 当前 trace 的公共 `token_usage` 记录最终 answer LLM 的 tokens；selector 的 query-time prompt tokens 没有作为独立公共字段汇总。`search_latency_ms` 却包含 selector 调用。因此 MemoChat 的现有推理 token 汇总可能漏计这部分输入成本；分析效率时应从 selector 请求单独采集实际 prompt tokens。

### 对效率实验的含义

MemoChat 的异常 latency 为一个 query-time 候选目录瓶颈案例：少量 per-question corpus 时 selector 很轻，共享大语料或长对话产生的大 topic 目录时，selector LLM 调用可主导查询耗时。这使 MemoChat 成为针对“大候选目录选择”做效率 ablation 的候选 parent。一个直接待验证的方向是将全目录 LLM selection 替换为 prepare 阶段建立的 topic embedding index，再比较相同 answer reader 下的质量、selector latency、端到端 latency 及完整的 query-time token；不预设它能超过其他方法或保留质量。

## Summary 触发条件

`_should_summarize` 来自 MemoryData `_should_summarize`（`runtime.py:290-292`），三个仓库的等价关系：

| 仓库 | 条件 |
|---|---|
| Memory-in | `word_count > 1024 \|\| dialog_count >= 10` |
| MemoryData | `word_count > 1024 \|\| dialog_count >= max(10, trigger_chunks)` |
| 本项目 | `dialog_count >= trigger_chunks(default=10) \|\| word_count > word_threshold(default=1024)` |

本项目将硬编码阈值改为可配置参数，默认值对齐。

## 结果观察

当前 7B 结果较低：LOCOMO answer F1 约 `0.068`、Recall@10 约 `0.051`；LongMemEval answer F1 约 `0.106`、Recall@10 约 `0.080`。检查 trace 后未发现文件结构或 source-id 对齐异常，主要问题来自 MemoChat/MemoryData 风格的 evidence block 排序：`topic-summary` 全部排在 `topic-dialogs` 前面，再统一 `[:top_k]` 截断。若 LLM 选择了较多 topics，`top_k=10` 很容易只保留 summaries，把 dialogs 截掉。summary 往往不足以保留具体答案细节，尤其 LongMemEval 的个人事实问题会受影响。

这个问题按 MemoryData 的 `combined_texts` 组装方式本身也可能存在。MemoryData 的 `sequential_memochat.yaml` 默认模型是 `Qwen3-8B`，并非明显更大的模型；Memory-in 的默认路径是一个 Qwen2.5 LoRA/SFT 模型路径，而不是本项目当前直接使用的原始 `Qwen2.5-7B-Instruct`。因此当前低分可能同时受 evidence 截断策略、summary 信息损失、LLM topic selection 能力和模型差异影响。若后续追求性能而非严格对齐 MemoryData，可做 ablation：按 topic interleave summary/dialogs，或把 `summary + dialogs` 合成一个 topic memory block，但这会改变 MemoryData 对齐口径。

## STOPWORDS

用于 `_tokens()` / `_extract_keywords()` 过滤无意义词，影响 fallback 的 keyword overlap。直接对齐 MemoryData `memory_runtime_support.py:21-26` 的完整 56 词版本。

注意：`_hash_embedding` 不使用 STOPWORDS 过滤，而是直接用 `re.findall(r"[A-Za-z0-9_]+", text.lower())` 提取所有 alphanumeric token，与 MemoryData 的 `_hash_embed_text` 一致。

## Fallback 检索：hash embedding

完全对齐 MemoryData `EmbeddingBackend._hash_embed_text`（`memory_runtime_support.py`）：

- **Hash 函数**：Python `hash()`（非 MD5）
- **Tokenization**：`re.findall(r"[A-Za-z0-9_]+", text.lower())`，不使用 STOPWORDS 过滤
- **特征**：unigram（权重 1.0）+ bigram（权重 0.5）
- **输出**：dense `np.array[float32]`，L2 归一化

score 加权与 MemoryData 一致：`0.8 * cosine + 0.2 * keyword_overlap`。

MemoryData 默认配置 `embedding_provider: hashing`（确认自 `sequential_memochat.yaml`），因此 fallback 路径使用 hash embedding 是正确的对齐行为。

## 内部数据结构

### `_TopicMemory`（参考 `MemoTopicRecord`）

参考 MemoryData runtime.py 的 `MemoTopicRecord`：

```python
# MemoryData
class MemoTopicRecord:
    topic_id: str
    topic: str
    summary: str
    dialogs: list[str]      # ← 纯文本列表
    start_order: int
    end_order: int

# 本项目
class _TopicMemory:
    topic_id: str
    topic: str
    summary: str
    dialogs: list[_DialogRecord]  # ← 结构化列表，每个 dialog 携带 source_ids
    start_order: int
    end_order: int
    source_ids: list[str]         # ← 新增：所有 dialogs source_ids 的并集
```

`dialogs` 从 `list[str]` 改为 `list[_DialogRecord]` 是为了追踪每个 turn 的 source_ids，支撑 memory-level 召回率计算。

### `_DialogRecord`（本项目建设）

本项目新增的数据类，MemoryData 无对应结构（其 dialogs 直接是 `list[str]`）：

```python
class _DialogRecord:
    text: str          # 格式化后的 turn 文本（对 LLM 可见）
    source_ids: list[str]  # 仅用于召回率，不暴露给 LLM
    session_id: str
    turn_id: str
    order: int         # 全局递增序号（每 turn +1），仅用于 trace 诊断：记录 topic 对应第几个到第几个 turn
```

## 实现辅助函数

本项目将若干逻辑拆成小函数，主要是为了把 Memory-in 的脚本式实现接入 `RAGMethod` 生命周期，并复用 MemoryData runtime 中的工程化 fallback 思路。

- `_dedupe`: 本项目实现的 source-id 去重工具，用于保持 `source_ids` 顺序稳定，避免同一 turn/session 被重复计入 recall。
- `_tokens`: 参考 MemoryData `extract_keywords()` 的 tokenization 思路，提取英文/数字关键词 token，并过滤 STOPWORDS。用于 fallback keyword overlap 和 hash embedding。
- `_extract_keywords`: 参考 MemoryData `extract_keywords()`（`memory_runtime_support.py:111-117`），按词频抽取关键词。只用于 fallback。
- `_keyword_overlap`: 参考 MemoryData `keyword_overlap()`（`memory_runtime_support.py:120-125`），计算 query keywords 和 candidate keywords 的重合度。只用于 fallback。
- `_hash_embedding` / `_cosine`: 参考 MemoryData hashing fallback embedding 的思路（`EmbeddingBackend._hash_embed_text`），用本地 hashing 向量做轻量语义兜底。只用于 fallback。
- `_build_summary`: 参考 MemoryData `build_summary()`（`memory_runtime_support.py:128-136`），在 LLM summary 失败时生成启发式短 summary。只用于 fallback。
- `_normalize_model_outputs`: 直接参考 Memory-in 和 MemoryData 的 `normalize_model_outputs()`，用于解析 LLM 输出的 `topic/summary/start/end`。

Memory-in 的 MemoChat 是单文件脚本风格；MemoryData 将 runtime 拆成类和 helper 函数。本项目采用后者的工程组织方式，但核心正常路径仍对齐 Memory-in：LLM topic segmentation 和 LLM topic selection。

## 环境

MemoChat 不依赖新的外部 submodule，也不需要单独创建专用环境。当前 A-MEM 使用的项目环境 `.venv-amem` 已包含本项目 runner 需要的依赖，并已通过 import/compile 和 dummy LLM smoke。

如果后续使用其它项目虚拟环境，需要确保至少具备本项目通用依赖，例如 `pyyaml`、`numpy`、`tqdm`、`tenacity`、`openai` 等。MemoChat 本身的 fallback 使用标准库 hashing，不额外要求 sentence-transformers。

## 运行命令

当前机器上 MemoChat 跑数使用已有 vLLM 端口：7B 使用 `8006`（GPU 4），14B 使用 `8007`（GPU 2,3）。MemoChat 的中间 memory LLM 和最终 answer LLM 使用同一个模型端口。

7B：

```bash
.venv-amem/bin/python scripts/run_memochat_locomo.py \
  --config configs/experiments/memochat_locomo.yaml \
  --llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct \
  --llm-base-url http://localhost:8006/v1 \
  --memory-llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct \
  --memory-llm-base-url http://localhost:8006/v1 && \
.venv-amem/bin/python scripts/run_memochat_longmemeval.py \
  --config configs/experiments/memochat_longmemeval.yaml \
  --llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct \
  --llm-base-url http://localhost:8006/v1 \
  --memory-llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct \
  --memory-llm-base-url http://localhost:8006/v1
```

14B：

```bash
.venv-amem/bin/python scripts/run_memochat_locomo.py \
  --config configs/experiments/memochat_locomo.yaml \
  --llm-model /raid5/zhiyangli/model/Qwen2.5-14B-Instruct \
  --llm-base-url http://localhost:8007/v1 \
  --memory-llm-model /raid5/zhiyangli/model/Qwen2.5-14B-Instruct \
  --memory-llm-base-url http://localhost:8007/v1 && \
.venv-amem/bin/python scripts/run_memochat_longmemeval.py \
  --config configs/experiments/memochat_longmemeval.yaml \
  --llm-model /raid5/zhiyangli/model/Qwen2.5-14B-Instruct \
  --llm-base-url http://localhost:8007/v1 \
  --memory-llm-model /raid5/zhiyangli/model/Qwen2.5-14B-Instruct \
  --memory-llm-base-url http://localhost:8007/v1
```

## 评估命令

7B 跑完后，使用 `8006`（GPU 4）作为 answer simplification LLM endpoint。当前 GPU 资源紧张时，LOCOMO eval 使用 CPU 模式（`CUDA_VISIBLE_DEVICES=`），LME eval 使用 GPU7。可在 `eval` tmux session 中并行执行。

LOCOMO 7B + 14B eval（一个窗口）：

```bash
CUDA_VISIBLE_DEVICES= bash scripts/eval_memory_predictions.sh \
  --benchmark locomo \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/memochat__locomo__qwen2.5-7b-instruct__seed42__top10__20260720-1150.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --simplify \
  --simplify-base-url http://localhost:8006/v1 \
  --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct && \
CUDA_VISIBLE_DEVICES= .venv-amem/bin/python scripts/eval_retrieval_recall.py \
  --benchmark locomo \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/memochat__locomo__qwen2.5-7b-instruct__seed42__top10__20260720-1150.jsonl \
  --traces /raid5/zhiyangli/LLM-KnowledgeArena-Results/traces/memochat__locomo__qwen2.5-7b-instruct__seed42__top10__20260720-1150.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --data-path /raid5/zhiyangli/benchmark/locomo/data/locomo10.json && \
CUDA_VISIBLE_DEVICES= bash scripts/eval_memory_predictions.sh \
  --benchmark locomo \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/memochat__locomo__qwen2.5-14b-instruct__seed42__top10__20260720-1150.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --simplify \
  --simplify-base-url http://localhost:8006/v1 \
  --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct && \
CUDA_VISIBLE_DEVICES= .venv-amem/bin/python scripts/eval_retrieval_recall.py \
  --benchmark locomo \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/memochat__locomo__qwen2.5-14b-instruct__seed42__top10__20260720-1150.jsonl \
  --traces /raid5/zhiyangli/LLM-KnowledgeArena-Results/traces/memochat__locomo__qwen2.5-14b-instruct__seed42__top10__20260720-1150.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --data-path /raid5/zhiyangli/benchmark/locomo/data/locomo10.json
```

LongMemEval 7B + 14B eval（另一个窗口，并行；统一使用 `8007` 的 7B simplification endpoint）：

```bash
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

CUDA_VISIBLE_DEVICES=7 bash scripts/eval_memory_predictions.sh \
  --benchmark longmemeval \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/memochat__longmemeval__qwen2.5-7b-instruct__seed42__top10__20260720-1411.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --simplify \
  --simplify-base-url http://localhost:8007/v1 \
  --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct && \
CUDA_VISIBLE_DEVICES=7 .venv-amem/bin/python scripts/eval_retrieval_recall.py \
  --benchmark longmemeval \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/memochat__longmemeval__qwen2.5-7b-instruct__seed42__top10__20260720-1411.jsonl \
  --traces /raid5/zhiyangli/LLM-KnowledgeArena-Results/traces/memochat__longmemeval__qwen2.5-7b-instruct__seed42__top10__20260720-1411.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --data-path /raid5/zhiyangli/benchmark/LongMemEval/data/longmemeval_s_cleaned.json && \
CUDA_VISIBLE_DEVICES=7 bash scripts/eval_memory_predictions.sh \
  --benchmark longmemeval \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/memochat__longmemeval__qwen2.5-14b-instruct__seed42__top10__20260720-1411.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --simplify \
  --simplify-base-url http://localhost:8007/v1 \
  --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct && \
CUDA_VISIBLE_DEVICES=7 .venv-amem/bin/python scripts/eval_retrieval_recall.py \
  --benchmark longmemeval \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/memochat__longmemeval__qwen2.5-14b-instruct__seed42__top10__20260720-1411.jsonl \
  --traces /raid5/zhiyangli/LLM-KnowledgeArena-Results/traces/memochat__longmemeval__qwen2.5-14b-instruct__seed42__top10__20260720-1411.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --data-path /raid5/zhiyangli/benchmark/LongMemEval/data/longmemeval_s_cleaned.json
```

## Answer LLM 对齐

最终 answer prompt 来自 Memory-in 的 `prompt_loco.json` `chatting` system prompt，与 MemoryData `runtime.py` 中 `PROMPTS["chatting"]` 同源：

```text
system:
You are an intelligent dialog bot. You will be shown Related Evidences
supporting for User Input, and Recent Dialogs between two speakers.
Each dialog contains timestamp and ID information in the format
[Time: session_time, ID: dia_id]. Please read, memorize, and understand
given materials, then generate one concise, coherent and helpful response.
Pay special attention to temporal information when answering
time-related questions.

user:
Related Evidences (with temporal information):
(1) ...
...
Question: ...
Note: Pay special attention to timestamps [Time: ...] and dialog
IDs [ID: ...] in the dialogs to provide accurate answers.

# Note:
The answer must be brief (under 5-6 words) and direct,
with no extra description.
```

中间 memory LLM 的 temperature/max_tokens 使用 MemoChat 参考默认，并在 trace 中累计到：

### Simplified F1 低于 Raw F1 的观察

对 MemoChat 的评估中，simplified F1 反而低于 raw F1，与其它 memory 方法（mem0、memorybank 等）相反。原因是 MemoChat 在检索失败时大量输出否定拒答句，例如：

```text
raw_pred: 'The information provided does not mention Melanie running a charity race.'
simp_pred: 'No mention of Melanie running a charity race.'
gold: ['The sunday before 25 May 2023']
```

raw 中 'The' 偶然命中 gold 的 'The sunday ...'，得到非零 F1（0.111）。simplifier 把 'The information provided does not mention ...' 改写成 'No mention of ...'，丢掉了偶然匹配的 'The'，simplified F1 变为 0.0。

这属于 simplifier 正确地清除了噪声匹配——既然没答对，不应该因为 common word 重合而加分。因此在没有 LLM-judge 时，simplified F1 是更保守、更公平的口径。但需要注意 MemoChat 的拒答句会让 raw 与 simplified 之间的差距方向与其它方法相反。

- `memory_llm_prompt_tokens`
- `memory_llm_completion_tokens`
- `memory_llm_total_tokens`

## Trace 字段

- `retrieved_docs`: 选中的 topic memory evidence blocks，以及可选 recent dialogs。
- `retrieved_docs[*].metadata.source_ids`: 对应原始 turn/session source ids。
- `extra.retrieved_source_id_groups`: 每个 retrieved evidence block 对应的 source id group。
- `extra.memochat_related_topics`: LLM/fallback 选中的 topic。
- `extra.memochat_related_summaries`: 选中 topic 的 summary。
- `extra.retrieval_mode`: `llm_topic_selection` 或 `fallback_hash_keyword`。

## Llama 3 70B-Instruct LOCOMO（正式运行）

运行 MemoChat 主方法；不包含单独的 Memory-in 变体。

```bash
CUDA_VISIBLE_DEVICES='' PYTHONUNBUFFERED=1 .venv-amem/bin/python scripts/run_memochat_locomo.py --config configs/experiments/memochat_locomo_llama3_70b_instruct.yaml
```

## Llama 3 70B-Instruct MAB-LME（正式运行）

```bash
CUDA_VISIBLE_DEVICES='' PYTHONUNBUFFERED=1 .venv-amem/bin/python scripts/run_memochat_longmemeval.py --config configs/experiments/memochat_mab_lme_llama3_70b_instruct.yaml
```
## Llama 3 70B-Instruct 结果评估

对任一 70B LOCOMO 或 MAB-LME run，填写实际的 `RID` 与 `BENCHMARK`（`locomo` 或 `mab_lme`）后运行：

```bash
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; RID=<run_id>; BENCHMARK=<locomo|mab_lme>; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' bash scripts/eval_memory_predictions.sh --benchmark "$BENCHMARK" --predictions "$R/predictions/$RID.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8009/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

### 2026-08-10：已选 70B run 的 simplified 重评估

LoCoMo（C1--C4）RID：`memochat__locomo__meta-llama-3-70b-instruct__seed42__top10__20260801-1711`；MAB-LME RID：`memochat__mab_lme__meta-llama-3-70b-instruct__seed42__top10__20260805-1536`。用 8009 Qwen2.5-7B-Instruct 的 `--simplify` 重新评估；仅 LoCoMo 加 `--categories 1,2,3,4`。
## 2026-08-16：Qwen2.5-14B 刷新结果评估

MAB-LME 使用 Qwen2.5-7B-Instruct @ `8006`，LoCoMo 使用 `8007` 做 simplified 评估：

```bash
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; M=/raid5/zhiyangli/model/Qwen2.5-7B-Instruct; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 bash scripts/eval_memory_predictions.sh --benchmark mab_lme --predictions "$R/predictions/memochat__mab_lme__qwen2.5-14b-instruct__seed42__top10__20260814-2122.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8006/v1 --simplify-model "$M"
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; M=/raid5/zhiyangli/model/Qwen2.5-7B-Instruct; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 bash scripts/eval_memory_predictions.sh --benchmark locomo --predictions "$R/predictions/memochat__locomo__qwen2.5-14b-instruct__seed42__top10__20260814-2253.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8007/v1 --simplify-model "$M"
```

## 2026-09-14：MSRS-Story 长答案重跑（Qwen2.5-7B，8006）

MSRS-Story 使用数据集级 `msrs_story_long_form` profile：最终回答不再要求
短实体/短语，`answer_max_tokens=1024`。MemoChat 的 memory LLM 与 answer LLM
复用同一个 `8006` endpoint。使用 260 个 test samples、共享 1,138 篇文档，
单独运行于 tmux session `memochat-msrs-story-8006`：

```bash
cd /home/lhz/code/LLM-KnowledgeArena && \
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 && \
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results && \
.venv-amem/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/memochat_docqa_msrs_story.yaml \
  --n-samples 260 --scope shared --output-dir "$R" \
  --run-id memochat_docqa__msrs_story__qwen25-7b__longform__8006__20260914 \
  --llm-base-url http://localhost:8006/v1 2>&1 | \
  tee /tmp/memochat-msrs-story-8006.log
```
