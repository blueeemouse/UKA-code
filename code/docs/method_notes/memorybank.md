# MemoryBank 方法接入笔记

## MAB LME（7B 正式运行）

```bash
.venv-mem0/bin/python scripts/run_memorybank_longmemeval.py \
    --config configs/experiments/memorybank_mab_lme.yaml
```

端口：8010，与其它快速方法串行复用。结果输出到 `/raid5/zhiyangli/LLM-KnowledgeArena-Results`，不手动指定 `run_id`。

### MAB-LME 评测

```bash
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
bash scripts/eval_memory_predictions.sh --benchmark mab_lme --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/memorybank__mab_lme__qwen2.5-7b-instruct__seed42__top10__20260728-1151.jsonl --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results --simplify --simplify-base-url http://localhost:8008/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

## 参考实现

- 论文: [MemoryBank: Enhancing Large Language Models with Long-Term Memory (arXiv 2305.10250)](https://arxiv.org/abs/2305.10250)
- 原始源码: [zhongwanjun/MemoryBank-SiliconFriend](https://github.com/zhongwanjun/MemoryBank-SiliconFriend)
- 复现参考: [Memory-in-the-LLM-Era](https://github.com/Miracle-Abracadabra/Memory-in-the-LLM-Era) `code/Method/memorybank/`

本 adapter 参考 Memory-in-the-LLM-Era 的独立复现实现，核心算法一致，但适配了本项目的 `RAGMethod` 接口和 `Sample` 数据结构。

**不使用原始 MemoryBank-SiliconFriend 仓库作为 submodule / 依赖。** 原始仓库依赖较老（`langchain==0.0.146`、`llama-index==0.5.23`、`openai==0.27.6`），不适合作为 submodule 直接引入。Memory-in-the-LLM-Era 的复现同样是自包含实现（`main.py` 655 行），不导入原始仓库，只依赖 `sentence-transformers` 和 `openai`。本文 adapter 遵循相同策略。

## Adapter 入口

```text
方法类: ragbench.methods.memory.memorybank:MemoryBankMemoryMethod
配置类: ragbench.methods.memory.memorybank:MemoryBankConfig
LOCOMO Runner:   scripts/run_memorybank_locomo.py
LongMemEval Runner: scripts/run_memorybank_longmemeval.py
```

## LongMemEval Full 评估命令

当前重新跑出的 LongMemEval full prediction 使用以下 run：

- 7B: `memorybank__longmemeval__qwen2.5-7b-instruct__seed42__top10__20260709-0341`
- 14B: `memorybank__longmemeval__qwen2.5-14b-instruct__seed42__top10__20260709-0341`

评估在 `eval` tmux session 的专用窗口中执行。answer simplification 统一使用 7B endpoint `http://localhost:8007/v1`；评估前设置 offline 环境变量，避免 embedding/semantic 模型访问 HuggingFace 网络：

```bash
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
```

7B：

```bash
CUDA_VISIBLE_DEVICES=7 bash scripts/eval_memory_predictions.sh \
  --benchmark longmemeval \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/memorybank__longmemeval__qwen2.5-7b-instruct__seed42__top10__20260709-0341.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --simplify --simplify-base-url http://localhost:8007/v1 \
  --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct && \
CUDA_VISIBLE_DEVICES=7 .venv-amem/bin/python scripts/eval_retrieval_recall.py \
  --benchmark longmemeval \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/memorybank__longmemeval__qwen2.5-7b-instruct__seed42__top10__20260709-0341.jsonl \
  --traces /raid5/zhiyangli/LLM-KnowledgeArena-Results/traces/memorybank__longmemeval__qwen2.5-7b-instruct__seed42__top10__20260709-0341.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --data-path /raid5/zhiyangli/benchmark/LongMemEval/data/longmemeval_s_cleaned.json
```

14B 使用相同命令结构，将模型名和 prediction/trace 文件名中的 `qwen2.5-7b-instruct` 替换为 `qwen2.5-14b-instruct`。

## 第三方方法源码

无 submodule 依赖。本 adapter 是纯 Python 适配代码，不引入第三方仓库。

## 方法内部流程

### prepare_sample(sample) — Ingestion

1. **分组 session**: 将 `sample.conversation_turns` 按 `session_id` 分组，保留每个 session 的 `timestamp`。这一步不依赖具体 benchmark 的 session 命名格式（LOCOMO 的 `session_*` 和 LongMemEval 的 haystack session IDs 均通过 loader 标准化为统一的 `session_id` 字段）。
2. **构建 session pairs**: 对每个 session，从相邻 turn 中取出不同 speaker 的前后对（`query/response` pair）。需要 `sample.metadata` 中的 `speaker_a` 和 `speaker_b` 来判断 speaker 身份，此逻辑与 LOCOMO/LongMemEval 的 loader 输出兼容。
3. **LLM 摘要**: 对每个 session 的 pairs 调用 memory LLM 生成：
   - **Event summary**: `SUMMARY_PROMPT_TEMPLATE`（来自原始 MemoryBank `summarize_content_prompt`），temperature = config.temperature + 0.3。
   - **Personality analysis**: `PERSONALITY_PROMPT_TEMPLATE`（来自原始 MemoryBank `summarize_person_prompt`），temperature = config.temperature + 0.3。
4. **构建 memory docs**: 将所有 session 的原始 pairs + summaries + personality 展开为文本列表，每条文本包含 session timestamp。格式：
   ```
   Session {timestamp}: {speaker}: {text} -> {speaker}: {text}          (原始 pair)
   Session {timestamp} Summary: {summary_text}                            (LLM 摘要)
   Session {timestamp} Personality: {personality_text}                    (个性分析)
   ```
5. **编码**: 用 `SentenceTransformer` 将所有 memory docs 编码为 `np.float32` 矩阵。如果 CUDA 可用，自动使用 GPU 加速编码；否则使用 CPU。

Memory docs 和 embeddings 保存在实例变量中（`self._memory_docs`、`self._doc_embeddings`），不落盘。

### answer(query) — 检索 + 回答

1. **向量检索**:
   - 用同一个 `SentenceTransformer` 编码 query
   - 计算与所有 memory docs 的 cosine similarity（numpy 实现，无 FAISS）
   - 取 top-k
2. **构造 prompt**: 将 top-k memory texts 填入 `ANSWER_PROMPT`（`{context_str}` 和 `{query_str}` placeholders）。**Prompt 文本基于 Memory-in-the-LLM-Era 的 `QA_PROMPT_TEMPLATE`，但增加了 "1-5 words" 字数限制，并去掉了末尾的 "Answer with contents from the context whenever possible. Be concise and direct." 指令。**
3. **回答**: 调用框架注入的 `answer_llm.complete(prompt)`，`temperature = 0.0`。
4. **返回**: `(Answer, Trace)`，Trace 含检索结果、prompt、raw_completion、token、latency。

## Namespace / 隔离规则

```text
每个 Sample 调一次 prepare_sample
所有 memory docs 和 embeddings 只在当前 sample 的内存中（self._memory_docs / self._doc_embeddings）
下一 sample 的 prepare_sample 会覆盖旧数据
不同 sample 之间完全隔离
LOCOMO: 一个 Sample（一次 conversation）→ 一次 prepare → 多个 QA 共享检索空间
LongMemEval: 一个 Sample（一个 question 的 haystack）→ 一次 prepare → 一个 QA
```

## LLM 配置

| 角色 | 用途 | 配置来源 | Temperature |
|------|------|---------|-------------|
| Memory LLM (内部) | Session summarization + personality analysis | `MemoryBankConfig.memory_llm_*` | `memory_llm_temperature`，默认 0.7（与原始 MemoryBank 一致） |
| Answer LLM (外部注入) | 最终 QA 回答 | Runner 注入的 `LocalVLLMClient` | 0.0 |

默认两个 LLM 使用同一个 vLLM endpoint 和模型（`Qwen2.5-7B-Instruct`）。

## Embedding 配置

- 模型: `sentence-transformers/all-MiniLM-L6-v2`（本地路径: `/raid5/zhiyangli/model/all-MiniLM-L6-v2`）
- 维数: 384
- 检索方式: numpy cosine similarity（无 FAISS / 向量数据库）
- GPU: 如果 CUDA 可用，自动使用 GPU 加速 `SentenceTransformer.encode()`；否则回退 CPU
- Embeddings 存储在内存中，不使用 index 文件

## Prompt 模板

### Answer Prompt（来自 Memory-in-the-LLM-Era；原始 MemoryBank 仅有 chatbot 对话 prompt，无 benchmark QA prompt）

```
Based on the following context from previous conversations, answer the question
(give concise and direct answer in 1-5 words, do not give thinking process).

Relevant Context:
---------------------
{context_str}
---------------------
Question: {query_str}

Answer:
```

### Summary / Personality Prompt（来自原始 MemoryBank `summarize_memory.py`）

```
# Summary
Please summarize the following dialogue as concisely as possible, extracting the 
main themes and key information. If there are multiple key events, you may 
summarize them separately. Dialogue content:

<dialogue turns>

Summarization:

# Personality
Based on the following dialogue, please summarize {speaker_a}'s personality 
traits and emotions, and devise response strategies based on your speculation. 
Dialogue content:

<dialogue turns>

{speaker_a}'s personality traits, emotions, and AI's response strategy are:
```

Prompt 文本与原始 MemoryBank `summarize_content_prompt` / `summarize_person_prompt` 函数**逐字一致**。

### System Prompt

summary 和 personality analysis 分别使用独立的 Memory-in-the-LLM-Era 风格 system prompt：

```
# Summary call
system: "You are an expert at summarizing conversations."
user:   <SUMMARY_PROMPT_TEMPLATE>

# Personality analysis call
system: "You are an expert in psychological analysis."
user:   <PERSONALITY_PROMPT_TEMPLATE>
```

原始 MemoryBank 源码的 system prompt 是角色扮演式的 conversation starter（"Below is a transcript of a conversation between a human and an AI assistant that is intelligent and knowledgeable in psychology."，后接两轮对话），不适合 benchmark 场景。本 adapter 采用 Memory-in-the-LLM-Era 的简洁 instruction 风格。

### Prompt 来源原则

- **Summary / Personality prompt**: 逐字来自原始 MemoryBank 仓库 `summarize_memory.py` 的 `summarize_content_prompt` / `summarize_person_prompt`。
- **System prompt**: 采用 Memory-in-the-LLM-Era 的简洁 instruction 风格（`"You are an expert at summarizing conversations."`），不使用原始 MemoryBank 的两轮角色扮演式 system prompt。
- **Answer prompt**: 原始 MemoryBank 是 AI 伴侣 chatbot，其 answer prompt 包含角色扮演和人格注入，不适合 benchmark QA 评测场景。因此采用 Memory-in-the-LLM-Era 为该 benchmark 设计的 QA prompt。
- **所有 prompt 以常量形式定义在 `memorybank.py` 中**，可通过 `MemoryBankConfig` 字段覆盖。

### 与 Memory-in-the-LLM-Era 的 MemoryBank 复现的差异

本文 adapter 的 summary/personality prompt 文本对齐原始 MemoryBank 源码，system prompt 和检索后端采用 Memory-in-the-LLM-Era 风格。主要异同：

**相同点：** 核心算法一致——session pairs 构建 → LLM summarization + personality analysis → SentenceTransformer embedding → cosine similarity 检索 top-k → answer prompt。余弦相似度公式（dot / norm_a / norm_b）、检索参数（top_k=10）、上下文格式化（`"\n".join()`）完全一致。都用 `all-MiniLM-L6-v2` 384 维 embedding。

**差异点：**

| 方面 | 本 adapter | Memory-in-the-LLM-Era |
|---|---|---|
| LLM 消息结构 | summary/personality prompt + Memory-in-the-LLM-Era 风格 system prompt（"You are an expert at..."） | 相同风格 system prompt（"You are an expert at..."） |
| **向量检索后端** | **numpy cosine similarity**（直接复现 Memory-in-the-LLM-Era，word-for-word 相同代码） | 同样 numpy cosine similarity |
| 原始 MemoryBank 使用 FAISS + `ChineseTextSplitter`（200 字切分）+ chunk merging。本 adapter 和 Memory-in-the-LLM-Era 均未使用 FAISS，因为：1) 原始切分器是为中文标点设计的，不适用于英文 benchmark；2) 简单 numpy cosine similarity 已验证在该 benchmark 上有效，且更易复现和维护 |
| Memory doc 粒度 | **每个 pair**（相邻交替 speaker 的 turn 对）作为一条 doc | 同：每个 pair 作为一条 doc |
| 原始 MemoryBank 以**单个 turn** 作为一条 doc（`"Conversation on {date}: [|User|]: {q}; [|AI|]: {r}"`）。本 adapter 跟随 Memory-in-the-LLM-Era 使用 pair 粒度，因为 conversation turns 数据天然是对话结构，pair 粒度比单 turn 提供更完整的上下文 |
| Answer prompt | 限制 "1-5 words"，末尾 bare `"Answer:"` | 无字数限制，末尾多 "Answer with contents from the context whenever possible. Be concise and direct." |
| Ebbinghaus 遗忘 | 已实现，默认关闭；公式修正了原始括号 bug | 完全没有遗忘机制 |
| Personality 检索 | personality analysis 作为 memory doc 参与向量检索 | 生成了 personality 但**不加入** memory docs（未用于检索） |
| LLM 分离 | answer_llm 和 memory_llm 可分开（不同端口/模型） | 全部用同一个 LLM |
| **时间解析** | 解析多种格式（"10:31 am on 13 October, 2023" / "2023/10/13" / "2023-10-13"）为 `datetime.date`，用于 Ebbinghaus 遗忘计算 | 时间戳当作 opaque string 直接拼入文本，不做日期解析 |
| **多模态** | 不处理 `blip_caption`（LOCOMO/LongMemEval 均为纯文本 benchmark，turn 中无图片描述字段） | `format_turn_text()` 检查 `blip_caption`，有则拼为 `"text (image description: caption)"`，为多模态数据预留 |
| GPU embedding | 自动检测 CUDA 并设置 `device="cuda"` | 无显式 GPU 处理 |
| 缓存 | 无（缓存不属于方法 adpater 层面职责） | 有 `_memorybank_cache/` 目录，保存 per-sample LLM 摘要结果避免重复调用 |
| Answer max_tokens | 可配置，默认 128 | 固定 5000 |
| Memory LLM temperature | `memory_llm_temperature`，**默认 0.7**（可配置，与原始 MemoryBank 的 `gpt-3.5-turbo` 一致） | **硬编码 0.3**（不可配置） |

## 与 Mem0 的关键差异

| 特性 | Mem0 | MemoryBank |
|------|------|------------|
| Memory 存储 | FAISS + SQLite | 内存 numpy 矩阵 |
| Ingestion LLM | Mem0 `infer=True` 提取实体、事实 | Session summarization + personality analysis |
| 检索方式 | FAISS 向量搜索 | numpy cosine similarity |
| Speaker 视角 | 双视角 (A→user/B→assistant, B→user/A→assistant) | 单视角（原始 pairs） |
| 持久化 | 每次 run 写入 runtime dir | 不落盘 |
| GPU embedding | Mem0 内部管理 | 自动检测 CUDA 加速 |
| Third-party 依赖 | mem0 submodule in `third_party/` | 无 (纯 adapter，`sentence-transformers` + `openai`) |

## 与原始 MemoryBank 论文的差异

本文 adapter 基于 Memory-in-the-LLM-Era 复现，**已实现 Ebbinghaus 遗忘机制**（可控开关），但未实现以下原始论文特性：

- **Personality-aware prompting**: 原始论文中 personality analysis 独立于 memory retrieval 注入 answer prompt（`prompt_utils.py:22`：`"Please refer to user's personality and response strategy: {personality}"`）。但该设计是为 AI 伴侣 chatbot 的角色扮演场景服务的（personality 总是被注入），在 benchmark 事实问答场景下不合理——personality 并非每个问题都需要。Memory-in-the-LLM-Era 生成了 personality 但**不加入** memory docs（实际相当于弃用）。本文 adapter 折中处理：将 personality analysis 也加入 memory docs 参与统一向量检索，按语义相关性**按需召回**，不强制注入 answer prompt。
- **Memory strength 持久化**: 遗忘机制中的 memory strength 在原始仓库中通过 JSON 文件持久化，本文 adapter 仅在内存中维护（per-sample 生命周期）。不影响 benchmark 评测结果。
- **跨 session overall summary / personality**: 原始 MemoryBank 在 per-session summarization 之后，额外调用 LLM 生成 `overall_history`（全局摘要）和 `overall_personality`（全局人格分析），并注入 chatbot answer prompt。本 adapter 未实现此步骤，因为：1) 它属于 AI 伴侣 chatbot 的 persona 系统，为角色扮演场景设计，不适用于 benchmark factual QA；2) Memory-in-the-LLM-Era 也未包含此步骤。

## 遗忘机制 (Ebbinghaus Forgetting)

原始 MemoryBank 实现了 Ebbinghaus 遗忘曲线（`forget_memory.py`），但**默认关闭**（`enable_forget_mechanism: False`）。本文 adapter 实现了相同机制，通过 `MemoryBankConfig.enable_forgetting` 控制（默认 `false`）。

### 算法

1. **初始强度**: `prepare_sample` 时每个 memory doc 的初始强度 S = 1.0。
2. **时间衰减**: 计算每个 doc 距最新 session 的天数 t，retrievability `R = exp(-t / (5 * S))`。
3. **遗忘判定**: `answer` 检索前，对每个 doc 以 `1 - R` 的概率丢弃（`random.random() >= R`）。
4. **回忆增强**: 被检索到的 doc 强度 +1。

### 配置

```yaml
# configs/methods/memorybank.yaml
config:
  enable_forgetting: true   # 默认 false
```

### 关键参数

- `S=1` 的 doc 在 5 天后 retrievability ≈ 0.368，约 63% 概率被遗忘
- `S=5` 的 doc 在 5 天后 retrievability ≈ 0.819，约 18% 概率被遗忘
- `S=10` 的 doc 在 5 天后 retrievability ≈ 0.905，约 9.5% 概率被遗忘
- 每次被检索到 → S += 1，减少后续遗忘概率

### Trace 字段

```text
n_forgotten_docs: 当前 query 被遗忘的 doc 数量（仅当 enable_forgetting=true 时有意义）
```

## Trace 字段说明

`Trace.extra` 中包含：

```text
prepare_latency_ms: prepare_sample 总耗时（含 LLM summarization + embedding 编码）
n_sessions: 当前 sample 的 session 数
n_sessions_with_pairs: 有有效 pairs 的 session 数
n_memory_docs: 构建的 memory docs 总数（pairs + summaries + personalities）
summary_call_count: LLM 摘要/个性分析调用数（每有效 session × 2）
llm_latency_ms: answer LLM 调用耗时
memory_search_latency_ms: 向量检索耗时（含 query encoding + cosine similarity）
n_retrieved_memories: 实际检索到的 memory 数
n_total_memory_docs: memory docs 总数
```

## 已知限制和 TODO

- **Ebbinghaus 遗忘机制已实现**（`MemoryBankConfig.enable_forgetting`，默认关闭）。原始公式 `exp(-t / 5*S)` 存在 Python 括号优先级 bug，本文修正为 `exp(-t / (5 * S))`，其余行为（初始 S=1、+1 召回增强、`random >= R` 丢弃）与原代码一致。日期解析（`_parse_date`）为 LOCOMO 日期格式（`"10:31 am on 13 October, 2023"`）自写的扩展，非来自原始 MemoryBank 源码（原始仅支持 `%Y-%m-%d`）。
- **Personality 与 summary 统一检索**：personality analysis 作为普通 memory doc 参与检索，不是独立的 prompt 字段。此做法是本文 adapter 自己的设计，原始 MemoryBank 将 personality 作为独立 prompt 字段注入，Memory-in-the-LLM-Era 生成了 personality 但未用于检索。
- **Summarization token 未计入 Trace.token_usage**：`trace.extra.prepare_token_usage_available: false`。Session summarization 的 token 消耗目前未单独跟踪（与 Mem0 一致的已知限制）。
- **适用于 LOCOMO 和 LongMemEval**：adapter 本身通过 `conversation_turns` 的 `session_id`/`speaker`/`content`/`timestamp` 字段与两个 benchmark 兼容，不依赖具体 benchmark 的命名。两个 benchmark 都有独立的 runner 和 experiment config。

## 检索召回率支持（source_ids 传递）

### 问题

MemoryBank 在 ingest 时将原始对话转成三种 memory doc（QA pair、summary、personality），doc_id 为 `memorybank:{sample_id}:{idx}`，与原始 turn 级 `dia_id`（LoCoMo）或 session 级 `answer_session_ids`（LongMemEval）失去关联，无法直接计算 retrieval recall。

### 方案

与 mem0 相同的 source_ids 机制：在 ingest 阶段记录每个 memory doc 源自的原始 turn_id 列表，检索时写入 `Document.metadata["source_ids"]`。

### 不同 doc 类型的 source_ids 粒度

MemoryBank 有三种 memory doc，source_ids 粒度不同：

| doc 类型 | source_ids 内容 | 粒度 | 失真程度 |
|------|------|------|------|
| QA pair doc | pair 中两个 turn 的 turn_id | **turn 级**（精确） | 低——文本直接包含两个 turn 的原文 |
| Summary doc | 该 session 所有 turn 的 turn_id | **session 级**（粗粒度） | 高——整个 session 压缩成一句摘要 |
| Personality doc | 该 session 所有 turn 的 turn_id | **session 级**（粗粒度） | 很高——提取的是 speaker 人格特征，与具体 turn 内容关联很弱 |

QA pair doc 的 source_ids 精度最高（与 mem0 的 batch 级相比更精确），因为 pair 的文本直接包含两个 turn 的原文。Summary 和 personality doc 的 source_ids 是 session 级上界——标注了整个 session 的所有 turn，但实际提取的信息可能只来自其中少数几个 turn。

### 改动点（4 处，均在 `memorybank.py`）

1. **`__init__`**：新增 `self._memory_doc_source_ids: list[list[str]]`，与 `self._memory_docs` 平行。
2. **`_build_session_pairs`**：返回值从 `list[dict]` 改为 `tuple[list[dict], list[list[str]]]`，每个 pair 携带 `[current_turn_id, next_turn_id]`。
3. **`prepare_sample`**：
   - QA pair doc：`doc_source_ids.extend(pair_turn_ids)`，每个 pair doc 挂 2 个 turn_id。
   - Summary / Personality doc：`doc_source_ids.append(session_turn_ids)`，挂该 session 全部 turn_id。
   - `self._memory_doc_source_ids = doc_source_ids`。
4. **`answer`**：`Document.metadata["source_ids"]` 从 `self._memory_doc_source_ids[idx]` 取值。

### 改完后的数据流

```
prepare_sample:
  Session 1, turns = [D1:0, D1:1, D1:2, D1:3]
    pairs = [(Caroline↔Donald), (Caroline↔Donald)]
    pair_turn_ids = [["D1:0","D1:1"], ["D1:2","D1:3"]]
    session_turn_ids = ["D1:0", "D1:1", "D1:2", "D1:3"]

    doc[0] = QA pair    → source_ids = ["D1:0", "D1:1"]
    doc[1] = QA pair    → source_ids = ["D1:2", "D1:3"]
    doc[2] = Summary    → source_ids = ["D1:0", "D1:1", "D1:2", "D1:3"]
    doc[3] = Personality → source_ids = ["D1:0", "D1:1", "D1:2", "D1:3"]

answer:
  search → top-k indices
  for idx in top_indices:
    Document(metadata={"source_ids": self._memory_doc_source_ids[idx], ...})

trace:
  retrieved_docs = [
    {doc_id: "memorybank:conv-1:2", metadata: {source_ids: ["D1:0","D1:1","D1:2","D1:3"], ...}}
  ]
```

### 与 mem0 source_ids 的对比

| 方面 | mem0 | memorybank |
|------|------|------------|
| 映射存储 | `_source_map: dict[memory_id, list[turn_id]]`（反查） | `_memory_doc_source_ids: list[list[turn_id]]`（索引平行） |
| 粒度 | batch 级（batch_size=2，多条 memory 共享同一组 turn_id） | QA pair 级（2 turn）/ session 级（全部 turn） |
| 精度 | 低——LLM extraction 可能丢掉某个 turn 的全部信息 | QA pair 高（原文保留）/ summary+personality 低（压缩） |
| 映射建立时机 | `memory.add()` 返回后捕获 memory_id | 构建 memory_docs 时同步收集 |

### Recall 计算方式

与 mem0 完全一致，eval 阶段 post-processing，详见 `scripts/eval_retrieval_recall.py`。trace 中 `retrieved_docs[i].metadata.source_ids` 即为每条检索结果覆盖的原始 id 列表。

**LoCoMo**：source_ids 直接是 `dia_id`，与 gold `supporting_doc_ids` 对齐。

**LongMemEval**：source_ids 是 `{session_id}:{turn_index}`，提取 session_id 后与 gold `answer_session_ids` 对齐。

### 评估 Retrieval Recall

```bash
.venv/bin/python scripts/eval_retrieval_recall.py \
    --benchmark locomo \
    --predictions /raid5/.../predictions/{run_id}.jsonl \
    --traces /raid5/.../traces/{run_id}.jsonl \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results
```

### 不需要改动的部分

- **dataloader**：`conversation_turns[i].turn_id` 已是 dia_id（LoCoMo）或 `{session_id}:{turn_index}`（LongMemEval）。
- **runner**：已序列化整个 `Document.metadata`，`source_ids` 会自动出现在 trace 中。
- **source_map 持久化**：不需要，内存中保持即可（与 mem0 一致）。

## 运行命令与实验结果

### LOCOMO

```bash
cd /home/lhz/code/LLM-KnowledgeArena

# 运行
.venv-mem0/bin/python scripts/run_memorybank_locomo.py \
    --config configs/experiments/memorybank_locomo.yaml \
    --llm-base-url http://localhost:8006/v1 \
    --memory-llm-base-url http://localhost:8006/v1

# 评估（非简化）
RID=memorybank__locomo__qwen2.5-7b-instruct__seed42__top10__20260610-0340
CUDA_VISIBLE_DEVICES=0 bash scripts/eval_memory_predictions.sh \
    --benchmark locomo \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/$RID.jsonl \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --semantic-model /raid5/zhiyangli/model/Qwen3-Embedding-0.6B

# 评估（LLM 简化，附加 simplified 指标到同一报告）
CUDA_VISIBLE_DEVICES=0 bash scripts/eval_memory_predictions.sh \
    --benchmark locomo \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/$RID.jsonl \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --semantic-model /raid5/zhiyangli/model/Qwen3-Embedding-0.6B \
    --simplify \
    --simplify-base-url http://localhost:8006/v1 \
    --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

| 指标 | MemoryBank (raw) | MemoryBank (simplified) | Mem0 (raw) | Mem0 (simplified) |
|---|---|---|---|---|
| EM | 0.133 | 0.145 | 0.116 | 0.122 |
| F1 | 0.334 | 0.333 | 0.313 | 0.311 |
| METEOR | 0.252 | 0.244 | 0.234 | 0.229 |
| BERTScore F1 | 0.450 | 0.436 | 0.426 | 0.417 |
| Cosine Sim | 0.721 | 0.724 | 0.706 | 0.707 |
| n | 1,540 | 1,540 | 1,540 | 1,540 |

### LongMemEval (sample100)

```bash
cd /home/lhz/code/LLM-KnowledgeArena

# 运行
.venv-mem0/bin/python scripts/run_memorybank_longmemeval.py \
    --config configs/experiments/memorybank_longmemeval_sample100.yaml \
    --llm-base-url http://localhost:8007/v1 \
    --memory-llm-base-url http://localhost:8007/v1

# 评估
RID=memorybank__longmemeval-sample100__qwen2.5-7b-instruct__seed42__top10__20260610-0343
CUDA_VISIBLE_DEVICES=0 bash scripts/eval_memory_predictions.sh \
    --benchmark longmemeval \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/$RID.jsonl \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --semantic-model /raid5/zhiyangli/model/Qwen3-Embedding-0.6B \
    --simplify \
    --simplify-base-url http://localhost:8007/v1 \
    --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

| 指标 | MemoryBank (raw) | MemoryBank (simplified) | Mem0 (raw) | Mem0 (simplified) |
|---|---|---|---|---|
| EM | 0.280 | 0.300 | 0.250 | 0.240 |
| F1 | 0.438 | 0.440 | 0.382 | 0.381 |
| METEOR | 0.339 | 0.327 | 0.267 | 0.263 |
| BERTScore F1 | 0.619 | 0.618 | 0.545 | 0.546 |
| Cosine Sim | 0.796 | 0.798 | 0.755 | 0.758 |
| n | 100 | 100 | 100 | 100 |

| 指标 | MemoryBank (raw) | MemoryBank (simplified) | Mem0 (raw) | Mem0 (simplified) |
|---|---|---|---|---|
| EM | — | — | — | — |
| F1 | — | — | — | — |
| METEOR | — | — | — | — |
| BERTScore F1 | — | — | — | — |
| Cosine Sim | — | — | — | — |
| n | 500 | 500 | — | — |

## LongMemEval 全量运行可行性

2026-06-10 smoke test（`--n-samples 2`，端口 8006）：

```
2 samples, 平均 49 sessions/sample
wall_clock: 727s (12 min)
  - prepare_sample: ~380s  (106 次 LLM 调用: summary + personality per session)
  - answer: ~0.5s per QA
  - memory search: <1s
```

推算全量：

| 规模 | samples | 预估 |
|---|---|---|
| sample100 (已有) | 100 (3-6 sessions) | ~15 min |
| 全量 | 500 (~47 sessions) | ~50 h |

瓶颈为 per-session summarization LLM 调用（~3.7s/次，无法并行）。全量 500 × 94 ≈ 47,000 次调用。

## Llama 3 70B-Instruct LOCOMO（正式运行）

```bash
CUDA_VISIBLE_DEVICES='' PYTHONUNBUFFERED=1 .venv-mem0/bin/python scripts/run_memorybank_locomo.py --config configs/experiments/memorybank_locomo_llama3_70b_instruct.yaml
```

## Llama 3 70B-Instruct MAB-LME（正式运行）

```bash
CUDA_VISIBLE_DEVICES='' PYTHONUNBUFFERED=1 .venv-mem0/bin/python scripts/run_memorybank_longmemeval.py --config configs/experiments/memorybank_mab_lme_llama3_70b_instruct.yaml
```
## Llama 3 70B-Instruct 结果评估

对任一 70B LOCOMO 或 MAB-LME run，填写实际的 `RID` 与 `BENCHMARK`（`locomo` 或 `mab_lme`）后运行：

```bash
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; RID=<run_id>; BENCHMARK=<locomo|mab_lme>; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' bash scripts/eval_memory_predictions.sh --benchmark "$BENCHMARK" --predictions "$R/predictions/$RID.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8009/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

### 2026-08-10：已选 70B run 的 simplified 重评估

LoCoMo（C1--C4）RID：`memorybank__locomo__meta-llama-3-70b-instruct__seed42__top10__20260731-0126`；MAB-LME RID：`memorybank__mab_lme__meta-llama-3-70b-instruct__seed42__top10__20260804-2323`。用 8009 Qwen2.5-7B-Instruct 的 `--simplify` 重新评估；仅 LoCoMo 加 `--categories 1,2,3,4`。

## 2026-08-14：Qwen2.5-14B 刷新（MAB-LME + LoCoMo）

本轮 answer / memory LLM 为 Qwen2.5-14B-Instruct @ `8006`，embedding 固定 GPU 0；LoCoMo prediction 已仅含 C1--C4。

```bash
CUDA_VISIBLE_DEVICES=0 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 .venv-mem0/bin/python scripts/run_memorybank_longmemeval.py --config configs/experiments/memorybank_mab_lme_14b.yaml
CUDA_VISIBLE_DEVICES=0 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 .venv-mem0/bin/python scripts/run_memorybank_locomo.py --config configs/experiments/memorybank_locomo_14b.yaml
```

正式 RID：MAB-LME `memorybank__mab_lme__qwen2.5-14b-instruct__seed42__top10__20260814-1026`；LoCoMo `memorybank__locomo__qwen2.5-14b-instruct__seed42__top10__20260814-1149`。

```bash
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 bash scripts/eval_memory_predictions.sh --benchmark mab_lme --predictions "$R/predictions/memorybank__mab_lme__qwen2.5-14b-instruct__seed42__top10__20260814-1026.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8009/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 bash scripts/eval_memory_predictions.sh --benchmark locomo --predictions "$R/predictions/memorybank__locomo__qwen2.5-14b-instruct__seed42__top10__20260814-1149.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8009/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

## 2026-09-14：MSRS-Story 长答案重跑（Qwen2.5-7B，8009）

MSRS-Story 使用数据集级 `msrs_story_long_form` profile：最终回答不再要求
1--5 个词，`answer_max_tokens=1024`。MemoryBank 的 answer LLM 和内部文档
summary LLM 都显式覆盖到 `8009`，避免落回方法默认的 `8000`。使用 260 个
test samples、共享 1,138 篇文档，单独运行于 tmux session
`memorybank-msrs-story-8009`：

```bash
cd /home/lhz/code/LLM-KnowledgeArena && \
export CUDA_VISIBLE_DEVICES=7 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 && \
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results && \
.venv-mem0/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/memorybank_docqa_msrs_story.yaml \
  --n-samples 260 --scope shared --output-dir "$R" \
  --run-id memorybank_docqa__msrs_story__qwen25-7b__longform__8009__20260914 \
  --llm-base-url http://localhost:8009/v1 \
  --memory-llm-base-url http://localhost:8009/v1 2>&1 | \
  tee /tmp/memorybank-msrs-story-8009.log
```
