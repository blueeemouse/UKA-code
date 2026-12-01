# Memory Benchmark 实现规划

本文档记录在本框架中接入 LOCOMO 与 LongMemEval，并在其上运行 Memory 类方法和 RAG 类方法的实现计划。

## 背景

当前框架的 README 约定：所有方法最终通过统一的 `RAGMethod` 风格接口接入，上层 pipeline 只关心方法是否能完成索引/记忆构建、加载和回答问题。

Memory benchmark 与普通 RAG benchmark 的任务形式不同，但仍应复用统一 runner、统一配置系统、统一结果输出目录和统一 trace 结构。区别应体现在数据 schema 的可选字段、benchmark-specific metadata、方法 adapter 以及 metrics 上。

## 接口原则

Memory 方法和 RAG 方法都应接入同一套实验 runner，但不要求它们内部逻辑相同。

统一入口用于保证实验可比：

```text
prepare data -> build index / build memory -> load -> answer -> score -> report
```

对不同方法，`build_index` 的含义不同：

| 方法类型 | build_index / ingest 的含义 |
| --- | --- |
| Dense/BM25 RAG | 将历史对话切 chunk 后建立检索索引 |
| Long Context | 可为空，运行时直接拼接历史上下文 |
| Mem0/Zep/MemoryBank | 将历史对话写入 memory store |
| MemGPT/Letta | 初始化 agent memory，并写入历史对话 |

如果后续发现 `build_index` 名称对 memory 方法过于别扭，可以在基类中增加可选 `ingest()` 方法。但第一阶段建议复用 `build_index`，减少 pipeline 分支。

## 数据加载目标

LOCOMO 和 LongMemEval 的 dataloader 不应只输出普通 QA 样本，而应保留 memory benchmark 需要的信息。

目标是把原始数据统一成内部 `Sample`（`ragbench.core.types.Sample`），使方法不直接依赖原始 JSON 格式。不新增第二套 Sample 类（如 MemorySample / ConversationSample），而是在现有 `Sample` 上增加可选字段，以兼容 main 分支已有 RAG 方法。

### 数据类设计（方案 C）

复用 main 分支 `core.types.Sample`，增加以下可选字段：

```python
sample_id: str | None = None
qa_items: list[dict[str, Any]] = field(default_factory=list)
conversation_turns: list[dict[str, Any]] = field(default_factory=list)
```

对于 memory benchmark，一个 `Sample` 代表一个 conversation/memory unit：

- `sample_id`：conversation 标识，用于 memory/index namespace 隔离
- `qa_items`：该 conversation 下的一批 QA（qid, question, answers, category, supporting_doc_ids, metadata）
- `conversation_turns`：原始 turn/message 列表，给 memory 方法 ingest 使用
- `context_docs`：conversation turns 转成的 Document 列表，给 RAG 方法 chunk/index 使用

对于普通 QA benchmark，这些字段为空，不影响已有 RAG 方法。

### 不做独立预处理

第一阶段 LOCOMO/LongMemEval loader 直接读取 raw JSON，不生成 processed JSONL。参考 Memory-in-the-LLM-Era 中 Memos/Mem0/Zep/MemoryBank 的做法，它们都是直接 `json.load` 或 `pd.read_json` 读取 raw LOCOMO。

如果后续出现以下情况再考虑加 prepare_data 步骤：
- raw 数据很大，loader 解析很慢
- 需要冻结某个 processed 版本用于论文复现
- 需要做昂贵预处理（chunking、embedding、OCR）

### qa_items 结构约定

每个 qa_items 中的 dict 至少包含：

```text
qid
question
answers
category / question_type
supporting_doc_ids
metadata
```

### conversation_turns 结构约定

每个 conversation_turns 中的 dict 至少包含：

```text
turn_id
content
speaker
session_id
timestamp
metadata
```

其中 `conversation_history` 是所有方法共同使用的历史来源：

| 方法 | 如何使用 conversation_history |
| --- | --- |
| RAG baseline | 切分为 chunks 并检索 |
| Long Context baseline | 直接拼接或按 token budget 截断 |
| Memory 方法 | 写入 memory store 后按 question 检索 |

## LOCOMO 数据格式观察

参考 `/home/lhz/code/Memory-in-the-LLM-Era/code/Dataset/LOCOMO/locomodemo.json`。

LOCOMO 原始 demo 是 list，每个元素对应一个对话样本：

```text
sample_id
qa[]
conversation
event_summary
observation
session_summary
```

`qa[]` 中每个问题包含：

```text
question
answer
evidence
category
```

`conversation` 中包含：

```text
speaker_a
speaker_b
session_1_date_time
session_1[]
session_2_date_time
session_2[]
...
```

每个 turn 可能包含：

```text
speaker
dia_id
text
img_url / blip_caption / query 等多模态相关字段
```

第一阶段建议只使用文本 `text`，但将 `img_url`、`blip_caption`、`query` 保存在 turn metadata 中，避免丢信息。

## LongMemEval 数据格式观察

参考 `/home/lhz/code/Memory-in-the-LLM-Era/code/Dataset/LONGMEMEVAL/longmemeval_demo.json`。

LongMemEval 原始 demo 是 list，每条记录包含：

```text
question_id
question_type
question
answer
question_date
haystack_dates[]
haystack_session_ids[]
haystack_sessions[]
answer_session_ids[]
```

`haystack_sessions` 是多 session 对话列表，每个 session 是若干 turn：

```text
role
content
```

`Memory-in-the-LLM-Era` 中提供的 `transform.py` 会将 LongMemEval 转成 LOCOMO-aligned schema，即：

```text
sample_id
qa[]
conversation
```

本框架不需要在一个 loader 中同时兼容多种输入格式。每个 dataset 有自己的 loader，但所有 loader 输出同一内部 `Sample`。

第一阶段 LOCOMO/LongMemEval loader 直接读取 raw JSON，不生成 processed JSONL。参考 Memory-in-the-LLM-Era 中 Memos/Mem0/Zep/MemoryBank 的做法，它们都是直接读取 raw LOCOMO JSON。如果后续出现以下情况再考虑加 prepare_data 步骤：raw 数据很大 loader 解析很慢、需要冻结 processed 版本用于论文复现、需要做昂贵预处理。

| 输入格式 | 处理方式 |
| --- | --- |
| LOCOMO | `locomo.py` loader 直接读取 raw JSON，返回 `list[Sample]` |
| LongMemEval | `longmemeval.py` loader 直接读取 raw JSON，返回 `list[Sample]` |

## 数据类设计（已确定：方案 C）

不新增第二套 Sample 类（如 MemorySample / ConversationSample），而是在现有 `Sample` 上增加可选字段。这样：
- 符合 README 的"统一 Sample 类"约定
- 兼容 main 分支已有 RAG 方法（它们只看 `context_docs`）
- 不引入平行数据类，减少 merge 冲突

### 扩展后的 Sample

在 main 分支现有 `Sample` 基础上增加可选字段：

```python
@dataclass
class Sample:
    # --- 原有字段（保持兼容）---
    qid: str
    question: str
    answers: list[str]
    supporting_doc_ids: list[str] = field(default_factory=list)
    context_docs: list[Document] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    # --- 新增 memory benchmark 可选字段 ---
    sample_id: str | None = None
    qa_items: list[dict[str, Any]] = field(default_factory=list)
    conversation_turns: list[dict[str, Any]] = field(default_factory=list)
```

### 语义说明

对于 memory benchmark：
- 一个 `Sample` = 一个 conversation / user history
- `sample_id`：conversation 标识，用于 memory/index namespace 隔离
- `qa_items`：该 conversation 下的一批 QA
- `conversation_turns`：原始 turn/message 列表，给 memory 方法 ingest 使用
- `context_docs`：conversation turns 转成的 Document 列表，给 RAG 方法 chunk/index 使用

对于普通 QA benchmark：
- 一个 `Sample` = 一个 QA
- `qa_items` 和 `conversation_turns` 为空，不影响已有 RAG 方法

### qa_items 结构约定

```python
{
    "qid": str,
    "question": str,
    "answers": list[str],
    "category": int | str,
    "supporting_doc_ids": list[str],
    "metadata": dict,
}
```

### conversation_turns 结构约定

```python
{
    "turn_id": str,
    "content": str,
    "speaker": str,
    "session_id": str,
    "timestamp": str,
    "metadata": dict,
}
```

### 检索范围隔离

LOCOMO 的检索范围应按 `sample_id` 隔离。RAG baseline 在 memory bench 上运行时，`prepare_sample` 对当前 conversation 的 `context_docs` 建 mini-index，回答该 conversation 下多个 QA 时只在该 mini-index 内检索。

是否需要全局索引 + sample_id metadata filter，后续需要和合作者 review 后确定。第一阶段优先接入 LOCOMO 数据和复现一个 Memory 方法，先确认 memory benchmark pipeline 与结果格式。

## 评估指标与运行时记录

当前框架 README 规划的指标包括：

```text
EM / F1
Recall@k / MRR / NDCG
LLM-as-Judge
token / latency / cost
LOCOMO J-score
LongMemEval metrics
```

参考 `Memory-in-the-LLM-Era/code/eval.py`，现有 memory 评估还使用：

```text
F1
METEOR
ROUGE-1/2/L
BLEU-1/2/3/4
semantic similarity
BERTScore F1
category-wise average
context_tokens for LongMemEval
```

评估相关信息分两类：运行时必须记录的信息，以及可后处理计算的性能指标。

运行时必须记录的信息包括：

```text
latency
token usage
cost
retrieved docs / retrieved memories
memory write time
memory read time
index / memory store path
method config snapshot
model config snapshot
```

这些信息如果运行时不记录，事后通常无法可靠恢复。

性能指标可以后处理计算，因为 predictions 中会保存原始回答、gold answer、question、metadata 和 retrieved evidence。包括：

```text
EM / F1
ROUGE / BLEU / METEOR
BERTScore
semantic similarity
LLM-as-Judge
category-wise averages
```

本框架中建议将指标分成四类：

| 类别 | 指标 | 目的 |
| --- | --- | --- |
| 答案质量 | EM, F1, ROUGE, BLEU, METEOR, BERTScore, semantic similarity, LLM judge | 判断回答是否正确 |
| 记忆能力 | category/question_type 分组得分，evidence hit rate，memory retrieval recall | 判断哪类记忆能力强/弱 |
| 检索质量 | recall@k, MRR, NDCG, retrieved evidence hit | 判断是否找到了证据 |
| 系统指标 | latency, token usage, cost, memory write time, memory read time, index size | 做系统分析和成本分析 |

第一阶段运行时至少保存：

```text
raw response
gold answer
retrieved docs / memories
latency
token usage
cost
category / question_type
evidence ids
```

第一阶段后处理至少实现：

```text
F1
ROUGE-L
semantic similarity
BERTScore F1
category-wise average
latency / token / cost trace
```

之后再补：

```text
LLM-as-Judge
evidence hit rate
LOCOMO J-score
LongMemEval task-specific metrics
```

### 当前评估入口

Memory benchmark 的 deterministic NLP 评估入口是：

```text
scripts/eval_memory_predictions.sh
scripts/eval_memory_predictions.py
```

默认评估指标对齐 `Memory-in-the-LLM-Era/code/eval.py` 和独立 `MemOS/evaluation/scripts/{locomo,longmemeval}`：

```text
lexical: exact_match, F1, METEOR, ROUGE-1/2/L, BLEU-1/2/3/4
semantic: Qwen3 embedding cosine similarity, BERTScore F1
LLM judge: 不在该脚本中运行，后续单独入口
```

Wrapper 脚本会设置默认资源路径：

```text
CUDA_VISIBLE_DEVICES=1
NLTK_DATA=/raid5/zhiyangli/LLM-KnowledgeArena-Results/resources/nltk_data
HF_HOME=/raid5/zhiyangli/model/huggingface-cache
HF_HUB_CACHE=/raid5/zhiyangli/model/huggingface-cache/hub
TRANSFORMERS_CACHE=/raid5/zhiyangli/model/huggingface-cache/transformers
```

评估当前 Mem0 LOCOMO run：

```bash
scripts/eval_memory_predictions.sh \
  --benchmark locomo \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/{run_id}.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results
```

如果 GPU 1 不空闲，可在命令前覆盖：

```bash
CUDA_VISIBLE_DEVICES=2 scripts/eval_memory_predictions.sh ...
```

输出文件：

```text
reports/{run_id}.memory_eval.json
reports/{run_id}.memory_eval.md
```

`memory_eval.json` 需要记录 eval invocation、环境变量、semantic model、BERTScore 设置和 git 状态，便于和生成阶段的 `logs/{run_id}.config.json` 对齐追溯。

## 需要新增的文件

### 数据 loader

```text
src/ragbench/data/loaders/locomo.py
src/ragbench/data/loaders/longmemeval.py（后续）
```

原因：两个 benchmark 原始格式不同，不能让每个 method 自己解析数据。loader 负责把原始 JSON 转成统一 `Sample` 列表。每个 dataset 使用自己的 loader，但所有 loader 输出同一 `Sample` 类型。

不需要独立 `schema.py`，数据类直接放在 `src/ragbench/core/types.py`。

### Pipeline

```text
src/ragbench/pipelines/run_memory_benchmark.py
```

原因：memory benchmark 的任务粒度是 conversation-level（prepare 一次，answer 多个 QA），与现有 `run_method.py` 的 sample-level QA runner 不同。这个 runner 不是 memory method 专用，而是 memory benchmark task-shape 的 runner，可以同时跑 RAG baseline 和 memory methods。

### 方法 adapter

```text
src/ragbench/methods/memory/mem0.py
```

原因：第一个接入的 memory 方法。实现 `RAGMethod` 接口（`prepare_sample` + `answer`），内部调用 mem0 SDK。

### 第三方源码

```text
third_party/mem0（git submodule）
```

原因：mem0 官方仓库 https://github.com/mem0ai/mem0 ，按框架 README 约定以 submodule 形式引入。wrapper 从 `third_party/mem0` import。

### 数据配置

```text
configs/datasets/locomo.yaml
```

原因：记录数据路径、split、抽样数量等。

### 方法配置

```text
configs/methods/mem0.yaml
```

原因：记录 mem0 的 LLM/embedder/vector store 配置。

## 配置模板现状

main 分支已有：

```text
configs/datasets/hotpotqa.yaml
configs/methods/naive_rag.yaml
configs/models/qwen25-7b-vllm.yaml
configs/models/all-minilm-l6-v2.yaml
configs/experiments/naive_rag_hotpotqa.yaml
```

memory benchmark 需要新增：

```text
configs/datasets/locomo.yaml
configs/methods/mem0.yaml
```

## 第一阶段推荐实现顺序

1. 扩展 `core.types.Sample`，增加 `sample_id`、`qa_items`、`conversation_turns` 可选字段。
2. 实现 LOCOMO loader（直接读 raw JSON，返回 `list[Sample]`）。
3. 实现 `run_memory_benchmark.py`（conversation-level runner）。
4. 将 mem0 添加为 `third_party/mem0` submodule。
5. 实现 `methods/memory/mem0.py` wrapper（`prepare_sample` = ingest，`answer` = search + generate）。
6. 用 LOCOMO demo 端到端跑通 mem0。
7. 用现有 NaiveRAG 通过 `run_memory_benchmark` 跑 LOCOMO 作为 RAG baseline。
8. 补充评测指标（F1、ROUGE-L、category-wise）。
9. 后续接入 LongMemEval loader 和更多 memory 方法。

## mem0 集成细节

Mem0 是第一个接入的 memory 方法。方法复现细节、prompt 策略、speaker 双视角、`infer` 行为、FAISS runtime、token usage 缺口和最小验收标准记录在：

```text
docs/method_notes/mem0.md
```

在 benchmark plan 中只保留接口映射层面的约定：

```text
prepare_sample(sample):
    sample_id = sample.sample_id or sample.qid
    speaker_a = sample.metadata["speaker_a"]
    speaker_b = sample.metadata["speaker_b"]
    speaker_a_user_id = f"{sample_id}::speaker_a"
    speaker_b_user_id = f"{sample_id}::speaker_b"
    build speaker_a_messages / speaker_b_messages from sample.conversation_turns
    batch memory.add(messages=batch, user_id=speaker_a_user_id, metadata=..., infer=config.infer)
    batch memory.add(messages=batch, user_id=speaker_b_user_id, metadata=..., infer=config.infer)

answer(query):
    sample_id / speaker_a / speaker_b from query.metadata
    search A memories with filters={"user_id": speaker_a_user_id}
    search B memories with filters={"user_id": speaker_b_user_id}
    convert search results to Document list
    build LOCOMO answer prompt（后续应统一为 benchmark-level shared prompt）
    response = answer_llm.complete(prompt)
    return Answer(text=response_text), Trace(...)
```

## 公平性约定

Memory 类方法和 RAG 类方法在同一 benchmark 上比较时，应固定：

```text
LLM
embedding model
temperature
max output tokens
top_k
chunk size / overlap
history 使用范围
是否允许测试时更新 memory
是否按 user/session 隔离 memory
是否计入 memory write 成本
```

默认第一版约定：

```text
先写入历史，再回答问题
评测过程中不使用 ground truth 更新 memory
每个 sample/user/session 隔离 memory
Memory 写入成本和读取成本都计入系统指标
```
