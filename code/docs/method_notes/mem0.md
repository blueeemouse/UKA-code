# Mem0 方法复现笔记

## MAB LME（7B 正式运行）

```bash
.venv-mem0/bin/python scripts/run_mem0_longmemeval.py \
    --config configs/experiments/mem0_mab_lme.yaml
```

端口：8004。结果输出到 `/raid5/zhiyangli/LLM-KnowledgeArena-Results`，不手动指定 `run_id`。

### MAB-LME 评测

```bash
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
bash scripts/eval_memory_predictions.sh --benchmark mab_lme --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/mem0__mab_lme__qwen2.5-7b-instruct__seed42__top10__20260728-1041.jsonl --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results --simplify --simplify-base-url http://localhost:8008/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

本文记录 Mem0 在本框架中的接入方案、参考实现差异、实现边界和待验证点。Benchmark 数据 schema、runner 与评估指标的通用设计见 `docs/benchmark_notes/memory_benchmarks_plan.md`。

## 接入边界

Mem0 以 git submodule 形式放在：

```text
third_party/mem0
```

第一版主要通过本框架 adapter 接入：

```text
src/ragbench/methods/memory/mem0.py
```

adapter 负责把本框架的 `Sample` / `Query` / `Answer` / `Trace` 映射到 mem0 SDK 的 `Memory.add`、`Memory.search` 和 `memory.llm.generate_response`。

只有当 token usage、成本或运行时细粒度统计无法通过 wrapper/callback 获得时，才维护 submodule patch。

当前维护了一个最小 submodule patch，用于兼容本地 LLM 在 Mem0 v3 additive extraction 中偶尔返回 `{"memory": ["..."]}` 的情况。patch 记录在：

```text
patches/third_party/mem0-normalize-extracted-memories.patch
```

实际改动位于：

```text
third_party/mem0/mem0/memory/main.py
```

该 patch 不修改 Mem0 的默认 extraction prompt，也不覆盖 Mem0 内部 extraction/update 的 `max_tokens`；只在 JSON 解析后把字符串 memory item 归一化为 `{"text": "..."}`，避免新版 Mem0 在 `str.get("text")` 处崩溃。

## 与框架方法风格对齐

main 分支已有 `NaiveRAG`、`RerankRAG`、`SubQueryRAG` 的共同模式是：

```text
dataclass Config
class Method(RAGMethod)
prepare_sample(sample)
answer(query) -> tuple[Answer, Trace]
Trace 保存 retrieved_docs / prompt / raw_completion / token_usage / latency_ms / extra
```

Mem0 adapter 也使用同一结构：

```text
Mem0Config
Mem0MemoryMethod(RAGMethod)
```

`requires_corpus_index = False`，因为 memory benchmark runner 会对每个 conversation-level `Sample` 调一次 `prepare_sample`，然后回答该 conversation 下多个 QA。

## Prompt 策略

main 分支当前方法把方法配置和 LLM 配置拆开：方法类接收外部注入的 `LLMClient`，方法 config 只保存方法自身参数。Prompt 方面，当前实现没有在框架层强制所有方法共用同一个 prompt，但从公平比较角度看，同一 benchmark 上不同方法的最终 answer prompt 最好逐步统一。

现状是：

```text
NaiveRAG / RerankRAG 使用同一普通 QA answer prompt
SubQueryRAG 使用自己的 decomposition prompt，并复用普通 QA answer prompt
```

这说明当前框架要求的是输出与 trace 对齐，尚未抽象出 benchmark-level shared answer prompt。后续应为 LOCOMO / LongMemEval 选择一个足够好的统一 answer prompt，使不同方法的最终回答阶段尽量可比。

Mem0 第一版内置的 `DEFAULT_ANSWER_PROMPT` 是临时默认，参考 LOCOMO/Mem0 评估 prompt。它应允许通过 `Mem0Config.prompt_template` 覆盖；一旦框架有 benchmark-level shared prompt，应优先由 runner/config 注入统一 prompt。Mem0 内部 memory extraction/update 这类方法专属 LLM 调用仍使用 Mem0 自己的 prompt。

LOCOMO/Mem0 参考 prompt 强调：

```text
两位 speaker
timestamp
相对时间换算
短答案
不要混淆 memory 中提到的人名和真实用户
```

参考位置：

```text
/home/lhz/code/Memory-in-the-LLM-Era/code/Method/mem0/main.py
/home/lhz/code/all_mem/MemOS/evaluation/scripts/locomo/prompts.py
third_party/mem0/mem0/configs/prompts.py
```

注意：`third_party/mem0/mem0/configs/prompts.py` 中的 prompt 主要用于 memory extraction/update。最终 answer prompt 由本框架 adapter/config 提供，并记录到 `Trace.prompt`。

## 两套 speaker 视角

LOCOMO 是双人对话，而 Mem0 的核心隔离单位是 `user_id`。Mem0 的 memory extraction prompt 默认倾向于从 `user` messages 中抽取该用户的个人记忆。因此同一段对话需要构造成两个视角：

```text
speaker_a 视角：
    speaker_a 的 turn -> role=user
    speaker_b 的 turn -> role=assistant

speaker_b 视角：
    speaker_b 的 turn -> role=user
    speaker_a 的 turn -> role=assistant
```

这不是本框架新增假设，而是参考实现的一致做法：

```text
third_party/mem0/evaluation/src/memzero/add.py
    speaker_a_user_id = f"{speaker_a}_{idx}"
    speaker_b_user_id = f"{speaker_b}_{idx}"
    messages / messages_reverse 分别写入两个 user_id

/home/lhz/code/all_mem/MemOS/evaluation/scripts/locomo/locomo_ingestion.py
    speaker_a_messages / speaker_b_messages 分别写入 speaker_a_user_id / speaker_b_user_id

/home/lhz/code/Memory-in-the-LLM-Era/code/Method/mem0/main.py
    build_session_messages 返回 speaker_a_messages / speaker_b_messages

/home/lhz/code/Memory-in-the-LLM-Era/code/Method/memos/locomo_ingestion.py
    messages / messages_reverse 分别写入 conv_id_speaker_a / conv_id_speaker_b
```

回答问题时也分别 search 两个 `user_id`，再把两边 memories 一起放入 answer prompt。

## user_id namespace

参考实现中的规则包括：

```text
third_party/mem0/evaluation: f"{speaker}_{idx}"
MemOS eval: f"locomo_exp_user_{conv_idx}_speaker_a_{version}"
Memory-in-the-LLM-Era Mem0: f"{speaker}_{sample_id}"
Memory-in-the-LLM-Era Memos: f"locomo_exp_user_{idx}_speaker_a" / f"locomo_exp_user_{idx}_speaker_b"
```

本框架建议采用 sample-first 且 speaker-role-stable 的规则：

```text
speaker_a_user_id = f"{sample_id}::speaker_a"
speaker_b_user_id = f"{sample_id}::speaker_b"
```

原因：

```text
sample_id 在前，方便按 conversation 定位 runtime 数据
speaker_a/speaker_b 是稳定角色，不受真实 speaker 名中的空格、重名、特殊字符影响
真实 speaker 名仍保存到 metadata 和 prompt 中
```

## Mem0 写入与 infer

`Memory.add(..., infer=True)` 是 Mem0 的 memory 写入行为参数，不是评估指标参数。它决定写入 memory store 时是否调用 LLM 抽取、去重、更新 memory。

当前 submodule 中 `Memory.add` 的逻辑：

```text
infer=False:
    每条 message 直接作为 memory 写入 vector store

infer=True:
    先检索已有 memories
    调用 LLM extraction prompt 生成结构化 memory
    对 memory 做 hash dedup
    写入 vector store 和 history db
    尝试做 entity linking
```

Memory-in-the-LLM-Era 的 Mem0 实现明确使用：

```python
memory.add(
    messages=batch,
    user_id=user_id,
    metadata={"timestamp": timestamp, "speaker": speaker},
    infer=True,
)
```

因此本框架第一版默认 `infer=True`，以贴近 Mem0 原始方法。后续可以通过 config 改成 `infer=False` 做 ablation 或低成本 smoke。

## LLM 使用方式

Mem0 的 `Memory.from_config` 接收一个 `llm` 配置。当前 submodule 中 `memory.llm` 会用于：

```text
memory.add(..., infer=True) 时的 memory extraction/update
```

Memory-in-the-LLM-Era 的 Mem0 是另一种做法：`create_memory_runtime` 只构造一个 `Memory.from_config(...)`，后续 `memory.add(..., infer=True)` 和 `memory.llm.generate_response(...)` 都走同一个 runtime 的 LLM 配置。

本框架第一版选择与 main 分支方法风格对齐：最终 answer LLM 通过 `answer_llm: LLMClient` 外部注入；`Mem0Config` 中的 `memory_llm_*` 只配置 Mem0 内部 memory extraction/update runtime。这样最终答案的 token/latency 可以复用框架 `LocalVLLMClient` 的统计方式。

实验配置优先写在 YAML 中，dataclass 默认值只作为没有配置文件或字段缺省时的兜底。第一版配置模板：

```text
configs/methods/mem0.yaml
configs/models/qwen25-7b-instruct-vllm.yaml
configs/models/all-minilm-l6-v2.yaml
```

当前分支尚未实现通用 YAML registry loader；main 分支现有脚本也是通过 argparse 手动实例化 `LocalVLLMClient` / `DenseRetriever` / method。后续接入统一 runner 时，应按 README 约定从这些 YAML 构造方法和模型对象。

## Vector Store 与索引

Mem0 不是“不用索引”。它内部使用 vector store 保存 memory 并检索。当前 submodule 支持多种 vector store，`third_party/mem0/mem0/vector_stores/configs.py` 中包含 `faiss` provider。

Memory-in-the-LLM-Era 的 Mem0 实现使用 FAISS：

```text
from mem0.vector_stores.faiss import FAISS
FAISS(collection_name=method_name, path=faiss_path, embedding_model_dims=embedding_dim)
Memory.from_config({"vector_store": {"provider": "faiss", ...}})
```

本框架第一版也默认使用 FAISS，减少外部服务依赖：

```text
vector_store.provider = "faiss"
vector_store.config.path = <memory_dir>/faiss
history_db_path = <memory_dir>/history.db
```

`memory_dir` 由 runner 按 `output_dir` 和 `run_id` 自动派生，例如：

```text
/raid5/zhiyangli/LLM-KnowledgeArena-Results/runtime/mem0/<run_id>
```

不要手动写入 experiment YAML，也不要放入仓库。

### Memory Runtime 生命周期（per-sample 隔离）

对齐 Memory-in-the-LLM-Era 的做法，每个 sample 使用独立的 `Memory` 运行时，用完即弃：

```text
__init__:       self.memory = None
prepare_sample: _close_memory_runtime()   # 释放上一个 sample 的 FAISS 索引
                self.memory = _create_memory_runtime(config)  # 新建空 FAISS
                ingest...
answer:         self.memory.search(...)   # 在当前 sample 的索引中检索
```

**为什么不能共享一个 `Memory` runtime：**

FAISS 的 `search()` 是先在整个索引上做 ANN 搜索取 `fetch_k=top_k*2` 个结果，再用 `user_id` 做**后过滤**。如果索引跨 sample 累积，第 N 个 sample 的相关向量会被前 N-1 个 sample 的海量向量淹没在 ANN 搜索阶段，导致 recall 下降。

> memory-in 参考：`create_memory_runtime()` 在每 sample 循环内调用，`finally` 中 `close_memory_runtime()` 释放。

### Embedding provider

Mem0 submodule 已经支持本地 embedding，不需要为了本地模型大改源码。`mem0.embeddings.huggingface.HuggingFaceEmbedding` 在未设置 `huggingface_base_url` 时会直接调用：

```python
SentenceTransformer(self.config.model)
```

因此第一版默认使用本地 SentenceTransformer 模型，并与 main 分支 smoke 配置保持一致：

```text
memory_embedding_provider = "huggingface"
memory_embedding_model = "/raid5/zhiyangli/model/all-MiniLM-L6-v2"
memory_embedding_dim = 384
memory_embedding_base_url = null
```

优先选择本地 embedding 的原因是：

```text
与 main 分支 DenseRetriever 的本地模型口径更接近
少一个 embedding 服务进程依赖
不需要修改 Mem0 源码
暂不保留 embedding API/base_url 配置，避免第一版过度设计
```

## Search API 与返回结构

当前 submodule 的 OSS `Memory.search` 签名是：

```python
memory.search(
    query=question,
    filters={"user_id": user_id},
    top_k=retrieve_k,
)
```

不是旧版或 hosted client 常见的 `user_id=...` / `limit=...` 形式。

返回值是：

```python
{"results": [memory_item, ...]}
```

每个 memory item 至少可用于构造 `Document` 的字段：

```text
id
memory
score
hash
created_at
updated_at
metadata
```

映射规则：

```text
Document.doc_id <- id
Document.text <- memory
Document.score <- score
Document.metadata <- metadata + user_id + source=mem0
```

## 时间、Token 与成本指标

最终不同方法的输出指标必须对齐，尤其是：

```text
answer latency
memory write latency
memory search latency
LLM generation latency
prompt tokens
completion tokens
total tokens
estimated cost
retrieved memory count
```

第一版先实现最可靠、最容易与 main 分支对齐的统计口径。

### Trace 字段说明

Mem0 的 trace 使用框架通用 `Trace` 字段，但由于 memory 方法存在 ingestion/search 两个阶段，`extra` 中会保存更多方法专属信息。

顶层字段含义：

```text
sample_id: LOCOMO conversation-level sample id，例如 conv-26
qid: 当前 QA id
retrieved_docs: Mem0 search 返回的 memories，已映射为 Document
reasoning_steps: 预留给多步推理方法；当前 Mem0 为空列表
tool_calls: 预留给工具调用方法；当前 Mem0 为空列表
prompt: 最终 answer LLM 收到的完整 prompt
raw_completion: 最终 answer LLM 原始输出
token_usage: 最终 answer LLM 的 token usage，不包含 prepare/ingestion
latency_ms: 当前 query 的 search + answer 总耗时，不包含 prepare_sample
extra: Mem0 专属 search、prepare 和 namespace 信息
```

`retrieved_docs` 中每条 memory 的字段含义：

```text
doc_id: Mem0 memory id
title: speaker 名称
score: Mem0 vector search score
text: memory 文本
metadata.source: 固定为 mem0
metadata.user_id: 当前 memory 所属 speaker namespace
metadata.hash / created_at / updated_at: Mem0 runtime 返回的 memory 元信息
metadata.sample_id / speaker / session_id / timestamp: ingestion 时写入的 LOCOMO 元信息
metadata.source_ids: 该 memory 源自的原始 turn_id 列表（batch 级粒度），用于 retrieval recall 计算
```

`extra` 字段含义：

```text
llm_latency_ms: 最终 answer LLM 调用耗时
memory_search_latency_ms: 两个 speaker namespace search 的总耗时
speaker_a_search_latency_ms: speaker_a namespace search 耗时
speaker_b_search_latency_ms: speaker_b namespace search 耗时
n_speaker_a_memories: speaker_a search 返回 memory 数
n_speaker_b_memories: speaker_b search 返回 memory 数
speaker_a_user_id: 当前 sample 的 speaker_a Mem0 user_id
speaker_b_user_id: 当前 sample 的 speaker_b Mem0 user_id
prepare_latency_ms: 当前 sample prepare_sample 的 ingestion 总耗时
memory_add_call_count: prepare_sample 中调用 Memory.add 的次数
memory_add_batch_count: prepare_sample 中写入的 batch 数
prepare_token_usage_available: 是否拿到了 prepare/ingestion 阶段 Mem0 内部 LLM token
```

注意：`prepare_latency_ms`、`memory_add_call_count`、`memory_add_batch_count` 是 sample-level prepare 统计，会随该 sample 下每个 QA 的 trace 一起重复记录，方便只看单条 trace 时也能知道该 sample 的 ingestion 成本。它们不是当前 query 单独产生的开销。

### 第一版统计口径

最终回答阶段使用框架自己的 `LocalVLLMClient`，而不是直接调用 `memory.llm.generate_response`。这样可以复用 main 分支的 OpenAI-compatible vLLM token 统计方式，从 response usage 中获得：

```text
answer_prompt_tokens
answer_completion_tokens
answer_total_tokens
llm_latency_ms
answer_latency_ms / Trace.latency_ms
```

`Trace.token_usage` 第一版只记录单次最终回答的 token：

```python
Trace.token_usage = {
    "prompt_tokens": answer_prompt_tokens,
    "completion_tokens": answer_completion_tokens,
}
```

`prepare_sample` 阶段先只记录可直接稳定获得的系统开销：

```text
prepare_latency_ms
memory_add_call_count
memory_add_batch_count
prepare_token_usage_available = false
```

`prepare` 阶段不均摊到每个 QA，也不在第一版硬填 token。原因是 `memory.add(..., infer=True)` 进入 Mem0 SDK 内部，当前 submodule 的 vLLM provider 没有暴露 `response.usage`。因此 `prepare_token_usage_available = false` 只是明确标记 prepare token 当前没有计入，不代表 prepare 阶段没有 LLM 调用。

answer 阶段额外记录 memory search 相关时间：

```text
memory_search_latency_ms
speaker_a_search_latency_ms
speaker_b_search_latency_ms
n_speaker_a_memories
n_speaker_b_memories
```

### prepare token 后续方案

Mem0 内部 memory extraction/update 的 token 如果未来要做端到端成本分析，需要单独补齐；如果只比较最终回答阶段的 LLM 开销，可以继续保持当前 answer-only token 口径，但必须在报告和方法文档中明确说明。

当前 submodule 的 `third_party/mem0/mem0/llms/vllm.py` 中 `generate_response` 会拿到 OpenAI-compatible response，但只返回解析后的文本，丢弃了 `response.usage`：

```python
response = self.client.chat.completions.create(**params)
return self._parse_response(response, tools)
```

后续 patch 方向是让 Mem0 的 vLLM provider 保存或累计 usage：

```text
response.usage.prompt_tokens
response.usage.completion_tokens
response.usage.total_tokens
```

然后在 `prepare_sample()` 前后读取 delta，记录为 sample-level prepare token，而不是均摊到单个 QA。

### 成本分析要求

token/cost 指标是后续系统分析关键项。当前第一版使用以下标记明确 prepare token 缺口：

```text
prepare_token_usage_available = false
```

如果未来报告端到端系统成本，至少需要实现：

```text
answer token usage: available
prepare latency: available
prepare token usage: available
```

第一版 runner 汇总的 `prompt_tokens_total` / `completion_tokens_total` 只代表 answer 阶段 token。后处理时如果要计算总系统成本，需要在 prepare token 可用后再加上 sample-level prepare token；如果只分析最终回答成本，则继续使用当前汇总即可。

## Graph 开关

保留：

```text
enable_graph: bool = False
```

第一版默认 false。graph 版本需要额外 graph store（例如 Neo4j）和 relations trace，等 vector-only Mem0 跑通后再补。

## LongMemEval 运行成本

Mem0 正式语义使用：

```text
infer=true
batch_size=2
```

该设置对齐 Mem0 默认行为和 Memory-in-the-LLM-Era 的 Mem0 配置。`infer=true` 会在 `memory.add` 阶段调用 Mem0 内部 LLM 抽取 memory；`batch_size=2` 表示每次 `memory.add` 处理 2 条 dialogue messages。

LongMemEval_S 每个 question 自带几十个 sessions，展开后可能有数百个 turns。当前 adapter 会先为每个 question ingest 其完整 haystack，再回答该 question，因此完整 LongMemEval_S 对 Mem0 的 ingestion 成本很高。

### 实测运行时（2026-06-10）

取完整 LongMemEval_S 前 3 个 question 实测（Model: Qwen2.5-7B-Instruct, infer=true, batch_size=2）：

```text
3 samples 总耗时：~4648 秒（~77 分钟）
单 sample 平均：~1549 秒（~26 分钟）
```

全量 500 个估算：

```text
完整 LongMemEval_S 500 题：~215 小时（~9 天）
```

注意 sample100 数据集同时采样了 sample 数和每 sample 的对话长度，不能用它的单 sample 耗时来推算全量。

### LongMemEval 全量运行命令

`mem0` 不需要 vLLM tool-call 支持。若 8005 端口运行的是 Qwen2.5-7B-Instruct，可用同一服务承担 memory extraction 和最终回答：

```bash
cd /home/lhz/code/LLM-KnowledgeArena

.venv-mem0/bin/python scripts/run_mem0_longmemeval.py \
  --config configs/experiments/mem0_longmemeval.yaml \
  --llm-base-url http://localhost:8005/v1 \
  --memory-llm-base-url http://localhost:8005/v1
```

不指定 `--run-id` 时脚本会自动生成带时间戳的 run id，格式与其它 LongMemEval 全量结果一致：

```text
mem0__longmemeval__qwen2.5-7b-instruct__seed42__top10__YYYYMMDD-HHMM
```

### 采样策略

第一阶段先在派生采样集上跑 Mem0 LongMemEval。采样策略参考 LongMemEval 原论文 pilot 中的低成本评估思路：随机采样 100 题，并裁剪每题的 distractor history；同时跳过不适合该阶段人工/系统评估设置的题型。具体采样规则记录在 `docs/benchmark_notes/longmemeval.md`，对应脚本是 `scripts/create_longmemeval_sample.py`。

### LongMemEval sample100 评估命令

已得到 predictions 后，使用独立评估脚本计算 lexical 和 semantic 指标。评估阶段显式指定 GPU 0，并复用 `.venv-eval` 环境：

```bash
CUDA_VISIBLE_DEVICES=0 \
NLTK_DATA="/raid5/zhiyangli/LLM-KnowledgeArena-Results/resources/nltk_data" \
HF_HOME="/raid5/zhiyangli/model/huggingface-cache" \
HF_HUB_CACHE="/raid5/zhiyangli/model/huggingface-cache/hub" \
TRANSFORMERS_CACHE="/raid5/zhiyangli/model/huggingface-cache/transformers" \
/home/lhz/code/LLM-KnowledgeArena/.venv-eval/bin/python \
  /home/lhz/code/LLM-KnowledgeArena/scripts/eval_memory_predictions.py \
  --benchmark longmemeval \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/mem0__longmemeval-sample100__qwen2.5-7b-instruct__seed42__top10__20260605-1633.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results
```

该命令生成：

```text
/raid5/zhiyangli/LLM-KnowledgeArena-Results/reports/mem0__longmemeval-sample100__qwen2.5-7b-instruct__seed42__top10__20260605-1633.memory_eval.md
/raid5/zhiyangli/LLM-KnowledgeArena-Results/reports/mem0__longmemeval-sample100__qwen2.5-7b-instruct__seed42__top10__20260605-1633.memory_eval.json
```

### LongMemEval full 评估命令

```bash
bash scripts/eval_memory_predictions.sh \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/mem0__longmemeval__qwen2.5-7b-instruct__seed42__top10__20260620-0752.jsonl \
    --benchmark longmemeval \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8008/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

## Llama 3 70B-Instruct LOCOMO（正式运行）

```bash
CUDA_VISIBLE_DEVICES='' PYTHONUNBUFFERED=1 .venv-mem0/bin/python scripts/run_mem0_locomo.py --config configs/experiments/mem0_locomo_llama3_70b_instruct.yaml
```

## Llama 3 70B-Instruct MAB-LME（正式运行）

```bash
CUDA_VISIBLE_DEVICES='' PYTHONUNBUFFERED=1 .venv-mem0/bin/python scripts/run_mem0_longmemeval.py --config configs/experiments/mem0_mab_lme_llama3_70b_instruct.yaml
```

## 检索召回率支持（source_ids 传递）

### 问题

Memory 方法在 ingest 时对原始对话做了 LLM extraction/聚合，生成的 memory 条目拥有自己的 uuid，与原始 turn 级 `dia_id`（LoCoMo）或 session 级 `answer_session_ids`（LongMemEval）失去了关联。导致 trace 中 `retrieved_docs[i].doc_id` 是 mem0 memory uuid，无法直接与 gold evidence 对齐计算 retrieval recall。

### 方案

参考 MemoryData 的 `mem0_source_map` 机制，在 ingest 阶段捕获 `memory.add()` 返回的 memory_id，建立 `memory_id → [turn_id, ...]` 映射（source_map）。检索时反查 source_map，将原始 turn_id 列表写入 `Document.metadata["source_ids"]`。

与 MemoryData 的区别：
- MemoryData 通过 `[LOCOMO_META source_ids=...]` 文本标记从 formatted_message 中解析 dia_ids，本框架直接从 `conversation_turns[i].turn_id` 获取，不需要文本标记。
- MemoryData 需要持久化 source_map（ingest 和 query 是两个独立阶段），本框架的 `prepare_sample` + `answer` 在同一进程同一生命周期内完成，source_map 保持在内存即可。

### 粒度

source_map 的粒度是 **batch 级**（`batch_size=2`），即一个 batch 内所有 turn 的 turn_id 都挂到该 batch 产生的每条 memory 上。一个 batch 可能产生多条 memory（mem0 LLM extraction 从 2 条 turn 中提取出 N 条事实），它们共享同一组 turn_id。

```
batch = [turn D1:3, turn D1:4]  → turn_ids = ["D1:3", "D1:4"]
  → mem0 LLM extraction →
    memory uuid-aaa "Caroline likes hiking"  → source_map[uuid-aaa] = ["D1:3", "D1:4"]
    memory uuid-bbb "Caroline visited Paris" → source_map[uuid-bbb] = ["D1:3", "D1:4"]
```

### 改动点（6 处，均在 `mem0.py`）

1. **`__init__` / `_close_memory_runtime`**：新增 `self._source_map: dict[str, list[str]]`，close 时清空。
2. **`_normalize_add_results`**（新增 helper）：规整 `memory.add()` 的返回值为 `[{"id": ...}, ...]`。mem0 的 add 返回值格式不固定（可能是 list、`{"results": [...]}`、`{"memory": [...]}`、或单个 `{"id": ...}`），该函数统一处理。
3. **`_build_perspective_messages`**：遍历 turns 时同步收集 `turn_id`，返回值新增 `turn_ids: list[str]`。
4. **`_session_batches`**：接收 `turn_ids`，每个 batch 切出对应的 `batch_turn_ids`，返回值新增第 4 个元素。
5. **`prepare_sample`**：捕获 `memory.add()` 返回值，通过 `_normalize_add_results` 规整后提取 memory_id，建 `source_map[memory_id] = [turn_id, ...]`。
6. **`_memory_to_doc`**：反查 source_map，将 `source_ids` 写入 `Document.metadata["source_ids"]`。

### 改完后的数据流

```
prepare_sample:
  batch = [turn D1:3, turn D1:4]  → turn_ids = ["D1:3", "D1:4"]
  results = memory.add(batch, ...)
    → mem0 提取出 memory uuid-aaa, uuid-bbb
  _source_map = {uuid-aaa: ["D1:3","D1:4"], uuid-bbb: ["D1:3","D1:4"]}

answer:
  search → [uuid-aaa (score=0.9), uuid-bbb (score=0.7)]
  _memory_to_doc(uuid-aaa) → Document(metadata={"source_ids": ["D1:3", "D1:4"]})
  _memory_to_doc(uuid-bbb) → Document(metadata={"source_ids": ["D1:3", "D1:4"]})

trace:
  retrieved_docs = [
    {doc_id: uuid-aaa, metadata: {source_ids: ["D1:3", "D1:4"], ...}},
    {doc_id: uuid-bbb, metadata: {source_ids: ["D1:3", "D1:4"], ...}}
  ]
```

### Recall 计算方式（eval 阶段 post-processing）

trace 中 `retrieved_docs[i].metadata.source_ids` 即为每条检索结果覆盖的原始 id 列表。

**LoCoMo**（gold 是 turn 级 dia_id）：
```
retrieved_source_id_groups = [doc.metadata["source_ids"] for doc in retrieved_docs]
gold = supporting_doc_ids  # ["D1:3"]
recall@k = |前 k 组覆盖的 ids ∩ gold| / |gold|
```

**LongMemEval**（gold 是 session 级 answer_session_ids，source_ids 是 turn 级 `{session_id}:{turn_index}`）：
```
retrieved_session_id_groups = [
    [tid.rsplit(":", 1)[0] for tid in doc.metadata["source_ids"]]
    for doc in retrieved_docs
]
gold = supporting_doc_ids  # ["answer_280352e9"]
recall@k = |前 k 组覆盖的 session_ids ∩ gold| / |gold|
```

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
- **runner**（`run_memory_benchmark.py`）：已序列化整个 `Document.metadata`，`source_ids` 会自动出现在 trace 中。
- **core/types.py**：`Document.metadata` 已存在。
- **source_map 持久化**：不需要，内存中保持即可。

## 接口映射

```text
prepare_sample(sample):
    sample_id = sample.sample_id or sample.qid
    speaker_a = sample.metadata["speaker_a"]
    speaker_b = sample.metadata["speaker_b"]
    speaker_a_user_id = f"{sample_id}::speaker_a"
    speaker_b_user_id = f"{sample_id}::speaker_b"
    build speaker_a_messages / speaker_b_messages / turn_ids from sample.conversation_turns
    for each batch (session_id, timestamp, batch_messages, batch_turn_ids):
        add_results = memory.add(messages=batch, user_id=..., metadata=..., infer=config.infer)
        for result in _normalize_add_results(add_results):
            _source_map[result.id] = batch_turn_ids

answer(query):
    sample_id / speaker_a / speaker_b from query.metadata
    search A memories with filters={"user_id": speaker_a_user_id}
    search B memories with filters={"user_id": speaker_b_user_id}
    convert search results to Document list (metadata includes source_ids from _source_map)
    build LOCOMO memory answer prompt
    response = answer_llm.complete(prompt)
    return Answer(text=response_text), Trace(...)
```

## 配置字段草案

```text
top_k
batch_size
infer
enable_graph
memory_llm_provider / memory_llm_model / memory_llm_api_key / memory_llm_base_url
memory_embedding_model / memory_embedding_dim
vector_store_provider = "faiss"
temperature
answer_max_tokens
prompt_template
```

最终 answer LLM 不放在 `Mem0Config` 中，而是像 main 分支方法一样通过外部 `LLMClient` 注入。
Mem0 内部 memory extraction/update 不显式覆盖 `max_tokens`，使用 Mem0 runtime 默认值；`answer_max_tokens` 控制最终回答阶段，当前保持 128 以对齐 main 分支 RAG 方法的最终回答口径。

如果后续接入统一 YAML registry，再将这些字段落到：

```text
configs/methods/mem0.yaml
```

## 最小验收标准

```text
1. .venv-mem0 可 import Mem0MemoryMethod / Mem0Config
2. 可以创建 Memory.from_config 且使用 FAISS runtime path
3. LOCOMO demo 的 prepare_sample 能写入两个 speaker namespace
4. answer 能分别 search 两个 namespace，retrieved_docs 可序列化到 traces
5. prediction 非空，Trace.prompt / raw_completion / latency_ms 存在
6. third_party/mem0 源码改动必须有 patch 文件和文档记录
7. 正式实验前补齐 token usage 或明确记录缺失原因
```

## 7B LoCoMo（历史运行记录）

```bash
.venv-mem0/bin/python scripts/run_mem0_locomo.py \
    --config configs/experiments/mem0_locomo.yaml \
    --llm-base-url http://localhost:8005/v1 \
    --memory-llm-base-url http://localhost:8005/v1
```

对应旧 run 的 simplified 评估：

```bash
bash scripts/eval_memory_predictions.sh \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/mem0__locomo__qwen2.5-7b-instruct__seed42__top10__20260708-1132.jsonl \
    --benchmark locomo \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8006/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

## Llama 3 70B-Instruct 结果评估

对任一 70B LOCOMO 或 MAB-LME run，填写实际的 `RID` 与 `BENCHMARK`（`locomo` 或 `mab_lme`）后运行：

```bash
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; RID=<run_id>; BENCHMARK=<locomo|mab_lme>; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' bash scripts/eval_memory_predictions.sh --benchmark "$BENCHMARK" --predictions "$R/predictions/$RID.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8009/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

### 2026-08-10：已选 70B run 的 simplified 重评估

LoCoMo（C1--C4）RID：`mem0__locomo__meta-llama-3-70b-instruct__seed42__top10__20260731-0118`；MAB-LME RID：`mem0__mab_lme__meta-llama-3-70b-instruct__seed42__top10__20260803-0651`。用 8009 Qwen2.5-7B-Instruct 的 `--simplify` 重新评估；仅 LoCoMo 加 `--categories 1,2,3,4`。

## 2026-08-15：Qwen2.5-14B 刷新（MAB-LME + LoCoMo）

本轮 answer / memory LLM 均为 Qwen2.5-14B-Instruct @ `8008`，本地 embedding 固定 GPU 0；LoCoMo prediction 仅含 C1--C4。

`mem0_mab_lme_14b.yaml` 在初次 14B 队列中遗漏，已于 2026-08-15 补齐；此前该队列在 IRCoT 后、尚未开始 mem0 时因配置文件不存在而停止，因此没有无效 mem0 artifact。

```bash
CUDA_VISIBLE_DEVICES=0 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 .venv-mem0/bin/python scripts/run_mem0_longmemeval.py --config configs/experiments/mem0_mab_lme_14b.yaml
CUDA_VISIBLE_DEVICES=0 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 .venv-mem0/bin/python scripts/run_mem0_locomo.py --config configs/experiments/mem0_locomo_14b.yaml
```

评估使用 Qwen2.5-7B-Instruct @ `8006`：

```bash
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; M=/raid5/zhiyangli/model/Qwen2.5-7B-Instruct; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 bash scripts/eval_memory_predictions.sh --benchmark mab_lme --predictions "$R/predictions/mem0__mab_lme__qwen2.5-14b-instruct__seed42__top10__20260815-0318.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8006/v1 --simplify-model "$M"
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; M=/raid5/zhiyangli/model/Qwen2.5-7B-Instruct; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 bash scripts/eval_memory_predictions.sh --benchmark locomo --predictions "$R/predictions/mem0__locomo__qwen2.5-14b-instruct__seed42__top10__20260815-0920.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8006/v1 --simplify-model "$M"
```
