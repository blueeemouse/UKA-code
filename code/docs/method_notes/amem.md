# A-MEM Method Note

## MAB LME（7B 正式运行）

```bash
.venv-amem/bin/python scripts/run_amem_longmemeval.py \
    --config configs/experiments/amem_mab_lme.yaml
```

端口：8008。结果输出到 `/raid5/zhiyangli/LLM-KnowledgeArena-Results`，不手动指定 `run_id`。

### MAB-LME 评测

```bash
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
bash scripts/eval_memory_predictions.sh --benchmark mab_lme --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/amem__mab_lme__qwen2.5-7b-instruct__seed42__top10__20260728-1041.jsonl --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results --simplify --simplify-base-url http://localhost:8008/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

本文档记录本项目接入 A-MEM 时的设计约定。A-MEM 第一版以 Memory-in-the-LLM-Era 的实现为主参考：turn-level ingestion、dense retriever、`AgenticMemorySystem.add_note()` 生命周期、answer 阶段只使用 top-k retrieved notes 都按它的代码理解。MemoryData 只作为 adapter 化与 recall/source tracking 的辅助参考，不追求 MemoryData 实验配置或数值复现。

## 参考实现

| 来源 | 路径 | 用途 |
|------|------|------|
| 官方源码 | `third_party/a-mem` | 方法核心逻辑，作为 git submodule 锁定版本 |
| Memory-in-the-LLM-Era | `/home/lhz/code/Memory-in-the-LLM-Era/code/Method/amem/` | 第一版主参考；参考原始 runner 的 turn-level ingestion、dense retrieval、top-k answer context 与 A-MEM core 调用方式 |
| MemoryData | `/home/lhz/code/all_mem/MemoryData/methods/a_mem/a_mem_adapter.py` | 辅助参考；参考 adapter 化与 source tracking；其 link expansion 行为保留为可选配置，不作为默认 |

## 实现口径

第一版不复现 MemoryData 的 `retrieve_num=2`、Qwen3-8B、Qwen3-Embedding-4B 等实验配置，而是沿用本项目现有 memory 方法的模型与超参数口径。方法行为优先贴近 Memory-in-the-LLM-Era：逐 turn 写入、默认 dense 检索、每个 turn 形成一个 A-MEM note，answer 阶段默认只使用 top-k retrieved notes。

## Submodule 与环境

A-MEM 官方源码作为 submodule 锁定到 `third_party/a-mem`：

```bash
git submodule add https://github.com/WujiangXu/AgenticMemory third_party/a-mem
git submodule update --init --recursive third_party/a-mem
```

当前机器根分区空间有限时，不要把 A-MEM venv 和 uv cache 放在项目根目录或 `/home/lhz/.cache/uv`。推荐把 venv 与 cache 放到 `/raid5`，再在项目根目录创建 `.venv-amem` symlink。

如果 `.venv-amem` 已存在但依赖安装中断，可先删除后重建：

```bash
rm -rf .venv-amem
```

创建 A-MEM 专用环境（推荐）：

```bash
mkdir -p /raid5/lhz/venvs/LLM-KnowledgeArena /raid5/lhz/uv-cache
UV_CACHE_DIR=/raid5/lhz/uv-cache uv venv /raid5/lhz/venvs/LLM-KnowledgeArena/.venv-amem --python 3.11
ln -sfn /raid5/lhz/venvs/LLM-KnowledgeArena/.venv-amem .venv-amem
```

A-MEM 官方 `requirements.txt` 包含 `torch`、`transformers`、`sentence-transformers`、`litellm` 等较重依赖。完整安装命令：

```bash
UV_CACHE_DIR=/raid5/lhz/uv-cache uv pip install --python .venv-amem/bin/python -e . -r third_party/a-mem/requirements.txt
```

如果网络下载 `torch`/`triton` 较慢或需要控制 torch 版本，建议先按机器 CUDA/CPU 情况单独安装 torch，再安装其余 requirements。A-MEM 第一版只需要 sentence-transformers embedding，CPU torch 即可跑通：

```bash
UV_CACHE_DIR=/raid5/lhz/uv-cache uv pip install --python .venv-amem/bin/python \
  --index-url https://download.pytorch.org/whl/cpu \
  torch==2.4.1
```

如需 CUDA 12.1 wheel，可改用：

```bash
UV_CACHE_DIR=/raid5/lhz/uv-cache uv pip install --python .venv-amem/bin/python \
  --index-url https://download.pytorch.org/whl/cu121 \
  torch==2.4.1
```

安装项目与其余 A-MEM 依赖：

```bash
UV_CACHE_DIR=/raid5/lhz/uv-cache uv pip install --python .venv-amem/bin/python -e . \
  numpy sentence-transformers scikit-learn nltk rank-bm25 openai litellm \
  rouge-score bert-score tqdm pandas python-dotenv pytest
```

本项目 wrapper 不要求 `third_party/a-mem` 是标准 Python package；实现时可通过配置的 `source_path` 将 submodule 根目录加入 `sys.path` 后 import `memory_layer.py`。

## Ingestion 粒度

第一版按 turn 写入 A-MEM，即每个对话 turn 对应一个 `MemoryNote`。

Memory-in-the-LLM-Era 的 A-MEM runner 在 `simple_qa.py` 中逐 turn 写入：

```python
for _, turns in sample.conversation.sessions.items():
    for turn in turns.turns:
        conversation_text = f"Speaker {turn.speaker} says : {turn.text}"
        agent.add_memory(conversation_text, time=turns.date_time)
```

`agent.add_memory()` 底层调用 A-MEM core 的 `add_note()`：

```python
def add_memory(self, content, time=None):
    self.memory_system.add_note(content, time=time)
```

因此 A-MEM core 不要求预先切 chunk。`add_note(content, time=...)` 会把传入文本作为一个 memory note 处理。

MemoryData 的 `agent_chunk_size` 属于 MemoryData benchmark/AgentWrapper 层面的 context chunking，不是 A-MEM core 的必需参数。本项目第一版不主动按 `chunk_size` 切分；如后续需要复现 MemoryData chunk-level 行为，再增加 `ingest_granularity: turn|chunk` 配置。

## Turn 格式化

本项目 loader 提供给每个 memory 方法的 `conversation_turns` 是统一的结构化 dict（speaker, content, timestamp, turn_id, session_id）。各方法自行决定暴露哪些字段给下游 LLM。

`_format_turn` 输出 `f"{speaker}: {content}"`，对齐 MemoryData 的 `benchmark/locomo/loader.py:_format_turn_text`。

| | MemoryData | Memory-in A-MEM | 本项目 |
|---|---|---|---|
| 写入格式 | `speaker: text` | `Speaker X says: text` | `speaker: content` |
| source_ids | 不暴露，通过 `parse_locomo_source_ids` 事后解析 | 不暴露 | 不暴露，走 `_note_source_map` |

source_ids 仅用于 recall 评估，通过 `_note_source_map`（note_id → source_ids 映射）独立追踪，不注入 LLM 可见文本。

## Memory LLM Backend

官方 A-MEM 的 `OpenAIController` 使用 `client.responses.create()` 且不接受 `base_url` 参数，无法直连本地 vLLM。两个参考仓库都修改了 vendored copy（改为 `chat.completions.create` 并增加 `base_url`）。

本项目保持 `third_party/a-mem/memory_layer.py` 原样不动，在 `_create_memory_system` 中通过 `_OpenAICompatibleJSONController` 替换 `memory_system.llm_controller.llm`，改用 `client.chat.completions.create()` + JSON `response_format`，兼容本地 vLLM。

## Answer Prompt

`DEFAULT_ANSWER_PROMPT` 来自 Memory-in `simple_qa.py:196-199`，字面一致：

```
Based on the context: {memories}, write an answer in the form of a short phrase
for the following question. Answer with exact words from the context whenever possible.
Question: {question}
Short answer:
```

MemoryData 不使用此 prompt，而是自定义 system + user messages（`a_mem_adapter.py:280-293`）。本项目跟随 Memory-in 的 prompt，但 answer LLM 使用 benchmark 统一入口（`self.answer_llm.complete()`），而非复用 memory LLM。Memory-in 的 answer 阶段额外有 LLM keyword 提取步骤（`generate_query_llm`），我们跳过这一步，直接用 question 文本 search——与 MemoryData 的做法一致。

## 检索与 Link Expansion

两个参考仓库的 A-MEM 检索阶段都**无条件展开 root memory 的 links**，没有开关。

MemoryData（`a_mem_adapter.py:240-252`）:

```python
for neighbor in root_memory.links or []:
    grouped_memories.append(neighbor_memory)
    if neighbor_count >= self.retrieve_k:  # per-root limit = retrieve_k
        break
```

Memory-in（`memory_layer.py:1602-1607`）:

```python
neighborhood = all_memories[i].links
for neighbor in neighborhood:
    memory_str += "talk start time:" + ...
```

本项目跟随参考仓库，默认展开（`expand_linked_neighbors: true`），每个 root memory 的 neighbor 上限为 `max_linked_neighbors=10`。官方源码和 MemoryData 的边界判断写在 append 之后，实际最多可能加入 `retrieve_k+1` 个 neighbor；本项目显式限制为 10 个，属于边界差异。

官方 A-MEM 评测脚本和 MemoryData 会把展开后的 root + neighbors 全部交给 answer；Memory-in 的 `simple_qa.py` 额外按 `retrieve_k` 截断展开后的字符串。本项目保留全部展开结果，并在 `Trace.extra` 中区分 `n_retrieved`（root search 数量）和 `n_context_memories`（含展开后的总数）。

## 上下文格式化

`_format_memory_note` 对齐 MemoryData 的 `_format_memory_note`（`a_mem_adapter.py:339-347`），五个字段扁平拼接：

```
talk start time:{timestamp}memory content: {content}memory context: {context}memory keywords: {keywords}memory tags: {tags}
```

Memory-in 的 `find_related_memories_raw` 使用相同格式。本项目完全对齐。

## 函数对齐总览

| 函数 | 来源 | 状态 |
|---|---|---|
| `_format_turn` | 对齐 MemoryData `_format_turn_text` | ✅ |
| `_import_memory_layer` | sys.path 模式，同 MemoryData | ✅ |
| `_create_memory_system` | 创建 AgenticMemorySystem + 替换 LLM 控制器 | ✅（自定义 adapter，不改 vendored copy） |
| `_OpenAICompatibleJSONController` | 自定义，替代官方 OpenAIController | ✅（功能等价 MemoryData/Memory-in 改后的 vendored copy） |
| `prepare_sample` | 逐 turn `add_note()`，同两个参考 | ✅ |
| `_source_ids_for_turn` | 自定义，benchmark recall 需要 | ✅ |
| `_retrieve_context` | root search + link expansion，同 MemoryData | ✅ |
| `_format_memory_note` | 对齐 MemoryData | ✅ |
| `answer` | Memory-in 的 DEFAULT_ANSWER_PROMPT + benchmark 统一 answer_llm | ✅ |
| `_source_ids_for_memory` | 自定义，recall 追踪 | ✅ |

## Recall Source Tracking

每个 A-MEM note 必须保留其来源 metadata：

| 数据集 | 最低需要保留的 source metadata |
|--------|--------------------------------|
| LOCOMO | `session_id`, `turn_index`; 如果 loader 提供 source ids，原样保留 |
| LongMemEval | `haystack_session_id`; 如果能定位到 session 内 message/turn，也一并保留 |

Answer 阶段返回 recall metadata 时，不能只看 root retrieved notes，也要合并 linked neighbor notes 的 source ids。这样 A-MEM 的 link expansion 不会让 recall 统计丢失来源。

## Retriever 模式

第一版默认使用 dense retriever。

MemoryData 的 `hybrid_a_mem.yaml` 没有显式设置 `a_mem_retriever_type`，初始化默认值是 `dense`：

```python
retriever_type=agent_config.get('a_mem_retriever_type', 'dense')
```

MemoryData adapter 支持 `hybrid`，但它不是默认实验配置。hybrid 不是 dense top-k 和 sparse top-k 的 union，而是对同一 corpus 同时计算 BM25 score 和 semantic score，归一化后线性加权：

```python
hybrid_score = bm25_weight * bm25_score + (1.0 - bm25_weight) * semantic_score
```

## Link Expansion

A-MEM 写入 `add_note()` 时会在已有 memories 中检索近邻，并由 LLM 判断是否建立或更新 links。原始 A-MEM 代码在 `process_memory()` 中调用：

```python
neighbor_memory, indices = self.find_related_memories(note.content, k=5)
```

如果 LLM 判断需要连接，会更新 `MemoryNote.links`。

Memory-in-the-LLM-Era 的 `find_related_memories_raw` 在 answer 检索时**也展开 links**（`memory_layer.py:1602-1607`），不是只返回 root top-k。

MemoryData 同样在 answer 检索阶段做 root search 后展开 root note 的 links。

```python
indices = self.memory_system.retriever.search(question, self.retrieve_k)
for index in indices:
    root_memory = all_memories[index]
    for neighbor in root_memory.links or []:
        grouped_memories.append(neighbor_memory)
        if neighbor_count >= self.retrieve_k:
            break
```

两个参考仓库都无条件展开，没有开关。本项目默认跟随：

```yaml
expand_linked_neighbors: true        # 默认展开，对齐两个参考仓库
max_linked_neighbors: 10             # 每个 root 最多展开的 neighbor 数
```

由于展开后最终 answer 上下文可能超过 `top_k`，`Trace.extra` 中区分 `n_retrieved` 和 `n_context_memories`。
```

## Memory LLM 配置

A-MEM 有两个 LLM 使用阶段：

- `memory_llm`：写入阶段使用，用于 `MemoryNote` 的 context、keywords、tags 抽取，以及 evolution/link 判断。
- `answer_llm`：answer 阶段使用，用于根据 retrieved memories 生成最终短答案。

第一版保留 A-MEM 官方/Memory-in-the-LLM-Era 的写入阶段默认口径：

```yaml
memory_llm_temperature: 0.7
memory_llm_max_tokens: 2000
```

参考依据是 A-MEM 官方 `get_completion(..., temperature=0.7)` 默认使用 0.7；官方当前 `OpenAIController` 的 `max_tokens` 实际为 1000。本项目配置默认 `memory_llm_max_tokens=2000`，是为本地 vLLM 的 JSON metadata/evolution 输出预留更大空间，并非与官方 token 上限完全一致。本项目的 `MemoryBank` 也使用较高 temperature 做 memory construction（summarization/personality extraction），因此 A-MEM 的 memory construction 阶段不强行改成 deterministic。

最终 answer 阶段仍保持本项目 memory 方法统一口径：

```yaml
temperature: 0.0
answer_max_tokens: 128
```

如需做严格可复现实验，可另建 deterministic 配置，将 `memory_llm_temperature` 设为 `0.0`；默认 `amem.yaml` 保持官方 A-MEM 口径。

## 运行命令

当前机器上 A-MEM 正式跑数沿用已有 vLLM 端口：7B 使用 `8005`，14B 使用 `8009`。A-MEM 的写入阶段 `memory_llm` 和最终 answer 阶段 `answer_llm` 使用同一个模型端口。

7B：

```bash
.venv-amem/bin/python scripts/run_amem_locomo.py \
  --config configs/experiments/amem_locomo.yaml \
  --llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct \
  --llm-base-url http://localhost:8005/v1 \
  --memory-llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct \
  --memory-llm-base-url http://localhost:8005/v1

.venv-amem/bin/python scripts/run_amem_longmemeval.py \
  --config configs/experiments/amem_longmemeval.yaml \
  --llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct \
  --llm-base-url http://localhost:8005/v1 \
  --memory-llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct \
  --memory-llm-base-url http://localhost:8005/v1
```

14B：

```bash
.venv-amem/bin/python scripts/run_amem_locomo.py \
  --config configs/experiments/amem_locomo.yaml \
  --llm-model /raid5/zhiyangli/model/Qwen2.5-14B-Instruct \
  --llm-base-url http://localhost:8009/v1 \
  --memory-llm-model /raid5/zhiyangli/model/Qwen2.5-14B-Instruct \
  --memory-llm-base-url http://localhost:8009/v1

.venv-amem/bin/python scripts/run_amem_longmemeval.py \
  --config configs/experiments/amem_longmemeval.yaml \
  --llm-model /raid5/zhiyangli/model/Qwen2.5-14B-Instruct \
  --llm-base-url http://localhost:8009/v1 \
  --memory-llm-model /raid5/zhiyangli/model/Qwen2.5-14B-Instruct \
  --memory-llm-base-url http://localhost:8009/v1
```

## NQ-REAR Document QA 全量运行（2026-09-10）

NQ-REAR 使用 HippoRAG2/REAR 的 9,633 条 shared passages 和 1,000 条 query；
`scope=shared` 使 corpus 只 prepare 一次，随后所有 query 复用同一个 A-MEM memory state。
本次使用 Qwen2.5-7B-Instruct 的 vLLM endpoint `8006`。`.venv-amem` 为 CPU-only
PyTorch，因此本地 MiniLM embedding 使用 CPU；A-MEM 不需要 Neo4j、远程 embedding API
或 reranker。

```bash
cd /home/lhz/code/LLM-KnowledgeArena
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1

.venv-amem/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/amem_docqa_nq_rear.yaml \
  --n-samples 1000 \
  --scope shared \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id amem_docqa__nq_rear__qwen25-7b__full__8006__20260910 \
  --llm-base-url http://localhost:8006/v1 \
  --memory-llm-base-url http://localhost:8006/v1
```

启动 session：`nq-rear-amem-full-8006`。对应的 metrics、predictions、traces 和配置快照
均写入 `/raid5/zhiyangli/LLM-KnowledgeArena-Results`；此前 100-doc smoke 的线性估计为
全量约 19 小时，最终以 metrics 中的实际 wall-clock 为准。

## 评估命令

LOCOMO prediction 跑完后，在 `eval` tmux session 中使用 7B answer simplification LLM 的 `8007` endpoint。评估时先设置 HuggingFace offline 环境变量，避免 sentence-transformers 访问网络；本地 embedding/semantic 模型已缓存。

```bash
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
```

7B LOCOMO：

```bash
CUDA_VISIBLE_DEVICES=7 bash scripts/eval_memory_predictions.sh \
  --benchmark locomo \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/amem__locomo__qwen2.5-7b-instruct__seed42__top10__20260721-0411.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --simplify --simplify-base-url http://localhost:8007/v1 \
  --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct && \
CUDA_VISIBLE_DEVICES=7 .venv-amem/bin/python scripts/eval_retrieval_recall.py \
  --benchmark locomo \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/amem__locomo__qwen2.5-7b-instruct__seed42__top10__20260721-0411.jsonl \
  --traces /raid5/zhiyangli/LLM-KnowledgeArena-Results/traces/amem__locomo__qwen2.5-7b-instruct__seed42__top10__20260721-0411.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --data-path /raid5/zhiyangli/benchmark/locomo/data/locomo10.json
```

14B LOCOMO 使用同样的 7B simplification endpoint，将 prediction/trace 路径替换为 `qwen2.5-14b-instruct__seed42__top10__20260721-0412`。

## 运行中观察

### 2026-07-21：代码对齐后的重跑

- **7B**：`amem__locomo__qwen2.5-7b-instruct__seed42__top10__20260721-0411`（exp:amem-7b，端口 8005）
- **14B**：`amem__locomo__qwen2.5-14b-instruct__seed42__top10__20260721-0412`（exp:11，端口 8009）

主要变更：`_format_turn` 去掉 `[source_ids: ...]` 前缀、`_format_memory_note` 对齐 MemoryData 扁平格式、`expand_linked_neighbors` 默认 `true`。

### 早期观察

LOCOMO 的早期 A-MEM 7B 输出中出现过 `yesterday`、`Last year` 这类相对时间答案。它们可能来自 retrieved conversation 的原文表达，并且在完整对话语境中可以推理到 gold answer（如具体日期或年份），因此不应直接归类为代码错误。

这个现象更适合归因于 answer prompt 和 LLM 能力：当前 prompt 要求 `short phrase` 和 `exact words from the context whenever possible`，但没有明确要求把相对时间归一化为评测期望的绝对日期/年份。后续分析 A-MEM LOCOMO temporal 类别时，应单独检查这类相对时间表达对 simplified F1/EM 的影响；如需 ablation，可尝试在 answer prompt 中增加“若问题需要日期/年份，基于上下文推理并输出绝对时间”的约束。

## Trace 字段

A-MEM 的 `Trace.extra` 建议记录以下字段：

| 字段 | 含义 |
|------|------|
| `n_memories` | 当前 sample ingest 后 A-MEM store 中的 memory note 总数；turn-level ingestion 下通常接近 turn 数 |
| `memory_add_count` | `prepare_sample()` 阶段调用 `add_note()` 的次数；用于确认 ingestion 粒度和估算写入阶段 LLM 调用量 |
| `n_retrieved` | 本次 query 通过 dense root search 返回的 root note 数量，通常不超过 `top_k` |
| `n_context_memories` | 最终放入 answer prompt 的 note 数量；默认等于 `n_retrieved`，仅当 `expand_linked_neighbors=true` 时可能超过 `top_k` |
| `expand_linked_neighbors` | 是否展开 root notes 的 linked neighbors；默认 `true` |
| `retriever_type` | A-MEM 检索模式；第一版默认 `dense` |
| `search_latency_ms` | root search + link expansion 的耗时 |
| `llm_latency_ms` | 最终 answer LLM 耗时 |
| `memory_llm_prompt_tokens` | A-MEM 写入阶段 metadata/evolution LLM 的 prompt token 累计 |
| `memory_llm_completion_tokens` | A-MEM 写入阶段 metadata/evolution LLM 的 completion token 累计 |
| `memory_llm_total_tokens` | A-MEM 写入阶段 metadata/evolution LLM 总 token 数 |

最终 answer LLM 的 token 仍记录在标准 `Trace.token_usage` 中。A-MEM 写入阶段使用官方 core 的 `add_note()`，本项目 wrapper 通过 OpenAI-compatible controller 累积该阶段 token，并写入 `Trace.extra`。

## 第一版口径

| 项 | 选择 |
|----|------|
| 官方源码 | `third_party/a-mem` submodule |
| 检索 | dense |
| ingestion | turn-level |
| answer context | root retrieved notes；**默认展开 linked neighbor notes** |
| link neighbor 上限 | per-root 10 个（`max_linked_neighbors`） |
| answer prompt | Memory-in 的 `DEFAULT_ANSWER_PROMPT` |
| answer LLM | benchmark 统一 answer_llm |
| 上下文格式化 | 对齐 MemoryData `_format_memory_note`（扁平拼接） |
| embedding | 沿用本项目 memory 方法配置，默认 `all-MiniLM-L6-v2` |
| LLM backend | 不改 vendored copy，通过 `_OpenAICompatibleJSONController` 适配 vLLM |

## 评估命令

### Answer 评估

```bash
bash scripts/eval_memory_predictions.sh \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/{run_id}.jsonl \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8006/v1 \
    --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

### Retrieval Recall

```bash
.venv/bin/python scripts/eval_retrieval_recall.py \
    --benchmark locomo \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/{run_id}.jsonl \
    --traces /raid5/zhiyangli/LLM-KnowledgeArena-Results/traces/{run_id}.jsonl \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results
```

## Llama 3 70B-Instruct LOCOMO（正式运行）

```bash
CUDA_VISIBLE_DEVICES='' PYTHONUNBUFFERED=1 .venv-amem/bin/python scripts/run_amem_locomo.py --config configs/experiments/amem_locomo_llama3_70b_instruct.yaml
```

## Llama 3 70B-Instruct MAB-LME（正式运行）

```bash
CUDA_VISIBLE_DEVICES='' PYTHONUNBUFFERED=1 .venv-amem/bin/python scripts/run_amem_longmemeval.py --config configs/experiments/amem_mab_lme_llama3_70b_instruct.yaml
```
## Llama 3 70B-Instruct 结果评估

对任一 70B LOCOMO 或 MAB-LME run，填写实际的 `RID` 与 `BENCHMARK`（`locomo` 或 `mab_lme`）后运行：

```bash
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; RID=<run_id>; BENCHMARK=<locomo|mab_lme>; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' bash scripts/eval_memory_predictions.sh --benchmark "$BENCHMARK" --predictions "$R/predictions/$RID.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8009/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

### 2026-08-10：已选 70B run 的 simplified 重评估

LoCoMo（C1--C4）RID：`amem__locomo__meta-llama-3-70b-instruct__seed42__top10__20260731-1327`；MAB-LME RID：`amem__mab_lme__meta-llama-3-70b-instruct__seed42__top10__20260804-0742`（忽略零字节的 20260803-0657 失败尝试）。用 8009 Qwen2.5-7B-Instruct 的 `--simplify` 重评估；仅 LoCoMo 加 `--categories 1,2,3,4`。

## 2026-08-14：Qwen2.5-14B 刷新（MAB-LME + LoCoMo）

本轮使用 Qwen2.5-14B-Instruct @ `8006`，本地 embedding 固定 GPU 0；LoCoMo prediction 已仅含 C1--C4。

```bash
CUDA_VISIBLE_DEVICES=0 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 .venv-amem/bin/python scripts/run_amem_longmemeval.py --config configs/experiments/amem_mab_lme_14b.yaml
CUDA_VISIBLE_DEVICES=0 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 .venv-amem/bin/python scripts/run_amem_locomo.py --config configs/experiments/amem_locomo_14b.yaml
```

正式 RID：MAB-LME `amem__mab_lme__qwen2.5-14b-instruct__seed42__top10__20260813-0944`；LoCoMo `amem__locomo__qwen2.5-14b-instruct__seed42__top10__20260814-0131`。

```bash
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 bash scripts/eval_memory_predictions.sh --benchmark mab_lme --predictions "$R/predictions/amem__mab_lme__qwen2.5-14b-instruct__seed42__top10__20260813-0944.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8009/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 bash scripts/eval_memory_predictions.sh --benchmark locomo --predictions "$R/predictions/amem__locomo__qwen2.5-14b-instruct__seed42__top10__20260814-0131.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8009/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```
# Qwen3.5-27B / 8013 实验队列（2026-09）

该组实验统一使用 `.venv-amem`、Qwen3.5-27B vLLM（8013）、本地
`all-MiniLM-L6-v2` embedding，并通过 `enable_thinking=false` 关闭思考模式。
LoCoMo 已有效完成；MAB-LME 当前正在重跑，成功后自动接续 DocQA 队列。

MAB-LME 命令：

```bash
cd /home/lhz/code/LLM-KnowledgeArena
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
.venv-amem/bin/python -u scripts/run_amem_longmemeval.py \
  --config configs/experiments/amem_mab_lme.yaml \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --llm-model qwen35-27b --llm-base-url http://localhost:8013/v1 \
  --memory-llm-model qwen35-27b --memory-llm-base-url http://localhost:8013/v1 \
  --disable-thinking
```

MAB 成功后的自动续跑脚本为
`scripts/run_qwen35_amem_docqa_after_mab.sh`，按 2Wiki、HotpotQA、GraphRAG
medical/novel、NQ-REAR、MSRS-Story 串行运行，并显式使用 Qwen3.5 tokenizer。

## 7B baseline MAB-LME artifact 五路构建（2026-10-07）

本轮用正常 `AMemMemoryMethod` 的 `memory_snapshot_mode: save` 构建可被后续
27B reader 复用的 7B post-evolution state；它是 prepare-only，不运行 MAB 的 QA。
五个 7B 服务 `8006,8007,8008,8009,8012` 各构建一个 LongMemEval-S conversation，
并与 DocQA 的 HotpotQA/2Wiki 分片构建并行执行。

```bash
tmux new-session -d -s amem-7b-artifact-build \
  'cd /home/lhz/code/LLM-KnowledgeArena && exec ./scripts/run_amem_7b_artifact_build_parallel.sh 20261007-7b-baseline-parallel 2>&1 | tee /tmp/amem-7b-artifact-build-20261007-7b-baseline-parallel.log'
```

MAB 配置是 `configs/experiments/amem_snapshot_build_mab_lme_7b_baseline.yaml`，
artifact 保存到：

```text
/raid5/zhiyangli/LLM-KnowledgeArena-Results/amem_snapshots/mab_lme/qwen25-7b-instruct-baseline/
```

端口级日志为 `/tmp/amem-7b-artifact-build-20261007-7b-baseline-parallel-port{8006,8007,8008,8009,8012}.log`。

## 27B snapshot-load 的 LoCoMo / MAB 简化 EM/F1（8008）

DocQA 六项保留 runner 已输出的原生 EM/F1（GraphRAG-Bench 同时报 Rouge-L），不使用
LLM-Judge。LoCoMo 与 MAB-LME 则沿用既有 `eval_memory_predictions.sh --simplify` 格式，
对本轮 prediction 先作答案简化、再计算 EM/F1。简化模型固定为 8008 的
`/raid5/zhiyangli/model/Qwen2.5-7B-Instruct`；8013 是 27B answer 模型，不能用于本步骤。

```bash
tmux new-session -d -s amem-qwen35-simplify-8008 \
  'cd /home/lhz/code/LLM-KnowledgeArena && exec ./scripts/eval_qwen35_amem_locomo_mab_snapshot_simplify_8008.sh 2>&1 | tee /tmp/amem-qwen35-simplify-8008.log'
tmux new-window -t amem-qwen35-simplify-8008 -n monitor \
  'tail -F /tmp/amem-qwen35-simplify-8008.log'
```

后续 27B 复用该目录的正式 load 配置是
`configs/experiments/amem_mab_lme_qwen35_27b_snapshot_load.yaml`；它由
`scripts/run_qwen35_amem_remaining_snapshot_reuse_serial.sh` 与 LoCoMo、HotpotQA、2Wiki
一并串行运行，确保 MAB 不再重复 27B prepare。

该串行队列于 2026-10-08 以 tag `20261008-remaining-7b-snapshot-load` 在 tmux
`amem-qwen35-remaining-snapshot-reuse-8013` 启动；日志为
`/tmp/amem-qwen35-remaining-snapshot-reuse-8013.log`。
