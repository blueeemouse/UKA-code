# Zep (Graphiti) 方法笔记

## 概述

Zep 使用 Graphiti 构建**时序知识图谱**（temporal knowledge graph）来管理对话记忆。每个对话轮次作为一个 `episode` 被添加到图中，由 LLM 自动提取实体（entity nodes）和关系（entity edges），并按时间管理事实的有效期。

## 参考实现

- **Graphiti 源码**: `third_party/graphiti` (git submodule, `https://github.com/getzep/graphiti.git`)
- **commit**: `9f2b63d`
- **版本**: submodule `pyproject.toml` 声明为 `graphiti-core==0.29.2`；该版本使用 `source_entity_name` / `target_entity_name` 的 edge schema。MemoryData 和 Memory-in 的依赖文件固定为 `graphiti-core==0.24.1`，不能直接混用它们的旧 ID schema。
- **原始论文/方法**: [Graphiti](https://github.com/getzep/graphiti) by Zep
- **第三方案例**: `Memory-in-the-LLM-Era/code/Method/zep/` — 参考其 LOCOMO 集成模式

## 核心概念

| 概念 | 说明 |
|------|------|
| Episode | 一个对话轮次（一段 utterance），含 speaker、content、timestamp |
| Entity Node | LLM 从 episode 中提取的命名实体（人、物、地点等） |
| Entity Edge | 实体间的关系（带事实描述、valid_at / invalid_at 时间范围） |
| Community | 相关实体的聚类，可生成 summary |
| Saga | 跨多个 episode 的持续性话题/事件 |
| Group ID | 图分区键。每个 sample 使用不同的 group_id 实现隔离 |

## Adapter 入口

`src/ragbench/methods/memory/zep.py:ZepMemoryMethod`

### 配置参数 (`ZepConfig`)

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `top_k` | 10 | 检索 top 结果数 |
| `method_name` | "zep" | 方法标识 |
| `memory_llm_model` | Qwen2.5-7B-Instruct | Graphiti entity extraction 用的模型 |
| `memory_llm_base_url` | http://localhost:8000/v1 | 方法内部 LLM 的 base URL |
| `memory_llm_temperature` | 0.0 | **Extraction LLM 温度**（entity/edge 抽取用）。Graphiti 默认 1，对 7B 模型结构化 JSON 输出极不友好，必须设为 0 |
| `memory_embedding_model` | all-MiniLM-L6-v2 | 实体/边 embedding 模型 |
| `memory_embedding_base_url` | http://localhost:7999/v1 | Embedding server URL |
| `memory_embedding_dim` | 384 | Embedding 维度 |
| `falkordb_*` | localhost:6379 | FalkorDB 图数据库连接 |
| `reset_on_init` | true | 初始化时重建 index |
| `use_bulk` | true | 批量 vs 逐条 add_episode |
| `skip_community` | true | 跳过 `build_communities`（省 O(N²) LLM 调用，参考 MemoryData 做法） |
| `extraction_input_budget_tokens` | `null` | 可选的 Graphiti **主 extraction 输入**上限；保留 current episode 原文，仅裁减 previous-message context |
| `answer_max_tokens` | 128 | 最终 answer LLM 最大 token |
| `temperature` | 0.0 | **Answer LLM** 温度 |
| `prompt_template` | DEFAULT_ANSWER_PROMPT | Answer prompt 模板 |

**注意**: `temperature` 只控制 answer LLM，`memory_llm_temperature` 控制 extraction LLM。两个 LLM 是独立的客户端实例，可以指向同一模型服务但使用不同温度。

### 正式 runner、bulk 配置与 graph 复用

LoCoMo、LongMemEval/MAB 等正式 Zep 实验始终通过
`scripts/run_zep_locomo.py` / `scripts/run_zep_longmemeval.py` 调用
`_run_zep_async.py`，不使用 `ZepMemoryMethod.prepare_sample()` 的同步路径。
该 async runner 的正式 ingest 路径固定对每个 turn 调用
`await graphiti.add_episode(...)`；它不会根据 `use_bulk` 切换到
`add_episode_bulk`。因此 `configs/methods/zep.yaml` 中保留的
`use_bulk: true` 在这些正式脚本中不改变实际写入方式；I08/I09 设置
`use_bulk: false` 是为了显式保证 hook 所需的逐 turn 路径，并不造成实际
ingest 路径差异。只有直接使用同步 `ZepMemoryMethod` 时，`use_bulk` 才会
切换 bulk 与逐条写入。

使用 `load_existing_graph=True` 复用 Neo4j graph 时，runner 会跳过所有
episode ingest（`add_episode_call_count=0`），只执行检索和回答。这个模式
适合固定 graph 的 reader/QA 对照，不适合 I08/I09：两者的干预点位于新
episode 写入时的冲突失效处理，必须 fresh ingest 才能触发 hook。

Extraction LLM 使用 `RobustOpenAIGenericClient`（`src/ragbench/methods/memory/_robust_openai_client.py`），继承自 `OpenAIGenericClient`，增加了：
- 多级 JSON 解析回退（code fence 提取 → `raw_decode` → `dirtyjson` → `demjson3` → fragment 修复）
- JSON 解析失败时发送 repair prompt 让 LLM 修正
- 最终 fallback 返回空列表而非抛异常
- entity/edge 数量限制（≤16 entities, ≤24 edges）
- `json_object` 模式（schema 注入 prompt，不依赖 API `json_schema` 约束）

其中 edge normalizer 按当前 Graphiti 版本保留 `source_entity_name` / `target_entity_name`；旧版
`source_entity_id` / `target_entity_id` 输入若没有实体表可供安全映射，则丢弃而不伪造当前 schema。

### 流程

```
prepare_sample(sample):
  for each session:
    for each turn:
      graphiti.add_episode(episode_body=turn, group_id=sample_id, reference_time=t)
  if skip_community is False:
      graphiti.build_communities(group_ids=[sample_id])

answer(query):
  results = graphiti.search_(query, group_ids=[sample_id])
  context = format(retrieved_facts)
  answer = answer_llm.complete(prompt_template.format(context, question))
```

每个 `add_episode` 调用在 `_run_zep_async.py` 中被 try/except 包裹，
单个 episode 的 JSON 解析失败不会中断整个 sample（参考 memory-in-the-llm-era 的做法）。

### Memory benchmark 的 sample-level 生命周期

需要将 memory benchmark 与 document-QA 的两种 corpus 协议区分开：

| 场景 | 一个逻辑 `group_id` 对应的内容 |
|---|---|
| QA question-local | 一道 question 的独立 corpus |
| QA shared-corpus | 整个共享 corpus，所有 questions 共用 |
| Memory benchmark | 一个 conversation/context sample，多个 query 共用 |

LOCOMO loader 按 conversation 返回一个 `Sample`；该 sample 的 `conversation_turns`/`context_docs` 保存完整
conversation，`qa_items` 保存该 conversation 的全部问题。`run_memory_benchmark` 对每个 sample 只调用一次
`prepare_sample()`，然后回答其中的所有 QA。因此它不是“一条 query 一个 corpus”，而是“一个 sample/context 对应多个
query”；多个 conversation 才对应多个逻辑分区。当前 LOCOMO 数据实际返回 10 个 conversation-level samples，
每个 sample 有独立的 `sample_id`。

Zep 在 memory 路径中以 `sample_id` 作为 `group_id` 写入和检索：同一 conversation 的多个 query 复用同一个 graph，
不同 conversation 通过不同 `group_id` 隔离。若将来为 memory benchmark 增加 graph 持久化，state 应记录每个 sample
的 `group_id`，而不是为每个 query 建立 database 或 group。这个结论目前只作为生命周期/隔离协议记录；当前没有计划
在 memory benchmark 上重跑，也不在本次修改中新增其 graph save/load 接口。

### Answer Context 的各粒度 limits

zep 检索返回四种粒度（edges、nodes、episodes、communities），每种粒度独立取 top 条拼入 answer prompt。`top_k` 会显式传给 Graphiti 的 `SearchConfig.limit`；Graphiti 对四种粒度分别应用这个 limit，因此这里的 `top_k` 是 **per-granularity limit**，不是四种结果合计的总上限。answer context 仍沿用 Memory-in-the-LLM-Era 和 MemoryData zep_local 的 5/5/all/3 结构：

| 粒度 | limit | 说明 |
|------|-------|------|
| Edges | 5 | 实体关系（name: fact） |
| Nodes | 5 | 实体节点（name: summary） |
| Episodes | **ALL（在 Graphiti 返回结果内）** | 原始对话轮次（source_description: content）。因此最多为 `top_k` 条；source_ids 仅从此粒度提取 |
| Communities | 3 | 社区摘要（name: summary） |

与 RAG 方法不同，zep 不是"取总共 top-k 个 doc"，而是"每种粒度各取最多 top-k 条，再按 5/5/all/3 组织 context"。这是 Graphiti 的多粒度 SearchResults 结构；edges/nodes/episodes 是不同性质的信息，不在 Graphiti 内混合排序。answer context 按 `Edges → Nodes → Episodes → Communities` 顺序拼接为章节。

## Prompt

### Answer prompt

`_run_zep_async.py` 的 answer prompt 对齐 Memory-in-the-LLM-Era / MemoryData zep_local：

**System prompt:**
```
You are a helpful expert assistant answering user questions from retrieved conversation memories.
Answer briefly and precisely using only the provided context. If the context is insufficient, abstain.

When interpreting memories, use the timestamp to determine when an event happened, not when someone talked about it.

Example:
Memory: (2023-03-15T16:33:00Z) I went to the vet yesterday.
Question: What day did I go to the vet?
Correct answer: March 15, 2023
```

**User prompt:**
```
# CONTEXT
{context_str}

# QUESTION
{question}

Answer briefly and directly based only on the context. The answer should be less than 5-6 words.
```

时序指令和示例来自 Memory-in-the-LLM-Era，MemoryData 有指令无示例。两者都有 "use the timestamp to determine when an event happened, not when someone talked about it"。

`zep.py`（RAGMethod 版本）使用独立的 `DEFAULT_ANSWER_PROMPT`，包含 7 条 numbered instructions，风格不同。当前实际跑的是 `_run_zep_async.py`，`zep.py` 未启用。

### Edge 时间标注

edge 格式化与 MemoryData / Memory-in-the-LLM-Era 对齐：

```
{name}: {fact}(Expired at: ...)(Valid from: ...)(Valid until: ...)
```

三个时间字段均从 Graphiti `EntityEdge` 对象直接读取，无额外处理。

### 方法内部 prompt（Graphiti 自带）

Graphiti 的 entity extraction / edge extraction / community building 使用内置 prompt（`graphiti_core/prompts/`），不可配置。这些 prompt 会调用 `memory_llm` 来完成实体识别和关系推理。

## Graph Database

Graphiti 支持多种图数据库驱动。通过 method config 选择：

### FalkorDB embedded（默认）

无需外部服务，进程内启动图数据库（基于 `redislite`）。

```yaml
falkordb_embedded: true
```

### FalkorDB standalone

```bash
docker run -p 6379:6379 falkordb/falkordb
```

```yaml
falkordb_embedded: false
falkordb_host: localhost
falkordb_port: 6379
```

### Neo4j（对齐 MemoryData / Memory-in-the-LLM-Era）

两个参考实现均使用 Neo4j。需要先启动 Neo4j 服务。

**注意**：zep 的 `add_episode` 涉及多次 LLM/embedding 调用，默认 30s 的事务超时对 7B 模型可能不够（会导致 Connection error），需显式设长：

当前 7B edge-schema 修复后的重跑使用独立容器和 `/raid5/lhz` bind mount，具体启动命令见文末
“Qwen2.5-7B edge-schema 修复后的重跑”一节；不要再使用旧的 7687/7688 端口示例。

### 70B 重跑：将数据库显式放在 `/raid5/lhz`

Docker 默认 anonymous volume 位于根分区 `/var/lib/docker`；一次 70B LOCOMO 运行曾因此耗尽 `/`，导致
Neo4j 返回 `DatabaseUnavailable`。70B 重跑必须使用 `/raid5/lhz` bind mount。下面命令只删除同名旧**容器**，
不删除 `neo4j:5` 镜像：

```bash
docker rm -f -v neo4j-zep-70b 2>/dev/null || true
mkdir -p /raid5/lhz/neo4j-zep-70b/{data,logs}

docker run -d --name neo4j-zep-70b \
    -p 7691:7687 -p 7478:7474 \
    -e NEO4J_AUTH=neo4j/neo4jneo4j \
    -e NEO4J_dbms_transaction_timeout=300s \
    -e NEO4J_db_transaction_timeout=300s \
    -v /raid5/lhz/neo4j-zep-70b/data:/data \
    -v /raid5/lhz/neo4j-zep-70b/logs:/logs \
    neo4j:5
```

对应实验配置使用 `neo4j_uri: bolt://localhost:7691`。

默认为 FalkorDB embedded（最方便本地跑）。需对齐参考仓库时切换到 Neo4j。

**Neo4j Community Edition 注意**：不支持 `CREATE DATABASE`，并行实验需不同端口映射各自容器。每次重跑同容器需 `docker rm -f` 清除旧数据。

## 服务启动（Neo4j 模式）

zep 使用 Neo4j 时需要两个额外服务：

```bash
# 1. Neo4j 图数据库（上面已说明）
docker ps | grep neo4j-zep  # 确认运行中

# 2. Embedding 服务（port 7999，用于 Graphiti 的 node dedup）
nohup .venv-zep/bin/python scripts/serve_openai_embeddings.py \
    --model /raid5/zhiyangli/model/all-MiniLM-L6-v2 \
    --port 7999 \
    --device cpu \
    > /tmp/embedding_7999.log 2>&1 &

# 验证
curl http://localhost:7999/v1/embeddings -X POST -H "Content-Type: application/json" \
    -d '{"input":"test","model":"test"}' | python3 -c "import sys,json; print(len(json.load(sys.stdin)['data'][0]['embedding']))"
# 预期输出: 384
```

LLM 服务（port 8005 for 7B / 8008 for 14B）按现有 vLLM 起即可。

### 时间戳解析

`reference_time` 是 Graphiti 时序推理的关键输入。`_parse_timestamp` 按顺序尝试以下格式，均失败则 `raise ValueError`（不静默回退）：

1. **LOCOMO**: `"%I:%M %p on %d %B, %Y"`（如 `"1:56 pm on 8 May, 2023"`）
2. **LongMemEval**: `"%Y/%m/%d (%a) %H:%M"`（如 `"2023/05/20 (Sat) 02:21"`）
3. **ISO-8601**: `datetime.fromisoformat` 兜底

### Group ID 隔离

每个 sample 使用其 `sample_id` 作为 `group_id`，实现 graph partition 级别的隔离。不同 sample 的实体/边不会互相干扰。

## 检索召回率支持（source_ids 传递）

### 方案

Zep 每个 turn 作为一个 episode 插入 Graphiti，episode 的 `name` 字段为 `"Turn {turn_id}"`（turn_id 即 dia_id 或 `{session_id}:{turn_index}`）。检索时从 episode 的 `name` 中 parse turn_id，写入 `Document.metadata["source_ids"]`。

粒度是 **turn 级**（1 episode = 1 turn）。这是四种 memory 方法中最精确的 source_ids 粒度。

与 MemoryData 的 zep 实现对比：MemoryData 用 chunk 级 `[LOCOMO_META]` text marker 嵌入 source_ids，query 时 regex parse 回来。我们的实现更干净——不污染文本，直接利用 episode name 元数据字段。

### 改动点

**`_run_zep_async.py`**：
1. `extract_docs` 对 episode 从 `item.name` parse turn_id → `metadata["source_ids"]`，对 edge/node/community 写空列表。
2. `process_sample` 额外提取 `episode_source_id_groups` 写入 `trace.extra`，**独立于 `retrieved_docs` 的混合排序**，对齐 MemoryData 仅对 episode 计算 recall 的做法。

**`scripts/eval_retrieval_recall.py`**：
- `_detect_retrieval_mode` 和 `_compute_recall_for_trace` 优先检查 `trace.extra.episode_source_id_groups`，存在则直接用它算 recall，跳过 `retrieved_docs[*].metadata.source_ids` 的提取。

### 注意

- **answer context 与 recall 解耦**：`search_ctx` 保持 Edges → Nodes → Episodes → Communities 章节拼接（给 LLM 看的 prompt），顺序不受 `extract_docs` 影响。
- **edge/node 无 source_ids**：Graphiti 的 entity/edge 通过 LLM extraction 跨多个 turn 聚合而成，无法映射回单个 turn_id。只有 episode 可以 1:1 映射。
- **完整 trace 需要重跑**：现有 zep traces 不含 `metadata.source_ids` 字段。

## Trace 指标

| 字段 | 记录 |
|------|------|
| `retrieved_docs` | 每个 doc 含 `doc_id`、`text`、`score`、`metadata.source`（edge/node/episode/community）、`metadata.source_ids`（episode 为 [turn_id]，其他为空列表） |
| `prompt` | 完整 answer prompt |
| `raw_completion` | LLM 原始输出 |
| `token_usage` | LLM 调用的 prompt_tokens + completion_tokens |
| `latency_ms` | 总耗时 |
| `extra.llm_latency_ms` | Answer LLM 调用耗时 |
| `extra.search_latency_ms` | Graphiti 检索耗时 |
| `extra.n_edges/n_nodes/n_episodes/n_communities` | 各类型检索结果数 |
| `extra.prepare_latency_ms` | 数据摄入耗时 |
| `extra.add_episode_call_count` | add_episode 调用次数 |
| `extra.build_communities_latency_ms` | 社区构建耗时 |

## 环境

使用单独的 `.venv-zep` 环境，Python ≥ 3.12（falkordblite 嵌入式要求）。

注意：本项目的 `pyproject.toml` 中 `requires-python = ">=3.10,<3.12"`，但 falkordblite 要求 Python ≥ 3.12。因此安装主项目时需要用 `--no-build-isolation` 跳过该版本限制。

创建步骤：

```bash
# 如没有 Python 3.12，先安装
uv python install 3.12

cd /path/to/LLM-KnowledgeArena

# 创建虚拟环境
uv venv .venv-zep --python 3.12

# 安装 graphiti（falkordblite 嵌入式）
uv pip install --python .venv-zep/bin/python -e third_party/graphiti[falkordblite]

# 安装主项目（跳过 pyproject.toml 的 requires-python 版本限制）
uv pip install --python .venv-zep/bin/python hatchling editables
uv pip install --python .venv-zep/bin/python -e . --no-build-isolation
```

如果使用独立 FalkorDB 服务而非嵌入式（Python 3.11 也可用）：

```bash
docker run -p 6379:6379 falkordb/falkordb
uv pip install --python .venv-zep/bin/python -e third_party/graphiti[falkordb]
```

如果使用独立 FalkorDB 服务而非嵌入式（Python 3.11 也可用）：

```bash
docker run -p 6379:6379 falkordb/falkordb
uv pip install --python .venv-zep/bin/python -e third_party/graphiti[falkordb]
```

### LOCOMO 评估命令

```bash
# 7B
bash scripts/eval_memory_predictions.sh \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/zep__locomo__qwen2.5-7b-instruct__seed42__top10__20260710-1920.jsonl \
    --benchmark locomo \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8005/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# 14B
bash scripts/eval_memory_predictions.sh \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/zep__locomo__qwen2.5-14b-instruct__seed42__top10__20260710-1920.jsonl \
    --benchmark locomo \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8005/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

### 评估 Retrieval Recall

```bash
# zep 的 recall 从 episode 粒度独立计算（不混合 node/edge）
.venv-zep/bin/python scripts/eval_retrieval_recall.py \
    --benchmark locomo \
    --predictions {predictions_dir}/{run_id}.jsonl \
    --traces {traces_dir}/{run_id}.jsonl \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --data-path /raid5/zhiyangli/benchmark/locomo/data/locomo10.json
```

评估逻辑：`_detect_retrieval_mode` 优先检测 `trace.extra.episode_source_id_groups`，直接从 episode 结果计算 recall（对齐 MemoryData 仅对 episode 算 recall 的做法）。node/edge 的 source_ids 为空，不参与计算。

## 已知限制和性能分析

### 已修复问题

0. **Graphiti edge schema 兼容性（已修复）**：旧版 robust client 参考了 Graphiti 0.24.x / MemoryData
   的 `source_entity_id` / `target_entity_id` 格式，但本项目 submodule 为 0.29.2，模型按 prompt 返回
   `source_entity_name` / `target_entity_name`。旧 normalizer 会把合法 edge 静默转换为空列表，因此旧
   结果中的 `RELATES_TO=0` 不能证明模型没有抽取关系。当前仅修改本项目 adapter，保留新版 Graphiti
   schema，不修改 `third_party/graphiti`；对应的 name-based schema 单元测试见
   `tests/unit/test_methods/test_zep_edge_schema.py`。

以下问题已通过参考 MemoryData 和 memory-in-the-llm-era 的实现得到解决：

1. **JSON 解析错误（已修复）**：Qwen2.5-7B 生成的长结构化 JSON 经常格式不合法。原版 `OpenAIGenericClient` 仅做 `json.loads`，失败后触发 4 次指数退避 retry（5~120s），在 temperature=0 时输出确定性地相同，retry 毫无意义。
   - **修复**：引入 `RobustOpenAIGenericClient`（`src/ragbench/methods/memory/_robust_openai_client.py`），继承 `OpenAIGenericClient`，增加：
     - 多级 JSON 解析回退：code fence 提取 → `json.loads` → `raw_decode` → `dirtyjson` → `demjson3` → fragment 平衡修复 → 截断重试
     - 解析失败时发送 repair prompt 让 LLM 自行修正 JSON
     - 最终 fallback 返回空列表（不抛异常）
     - entity/edge 数量限制（≤16 entities, ≤24 edges），减少输出长度
     - `json_object` 模式替代 `json_schema`，schema 注入 prompt（对本地 vLLM 更友好）
   - 同时将 extraction LLM 的 temperature 从 graphiti 默认的 1 改为 `memory_llm_temperature: 0.0`

2. **单个 episode 失败阻断整个 sample（已修复）**：
   - `_run_zep_async.py` 中每个 `add_episode` 调用被 try/except 包裹，失败只跳过当前 turn（参考 memory-in-the-llm-era 的做法）

3. **Community building O(N²) 时间（已优化）**：
   - `skip_community: true`（默认），直接跳过 `build_communities`（参考 MemoryData 的做法）

### 实测数据（修复后，Neo4j + Qwen2.5-7B, 3 样本）

| 样本 | prep 时间 |
|------|-----------|
| 001be529 | 588s (~10min) |
| 0100672e | 368s (~6min) |
| 01493427 | 521s (~9min) |
| **平均** | **493s (~8.2min)** |

prep 时间包括 add_episode（LLM entity/edge extraction）和 embedding。search + answer 每个 query 只需 0.6-10.4s。

### 预期全量耗时

| 实验 | 样本数 | 预估耗时 |
|------|--------|----------|
| LOCOMO | 10 | ~1.5-2.5 小时（turn 数更多） |
| LME sample100 | 100 | ~13.7 小时 |
| LME 全量 | ~2083 | ~285 小时（~12 天） |

瓶颈仍然是每个 episode 的 LLM entity extraction，在 7B 模型上每次 10-30s。

### 根因

Graphiti 的 entity extraction 是为**大模型（GPT-4 级别）** 设计的，在 7B 模型上：
- 生成长结构化 JSON（实体列表、关系列表）不稳定
- 长 prompt 下生成质量下降，触发重试
- 每次 LLM 调用耗时长

原论文能跑通全量 LongMemEval 是因为使用了更快的商业 API。

### Async Runner（独立入口）

Graphiti SDK 是纯 async 的，而框架 `RAGMethod` 接口是同步的。直接通过 `loop.run_until_complete()` 在主线程桥接 async 会导致长时间运行后的 future 堆积甚至死锁。

因此 Zep 实现在框架 adapter（`zep.py`）之外维护了一个纯 async runner：

```text
src/ragbench/methods/memory/_run_zep_async.py
```

该文件包含完整的 async ingest → community building → search → answer 流程，不经过 `RAGMethod` 接口。`scripts/run_zep_locomo.py` 和 `scripts/run_zep_longmemeval.py` 都导入并调用它。

Zep 的 Graphiti ingest LLM 开销由 adapter 侧的 `RobustOpenAIGenericClient` 直接读取每次
OpenAI-compatible response 的 `usage` 并计时。每个 sample 在 ingest 开始时 reset，完成后将
`prepare_latency_ms`、`prepare_llm_prompt_tokens`、`prepare_llm_completion_tokens`、
`prepare_llm_total_tokens`、`prepare_llm_call_count` 及对应的 `ingest_*` 别名写入 trace；
runner 同时写入 `metadata/{run_id}.jsonl` 并在 metrics 汇总。统计包含 Graphiti 内部的
extraction/dedup/community/repair/retry LLM 请求；embedding、Neo4j 写入包含在 wall-clock
ingest latency 中，但不冒充 LLM token。

### 可选优化

- **跳过 `build_communities`**：省掉 ~50 次 LLM 调用/sample，速度提升 ~3x，但丢失社区摘要信息
- **使用更快的 LLM**：如果有 72B 或更强模型可大幅提速
- **限制实体抽取粒度**：通过 `entity_types` / `excluded_entity_types` 减少抽取实体数

### 残留问题

- 框架 sync bridge 的 `loop.run_until_complete()` 在长时间运行后可能有 pending future 问题，建议用纯 async runner（`scripts/run_zep_locomo.py` / `run_zep_longmemeval.py`）
- 退出时 redislite 的 `RuntimeWarning: coroutine shutdown was never awaited` 无害
- **70B Llama-3 LOCOMO 旧运行无效（已定位）**：`zep__locomo__meta-llama-3-70b-instruct__seed42__top10__20260801-1708` 的 1,986 条 trace 均为 `add_episode_call_count=0`、无检索/answer prompt。根因不是 JSON decode：Graphiti 默认将每次内部抽取调用的 `max_tokens` 设为 16,384；8010 的 Llama-3-70B-Instruct 服务总 context window 为 8,192，连首条 episode（约 2,176 input tokens）也因预留 16K output 而被 vLLM 以 400 拒绝。`memory_llm_max_tokens` 默认保持 16,384 以复现旧配置；70B LoCoMo YAML 显式设为 1,024。隔离 smoke 已验证前 8 个 turn 可以完成 ingest、检索并回答 `LGBTQ support group.`。`RobustOpenAIGenericClient` 的 JSON repair 仍较 MemoryData `zep_local` 少 `NodeResolutions` / `EntitySummary` 的 schema normalization 与 fallback，后续正式重跑时仍应留意该独立风险。该 runner 同时已改为优先读取框架统一的 `qa["answers"]`（保留旧 `qa["answer"]` fallback）。

## Llama 3 70B-Instruct LOCOMO（正式运行）

使用 embedding API `7999` 和隔离 Neo4j `bolt://localhost:7691`。

```bash
CUDA_VISIBLE_DEVICES='' PYTHONUNBUFFERED=1 .venv-zep/bin/python scripts/run_zep_locomo.py --config configs/experiments/zep_locomo_llama3_70b_instruct.yaml
```

## Llama 3 70B-Instruct MAB-LME（正式运行）

与 LoCoMo 复用 embedding API `7999` 和隔离 Neo4j `bolt://localhost:7691`；Neo4j 容器
`neo4j-zep-70b` 必须运行，且其 data/log bind mount 保持在 `/raid5/lhz/neo4j-zep-70b`。70B Llama
服务的总 context 为 8192，因此该配置将 Graphiti 的 `memory_llm_max_tokens` 限为 1024，并将
`extraction_input_budget_tokens=7000`。后者只控制 Graphiti 的主 entity/edge extraction prompt：对
默认按时间取到的最多 10 条 previous episodes，从最近者开始累积到 7000-token 输入预算；current turn
始终原样保留。该行为通过 `add_episode(previous_episode_uuids=...)` 在我们的 async adapter 中实现，不修改
Graphiti submodule，也不改变 `null` 默认值下的 7B / 原始 Graphiti 行为。trace 的
`extra.ingestion_previous_context_budget` 会汇总候选、实际送入、丢弃的 previous context 数量及实际 token 数。

离线归因显示，90 条 70B MAB 主 extraction 超窗候选的固定 prompt 为 2,926 tokens、current turn 仅增加
36--803 tokens，而 previous-10 增加 3,475--4,710 tokens；去掉 previous context 后 90/90 都能为 1024-token
completion 留出空间。因此优先约束 previous context，而非截断这次要抽取的 current turn。

### 已知限制：MAB-LME 的 Graphiti node dedup 仍可超出 8K

2026-08-13 的真实 70B MAB 诊断表明，上述 adapter 侧处理能避免主 extraction 的 previous-episode
超窗，但不能约束 `Graphiti.add_episode()` 内部后续的 `dedupe_nodes.nodes` 请求。该 prompt 会把 current
episode、previous episodes、刚抽取的实体以及从图中检索到的候选实体一并装入；Graphiti 源码没有按目标模型
context window 做统一预算。将 `extraction_input_budget_tokens` 从正式配置的 7000 进一步下调至 5000 的
临时诊断中，三个原本失败的 turns 仍分别产生
7,420、8,587、7,838 **input tokens**（对应的 user message 为约 29.7K、33.1K、30.0K 字符）；前两项再加
1024-token completion reservation 或输入本身已超过 Llama-3-70B-Instruct 的 8,192-token 服务窗口，因而被
vLLM 400 拒绝并使该 episode skip。

我们没有进一步裁剪 Graphiti 的实体候选或修改 third-party dedup 语义：这会改变方法核心的图去重行为，而不再是
通用的调用适配。因此 Llama-3-70B-Instruct 上的 Zep MAB-LME 仅保留为故障诊断，不视为有效正式结果。此限制是
Graphiti/Zep 实现未适配小 context window 的工程问题；7B 配置仍为预算 `null`，不受该 70B 专用改动影响。

与 Letta 和另一个 Zep benchmark run 串行执行：

```bash
CUDA_VISIBLE_DEVICES='' TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 .venv-zep/bin/python scripts/run_zep_longmemeval.py --config configs/experiments/zep_mab_lme_llama3_70b_instruct.yaml
```
## Llama 3 70B-Instruct 结果评估

当前已有的 70B LOCOMO artifacts 均在诊断/无效状态；若重跑得到有效 `RID`，填写实际的 `RID` 后运行：

```bash
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; RID=<run_id>; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' bash scripts/eval_memory_predictions.sh --benchmark locomo --categories 1,2,3,4 --predictions "$R/predictions/$RID.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8009/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

## Qwen2.5-7B edge-schema 修复后的重跑

这次正式重跑不复用已有 Neo4j 数据库。使用独立容器 `neo4j-zep-7b-rerun`，Bolt 地址为
`bolt://localhost:7700`，Browser 地址为 `http://localhost:7500`，数据与日志分别保存在
`/raid5/lhz/neo4j-zep-7b-rerun/data` 和 `/raid5/lhz/neo4j-zep-7b-rerun/logs`。LLM 使用
8009，embedding API 使用 7994；Neo4j 事务超时为 300 秒。两个 benchmark 串行执行，run ID 由 runner 自动生成。
smoke 使用的是另一套临时 Neo4j（7720/7520），不会与本次正式运行混用。

当前 7B 正式配置使用 `extraction_input_budget_tokens=28000` 和
`memory_llm_max_tokens=2048`。前者限制主 extraction 请求中可带入的 previous-episode
上下文，保留 current episode 原文；后者限制 Graphiti 内部 extraction/dedup 请求的输出预留。
Qwen2.5-7B-Instruct 的 32K context 下，两个长样例 smoke 均无 400、skip 或空回答，但正式结果
仍需以实际 run trace 为准。

这两个外部服务需要在 runner 之前启动；runner 本身不会启动或管理它们：

```bash
# Qwen2.5-7B-Instruct answer/extraction LLM（8009）
python -m vllm.entrypoints.openai.api_server \
    --model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct \
    --host 0.0.0.0 \
    --port 8009

# Graphiti node/edge dedup embedding API（7994，当前使用 cuda:0）
CUDA_VISIBLE_DEVICES=0 .venv-zep/bin/python scripts/serve_openai_embeddings.py \
    --model /raid5/zhiyangli/model/all-MiniLM-L6-v2 \
    --host 127.0.0.1 \
    --port 7994 \
    --device cuda:0
```

可用下面的请求确认 embedding 服务返回 384 维向量：

```bash
curl http://localhost:7994/v1/embeddings -X POST \
    -H "Content-Type: application/json" \
    -d '{"input":"test","model":"all-MiniLM-L6-v2"}' \
    | python3 -c "import sys,json; print(len(json.load(sys.stdin)['data'][0]['embedding']))"
```

如果需要从空实例重新创建服务：

```bash
docker rm -f neo4j-zep-7b-rerun
docker run -d --name neo4j-zep-7b-rerun \
    -p 7700:7687 -p 7500:7474 \
    -e NEO4J_AUTH=neo4j/neo4jneo4j \
    -e NEO4J_dbms_transaction_timeout=300s \
    -e NEO4J_db_transaction_timeout=300s \
    -v /raid5/lhz/neo4j-zep-7b-rerun/data:/data \
    -v /raid5/lhz/neo4j-zep-7b-rerun/logs:/logs \
    neo4j:5
```

```bash
cd /home/lhz/code/LLM-KnowledgeArena
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
.venv-zep/bin/python scripts/run_zep_locomo.py --config configs/experiments/zep_locomo_7b_edgefix.yaml && \
.venv-zep/bin/python scripts/run_zep_longmemeval.py --config configs/experiments/zep_mab_lme_7b_edgefix.yaml
```

LoCoMo 的配置只运行 C1--C4；MAB-LME 使用当前 MAB loader。两个配置均指向全新的 Neo4j，
因此不会混入旧 Zep/DocQA 实验中的同名 sample group 数据。LoCoMo 的过滤现在在共享 async
runner 的 QA loop 内生效：完整 conversation 仍只 ingest 一次，但 Cat5 不会再发起 search/answer
请求，`metrics.n_questions` 也只统计 C1--C4。这样可以正确计入“共享 ingestion + C1--C4 查询”的总耗时。

### 2026-08-10：70B 归档 run 的 simplified 重评估

选择修复后且非空的 LoCoMo（C1--C4）RID `zep__locomo__meta-llama-3-70b-instruct__seed42__top10__20260806-1146` 和 MAB-LME RID `zep__mab_lme__meta-llama-3-70b-instruct__seed42__top10__20260806-2337`。后者仍有 Graphiti extraction 超 8K 的已知缺陷，因此 simplified 分数仅作故障归档。两者使用 8009 Qwen2.5-7B-Instruct；LoCoMo 必须加 `--categories 1,2,3,4`。
## 2026-08-16：Qwen2.5-14B 刷新结果评估

使用 Qwen2.5-7B-Instruct @ `8006` 做 MAB-LME simplified 评估。LoCoMo 的本次 prediction 意外含 C5：runner 仅过滤 sample、而未把 `include_categories` 传入后续 QA loop。因此评估与开销统计必须显式限定 C1--C4，不能使用 run summary 的 1986-QA 聚合值。

```bash
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; M=/raid5/zhiyangli/model/Qwen2.5-7B-Instruct; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 bash scripts/eval_memory_predictions.sh --benchmark mab_lme --predictions "$R/predictions/zep__mab_lme__qwen2.5-14b-instruct__seed42__top10__20260813-1427.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8006/v1 --simplify-model "$M"
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; M=/raid5/zhiyangli/model/Qwen2.5-7B-Instruct; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 bash scripts/eval_memory_predictions.sh --benchmark locomo --categories 1,2,3,4 --predictions "$R/predictions/zep__locomo__qwen2.5-14b-instruct__seed42__top10__20260814-1407.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8007/v1 --simplify-model "$M"
```

## 2026-09：LoCoMo 独立 graph 构建（8008/8012 并行，已完成）

不复用上一轮 `partial` graph；本轮使用独立 workspace：

```text
LLM:            8008 / 8012
Embedding:      8008 → 7994；8012 → 7995
Neo4j Bolt:     bolt://localhost:7743
Neo4j data:     /raid5/lhz/neo4j/zep/locomo/qwen25-7b-parallel-8008-8012/data
Graph manifest: /raid5/lhz/neo4j/zep/locomo/qwen25-7b-parallel-8008-8012/graph_state.json
Config:         configs/experiments/zep_locomo_graph_parallel_8008_8012.yaml
```

实际运行信息：

```text
Run ID:         zep__locomo__qwen25-7b__graph-parallel__ports8008-8012__20260922-094532
Result root:    /raid5/zhiyangli/LLM-KnowledgeArena-Results/parallel/zep__locomo__qwen25-7b__graph-parallel__ports8008-8012__20260922-094532
Neo4j container: neo4j-zep-locomo-parallel-8008-8012
Status:         complete
Samples:        10/10 completed；episode_errors=0
```

本轮 graph 数据和 manifest 已可复用；两个 worker 各处理 5 个不重叠 sample。构建阶段只有
prepare 开销，没有 answer-stage 开销。两个 worker 合计 prepare LLM calls `23,838`，prompt
tokens `49,212,659`，completion tokens `1,926,208`，total tokens `51,138,867`；累计
prepare latency `23,940,551 ms`。worker 的明细仍保存在上述 `Result root` 下的
`worker-8008-*`、`worker-8012-*` 目录。

启动前先完成一次 Neo4j schema/index 初始化，再运行：

```bash
cd /home/lhz/code/LLM-KnowledgeArena
.venv-zep/bin/python scripts/init_zep_neo4j_schema.py \
    --uri bolt://localhost:7743 \
    --database neo4j

TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 \
.venv-zep/bin/python scripts/run_zep_locomo_parallel.py \
    --config configs/experiments/zep_locomo_graph_parallel_8008_8012.yaml \
    --ports 8008,8012 \
    --embedding-base-urls http://localhost:7994/v1,http://localhost:7995/v1
```

## 2026-09：MAB-LME 独立 graph 构建（8006/8009/8012 并行，已完成）

本轮不复用旧的 Zep graph，使用全新的 Neo4j workspace。MAB-LME 的 5 个 context sample
按 `2/2/1` 分到三个 worker，每个 sample 只由一个端口负责；Graphiti 的 `group_id` 为
MAB-LME `sample_id`，因此不同 sample 的 graph 数据保持隔离。

```text
Run ID:          zep__mab_lme__qwen25-7b__graph-parallel__ports8006-8009-8012__20260923-010503
Status:          complete
LLM:             8006 / 8009 / 8012
Embedding:       8006 → 7996；8009 → 7997；8012 → 7998（均为 GPU4 独立服务）
Neo4j container:  neo4j-zep-mab-lme-parallel-8006-8009-8012
Neo4j Bolt:      bolt://localhost:7744
Graph data:      /raid5/lhz/neo4j/zep/mab_lme/qwen25-7b-parallel-8006-8009-8012/data
Graph logs:      /raid5/lhz/neo4j/zep/mab_lme/qwen25-7b-parallel-8006-8009-8012/logs
Graph manifest:  /raid5/lhz/neo4j/zep/mab_lme/qwen25-7b-parallel-8006-8009-8012/graph_state.json
Result root:     /raid5/zhiyangli/LLM-KnowledgeArena-Results/parallel/zep__mab_lme__qwen25-7b__graph-parallel__ports8006-8009-8012__20260923-010503
Config:          configs/experiments/zep_mab_lme_graph_parallel_3port.yaml
```

本轮 5/5 个 sample 完成，`episode_errors=0`，manifest 为 `complete`，可用于后续 graph
复用。三个 worker 的输入、metadata、metrics 和日志分别位于上述 `Result root` 下的
`worker-8006-0`、`worker-8009-1`、`worker-8012-2` 目录。构建阶段为 graph-only，因此没有
answer-stage 开销；详细 prepare token/latency 统计保存在各 worker 的 `metrics/*.json` 和
`metadata/*.jsonl` 中。

## 2026-10-03：Qwen3.5-27B graph-reuse 串行实验

本轮只替换 answer/extraction LLM，复用上一轮已经完成的 Qwen2.5-7B graph，不重新 ingest。
八个 benchmark 按 LoCoMo、MAB-LME、2Wiki、HotpotQA、GraphRAG medical、GraphRAG novel、
NQ-REAR、MSRS-Story 的顺序串行运行。统一配置如下：

```text
Zep runner:       .venv-zep/bin/python（Python 3.12.13）
Answer LLM:       qwen35-27b @ http://127.0.0.1:8013/v1
Model path:       /raid5/zhiyangli/model/Qwen3.5-27B
Tokenizer:        /raid5/zhiyangli/model/Qwen3.5-27B（所有 runner 显式传入）
Embedding:        .venv-zep/bin/python serve_openai_embeddings.py
Embedding model:  /raid5/zhiyangli/model/all-MiniLM-L6-v2
Embedding API:    http://127.0.0.1:8020/v1（384 维，GPU 7）
Thinking:         disabled
Queue tmux:       qwen35-zep-graph-reuse-8013
Queue log:        /tmp/qwen35-zep-graph-reuse-8013.log
Queue script:     scripts/run_qwen35_zep_graph_reuse_serial.sh
Resume point:     START_FROM=2wiki（用于已完成 LoCoMo/MAB 后续跑）
```

启动队列的命令为：

```bash
tmux new-session -d -s qwen35-zep-graph-reuse-8013 \
  'cd /home/lhz/code/LLM-KnowledgeArena && exec ./scripts/run_qwen35_zep_graph_reuse_serial.sh > /tmp/qwen35-zep-graph-reuse-8013.log 2>&1'
tmux new-window -t qwen35-zep-graph-reuse-8013 -n monitor \
  'tail -F /tmp/qwen35-zep-graph-reuse-8013.log'
```

脚本中的 LoCoMo/MAB runner 仍保持原来的 `.venv-zep/bin/python -u scripts/run_*.py --config ...`
格式，只额外传入 `--llm-model qwen35-27b`、8013、8020、`--disable-thinking` 和
`--load-graph-state`。graph manifest 与 Neo4j 映射如下：

Document-QA runner 也显式传入 `--tokenizer-model /raid5/zhiyangli/model/Qwen3.5-27B`，
覆盖配置中原有的 Qwen2.5-7B tokenizer。这样即使 runner 初始化输入预算器，也不会把
服务名 `qwen35-27b` 当作 Hugging Face 仓库名；本轮仍通过 `--load-graph-state` 跳过实际
document ingest，检索和答案流程不变。

```text
LoCoMo       7743  /raid5/lhz/neo4j/zep/locomo/qwen25-7b-parallel-8008-8012/graph_state.json
MAB-LME      7744  /raid5/lhz/neo4j/zep/mab_lme/qwen25-7b-parallel-8006-8009-8012/graph_state.json
2Wiki        7827  /raid5/lhz/neo4j/zep/2wikimultihopqa/qwen25-7b/run-8009-20260911/graph_state.json（复用备用端口；原 7727 被其它容器占用）
HotpotQA     7725  /raid5/lhz/neo4j/zep/hotpotqa/qwen25-7b/graph-v3-8006/graph_state.json
GRAG medical 7804  /raid5/lhz/neo4j/zep/graphrag-bench/medical/qwen25-7b-20260912/state/graph_state.json（备用端口；原 7704 被 Mem0-G 占用）
GRAG novel   7805  /raid5/lhz/neo4j/zep/graphrag-bench/novel/qwen25-7b-20260912/state/graph_state.json（备用端口）
NQ-REAR      7728  /raid5/lhz/neo4j/zep/nq-rear/qwen25-7b-8006-20260913/state/graph_state.json
MSRS-Story   7729  /raid5/lhz/neo4j/zep/msrs-story/qwen25-7b-8006-20260913/state/graph_state.json
```

上述八个 manifest 在启动前均已确认 `status=complete`，并且对应 Neo4j 服务均已监听。
`.venv-zep` 只负责 Zep/Graphiti runner；27B vLLM 使用独立的
`/raid5/lhz/venv/qwen35-vllm` 环境，当前版本为 `vllm 0.30.1rc1.dev144+g5ff3bbfb0`，
因此不会把 Zep 依赖和 vLLM 依赖混在一起。

### 2026-10-03：27B 与 7B 输出风格差异的核查

GraphRAG-Bench medical/novel 的较低分数不是检索图没有复用成功。需要注意，GraphRAG-Bench
loader 将样本级 `supporting_doc_ids` 留空，因此不能用该字段证明检索一致；直接比较两轮
trace 中的 `retrieved_docs` 文本集合后，medical 的 1000/1000 题、novel 的 999/999 个
共同题目的检索文本集合一致，只是返回顺序可能不同。2Wiki、HotpotQA、NQ-REAR 和
MSRS-Story 的样本级 supporting-doc 对比也分别是 1000/1000、1000/1000、1000/1000、
260/260 一致。因此在这些对比中，主要变化发生在 answer LLM，而不是图检索结果。

注意：早期分析曾误用了 2026-08-24 的旧 2Wiki run（EM/F1=42.40%/50.83%）和
2026-08-22 的旧 HotpotQA run（EM/F1=54.50%/67.71%）。这两轮已经被主表明确标记为
旧结果，不应作为当前 7B baseline。下面的判断统一使用主表登记的 2026-09-11/13/14
结果：2Wiki 29.70%/36.63%、HotpotQA 40.80%/51.99%、NQ-REAR 43.40%/55.46%、
MSRS-Story F1/ROUGE-L=25.49%/15.31%。

在统一 prompt、关闭 thinking 的条件下，Qwen3.5-27B 在短答案/事实抽取任务上表现出更
保守的答案选择倾向：更容易输出 `Not mentioned in the provided context`、`No information
provided` 等拒答，或者选择上下文中不对应问题的实体。典型例子包括：

| benchmark | 7B 输出 | 27B 输出 | 说明 |
|---|---|---|---|
| GraphRAG medical | `Stage 0 ... innermost layer...` | `Not mentioned in the provided context` | 文档相同，但 27B 没有抽取已有事实 |
| GraphRAG novel | `Normandy` | `Gharb` | 27B 选择了错误地点实体 |
| 2Wiki | 部分样本出现拒答 | 27B 也出现拒答，但总体 F1 高于主表 7B | 同一 supporting documents |
| HotpotQA | 部分样本出现拒答 | 27B 也出现拒答，但总体 F1 略高于主表 7B | 同一 supporting documents |

拒答样式的粗略计数如下（按 prediction 文本关键词统计，不是正式指标）：

| benchmark | 7B | 27B |
|---|---:|---:|
| GraphRAG medical | 0.2% | 3.0% |
| GraphRAG novel | 0.5% | 3.9% |
| 2Wiki | 1.6% | 13.4% |
| HotpotQA | 1.0% | 4.7% |
| NQ-REAR | 0.4% | 3.0% |
| MSRS-Story | 4.2% | 9.2% |

因此更准确的表述是：27B 的保守倾向在多个 benchmark 都能观察到，但不一定都会转化为
总体指标下降。现有主表对齐的 27B/7B 结果显示：

- 2Wiki 上 27B 的 EM/F1 为 40.50%/46.40%，高于主表 7B 的 29.70%/36.63%；HotpotQA
  上 27B 的 EM/F1 为 42.40%/53.97%，也略高于 7B 的 40.80%/51.99%。这说明拒答率
  增加并不必然压过 27B 在实体选择和多跳整合上的收益。
- NQ-REAR 上两者 F1 接近（27B 43.22% vs 7B 43.40%），但 27B EM 较低（33.50% vs
  43.40%），说明 27B 可能给出部分匹配答案，却更少产生完全匹配的短答案。
- GraphRAG-Bench medical 全部是 Fact Retrieval，且使用 token-level F1/ROUGE-L；
  27B 更短的答案、漏掉并列事实和拒答会被直接惩罚，因此现象最容易观察到。
- GraphRAG-Bench novel 是混合任务。27B 在 Complex Reasoning 和 Contextual Summarize
  子类上高于 7B，但在 Fact Retrieval（27B 21.76% vs 7B 28.01% F1）和 Creative
  Generation（8.70% vs 21.91%）上更差，整体下降主要由事实抽取样本造成。具体而言，
  491 个 Fact Retrieval 样本带来约 −3.07 个百分点的总体贡献，297 个 Complex Reasoning
  样本带来约 +1.14 个百分点，178 个 Contextual Summarize 带来约 +0.43 个百分点，
  34 个 Creative Generation 再带来约 −0.45 个百分点，合计约 −1.94 个百分点。
- 因此 GraphRAG-Bench 并非完全没有多跳收益：在其 297 个 Complex Reasoning 样本上，
  27B F1 为 27.07%，高于 7B 的 23.22%。只是 medical 当前选取的 1000 题全是 Fact
  Retrieval，novel 也有 491/1000 是 Fact Retrieval；多跳收益被题型占比和短答案抽取
  损失抵消。
- 2Wiki/HotpotQA 与 GraphRAG-Bench 的相似性主要体现在需要跨证据整合，但当前 Zep 主表
  的 2Wiki/HotpotQA gold answer 平均约 2.4 词，27B 只需输出一个短实体/短答案即可获得
  EM/F1；GraphRAG medical 的 gold answer 平均约 11 词，novel Fact Retrieval 平均约
  6.3 词，且 F1/ROUGE-L 更奖励覆盖完整答案。因此同样的多跳能力在 GraphRAG-Bench
  上会被“回答过短/漏掉事实”更强地惩罚。
- MSRS-Story 是长篇叙事生成任务，且两轮都使用专门的 long-form prompt（明确要求 coherent
  summary、include relevant details、`answer_max_tokens=1024`，并要求不要强制输出短实体）。
  在这个 prompt 下，27B 平均输出约 237 词，7B 约 111 词；27B 的 token recall 为
  17.91%，高于 7B 的 12.45%，但 precision 较低（16.70% vs 24.57%）。因此其更完整的
  长答案使整体 F1 从 25.49% 提升到 28.63%，ROUGE-L 从 15.31% 提升到 15.95%。这
  说明“27B 偏短”不是模型的固定属性，而是依赖任务和 prompt；更准确地说，27B 在短答案
  事实抽取 prompt 下更保守，在明确要求长篇综合时会生成更长答案。

结论：本轮现象应记录为 **Qwen3.5-27B 的输出策略具有任务/Prompt 条件性：在短答案事实
抽取场景下更容易保守拒答，GraphRAG-Bench 的事实抽取指标把这种差异放大；在明确要求
长篇综合的 MSRS-Story prompt 下则会生成更长、更高 recall 的答案**。但在 2Wiki、HotpotQA 等任务上，27B
在多跳整合/实体选择方面的收益可以抵消拒答损失；NQ-REAR 则表现为 F1 接近而 EM 下降。
这不是 Zep graph-reuse 或 embedding 复用失败。后续若要做诊断，可在不改变正式实验设置
的前提下，单独统计拒答率、答案长度、实体命中率，并与 long-form recall 分开报告；不应
直接修改正式 prompt 来消除该模型差异。

### 2026-11-12：LoCoMo prepare-only 开销补测

为补齐 prepare 阶段开销，本轮对 LoCoMo 的 10 个 conversation 运行 graph-only ingest，未执行
QA/search/answer。Run ID 为
`zep__locomo__qwen25-7b__prepare-only__20261112`，使用 Qwen2.5-7B-Instruct API `8005`、
GPU 5 上的 `all-MiniLM-L6-v2` embedding API `8021`，以及独立 Neo4j 容器
`neo4j-zep-locomo-prepare-20261112`（Bolt `7743`）。

Neo4j graph 数据和日志分别保存在以下 bind-mounted 目录。补测结束后容器已停止以释放内存；
容器及数据目录保留，需要复用时可用 `docker start neo4j-zep-locomo-prepare-20261112` 重启。

```text
Graph data:  /raid5/lhz/neo4j/zep/locomo/qwen25-7b-prepare-only-20261112/data
Graph logs:  /raid5/lhz/neo4j/zep/locomo/qwen25-7b-prepare-only-20261112/logs
Metrics:     /raid5/zhiyangli/LLM-KnowledgeArena-Results/zep_prepare_only_20261112/locomo/metrics/zep__locomo__qwen25-7b__prepare-only__20261112.json
Metadata:    /raid5/zhiyangli/LLM-KnowledgeArena-Results/zep_prepare_only_20261112/locomo/metadata/zep__locomo__qwen25-7b__prepare-only__20261112.jsonl
Resolved config: /raid5/zhiyangli/LLM-KnowledgeArena-Results/zep_prepare_only_20261112/locomo/logs/zep__locomo__qwen25-7b__prepare-only__20261112.config.json
Console log: /tmp/zep_prepare_only_locomo_20261112.log
```

Prepare token usage was available for all 10 samples: input `49,385,097`, output `1,934,200`,
total `51,319,297`; cumulative prepare latency was `24,022,422.8 ms`. No QA inference was run.
