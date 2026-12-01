# Zep / Graphiti Document-QA 变体

本文件定义计划中的 `zep_docqa`。原 `zep` 的 LoCoMo/MAB-LME conversation-memory adapter、其 Graphiti prompt、
服务配置与复现结果均不得修改。通用迁移原则见 [memory_to_document_qa.md](memory_to_document_qa.md)。

## 适配目标与隔离

每个 QA sample 是一组独立 reference documents 加一个 question，不是跨时间的用户对话。DocQA 变体使用独立
`group_id=qid`，每题结束后不复用图状态；运行路径使用新的 async runner，而不是修改既有
`_run_zep_async.py` 的 conversation `process_sample()`。

```text
source document
  -> Graphiti text episode
  -> entity / edge / episode retrieval
  -> main-aligned QA answer prompt
```

## 必须替换的 conversation 假设

| 原 conversation 路径 | `zep_docqa` 路径 |
|---|---|
| `EpisodeType.message` | `EpisodeType.text` |
| `\n{speaker}: {content}` | 带 title/source 的原始 reference document 文本 |
| `source_description="conversation between ..."` | 中性 document source description：明确它是 factual QA reference，不是对话、没有 user/assistant identity |
| 解析真实 turn timestamp | 每题所有 source 使用同一个可配置、确定的 UTC reference time |
| `name="Turn {turn_id}"` | `name="Document {document.doc_id}"` |
| 对话/时间优先的 answer prompt | main 分支对齐的 `DOCUMENT_QA_SYSTEM_PROMPT` + `DOCUMENT_QA_ANSWER_PROMPT` |

`reference_time` 不能为 `None`：Graphiti `add_episode()` 和 `RawEpisode` 都要求 `datetime`，内部将其写作
episode `valid_at`、用于 previous-episode 检索过滤，并直接调用 `.isoformat()`。所有 documents 使用同一固定时间，
避免将 loader 顺序伪造成事实更新顺序；最终 QA prompt 不提“最新事实优先”。

## `source_description` 与 extraction prompt

`source_description` 不是单纯展示 metadata：它会被 Graphiti 存储、全文索引、返回至 episode evidence，并进入 node
extraction prompt。因此 DocQA 必须替换为类似：

```text
Reference document for factual question answering. This source is not a conversation
and contains no user or assistant identity.
```

同时在 Graphiti `add_episode()` 的 `custom_extraction_instructions` 传入 document-QA 约束：只抽取原文明确支持的
实体、关系、日期、数量与事实；不推断用户偏好、意图、助手身份或未陈述关系。这是 DocQA adapter 的专属参数，不能
改变 conversation Zep 的内置/现有 extraction 行为。

## Retrieval、回答与 provenance

- 保留 Graphiti 的 edge/node/episode/community 检索语义及其各粒度 limits；不把它伪装成普通 top-k 向量检索。
- QA answer context 遵循 Memory-in/source 的固定顺序 `Edges → Nodes → Episodes → Communities`，但针对 factual QA
  使用受控的 `2/2/1/0` 配额：`Edges≤2、Nodes≤2、Episodes≤1、Communities=0`。这与 QA 的 `top_k=5` 语义相容：
  Graphiti 先为每个启用 scope 检索最多 5 个候选，再由 adapter 选择较小的回答 context；不能把不同粒度的 unit
  数量作一一等价比较。Memory benchmark 仍保留源码对齐的 `5/5/all/3`。QA adapter 显式关闭 community search，
  并且不调用 `build_communities()`。
- episode 的 name 可解析回 document id；`Trace.retrieved_docs[*].metadata.source_ids` 仅对 episode 填 `[document_id]`。
  edge/node/community 是跨 source 推理结果，保留空 source-id；trace 另记录所有检索到的 episode source-id groups。
- 最终 answer 只使用 main-aligned QA prompt，context 仍由 Graphiti 各粒度 evidence 构造；不带 conversation/timestamp
  指令。
- 每篇 document 的 Graphiti 写入失败必须被隔离、记录到 prepare stats，不能使该题后续 documents 或回答整体跳过。

### GraphRAG-Bench medical / novel 的共享 corpus

这两个 subset 与 HotpotQA、TriviaQA、2Wiki、FRAMES 的 question-local 语料协议不同：同一个 subset 的所有问题共享
一套 chunked corpus。因此 `scripts/run_zep_document_qa.py --scope subset` 使用独立的全局生命周期：

```text
load one subset -> add every corpus chunk once -> search the same Graphiti group for every question -> score every answer
```

对应的 `zep_docqa_graphrag_bench_medical.yaml` 和 `zep_docqa_graphrag_bench_novel.yaml` 只新增运行配置，不改变旧的
逐题路径。原始 benchmark `qid` 保留在 prediction/trace 中；Graphiti 的内部 `group_id` 使用 `corpus_id + run_id` 的
安全化版本，因为 Graphiti 不允许 `:` 等字符。这样重跑不会检索同一 Neo4j 实例中旧 run 的 episode，同时不会改变
结果文件中的 qid。global runner 的 `qa` 使用框架相同的 `best_score`/`aggregate`，并附加 GraphRAG-Bench 的
`long_form` 与 `long_form_by_type` 指标。

question-local runner 现在也在每题 answer 请求结束后直接调用同一个
`ragbench.metrics.em_f1.best_score`，将逐题 `em`/`f1` 写入 predictions，并在最终 metrics
写入 `qa` 汇总。这样 HotpotQA、2Wiki、TriviaQA、FRAMES 的新运行不再依赖事后脚本才能得到
标准 EM/F1；历史运行仍可使用 `scripts/eval_zep_document_qa.py` 重新评估。

### Graph 持久化与后续加载

Graphiti 没有把 graph 序列化为 JSON/文件的 `save()` / `load()` API；图数据由 Neo4j 持久化。本项目启动 Neo4j
时将 `/data` bind-mount 到 `/raid5/lhz/neo4j/.../data`，因此容器停止或重启后，原有 episodes、nodes、edges
（以及若构建过的 communities）仍可由连接同一数据目录的 Graphiti 实例查询。`graphiti.close()` 只关闭客户端
连接，不会删除图。

当前 `run_zep_document_qa.py` 的普通流程仍是“连接数据库后重新 ingest，再 query”；
question-local 路径使用 sample id 隔离，shared-corpus 路径使用 `corpus_id + run_id` 隔离。因此正式重跑应使用
新的 Neo4j 数据目录，不能把“数据库可持久化”误认为普通 runner 会自动复用旧图。现在通过下面的 opt-in
load-only 模式显式复用已保存的 group id。

当前 runner 已提供这个 opt-in 模式：正常完成运行后默认在结果目录写入
`metadata/<run_id>.graph_state.json`；也可以将 state 与统一 graph 目录放在一起：

```bash
python scripts/run_zep_document_qa.py ... \
  --save-graph-state /raid5/lhz/neo4j/zep/<dataset>/<model>/<graph-id>/graph_state.json

python scripts/run_zep_document_qa.py ... \
  --load-graph-state /raid5/lhz/neo4j/zep/<dataset>/<model>/<graph-id>/graph_state.json
```

load-only 会复用 state 中的 Neo4j URI/database 和 group id，并跳过 `add_episode()`；它不会复制或导出 Neo4j
数据。state 只会在完整 runner 返回后标记为 `complete`，中断的 ingest 不会自动成为可加载 graph。

需要区分“保存 graph”和“保存 state”：前者由 Neo4j 的 `/data` bind mount 决定，后者由 runner 的
`graph_state.json` 决定。正式实验推荐显式使用：

```bash
GRAPH_ROOT=/raid5/lhz/neo4j/zep/2wikimultihopqa/qwen25-7b/graph-v1
mkdir -p "$GRAPH_ROOT/data" "$GRAPH_ROOT/logs"
docker run -d --name neo4j-zep-2wiki-7b-v1 \
  -p 7720:7687 -p 7520:7474 \
  -e NEO4J_AUTH=neo4j/neo4jneo4j \
  -v "$GRAPH_ROOT/data:/data" -v "$GRAPH_ROOT/logs:/logs" neo4j:5

.venv-zep/bin/python -u scripts/run_zep_document_qa.py \
  --config configs/experiments/zep_docqa_twowikimultihopqa_7b.yaml \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --neo4j-uri bolt://localhost:7720 \
  --save-graph-state "$GRAPH_ROOT/graph_state.json"
```

此时 graph 保存在 `GRAPH_ROOT/data`，state 保存在 `GRAPH_ROOT/graph_state.json`。之后可用：

```bash
.venv-zep/bin/python -u scripts/run_zep_document_qa.py \
  --config configs/experiments/zep_docqa_twowikimultihopqa_7b.yaml \
  --output-dir /raid5/lhz/LLM-KnowledgeArena-Results-load \
  --load-graph-state "$GRAPH_ROOT/graph_state.json"
```

如果只想进行一次性实验，不保留可复用 graph，则必须同时做到两点：

1. Neo4j 不使用持久化 bind mount，例如使用临时容器（单独端口，避免影响其它 graph）：

```bash
docker run --rm --name neo4j-zep-2wiki-7b-temp \
  -p 7721:7687 -p 7521:7474 \
  -e NEO4J_AUTH=neo4j/neo4jneo4j neo4j:5
```

2. runner 显式关闭 state 保存：

```bash
.venv-zep/bin/python -u scripts/run_zep_document_qa.py \
  --config configs/experiments/zep_docqa_twowikimultihopqa_7b.yaml \
  --output-dir /raid5/lhz/LLM-KnowledgeArena-Results-no-graph \
  --neo4j-uri bolt://localhost:7721 \
  --no-save-graph-state
```

一次性容器停止并删除后，其 graph 不再可复用；如果只加 `--no-save-graph-state` 而仍使用 bind-mounted
Neo4j，graph 数据仍然会保留，只是 runner 不再知道如何自动加载它。

2026-09-10 已完成一条端到端 synthetic smoke：在
`/raid5/lhz/neo4j/zep/zep-mini-2wiki/qwen25-7b/graph-v1/` 中 ingest 两个真实 Graphiti text episodes，自动保存
`graph_state.json`（`group_id=mini-zep-q1`）；随后启动新的 runner 进程使用 `--load-graph-state`，得到
`graph_reused=true`、`add_episode_call_count=0`、`ingest_llm_call_count=0`、`errors=0`，且 QA EM/F1 为
`1.0/1.0`。这验证了“新 graph ingest → state 保存 → 新进程 load-only → 检索回答”的完整链路。

ID 规则需要明确区分：question-local 路径的 `group_id` 是 `sample_id or qid`，通常可由数据稳定重建；
shared-corpus 路径正常 ingest 时仍使用 `safe(corpus_id + run_id)` 以隔离不同 run，因此必须依赖 state 保存的
精确 group id 才能复用。`run_id` 主要标识 predictions/traces/metrics 文件；它只有在 shared-corpus 的旧规则中
参与生成 group id，不能替代 state 中的 group id。

同日另以 1 个 corpus chunk、1 道题完成 shared-corpus smoke：正常 ingest 产生 3 次 ingest LLM 调用并保存
`corpus_id + run_id` 生成的 group id；新的 load-only 进程复用该 group，`add_episode_call_count=0`、
`ingest_llm_call_count=0`、`errors=0`。因此 sample-local 与 shared-corpus 两条加载路径均已验证。

真实小语料 smoke（2026-08-22）临时使用 Qwen 7B `8006`、现成 GPU embedding `7994`、现成 Neo4j Bolt `7702`，加载 medical
subset 的真实问题和 loader 生成的 chunk，仅将 corpus 截为 2 个 chunk 以避免把正式数百次 extraction 当作 smoke：
`n_samples=1`、`n_corpus_documents=2`、`errors=0`、`n_ingest_failures=0`。这证明了真实 LLM/embedding/Neo4j
链路和一次 ingest、多次 query 的 runner 生命周期；正式实验仍必须使用完整 corpus。

正式 GraphRAG-Bench Zep 使用独立服务，不复用上述 smoke/FRAMES 服务：embedding API 为 `7993`，Neo4j Bolt 为
`7703`。启动示例：

```bash
mkdir -p /raid5/lhz/neo4j/zep-graphrag-bench/data /raid5/lhz/neo4j/zep-graphrag-bench/logs
docker run -d --name neo4j-zep-graphrag-bench \
  -p 7703:7687 -p 7503:7474 \
  -e NEO4J_AUTH=neo4j/neo4jneo4j \
  -v /raid5/lhz/neo4j/zep-graphrag-bench/data:/data \
  -v /raid5/lhz/neo4j/zep-graphrag-bench/logs:/logs neo4j:5
.venv-zep/bin/python scripts/serve_openai_embeddings.py \
  --model /raid5/zhiyangli/model/all-MiniLM-L6-v2 \
  --host 127.0.0.1 --port 7993 --device cuda:0
```

## 长度与运行环境

- 单篇 source 需要沿用 Document-QA 的 ingestion token guard；默认仅约束 rendered document，给 Graphiti 私有
  extraction prompt 与生成预留空间。
- Graphiti 的 previous-episode context 另复用既有可选 extraction budgeter；默认 `null`，只有在实际遇到 context
  window 问题时才启用，且只裁减 previous context、不裁当前 document。
- 必须使用既有 `.venv-zep` 环境，不改用其他方法的 venv。
- 正式实验使用独立的 Neo4j container/port 与独立 embedding API port，不能与已有 Zep、Mem0-G 或 Letta 实例共用。
  Docker data/log bind mount 必须放在 `/raid5`，避免根分区空间耗尽。

## 计划中的文件

- `src/ragbench/methods/memory/zep_document_qa.py`：独立 document-aware Graphiti adapter；
- `scripts/run_zep_document_qa.py`：复用 shared document-QA loaders 的 async runner；
- `configs/methods/zep_docqa.yaml`、HotpotQA/TriviaQA/2Wiki/FRAMES experiment YAML；
- `pyarrow==22.0.0`：`.venv-zep` 以 `--no-deps` 补充，安装前后 freeze 仅新增该包。

## 服务与正式运行命令

HotpotQA、2WikiMultihopQA 和 TriviaQA 的当前正式重跑配置及完整启动命令见下方
“HotpotQA / 2WikiMultihopQA / TriviaQA budget rerun”一节。它们使用 LLM `8007`、专用
embedding API `7999`，以及分别独立的 Neo4j `7705`、`7706`、`7707`；不要再使用旧的
7699/7994 组合。Frames 保持自己的 8006/7994/7702 配置。

FRAMES 使用与现有 RAG 结果对齐的 `frames_localwiki` 协议，即 172 个本地文章缓存完整的 test questions；
不把其余只有 URL/title placeholder 的 652 题混入该协议。对应配置为
`configs/experiments/zep_docqa_frames_localwiki.yaml`，正式运行仍使用 `.venv-zep`、独立 Neo4j 与 7994
embedding 服务，例如：

```bash
.venv-zep/bin/python -u scripts/run_zep_document_qa.py --config configs/experiments/zep_docqa_frames_localwiki.yaml --output-dir "$R" --llm-base-url http://localhost:8006/v1
```

## GraphRAG-Bench medical / novel（历史共享 Neo4j 方案，已被下面的 8007 方案取代）

此前记录的方案使用共用 `neo4j-zep-graphrag-bench`（Bolt `7703`）和 embedding API `7993`；它保留为历史记录，
本轮不再使用该共用 Neo4j：

```bash
.venv-zep/bin/python -u scripts/run_zep_document_qa.py --config configs/experiments/zep_docqa_graphrag_bench_medical.yaml --scope subset --output-dir "$R" --llm-base-url http://localhost:8006/v1 &&
.venv-zep/bin/python -u scripts/run_zep_document_qa.py --config configs/experiments/zep_docqa_graphrag_bench_novel.yaml --scope subset --output-dir "$R" --llm-base-url http://localhost:8006/v1
```

### GraphRAG-Bench 8007 串行运行准备（2026-09-12）

本轮使用已经运行的 Qwen2.5-7B LLM `8007`。两个 subset 串行执行，因此只启动一个本项目 `.venv-zep` 的
embedding 服务 `7993`，使用 `all-MiniLM-L6-v2`，明确放在物理 GPU 7 上。embedding 服务位于 tmux session
`embedding-zep-graphrag-gpu7` 的 `graphrag-bench-7993` window：

```bash
tmux new-session -d -s embedding-zep-graphrag-gpu7 -n graphrag-bench-7993 -c /home/lhz/code/LLM-KnowledgeArena \
  'CUDA_VISIBLE_DEVICES=7 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 .venv-zep/bin/python -u scripts/serve_openai_embeddings.py --model /raid5/zhiyangli/model/all-MiniLM-L6-v2 --host 127.0.0.1 --port 7993 --device cuda:0'
```

本轮两个 subset 分别使用独立的 GraphRAG-Bench Neo4j 容器和 bind-mounted data 目录。此前共用的旧
`neo4j-zep-graphrag-bench` 容器已停止，但其旧数据 `/raid5/lhz/neo4j/zep-graphrag-bench` 保留，不作为本轮运行的
数据库：

```bash
MEDICAL_ROOT=/raid5/lhz/neo4j/zep/graphrag-bench/medical/qwen25-7b-20260912
NOVEL_ROOT=/raid5/lhz/neo4j/zep/graphrag-bench/novel/qwen25-7b-20260912
mkdir -p "$MEDICAL_ROOT/data" "$MEDICAL_ROOT/logs" "$NOVEL_ROOT/data" "$NOVEL_ROOT/logs"

docker run -d --name neo4j-zep-graphrag-medical \
  -p 7704:7687 -p 7504:7474 \
  -e NEO4J_AUTH=neo4j/neo4jneo4j \
  -e NEO4J_dbms_transaction_timeout=300s -e NEO4J_db_transaction_timeout=300s \
  -v "$MEDICAL_ROOT/data:/data" -v "$MEDICAL_ROOT/logs:/logs" neo4j:5

docker run -d --name neo4j-zep-graphrag-novel \
  -p 7705:7687 -p 7505:7474 \
  -e NEO4J_AUTH=neo4j/neo4jneo4j \
  -e NEO4J_dbms_transaction_timeout=300s -e NEO4J_db_transaction_timeout=300s \
  -v "$NOVEL_ROOT/data:/data" -v "$NOVEL_ROOT/logs:/logs" neo4j:5
```

medical Neo4j 使用 Bolt `7704`、HTTP `7504`，novel Neo4j 使用 Bolt `7705`、HTTP `7505`；两个容器内部均使用默认
`neo4j` database。本轮每个 subset 的 shared-corpus runner 只连接自己的 Neo4j，因此两个 bench 在物理存储上也隔离。

本轮正式串行命令已发送到 tmux session `zep-graphrag-bench-8007` 的 `serial-run` window；当前正在运行
medical runner，novel runner 由 `&&` 等待 medical 成功退出后自动启动：

```bash
cd /home/lhz/code/LLM-KnowledgeArena
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results
MEDICAL_ROOT=/raid5/lhz/neo4j/zep/graphrag-bench/medical/qwen25-7b-20260912
NOVEL_ROOT=/raid5/lhz/neo4j/zep/graphrag-bench/novel/qwen25-7b-20260912
mkdir -p "$MEDICAL_ROOT/state" "$NOVEL_ROOT/state"

.venv-zep/bin/python -u scripts/run_zep_document_qa.py \
  --config configs/experiments/zep_docqa_graphrag_bench_medical.yaml \
  --scope subset \
  --output-dir "$R/zep-graphrag-bench-medical-qwen25-7b-20260912" \
  --llm-base-url http://127.0.0.1:8007/v1 \
  --neo4j-uri bolt://127.0.0.1:7704 \
  --save-graph-state "$MEDICAL_ROOT/state/graph_state.json" && \
.venv-zep/bin/python -u scripts/run_zep_document_qa.py \
  --config configs/experiments/zep_docqa_graphrag_bench_novel.yaml \
  --scope subset \
  --output-dir "$R/zep-graphrag-bench-novel-qwen25-7b-20260912" \
  --llm-base-url http://127.0.0.1:8007/v1 \
  --neo4j-uri bolt://127.0.0.1:7705 \
  --save-graph-state "$NOVEL_ROOT/state/graph_state.json"
```

上述命令显式使用 `--scope subset`，保证每个 subset 的 corpus 只 ingest 一次、随后回答该 subset 的全部问题；
两个 runner 分别连接各自的 Neo4j，`--save-graph-state` 分别保存对应 corpus group 的定位信息，实际 graph 仍保存在
各自 Neo4j 的 `data` 目录中。

### Extraction budget（2026-08-22）

Graphiti 的 edge extraction 内部默认请求 `max_tokens=16384`。这对 Qwen2.5-7B 的 32K context
不安全：即使输入低于 28K，输入加 16K 输出预留仍可能被 vLLM 直接拒绝。因此 DocQA 配置单独将
`memory_llm_max_tokens` 设为 `2048`；该值由我们自己的 Graphiti OpenAI-compatible client 对所有内部
extraction/repair 请求统一封顶，不修改原始 Graphiti submodule。

同时，`extraction_input_budget_tokens=28000` 约束 Graphiti 主 extraction prompt（包含 schema、当前
document 与 previous episodes），`ingest_document_token_budget=26000` 使用目标 LLM tokenizer 对当前
document 本身做保守截断，余量留给 extraction prompt 与输出。previous episodes 则按完整 extraction
prompt token 数从最近向前选择，并将裁剪统计写入 trace 的
`extra.ingestion_previous_context_budget`；文档截断写入 `extra.ingest_truncations`。这些设置只属于
`zep_docqa`，不会改变原有 conversation/MAB-LME 的 Zep 路径。

2026-08-21 的单样本 smoke 已通过：`n_samples=1`、`errors=0`、约 23.3 秒。Neo4j 可能打印 Graphiti 查询
访问空关系属性（如 `fact_embedding`、`episodes`）的 warning；本次 smoke 未转化为失败，正式实验仍需观察
是否出现实际 ingestion/query error。

本轮正式 FRAMES 重跑使用 `8006` 端口，run 位于 `docqa-formal:frames-zep-memochat-rerun`；Neo4j 使用默认
`neo4j` database，按
`group_id=qid` 隔离样本，不为每个 run 虚构 database 名称。

## FRAMES localwiki 正式运行（n172，8006 队列）

FRAMES 使用独立 Neo4j `neo4j-zep-docqa-rerun`，Bolt 端口为 7702；对应 experiment 已通过 method override
覆盖 `neo4j_uri`，不会写入原有 Zep 实例。启动命令为：

```bash
mkdir -p /raid5/lhz/neo4j/zep-docqa-rerun/data /raid5/lhz/neo4j/zep-docqa-rerun/logs
docker run -d --name neo4j-zep-docqa-rerun \
  -p 7702:7687 -p 7502:7474 \
  -e NEO4J_AUTH=neo4j/neo4jneo4j \
  -v /raid5/lhz/neo4j/zep-docqa-rerun/data:/data \
  -v /raid5/lhz/neo4j/zep-docqa-rerun/logs:/logs neo4j:5
```

正式运行命令：

```bash
.venv-zep/bin/python -u scripts/run_zep_document_qa.py --config configs/experiments/zep_docqa_frames_localwiki.yaml --output-dir "$R" --llm-base-url http://localhost:8006/v1
```

## HotpotQA / 2WikiMultihopQA / TriviaQA budget rerun

Frames 之后，另外三个 question-local QA benchmark 使用新的独立配置重跑。三个配置均继承
`configs/methods/zep_docqa.yaml` 中的输入保护：`ingest_document_token_budget=26000`、
`extraction_input_budget_tokens=28000`、`memory_llm_max_tokens=2048`。其中前者按 Qwen tokenizer
截断当前 document，后两者限制 Graphiti extraction 请求；不会修改原有 Zep conversation-memory 路径。

本轮使用 Qwen2.5-7B-Instruct `8007`，共用无状态 embedding API `7999`，但每个 benchmark 使用独立的
Neo4j 实例，避免不同 benchmark 的 Graphiti 数据混用：HotpotQA 使用 Bolt `7705`，2Wiki 使用 `7706`，
TriviaQA 使用 `7707`。对应配置分别是：

- `configs/experiments/zep_docqa_hotpotqa.yaml`
- `configs/experiments/zep_docqa_twowikimultihopqa.yaml`
- `configs/experiments/zep_docqa_triviaqa.yaml`

启动三个 Neo4j 实例（正式发送前执行）：

```bash
for spec in \
  "hotpotqa:7705:7505" \
  "twowikimultihopqa:7706:7506" \
  "triviaqa:7707:7507"; do
  IFS=: read -r name bolt http <<< "$spec"
  mkdir -p "/raid5/lhz/neo4j/zep-docqa-${name}-rerun/data" "/raid5/lhz/neo4j/zep-docqa-${name}-rerun/logs"
  docker run -d --name "neo4j-zep-docqa-${name}-rerun" \
    -p "${bolt}:7687" -p "${http}:7474" \
    -e NEO4J_AUTH=neo4j/neo4jneo4j \
    -v "/raid5/lhz/neo4j/zep-docqa-${name}-rerun/data:/data" \
    -v "/raid5/lhz/neo4j/zep-docqa-${name}-rerun/logs:/logs" neo4j:5
done
```

Embedding API `7999` 使用与 Frames 相同的模型和 GPU：

```bash
CUDA_VISIBLE_DEVICES=0 .venv-zep/bin/python scripts/serve_openai_embeddings.py \
  --model /raid5/zhiyangli/model/all-MiniLM-L6-v2 \
  --host 127.0.0.1 --port 7999 --device cuda:0
```

正式 runner 命令（串行，run ID 自动生成；三个配置内部均固定使用 8007）：

```bash
cd /home/lhz/code/LLM-KnowledgeArena
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results
.venv-zep/bin/python -u scripts/run_zep_document_qa.py --config configs/experiments/zep_docqa_hotpotqa.yaml --output-dir "$R" && \
.venv-zep/bin/python -u scripts/run_zep_document_qa.py --config configs/experiments/zep_docqa_twowikimultihopqa.yaml --output-dir "$R" && \
.venv-zep/bin/python -u scripts/run_zep_document_qa.py --config configs/experiments/zep_docqa_triviaqa.yaml --output-dir "$R"
```

## 当前 HotpotQA Qwen2.5-7B 正式运行（8006，graph 持久化）

上面的 HotpotQA/2Wiki/TriviaQA budget rerun 是历史记录，使用的是旧的 `8007/7999` 服务组合；本轮 HotpotQA
不使用那组服务。当前规范配置为 `configs/experiments/zep_docqa_hotpotqa_7b.yaml`，端口不写入配置文件名，
而由配置内容和启动命令明确指定：LLM `8006`、HotpotQA 专属 embedding `8014`、独立 Neo4j Bolt `7725`。

HotpotQA 使用本项目专属的 `all-MiniLM-L6-v2` embedding API `8014`；2Wiki 预留同一物理 GPU 7 上的专属 API `8015`，
二者都在 tmux session `embedding-zep-docqa-gpu7` 的独立窗口中运行。Neo4j 容器为 `neo4j-zep-hotpotqa-8006-v3`，数据和日志位于：
`/raid5/lhz/neo4j/zep/hotpotqa/qwen25-7b/graph-v3-8006/data` 和
`/raid5/lhz/neo4j/zep/hotpotqa/qwen25-7b/graph-v3-8006/logs`。

这里的 `graph-v3-8006` 不是 Zep 或 Graphiti 的版本号：此前 `graph-v2-8006` 对应一次被中断的运行，
因此本轮使用新的隔离目录，避免把部分 graph 混入正式结果。后续新实验应优先使用包含数据集、模型和运行标识的明确目录名，
不再单独依赖含义不明确的 `v2`/`v3`；本目录的具体含义、Neo4j 容器和 Bolt 端口必须同时记录在方法文档中。

本轮 LLM 使用已经运行的 8006 服务；两个 Zep QA embedding 服务由本项目 `.venv-zep` 环境启动，命令记录如下：

```bash
# HotpotQA embedding（8014，物理 GPU 7）
CUDA_VISIBLE_DEVICES=7 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 \
  .venv-zep/bin/python -u scripts/serve_openai_embeddings.py \
  --model /raid5/zhiyangli/model/all-MiniLM-L6-v2 --host 127.0.0.1 --port 8014 --device cuda:0

# 2Wiki embedding（8015，物理 GPU 7）
CUDA_VISIBLE_DEVICES=7 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 \
  .venv-zep/bin/python -u scripts/serve_openai_embeddings.py \
  --model /raid5/zhiyangli/model/all-MiniLM-L6-v2 --host 127.0.0.1 --port 8015 --device cuda:0
```

LLM `8006` 的启动命令由已有的 vLLM tmux 服务负责：

```bash
python -m vllm.entrypoints.openai.api_server \
  --model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct \
  --port 8006 --host 0.0.0.0
```

两个 embedding 服务的 tmux 启动方式如下：

```bash
tmux new-session -d -s embedding-zep-docqa-gpu7 -n zep-hotpotqa-8014 -c /home/lhz/code/LLM-KnowledgeArena \
  'CUDA_VISIBLE_DEVICES=7 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 .venv-zep/bin/python -u scripts/serve_openai_embeddings.py --model /raid5/zhiyangli/model/all-MiniLM-L6-v2 --host 127.0.0.1 --port 8014 --device cuda:0'
tmux new-window -t embedding-zep-docqa-gpu7 -n zep-2wiki-8015 -c /home/lhz/code/LLM-KnowledgeArena \
  'CUDA_VISIBLE_DEVICES=7 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 .venv-zep/bin/python -u scripts/serve_openai_embeddings.py --model /raid5/zhiyangli/model/all-MiniLM-L6-v2 --host 127.0.0.1 --port 8015 --device cuda:0'
```

Neo4j 首次启动和持久化命令如下；宿主机的 `data` 目录映射到容器内的 `/data`，因此不要删除该目录：

```bash
GRAPH_ROOT=/raid5/lhz/neo4j/zep/hotpotqa/qwen25-7b/graph-v3-8006
mkdir -p "$GRAPH_ROOT/data" "$GRAPH_ROOT/logs"
docker run -d --name neo4j-zep-hotpotqa-8006-v3 \
  -p 7725:7687 -p 7525:7474 \
  -e NEO4J_AUTH=neo4j/neo4jneo4j \
  -v "$GRAPH_ROOT/data:/data" \
  -v "$GRAPH_ROOT/logs:/logs" \
  neo4j:5
```

canonical 启动命令（完整 HotpotQA validation，默认 `n_samples=1000`）为：

```bash
cd /home/lhz/code/LLM-KnowledgeArena
.venv-zep/bin/python -u scripts/run_zep_document_qa.py \
  --config configs/experiments/zep_docqa_hotpotqa_7b.yaml \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results/zep-hotpotqa-qwen25-7b-8006 \
  --llm-base-url http://127.0.0.1:8006/v1 \
  --neo4j-uri bolt://127.0.0.1:7725 \
  --save-graph-state /raid5/lhz/neo4j/zep/hotpotqa/qwen25-7b/graph-v3-8006/graph_state.json
```

本轮在 tmux session `zep-hotpotqa-qwen25-7b-8006` 中运行。graph 由 Neo4j `/data` bind mount 持久化，
runner 完成后额外保存 `graph_state.json`，供后续 `--load-graph-state` load-only 运行复用。

完整运行结束后，graph state 位于：

```text
/raid5/lhz/neo4j/zep/hotpotqa/qwen25-7b/graph-v3-8006/graph_state.json
```

后续复用同一 graph 时，保持 Neo4j 容器和上述 `data` 目录不变，使用 load-only 命令：

```bash
cd /home/lhz/code/LLM-KnowledgeArena
.venv-zep/bin/python -u scripts/run_zep_document_qa.py \
  --config configs/experiments/zep_docqa_hotpotqa_7b.yaml \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results/zep-hotpotqa-qwen25-7b-8006 \
  --llm-base-url http://127.0.0.1:8006/v1 \
  --neo4j-uri bolt://127.0.0.1:7725 \
  --load-graph-state /raid5/lhz/neo4j/zep/hotpotqa/qwen25-7b/graph-v3-8006/graph_state.json
```

`graph_state.json` 只保存 Neo4j 定位信息、scope 和 group id；真正的 graph 节点、边及 episode 都在
`$GRAPH_ROOT/data` 中。只有首次 runner 完整结束并写出 `status=complete` 的 state 后，才能执行上述复用命令。

## 当前 2WikiMultihopQA Qwen2.5-7B 运行（8009，graph 持久化）

2Wiki 使用独立 LLM `8009`、专属 embedding API `8015`（物理 GPU 7）和独立 Neo4j Bolt `7727`。
embedding 服务位于 tmux session `embedding-zep-docqa-gpu7` 的 `zep-2wiki-8015` 窗口；本次运行的
Neo4j 容器为 `neo4j-zep-2wiki-qwen25-7b-8009`，graph 数据和日志分别位于：

```text
/raid5/lhz/neo4j/zep/2wikimultihopqa/qwen25-7b/run-8009-20260911/data
/raid5/lhz/neo4j/zep/2wikimultihopqa/qwen25-7b/run-8009-20260911/logs
```

Neo4j 启动命令：

```bash
GRAPH_ROOT=/raid5/lhz/neo4j/zep/2wikimultihopqa/qwen25-7b/run-8009-20260911
mkdir -p "$GRAPH_ROOT/data" "$GRAPH_ROOT/logs"
docker run -d --name neo4j-zep-2wiki-qwen25-7b-8009 \
  -p 7727:7687 -p 7527:7474 \
  -e NEO4J_AUTH=neo4j/neo4jneo4j \
  -v "$GRAPH_ROOT/data:/data" \
  -v "$GRAPH_ROOT/logs:/logs" \
  neo4j:5
```

2Wiki runner 命令（完整 validation，默认使用配置中的样本数）以及 graph state 保存位置：

```bash
cd /home/lhz/code/LLM-KnowledgeArena
.venv-zep/bin/python -u scripts/run_zep_document_qa.py \
  --config configs/experiments/zep_docqa_twowikimultihopqa_7b.yaml \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results/zep-2wiki-qwen25-7b-8009 \
  --llm-base-url http://127.0.0.1:8009/v1 \
  --neo4j-uri bolt://127.0.0.1:7727 \
  --save-graph-state /raid5/lhz/neo4j/zep/2wikimultihopqa/qwen25-7b/run-8009-20260911/graph_state.json
```

本次 runner 放在 tmux session `zep-2wiki-qwen25-7b-8009` 中。后续复用时保持 Neo4j 容器和上述 `data`
目录不变，使用同一 state 文件改为 `--load-graph-state`；graph state 不是 graph 数据本身，真正的节点、边和
episode 保存在上述 `data` 目录。

2Wiki 的 load-only 命令为：

```bash
cd /home/lhz/code/LLM-KnowledgeArena
.venv-zep/bin/python -u scripts/run_zep_document_qa.py \
  --config configs/experiments/zep_docqa_twowikimultihopqa_7b.yaml \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results/zep-2wiki-qwen25-7b-8009 \
  --llm-base-url http://127.0.0.1:8009/v1 \
  --neo4j-uri bolt://127.0.0.1:7727 \
  --load-graph-state /raid5/lhz/neo4j/zep/2wikimultihopqa/qwen25-7b/run-8009-20260911/graph_state.json
```

## NQ-REAR / MSRS-Story 实验（2026-09-13 起，NQ LLM 8006，MSRS LLM 8010）

本轮运行两个 shared-corpus benchmark：NQ-REAR 的 1,000 道题和 MSRS-Story test split 的 260 道题。
两者使用独立的 experiment YAML、Neo4j 容器和 graph data 目录；现在由不同的 LLM 并行运行，并各自使用独立
embedding API。两套配置均显式关闭 community search，QA context 配额仍为 `2/2/1/0`，每个启用的 Graphiti
scope 的候选检索 limit 由配置中的 `top_k=5` 控制。

配置文件：

- `configs/experiments/zep_docqa_nq_rear.yaml`：NQ-REAR，LLM `8006`、embedding `8016`、Neo4j Bolt `7728`；
- `configs/experiments/zep_docqa_msrs_story.yaml`：MSRS-Story，LLM `8010`、embedding `8018`、Neo4j Bolt `7729`。

NQ-REAR 使用已经运行的 Qwen2.5-7B-Instruct `8006`，MSRS-Story 使用已经运行的同一模型 `8010`。两个
embedding 均使用本项目 `.venv-zep` 环境中的 `all-MiniLM-L6-v2`（384 维），监听在物理 GPU 7，但分别位于
不同 tmux session：NQ 使用 `embedding-zep-nq-msrs-gpu7` 的 `nq-msrs-8016` window，MSRS 使用
`embedding-zep-msrs-story-gpu7` 的 `msrs-story-8018` window。

```bash
tmux new-session -d -s embedding-zep-nq-msrs-gpu7 -n nq-msrs-8016 -c /home/lhz/code/LLM-KnowledgeArena \
  'CUDA_VISIBLE_DEVICES=7 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 .venv-zep/bin/python -u scripts/serve_openai_embeddings.py --model /raid5/zhiyangli/model/all-MiniLM-L6-v2 --host 127.0.0.1 --port 8016 --device cuda:0'

tmux new-session -d -s embedding-zep-msrs-story-gpu7 -n msrs-story-8018 -c /home/lhz/code/LLM-KnowledgeArena \
  'CUDA_VISIBLE_DEVICES=7 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 .venv-zep/bin/python -u scripts/serve_openai_embeddings.py --model /raid5/zhiyangli/model/all-MiniLM-L6-v2 --host 127.0.0.1 --port 8018 --device cuda:0'
```

两个 embedding API 均已通过实际 `/v1/embeddings` 请求验证，返回 384 维向量；NQ 使用 `8016`，MSRS 使用 `8018`。

Neo4j 分别使用以下 bind-mounted 目录；`graph_state.json` 只保存后续 load-only 所需的 URI/database/group id，真正的
Graphiti nodes、edges、episodes 保存在对应的 `data` 目录：

```bash
NQ_ROOT=/raid5/lhz/neo4j/zep/nq-rear/qwen25-7b-8006-20260913
MSRS_ROOT=/raid5/lhz/neo4j/zep/msrs-story/qwen25-7b-8006-20260913
mkdir -p "$NQ_ROOT/data" "$NQ_ROOT/logs" "$MSRS_ROOT/data" "$MSRS_ROOT/logs"

docker run -d --name neo4j-zep-nq-rear-qwen25-7b-8006 \
  -p 7728:7687 -p 7528:7474 \
  -e NEO4J_AUTH=neo4j/neo4jneo4j \
  -e NEO4J_dbms_transaction_timeout=300s -e NEO4J_db_transaction_timeout=300s \
  -v "$NQ_ROOT/data:/data" -v "$NQ_ROOT/logs:/logs" neo4j:5

docker run -d --name neo4j-zep-msrs-story-qwen25-7b-8006 \
  -p 7729:7687 -p 7529:7474 \
  -e NEO4J_AUTH=neo4j/neo4jneo4j \
  -e NEO4J_dbms_transaction_timeout=300s -e NEO4J_db_transaction_timeout=300s \
  -v "$MSRS_ROOT/data:/data" -v "$MSRS_ROOT/logs:/logs" neo4j:5
```

两个 Neo4j 容器均已验证为 `neo4j online`。MSRS 的 Neo4j 容器虽然名称和 data 路径沿用了最初准备时的
`8006` 标识，但此前一直是空库；本次 LLM 改为 `8010` 不需要重启或重建它，仍连接 Bolt `7729`。

NQ-REAR 的原始串行命令曾通过 `tmux send-keys` 发送到 `zep-qa-nq-msrs-8006:serial-run`；随后安装 guard，
让该 pane 在 NQ 结束后关闭，阻止串行命令中的 MSRS 段启动。NQ 仍在原进程中运行，完整日志写入
`/tmp/zep-qa-nq-msrs-8006.log`。原始命令保留如下，便于审计：

```bash
set -o pipefail; cd /home/lhz/code/LLM-KnowledgeArena
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
mkdir -p /raid5/lhz/neo4j/zep/nq-rear/qwen25-7b-8006-20260913/state /raid5/lhz/neo4j/zep/msrs-story/qwen25-7b-8006-20260913/state
.venv-zep/bin/python -u scripts/run_zep_document_qa.py --config configs/experiments/zep_docqa_nq_rear.yaml --n-samples 1000 --scope shared --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results/zep-nq-rear-qwen25-7b-8006 --llm-base-url http://127.0.0.1:8006/v1 --neo4j-uri bolt://127.0.0.1:7728 --save-graph-state /raid5/lhz/neo4j/zep/nq-rear/qwen25-7b-8006-20260913/state/graph_state.json 2>&1 | tee /tmp/zep-qa-nq-msrs-8006.log && \
.venv-zep/bin/python -u scripts/run_zep_document_qa.py --config configs/experiments/zep_docqa_msrs_story.yaml --n-samples 260 --scope shared --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results/zep-msrs-story-qwen25-7b-8006 --llm-base-url http://127.0.0.1:8006/v1 --neo4j-uri bolt://127.0.0.1:7729 --save-graph-state /raid5/lhz/neo4j/zep/msrs-story/qwen25-7b-8006-20260913/state/graph_state.json 2>&1 | tee -a /tmp/zep-qa-nq-msrs-8006.log
```

NQ runner 的当前进程为 `2501425`，guard 位于同一 session 的 `cancel-msrs-after-nq` window；guard 仅在该
NQ 进程退出后关闭 `serial-run` pane。

MSRS-Story 已改为独立并行运行，使用单独的 tmux session `zep-msrs-story-8010` 的 `run` window，日志写入
`/tmp/zep-msrs-story-8010.log`，实际命令为：

```bash
set -o pipefail; cd /home/lhz/code/LLM-KnowledgeArena
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
.venv-zep/bin/python -u scripts/run_zep_document_qa.py --config configs/experiments/zep_docqa_msrs_story.yaml --n-samples 260 --scope shared --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results/zep-msrs-story-qwen25-7b-8010 --llm-base-url http://127.0.0.1:8010/v1 --neo4j-uri bolt://127.0.0.1:7729 --save-graph-state /raid5/lhz/neo4j/zep/msrs-story/qwen25-7b-8006-20260913/state/graph_state.json 2>&1 | tee /tmp/zep-msrs-story-8010.log
```

NQ-REAR 运行完成后，其 graph state 写入 NQ 的 `state/graph_state.json`；MSRS-Story 的 graph state 写入
MSRS 的同名 `state/graph_state.json`。后续复用时保留对应 Neo4j 容器或重新挂载同一 `data` 目录，并将相应
命令替换为 `--load-graph-state`。两个 benchmark 不能交叉使用对方的 state 或 Neo4j data 目录。

## MultiHop-RAG 正式运行（共享 corpus，n1000，Qwen 7B）

MultiHop-RAG 使用独立 Neo4j `neo4j-zep-docqa-multihoprag`（Bolt `7710`，HTTP `7510`）和独立 embedding API `7991`；answer/memory LLM 使用 `8008`。
Neo4j 与 embedding 服务启动命令如下：

```bash
mkdir -p /raid5/lhz/neo4j/zep-docqa-multihoprag/data /raid5/lhz/neo4j/zep-docqa-multihoprag/logs
docker run -d --name neo4j-zep-docqa-multihoprag -p 7710:7687 -p 7510:7474 -e NEO4J_AUTH=neo4j/neo4jneo4j -v /raid5/lhz/neo4j/zep-docqa-multihoprag/data:/data -v /raid5/lhz/neo4j/zep-docqa-multihoprag/logs:/logs neo4j:5
CUDA_VISIBLE_DEVICES=0 .venv-zep/bin/python -u scripts/serve_openai_embeddings.py --model /raid5/zhiyangli/model/all-MiniLM-L6-v2 --host 127.0.0.1 --port 7991 --device cuda:0
```

MultiHop-RAG 按 main/adapter 的全局 corpus 协议只 ingest 一次，不手动指定 run ID：

```bash
cd /home/lhz/code/LLM-KnowledgeArena && export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 && R=/raid5/zhiyangli/LLM-KnowledgeArena-Results && .venv-zep/bin/python -u scripts/run_zep_document_qa.py --config configs/experiments/zep_docqa_multihoprag.yaml --n-samples 1000 --scope shared --output-dir "$R" --llm-base-url http://localhost:8008/v1
```

## NQ-HTML 正式运行（n1000，Qwen 7B）

NQ-HTML 使用独立 Neo4j `neo4j-zep-docqa-nq-html`（Bolt `7708`，HTTP `7508`）和独立 embedding API `7994`。
启动命令如下：

```bash
mkdir -p /raid5/lhz/neo4j/zep-docqa-nq-html/data /raid5/lhz/neo4j/zep-docqa-nq-html/logs
docker run -d --name neo4j-zep-docqa-nq-html -p 7708:7687 -p 7508:7474 -e NEO4J_AUTH=neo4j/neo4jneo4j -v /raid5/lhz/neo4j/zep-docqa-nq-html/data:/data -v /raid5/lhz/neo4j/zep-docqa-nq-html/logs:/logs neo4j:5
```

embedding API `7994` 已由 `.venv-zep` 使用 GPU 启动；正式 runner 使用 `8006`，不手动指定 run ID：

```bash
cd /home/lhz/code/LLM-KnowledgeArena && export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 && R=/raid5/zhiyangli/LLM-KnowledgeArena-Results && .venv-zep/bin/python -u scripts/run_zep_document_qa.py --config configs/experiments/zep_docqa_nq_html.yaml --output-dir "$R" --llm-base-url http://localhost:8006/v1
```

## Qwen2.5-14B HotpotQA 正式运行（n1000）

本轮使用独立 experiment YAML，answer/memory LLM 指向无 tool-call 的 `8007`，embedding API 使用
独立端口 `8011`，HotpotQA 使用独立 Neo4j `neo4j-zep-docqa-hotpotqa-rerun`（Bolt `7705`）。
Neo4j 已在宿主机运行，不与 Letta 或 Mem0-G 共用；embedding 和 Neo4j 服务不需要在每道题之间重启。
Zep 使用专用异步 runner，而不是通用 `run_document_qa_memory.py`。

```bash
cd /home/lhz/code/LLM-KnowledgeArena && export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 && R=/raid5/zhiyangli/LLM-KnowledgeArena-Results && .venv-zep/bin/python -u scripts/run_zep_document_qa.py --config configs/experiments/zep_docqa_hotpotqa_14b.yaml --output-dir "$R" --llm-base-url http://localhost:8007/v1
```

## Qwen2.5-14B 2WikiMultihopQA-dev 正式运行（n1000）

本轮使用独立的 Neo4j `neo4j-zep-docqa-twowikimultihopqa-14b`（Bolt `7712`，HTTP `7512`）和 GPU
embedding API `8012`；answer/memory LLM 指向无 tool-call 的 Qwen2.5-14B `8007`。embedding API 与
Letta 串行使用，不发生并发写入；Zep 使用专用异步 runner，run ID 自动生成，结果写入统一结果目录。

### 服务启动命令

```bash
mkdir -p /raid5/lhz/neo4j/zep-docqa-twowikimultihopqa-14b/data /raid5/lhz/neo4j/zep-docqa-twowikimultihopqa-14b/logs
docker run -d --name neo4j-zep-docqa-twowikimultihopqa-14b -p 7712:7687 -p 7512:7474 -e NEO4J_AUTH=neo4j/neo4jneo4j -v /raid5/lhz/neo4j/zep-docqa-twowikimultihopqa-14b/data:/data -v /raid5/lhz/neo4j/zep-docqa-twowikimultihopqa-14b/logs:/logs neo4j:5
CUDA_VISIBLE_DEVICES=0 .venv-zep/bin/python -u scripts/serve_openai_embeddings.py --model /raid5/zhiyangli/model/all-MiniLM-L6-v2 --host 127.0.0.1 --port 8012 --device cuda:0
```

### 正式运行命令

```bash
cd /home/lhz/code/LLM-KnowledgeArena && export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 && R=/raid5/zhiyangli/LLM-KnowledgeArena-Results && .venv-zep/bin/python -u scripts/run_zep_document_qa.py --config configs/experiments/zep_docqa_twowikimultihopqa_14b.yaml --output-dir "$R" --llm-base-url http://localhost:8007/v1
```

## Qwen2.5-7B 2WikiMultihopQA-dev top-k=5、context=2/2/1/0 重跑

本轮用于验证 Zep QA 修复后的 `Graphiti SearchConfig.limit` 传递及新的 QA context 配额。使用独立的
experiment YAML `configs/experiments/zep_docqa_twowikimultihopqa_7b.yaml`，读取
2Wiki dev 前 1,000 条；QA 的 `top_k=5` 作为 Graphiti 每个 result scope 的独立 limit，
不是跨 edges/nodes/episodes/communities 的全局总数；回答 prompt 的 scope 截断为
`Edges≤2、Nodes≤2、Episodes≤1、Communities=0`。最后一项是显式关闭 community search 的结果。

为避免 question-local 路径使用 `group_id=sample_id` 时混入旧 14B 图数据，本轮使用全新的
Neo4j `neo4j-zep-docqa-twowikimultihopqa-7b-final`（Bolt `7716`，HTTP `7516`），数据和日志分别位于
`/raid5/lhz/neo4j/zep-docqa-twowikimultihopqa-7b-final/data` 和 `.../logs`。此前误用旧 7712 实例的
3 条启动记录，以及随后在 7713 上启动但为隐藏式 pane 的 run，均已停止，不计入正式结果。

### 依赖服务

本轮复用已运行的服务，不重复启动：

- answer/extraction LLM：8007，进程为 `python -m vllm.entrypoints.openai.api_server --model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct --host 0.0.0.0 --port 8007`；
- embedding：8012，`.venv-zep/bin/python -u scripts/serve_openai_embeddings.py --model /raid5/zhiyangli/model/all-MiniLM-L6-v2 --host 127.0.0.1 --port 8012 --device cuda:0`，返回 384 维向量；
- Neo4j：`neo4j:5`，容器名和数据路径如上。

新建 Neo4j 实例的命令为：

```bash
mkdir -p /raid5/lhz/neo4j/zep-docqa-twowikimultihopqa-7b-final/data /raid5/lhz/neo4j/zep-docqa-twowikimultihopqa-7b-final/logs
docker run -d --name neo4j-zep-docqa-twowikimultihopqa-7b-final -p 7716:7687 -p 7516:7474 -e NEO4J_AUTH=neo4j/neo4jneo4j -e NEO4J_dbms_transaction_timeout=300s -e NEO4J_db_transaction_timeout=300s -v /raid5/lhz/neo4j/zep-docqa-twowikimultihopqa-7b-final/data:/data -v /raid5/lhz/neo4j/zep-docqa-twowikimultihopqa-7b-final/logs:/logs neo4j:5
```

### 启动和监控命令

完整 run 放在 tmux 会话 `zep-qa-2wiki-7b` 中，实际启动命令为：

```bash
tmux new-session -d -s zep-qa-2wiki-7b
tmux send-keys -t zep-qa-2wiki-7b:0 'cd /home/lhz/code/LLM-KnowledgeArena && export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 && .venv-zep/bin/python -u scripts/run_zep_document_qa.py --config configs/experiments/zep_docqa_twowikimultihopqa_7b.yaml --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results 2>&1 | tee /tmp/zep-qa-2wiki-7b.log' C-m
```

查看状态或日志：

```bash
tmux list-sessions | grep zep-qa-2wiki-7b
tail -f /tmp/zep-qa-2wiki-7b.log
```

2 条 smoke 已成功完成（`errors=0`，EM/F1 均为 1.0）。此前两次完整启动均未作为正式结果
保留：第一次误指向旧 7712，第二次虽使用 7713 但采用了不可见的直接启动方式，随后按可审查要求停止。
正式 run 使用新 7716，并通过 `tmux send-keys` 输入命令；run ID 以正式启动时实际输出为准。

### Ingest 开销统计口径

本轮及之后的 Zep run 会像 iRCoT 的 `prepare_with_metadata()` 一样，把 ingest 作为独立的
sample/corpus 生命周期记录到 `metadata/{run_id}.jsonl`，并在 metrics 中汇总。统计由
`RobustOpenAIGenericClient` 在每次 Graphiti 内部 OpenAI-compatible 请求返回时直接读取
`response.usage`，因此覆盖 entity/edge extraction、dedup、timestamp、repair/retry 等实际
LLM 请求，而不是用 tokenizer 估算：

- `prepare_latency_ms`：从开始 prepare 到全部 episode 写入完成的 wall-clock 时间，包含 Graphiti 的 embedding 和 Neo4j 写入；
- `prepare_llm_latency_ms`：所有 Graphiti prepare 阶段 LLM API 请求耗时之和；
- `prepare_llm_prompt_tokens`、`prepare_llm_completion_tokens`、`prepare_llm_total_tokens`：prepare 阶段 LLM 输入/输出/合计 token；
- `prepare_llm_call_count`、`prepare_llm_failed_call_count`：底层请求次数，repair 和 retry 作为实际额外请求计入。

QA trace 的 `extra` 也复制同一组 prepare 字段，方便按问题查看；answer 阶段的 token 和
端到端 latency 保留在 trace 的 `token_usage`、`latency_ms` 中，并在 run-level metrics
中汇总为 `inference_*` 字段。

### 实验启动固定检查项

每个方法在每个 benchmark 启动前，先确认：

1. answer/memory/extraction 模型已在目标端口启动，且服务返回的模型 ID 与配置一致；
2. embedding 服务已启动，模型路径、端口和向量维度与方法配置一致；
3. Neo4j/数据库等依赖已启动，端口、认证和数据目录正确，并与其它 run 隔离；
4. 使用独立 tmux shell，通过 `tmux send-keys` 输入可见的实际运行命令；
5. 同时保留 pane 输出和日志文件，先完成 smoke，再启动正式规模，并记录 run ID、进度和异常。
