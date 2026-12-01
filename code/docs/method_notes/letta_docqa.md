# Letta Document-QA 适配说明

## 适配边界

`letta_docqa` 是独立于 conversation Letta adapter 的 QA 变体，不修改
`src/ragbench/methods/memory/letta.py` 的既有路径。

每个 QA sample 创建一个 sample-local Letta agent；每个非空 source document
写入一条 archival memory passage：

```text
one question-specific corpus
    └── one source document = one archival passage
```

不构造 speaker、session、user profile 或伪造 conversation turn。每条 passage
使用 `document:<source_id>` tag，检索 trace 中通过该 tag 恢复 `source_ids`。

## Workflow 适配

默认使用 `answer_mode=workflow`，保留原 Letta workflow 的主要阶段：

```text
decision → archival search → answer → optional fallback
```

QA 场景的调整为：

- 保留 Letta workflow 的 decision 行为；模型可以在 `search_archival`、`search_recall`、
  `direct` 之间选择。QA adapter 不额外丢弃 decision 结果；
- `workflow_recall_enabled=false`：每个 sample 只有一个问题，没有跨问题的 recall memory；
- `workflow_curator_enabled=false`：没有用户对话需要写入人格/长期 recall memory；
- fallback 仍保留，用于初次回答为 `unknown`、空答案等情况时重新搜索 archival memory；
- 最终 answer 调用显式使用 document-QA system prompt；decision 使用独立的 workflow prompt。

## Prompt

最终回答使用与 main RAG/其它 DocQA 一致的语义：

```text
System:
You are a precise question-answering assistant. Use ONLY the provided context
to answer. If the answer is a named entity, date, number, or short phrase,
reply with that span only (no extra words, no full sentences). If the context
is insufficient, answer with your best guess based on the context.

User:
Context:
{memories}

Question: {question}
Answer:
```

decision prompt 改为 document QA 语义，提示当前 sample 有 question-specific
reference corpus，并优先选择 `search_archival`。原 Letta conversation prompt
中关于 conversation、timestamp、recall curator 的语义不用于最终回答。

## 输入长度与 archival passage

Letta archival memory 默认单条 passage 上限约 8192 tokens。adapter 使用
`max_archival_tokens=8192`，以 Letta 当前近似计数方式进行写入前保护；过长文档按 UTF-8
字节前缀截断，并在 `prepare_stats.archival_truncations` 中记录原始/发送长度和 source id。

这只限制写入 Letta archival memory 的单条 document，不改变 answer 阶段的检索 top-k。
answer 阶段仍复用已有 Letta workflow 的完整请求预算和 trace 审计逻辑。

### Archival search page size

`archival_memory_search` 的默认 page size 是 Letta 服务进程级设置，默认值保持为
`3`，因此不会改变 conversation/memory benchmark。为 QA bench 启动专用 Letta 服务时，
可通过环境变量局部设置为 `2`：

```bash
LETTA_RETRIEVAL_QUERY_DEFAULT_PAGE_SIZE=2 \
  .venv-letta/bin/letta server --host 127.0.0.1 --port 8284
```

该变量在服务启动时读取；已运行的 Letta 服务需要重启对应的专用实例才会生效。

## 配置与运行

方法配置：`configs/methods/letta_docqa.yaml`

实验配置：

- `configs/experiments/letta_docqa_hotpotqa.yaml`
- `configs/experiments/letta_docqa_triviaqa.yaml`

当前默认：

| 参数 | 值 |
|---|---|
| answer mode | workflow |
| top-k | 5 |
| answer max tokens | 128 |
| answer temperature | 0.0 |
| answer/memory LLM | Qwen2.5-7B-Instruct |
| answer/memory LLM endpoint | 8007 |
| Letta REST | 8284 |
| embedding endpoint | 7995 |
| archival passage budget | 8192 approximate tokens |
| archival search page size | default 3；QA 专用 Letta 服务建议 2 |
| answer input budget | 32000 tokens，包括 QA system/user chat template |
| dataset size | HotpotQA/TriviaQA 各前 1,000 题 |

通用 runner：`scripts/run_document_qa_memory.py`。正式运行前应先确认 Letta REST、
PostgreSQL/pgvector 和独立 embedding 服务已经启动。

```bash
cd /home/lhz/code/LLM-KnowledgeArena
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
.venv-letta/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/letta_docqa_hotpotqa.yaml --llm-base-url http://localhost:8007/v1 --memory-llm-base-url http://localhost:8007/v1
.venv-letta/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/letta_docqa_triviaqa.yaml --llm-base-url http://localhost:8007/v1 --memory-llm-base-url http://localhost:8007/v1
```

两个数据集应在同一 8007 answer LLM 上串行执行；run ID 由 runner 自动生成，结果写入
统一 `/raid5/zhiyangli/LLM-KnowledgeArena-Results`。

## 与原 Letta adapter 的区别

| 方面 | conversation Letta | `letta_docqa` |
|---|---|---|
| 写入单位 | session conversation | source document |
| speaker/session | 使用 | 不构造 |
| answer mode | 可 agent-loop/retrieval/workflow | 默认 workflow |
| top-k | conversation 配置通常为 10 | 5，与 main QA 对齐 |
| recall curator | 可启用 | 关闭 |
| final answer prompt | conversation memories | document-QA context |
| sample 隔离 | 一个 sample 一个 agent | 一个 sample 一个 agent |

`_first_sentence()` 仍保留在 DocQA workflow 中，因为它是 Memory-in workflow 参考实现的
一部分；但 trace 同时保留 `raw_completion`，便于后续检查句号截断是否损伤 QA 答案。

## 2WikiMultihopQA dev（n1000）

2Wiki 每题独立写入 10 篇 Wikipedia paragraphs，dataset YAML 固定 dev 前 1,000 题。本次使用 8010，
在 A-MEM、MemoChat 后串行运行；Letta REST/embedding 服务保持既有独立实例：

```bash
.venv-letta/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/letta_docqa_twowikimultihopqa.yaml --output-dir "$R" --llm-base-url http://localhost:8010/v1 --memory-llm-base-url http://localhost:8010/v1
```

没有修改 Letta third-party 源码，也没有修改原有 Letta conversation runner。

## HotpotQA 正式运行（n1000，8010）

HotpotQA 同样按每题独立 corpus 运行，复用 Letta REST `8284`、embedding API `7999` 和 tool-call LLM `8010`：

```bash
.venv-letta/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/letta_docqa_hotpotqa.yaml --output-dir "$R" --llm-base-url http://localhost:8010/v1 --memory-llm-base-url http://localhost:8010/v1
```

## FRAMES localwiki 正式运行（n172，8008 队列）

```bash
.venv-letta/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/letta_docqa_frames_localwiki.yaml --output-dir "$R" --llm-base-url http://localhost:8008/v1 --memory-llm-base-url http://localhost:8008/v1
```

## GraphRAG-Bench medical / novel（共享 corpus，n1000）

这两个 subset 使用 global runner：每个 subset 的 corpus 只 ingest 一次，随后回答该 subset 的 1,000 个问题。
本轮使用独立 GPU7 embedding API `8025`，与其它 Letta QA 实验分开；answer/memory LLM 使用 tool-call
Qwen `8006`，Letta REST 使用独立实例 `8289`（PostgreSQL/pgvector `5439`）。medical 完成后再启动 novel，
两个 subset 不并行运行。

```bash
cd /home/lhz/code/LLM-KnowledgeArena
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results
.venv-letta/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/letta_docqa_graphrag_bench_medical.yaml --scope subset --output-dir "$R" --llm-base-url http://localhost:8006/v1 --memory-llm-base-url http://localhost:8006/v1 &&
.venv-letta/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/letta_docqa_graphrag_bench_novel.yaml --scope subset --output-dir "$R" --llm-base-url http://localhost:8006/v1 --memory-llm-base-url http://localhost:8006/v1
```

## MultiHop-RAG 正式运行（共享 corpus，n1000，Qwen 7B）

本轮不复用 8284/5433，也不使用被其它实验占用的 7992/7993。Letta 使用独立 REST `8286`、PostgreSQL/pgvector `5435`、
GPU 0 embedding API `7990`；answer/memory LLM 使用 8009。启动命令如下：

```bash
mkdir -p /raid5/lhz/letta-pgvector-multihoprag-data
docker run -d --name letta-pgvector-multihoprag -e POSTGRES_DB=letta -e POSTGRES_USER=letta -e POSTGRES_PASSWORD=letta -p 127.0.0.1:5435:5432 -v /raid5/lhz/letta-pgvector-multihoprag-data:/var/lib/postgresql/data pgvector/pgvector:pg16
CUDA_VISIBLE_DEVICES=0 .venv-letta/bin/python scripts/serve_openai_embeddings.py --model /raid5/zhiyangli/model/all-MiniLM-L6-v2 --host 127.0.0.1 --port 7990 --device cuda:0
LETTA_PG_URI=postgresql://letta:letta@127.0.0.1:5435/letta LETTA_PG_USER=letta LETTA_PG_PASSWORD=letta LETTA_PG_HOST=127.0.0.1 LETTA_PG_PORT=5435 .venv-letta/bin/letta server --host 127.0.0.1 --port 8286
```

服务确认：

```bash
ss -ltn '( sport = :7990 or sport = :8286 or sport = :5435 )'
```

正式运行使用全局一次性 ingest，不手动指定 run ID：

```bash
cd /home/lhz/code/LLM-KnowledgeArena && export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 && R=/raid5/zhiyangli/LLM-KnowledgeArena-Results && .venv-letta/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/letta_docqa_multihoprag.yaml --n-samples 1000 --scope shared --output-dir "$R" --llm-base-url http://localhost:8009/v1 --memory-llm-base-url http://localhost:8009/v1
```

## NQ-HTML 正式运行（n1000，Qwen 7B）

本轮使用 NQ-HTML 专用的、全新初始化的 Letta 服务实例，不复用旧实验数据库中的数据：

- PostgreSQL/pgvector 容器：`letta-pgvector-nq-html-smoke`
- PostgreSQL 宿主机端口：`5433`
- Letta REST：`127.0.0.1:8284`
- Letta 专用 embedding API：`7995`
- answer/memory LLM：`8006`

旧的 `letta-pgvector-70b` 若仍保留，其容器应先停止；不要让两个实例同时占用
`5433`。下面的命令在独立 tmux session/window 中依次执行。

### 启动 NQ-HTML 专用 PostgreSQL/pgvector

```bash
mkdir -p /raid5/lhz/letta-pgvector-nq-html-smoke-data
docker run -d --name letta-pgvector-nq-html-smoke \
  -e POSTGRES_DB=letta \
  -e POSTGRES_USER=letta \
  -e POSTGRES_PASSWORD=letta \
  -p 127.0.0.1:5433:5432 \
  -v /raid5/lhz/letta-pgvector-nq-html-smoke-data:/var/lib/postgresql/data \
  pgvector/pgvector:pg16
```

等待数据库 ready 后，在空数据库中启用 pgvector，并执行 Letta 官方 Alembic migration：

```bash
docker exec letta-pgvector-nq-html-smoke \
  psql -U letta -d letta -c "CREATE EXTENSION IF NOT EXISTS vector;"

cd /home/lhz/code/LLM-KnowledgeArena/third_party/letta
LETTA_PG_URI='postgresql://letta:letta@127.0.0.1:5433/letta' \
LETTA_PG_USER=letta \
LETTA_PG_PASSWORD=letta \
LETTA_PG_HOST=127.0.0.1 \
LETTA_PG_PORT=5433 \
/home/lhz/code/LLM-KnowledgeArena/.venv-letta/bin/alembic upgrade head
```

### 启动 NQ-HTML 专用 Letta REST

在另一个 tmux window 中执行；正常启动标志是
`Uvicorn running on http://127.0.0.1:8284`：

```bash
cd /home/lhz/code/LLM-KnowledgeArena
LETTA_PG_DB=letta \
LETTA_PG_USER=letta \
LETTA_PG_PASSWORD=letta \
LETTA_PG_HOST=127.0.0.1 \
LETTA_PG_PORT=5433 \
.venv-letta/bin/letta server --host 127.0.0.1 --port 8284
```

启动并确认 REST 后，再运行下面的正式命令：

```bash
cd /home/lhz/code/LLM-KnowledgeArena && export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 && R=/raid5/zhiyangli/LLM-KnowledgeArena-Results && .venv-letta/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/letta_docqa_nq_html.yaml --output-dir "$R" --llm-base-url http://localhost:8006/v1 --memory-llm-base-url http://localhost:8006/v1
```

## NQ-REAR 正式运行（共享 corpus，n1000，8012）

NQ-REAR 使用共享的 9,633 条 passages，运行时显式指定 `--scope shared`，并为本实验隔离
Letta 数据库和服务：PostgreSQL/pgvector `5438`、Letta REST `8288`、GPU7 embedding API
`8024`；answer/memory LLM 使用已有的 tool-call Qwen `8012`。Letta QA 实例的 archival search
page size 通过 `LETTA_RETRIEVAL_QUERY_DEFAULT_PAGE_SIZE=2` 配置。

服务由 tmux session `letta-nq-rear-services-8012` 管理，embedding 和 Letta 分别位于
`embedding`、`letta` 窗口。正式 runner 命令为：

```bash
cd /home/lhz/code/LLM-KnowledgeArena
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results
.venv-letta/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/letta_docqa_nq_rear.yaml \
  --scope shared --output-dir "$R" \
  --run-id letta_docqa__nq_rear__qwen25-7b__llm8012__page2__full__20260915 \
  --llm-base-url http://localhost:8012/v1 \
  --memory-llm-base-url http://localhost:8012/v1
```

## Qwen2.5-14B HotpotQA 正式运行（n1000）

本轮使用独立的 Letta REST `8285`、PostgreSQL/pgvector `5434` 和 GPU embedding API `8011`；
answer/memory LLM 均为无 tool-call 的 Qwen2.5-14B `8007`。服务由 `docqa14b-services` session
管理，PostgreSQL 容器为 `letta-pgvector-14b`。正式结果写入统一结果目录，run ID 自动生成。

```bash
cd /home/lhz/code/LLM-KnowledgeArena && export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 && R=/raid5/zhiyangli/LLM-KnowledgeArena-Results && .venv-letta/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/letta_docqa_hotpotqa_14b.yaml --output-dir "$R" --llm-base-url http://localhost:8007/v1 --memory-llm-base-url http://localhost:8007/v1
```

## Qwen2.5-14B 2WikiMultihopQA-dev 正式运行（n1000）

本轮使用全新隔离的 Letta REST `8287`、PostgreSQL/pgvector `5436` 和 GPU embedding API `8012`；
answer/memory LLM 均为无 tool-call 的 Qwen2.5-14B `8007`。PostgreSQL 容器为
`letta-pgvector-2wiki-14b`，数据位于 `/raid5/lhz/letta-pgvector-2wiki-14b-data`。Letta 与 Zep 串行运行，
因此可以共享无状态的 embedding API `8012`。

### 服务启动命令

```bash
docker run -d --name letta-pgvector-2wiki-14b -e POSTGRES_DB=letta -e POSTGRES_USER=letta -e POSTGRES_PASSWORD=letta -p 127.0.0.1:5436:5432 -v /raid5/lhz/letta-pgvector-2wiki-14b-data:/var/lib/postgresql/data pgvector/pgvector:pg16
docker exec letta-pgvector-2wiki-14b psql -U letta -d letta -c "CREATE EXTENSION IF NOT EXISTS vector;"
cd /home/lhz/code/LLM-KnowledgeArena/third_party/letta && LETTA_PG_URI=postgresql://letta:letta@127.0.0.1:5436/letta LETTA_PG_USER=letta LETTA_PG_PASSWORD=letta LETTA_PG_HOST=127.0.0.1 LETTA_PG_PORT=5436 /home/lhz/code/LLM-KnowledgeArena/.venv-letta/bin/alembic upgrade head
cd /home/lhz/code/LLM-KnowledgeArena && LETTA_PG_URI=postgresql://letta:letta@127.0.0.1:5436/letta LETTA_PG_USER=letta LETTA_PG_PASSWORD=letta LETTA_PG_HOST=127.0.0.1 LETTA_PG_PORT=5436 .venv-letta/bin/letta server --host 127.0.0.1 --port 8287
CUDA_VISIBLE_DEVICES=0 .venv-zep/bin/python -u scripts/serve_openai_embeddings.py --model /raid5/zhiyangli/model/all-MiniLM-L6-v2 --host 127.0.0.1 --port 8012 --device cuda:0
```

### 正式运行命令

```bash
cd /home/lhz/code/LLM-KnowledgeArena && export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 && R=/raid5/zhiyangli/LLM-KnowledgeArena-Results && .venv-letta/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/letta_docqa_twowikimultihopqa_14b.yaml --output-dir "$R" --llm-base-url http://localhost:8007/v1 --memory-llm-base-url http://localhost:8007/v1
```
