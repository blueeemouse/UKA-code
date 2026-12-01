# MemGPT / Letta 方法复现笔记

## Letta 服务启动 / 重启（PostgreSQL 5437）

Letta runner 只连接 REST API；每次机器重启或 Letta 服务退出后，需要先恢复 PostgreSQL/pgvector
容器和 Letta REST server。当前隔离实例使用容器 `letta-pgvector-70b`（本机 `5433`）与 REST
端口 `8283`。仅重启 REST 不会删除 PostgreSQL 数据、Docker 镜像或 `/raid5` bind mount。

```bash
# 当前 smoke 使用的容器；若容器已经创建但未运行
docker start letta-paper-smoke-pg-5437

# 在独立 tmux window 中启动 Letta REST。
# 必须显式给出 5437；裸运行 `letta server` 会默认尝试 5432。
cd /home/lhz/code/LLM-KnowledgeArena
LETTA_PG_URI=postgresql://letta:letta@127.0.0.1:5437/letta \
LETTA_PG_DB=letta \
LETTA_PG_USER=letta \
LETTA_PG_PASSWORD=letta \
LETTA_PG_HOST=127.0.0.1 \
LETTA_PG_PORT=5437 \
.venv-letta/bin/letta server --host 127.0.0.1 --port 8283
```

正常启动的标志为 `Uvicorn running on http://127.0.0.1:8283`。实验配置的
`delete_agent_on_finish=true` 会清理正常完成的 sample agent；排障时优先重启 REST，不要直接删除
PostgreSQL 数据目录。

## Qwen3.5-27B agent-loop 实验（准备于 2026-10-05）

本轮使用真正的 `memgpt_letta + agent_loop` 身份，不使用旧的
`memgpt_letta_mab_lme.yaml`（它是 `letta_retrieval`，不是 MemGPT agent-loop）。Letta 的内部
agent 请求直接由 Letta 服务发往 8013，因此 Qwen3.5-27B 的 vLLM 启动脚本需要保留
`--default-chat-template-kwargs '{"enable_thinking": false}'`；普通 runner 的
`--disable-thinking` 只覆盖 runner 自己发出的请求，不能可靠地传入 Letta 内部请求。

配置文件、8 个 benchmark 的串行命令和 tokenizer 参数已经集中到：

```bash
scripts/run_memgpt_qwen35_27b_serial.sh
```

该脚本只在确认 8013、共享 Letta REST `8283` 和共享 embedding API `7999` 均已就绪后执行；脚本
本身会先做三项健康检查。LOCOMO/MAB-LME 使用专用的
`run_memgpt_letta_*.py`，其余六个 document-QA benchmark 使用 `run_document_qa_memory.py`，
并统一使用 Qwen3.5-27B tokenizer 与关闭 thinking。当前 27B 实验的 embedding 服务绑定 GPU4，
不会占用 Qwen3.5-27B 使用的 GPU3/5/6/7。

正式串行启动命令：

```bash
tmux new-session -d -s memgpt-qwen35-27b-serial \
  'cd /home/lhz/code/LLM-KnowledgeArena && exec ./scripts/run_memgpt_qwen35_27b_serial.sh 2>&1 | tee /tmp/memgpt-qwen35-27b-serial.log'
tmux new-window -t memgpt-qwen35-27b-serial -n monitor \
  'tail -F /tmp/memgpt-qwen35-27b-serial.log'
```

启动前后的 agent-loop 硬校验：

```bash
rg -n 'answer_mode: agent_loop|--answer-mode agent_loop' \
  configs/methods/memgpt_agentloop_docqa_qwen35_27b.yaml \
  configs/experiments/memgpt_agentloop_*qwen35_27b.yaml \
  scripts/run_memgpt_qwen35_27b_serial.sh
```

LOCOMO/MAB-LME 的 runner 额外显式传入 `--answer-mode agent_loop`；六个 document-QA 配置自身
显式设置 `answer_mode: agent_loop`。因此本轮不会把旧的 retrieval/workflow 配置误当成 MemGPT
结果。

本轮实际启动状态（2026-10-05）：

```text
tmux session: memgpt-qwen35-27b-serial
queue log:    /tmp/memgpt-qwen35-27b-serial.log
Letta:        8283 (PostgreSQL 5437)
Embedding:    7999 (GPU4, all-MiniLM-L6-v2)
LLM:          8013 (Qwen3.5-27B, enable_thinking=false)
first run:    memgpt_agentloop__locomo__qwen35-27b__8013__20261005-184500
```

此前因 Letta/embedding 未启动产生的 `20261005-181903` run，以及 tokenizer 映射修正前中断的
`20261005-182317` run，均不纳入结果。

### Qwen3.5 tokenizer 映射修正

Letta agent-loop 的 hard-eviction 预检会执行 `AutoTokenizer.from_pretrained()`。Qwen3.5 的
vLLM 外部服务名是 `qwen35-27b`，但 tokenizer 实际位于本地目录，因此 MemGPT 的内部
`memory_llm_model` 必须使用 `/raid5/zhiyangli/model/Qwen3.5-27B`。为使 Letta 发出的 OpenAI
请求仍能被 8013 接受，tool-call vLLM 启动脚本同时暴露两个 served name：

```bash
--served-model-name qwen35-27b /raid5/zhiyangli/model/Qwen3.5-27B
```

外部 answer LLM 仍使用 `qwen35-27b`；只有 Letta 内部 memory LLM 使用本地路径。二者指向
同一份权重，不改变模型或推理参数。`run_memgpt_qwen35_27b_serial.sh` 已同步使用这两个名字。

## MAB LME（7B workflow 修复后重跑）

此配置使用 workflow、`answer_request_input_budget_tokens=32000`、Letta `8284`、Qwen 7B
answer/memory LLM `8006`，以及独立 embedding API `7998`。run ID 由 runner 自动生成；结果写入
统一 `/raid5/zhiyangli/LLM-KnowledgeArena-Results` 目录。

```bash
cd /home/lhz/code/LLM-KnowledgeArena
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
PYTHONUNBUFFERED=1 .venv-letta/bin/python scripts/run_memgpt_letta_longmemeval.py \
  --config configs/experiments/memgpt_letta_workflow_mab_lme_rerun.yaml
```

## MAB LME（7B 正式运行）

```bash
.venv-letta/bin/python scripts/run_memgpt_letta_longmemeval.py \
  --config configs/experiments/memgpt_letta_mab_lme.yaml
```

使用 `retrieval_prompt` 模式；LLM 端口为 `8005`，Letta REST server 为 `8283`，embedding
服务为 `7999`。每个 MAB conversation 创建一个独立 agent，并回答该 context 的全部 query。

### 2026-07-29：MAB LME 的 32k 上下文边界

本次 7B 正式运行（300 QA）有 44 条 `RetryError(... BadRequestError)`。失败发生在
`retrieval_prompt` 的最终 `answer_llm` 调用，而非 Letta agent 创建、archival memory 写入或
检索：其余 256 条 QA 均正常完成。高置信度原因是最终 prompt 超出 8005 上 32k 模型服务的
可用上下文预算：成功请求的 prompt 已最高达 32,606 tokens，而 `answer_max_tokens=128`，几乎
贴近 `memory_llm_context_window=32,768`。top-10 passages 会被直接拼接，当前 adapter 只限制
单条 archival memory 的长度，未限制拼接后最终 answer prompt 的总 token 数；不同 query 命中
的 passage 长度不同，因此只有部分 query 触发 400。

此前 LOCOMO 的 Letta retrieval-prompt 正式运行（7B 和 14B，各 1,540 QA）均为 0 error，说明
这是 MAB LME 较长检索上下文暴露出的边界，而非通用 Letta/数据库故障。vLLM 当次的原始 400
响应正文未保留，故“上下文超限”基于 prompt token 分布和失败模式判断，尚非服务端逐字报错。
后续若重跑 MAB，应仅在该 benchmark 的配置/adapter 边界增加总 prompt token budget（或降低
`top_k`），避免改动 Letta third-party 源码及既有 LOCOMO 设置。

### MAB LME 评测

评估会将全部 300 QA 纳入分数；其中 44 条请求错误目前作为空 prediction 计零分，汇报时须同时
标明有效回答覆盖率 `256/300`。

```bash
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results
RID=memgpt_letta__mab_lme__qwen2.5-7b-instruct__seed42__top10__20260729-0912
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1

bash scripts/eval_memory_predictions.sh \
  --benchmark mab_lme \
  --predictions "$R/archive/20260817_additional_superseded_runs/predictions/$RID.jsonl" \
  --simplify \
  --simplify-base-url http://localhost:8006/v1
```

本文记录 `memgpt_letta` 在本框架中的接入方案、实现边界、运行依赖和 trace 口径。通用方法接入规范见 `docs/method_notes/method_integration_guide.md`。

## 方法身份（2026-09-12 Tier 0 拆分）

`memgpt_letta` 适配器里其实有两种身份，之前都用同一个 method name 汇报，导致结果口径混淆。
现已拆分，并在每条 trace 的 `extra` 中显式标注：

| 身份 | method_name + answer_mode | 是否 MemGPT | trace 标记 |
|------|---------------------------|-------------|-----------|
| MemGPT 论文对齐（agent loop） | `memgpt_letta` + `agent_loop` | 是 | `method_family=memgpt_paper_agentloop`，`paper_aligned=true` |
| Letta 仅作记忆后端（Memory-in 风格） | `letta_retrieval` + `retrieval_prompt` | 否 | `method_family=letta_memory_backend`，`paper_aligned=false` |
| Memory-in workflow 变体 | `memgpt_letta_wf` + `workflow` | 否 | 同上 |

- 只有 `agent_loop` 真正调用 `/v1/agents/{id}/messages`，让 Letta agent 自主选择工具；
  `retrieval_prompt`/`workflow` **不调用 agent loop**，等价于"把 Letta 当 archival 向量库 +
  外部 RAG/workflow"。
- 因此 7B/14B 的历史 `memgpt_letta` 结果（retrieval/workflow）**不应称为 MemGPT 复现**；
  它们现在是 `letta_retrieval` / `memgpt_letta_wf` 身份。历史 run id（`memgpt_letta__...`）
  仍指向拆分前的同一行为，`MEMORY_SUMMARY.md` 中的历史 RID 不受影响。
- `Trace.extra["paper_components"]` 逐项记录论文组件是否生效；其中
  `queue_manager_memory_pressure`（论文 C5）在本 benchmark 恒为 `false`，原因见下节。
- submodule 固定在 `third_party/letta` tag `0.16.8`（commit `113153571`）；版本与论文的差异、
  以及"是否需要换 submodule 版本"的结论见 `docs/method_notes/letta_source_analysis.md`。
- 完整差距分析与修改优先级见 `docs/method_notes/memgpt_letta_alignment_review.md`。

### C5（memory pressure / queue eviction）评测边界

本项目的 conversation-memory benchmark（LoCoMo / LongMemEval / MAB-LME）每题独立、
单次交互很短，**不会触发**论文的 queue manager（0.75 预警 / token 截断 / recursive summary）。
且 Letta 0.16.8 的 `/messages` agent loop 也不再实现该机制（见 `letta_source_analysis.md`）。
因此 C5 明确声明为**不在本 benchmark 评测范围**；若要评测它，需要另设 MSC 式多轮 session 任务。

## 当前 benchmark 运行策略：archival prefill + agentic answer（2026-09-13）

我们暂时放弃把论文式的 agent loop 用在**每个输入 chunk 的摄入阶段**。原因不是语义方向错误，
而是每个 chunk 都调用一次 `/messages`，并允许 agent 多步决定写入哪一层，成本会随 corpus 规模快速放大。
在 8007 的 tool-call smoke 中：

- GraphRAG-bench novel：10 个 chunk 的摄入耗时 141.2 秒，产生 10 次 LLM call、28 个 agent step、
  18 次工具调用；该 corpus 约 3264 个 chunk，线性外推已约 12.8 小时，且未计入上下文增长带来的额外开销。
- MAB-LME 首个 context：前 10 个 turn 打包为 2 个 chunk，摄入耗时 34.8 秒；该 context 当前约
  258 个 chunk，粗略外推约 75 分钟。这个数字只是规模预警，不代表完整数据集的精确耗时。

随后使用 8012 的 Qwen2.5-7B tool-call 服务、Letta 8283 和 embedding 7999 做了端到端验证：

- LOCOMO 1 个 sample、2 个问题：19 个 chunk 的 archival prefill 耗时 5.76 秒，摄入阶段
  `prepare_llm_call_count=0`；第一个问题成功调用 `archival_memory_search` 并返回非空答案。
  第二个问题因复用同一 agent 的 message buffer，请求达到 36,131 input tokens，超过 32k 上限并
  返回 500。这说明同一 context 的多 QA 在当前实现下不能直接全量运行，需先处理 buffer 清理或
  QA 上下文预算。
- LongMemEval 1 个 context、1 个问题：8 个 chunk 的 archival prefill 耗时 2.76 秒，摄入阶段
  仍为 0 次 LLM；回答阶段连续调用 3 次 `archival_memory_search`，但最终答案答偏，累计 prompt
  token 为 69,792。即 7B 已能触发检索工具，但长 context 下的检索-回答质量尚不稳定。

因此下一步不是立即全量运行，而是先确定 QA message buffer 策略，再用少量多 QA 样本检查答案
质量；`archival_prefill` 本身的端到端链路已经通过 smoke。

### Recall Memory 的语料边界与当前取舍（2026-09-14）

`conversation_search` 是 Letta/MemGPT 的 Recall Memory 检索工具。它搜索的是 agent 已经处理过的
message history，而不是一个天然独立于对话的“输入文档库”：其中可以包括 user message、assistant
message、inner thought、tool call 和 tool return。因此论文中的 Recall 语料**不等于前面 QA 的答案**；
前序 QA 只是连续对话场景下可能进入 message history 的一种内容。

论文的 DMR（Deep Memory Retrieval，深层记忆检索）设定把历史对话作为连续消息流，消息进入 FIFO 后持久化到 recall storage，回答时可以用
`conversation_search` 找回历史；这是 Recall 的主要使用场景。论文的 document-QA/KV 设定则把预先给定的
文档集合放入 archival storage，再由 agent 使用 `archival_memory_search` 检索。两种设定不能混为一谈。

本项目当前采用的是后者的工程口径：`archival_prefill` 直接把预先给定的 context chunks 写入 archival
memory，不通过 `/messages`，所以这些 context 不进入 FIFO，也不进入 Letta 的 Recall Memory。QA 阶段
保留 agentic loop，但正式工具面只开放 `archival_memory_search` 和 `send_message`，并隔离前题的 message
buffer；因此当前 benchmark 的 context 检索实际上是 archival-only，而不是 recall + archival。

这与两个参考实现的直接写入路径相似，但入口和粒度不同：

- **Memory-in-the-LLM-Era**（`code/Method/memgpt/letta_workflow.py`）在创建 agent 后、QA 前，按
  session 将日期和发言人拼成一段文本，再直接 `POST /v1/agents/{agent_id}/archival-memory`；不经
  `/messages`，所以 prepare 不调用 agent LLM。
- **MemoryData** 的默认 `config/hybrid_letta.yaml` 指定 `letta_mode: insert`、
  `agent_chunk_size: 2048`。`utils/agent.py` 中 `insert` 分支在 memorizing 时调用
  `passage_manager.insert_passage(...)` 直接插入 passage；`letta_mode: chat` 才会把输入发给
  `client.send_message(...)` 让 agent 处理。因此上述默认配置的 prepare 同样不调用 agent LLM。
- **本项目**按约 2048-token chunk 直接调用 `POST /v1/agents/{agent_id}/archival-memory`，并附加
  tags/provenance。此 endpoint 是 Letta REST API 的 passage 创建入口；它与 agent loop 中模型调用的
  `archival_memory_insert` tool 是不同入口，当前 prepare 用前者，不用后者。

因此当前 prepare 的 `prepare_llm_call_count`、prompt/completion/total token 都应为 0 或不适用；不需要
为直接 passage insert 估算 LLM token。仍可记录 prepare latency、插入数量和 embedding 服务开销（若可取到）。
Letta 为 passage 建立向量索引时可能调用 embedding 模型，但 embedding token/计算不属于 LLM 生成 token。

#### Archival passage 的持久化、embedding 与检索

在当前 Letta 0.16.8 配置下，archival memory 不是 adapter 进程中的 list/dict，也不是 JSON 文件：它由
Letta 服务端持久化为 `ArchivalPassage` 记录。当前服务使用 PostgreSQL，embedding 列使用 pgvector；记录包含
passage 文本、embedding、embedding 配置和 tags。`POST /v1/agents/{id}/archival-memory` 经
`insert_archival_memory_async` 做单条 passage token 上限检查后，调用 `PassageManager.insert_passage`；后者
请求 agent 配置的 embedding endpoint 生成向量，再写入 SQL。若 archive 配置 Turbopuffer，代码还会尝试
把相同 passage/embedding 双写到 Turbopuffer；本地 PostgreSQL/pgvector 是当前运行配置的主存储路径。

当前 `memgpt_letta.yaml` 明确指定 embedding 模型 `/raid5/zhiyangli/model/all-MiniLM-L6-v2`、
OpenAI-compatible endpoint `http://localhost:7999/v1`、维度 384。也就是说，embedding 由 Letta 服务端
请求本地服务完成，adapter 不直接算向量。QA 时 agent 调用 `archival_memory_search`，Letta 服务端通过
共享的 `search_agent_archival_memory_async` 生成 query embedding 并检索 passage；REST 搜索 endpoint 与
agent tool 共用此检索路径。默认是语义/向量相似度搜索，可加 tags、时间范围过滤；不是简单的字符包含搜索。

**大输入单元的风险：** Letta 的 `PassageManager.insert_passage` 当前直接设置 `text_chunks = [text]`，
不会在 passage manager 内部再按 embedding 模型长度切分；源码还有 TODO 提醒检查 embedding 模型 token 上限。
因此如果上游把很长的 session/文档作为一个 passage，完整文本仍会存入 passage 记录，但 embedding 请求可能
超过 embedding endpoint 的输入上限而报错，或由具体 embedding 服务截断/拒绝。Letta 这层代码不能保证
“完整 passage 都进入了向量”。当前 adapter 的 `ingestion_granularity: chunk` 与约 2048-token 切分正是
为了把检索单元控制在合适大小；若以后改成 session/document 粒度，应先确认 embedding 模型的最大输入长度，
并在 adapter 侧切分，或显式验证 endpoint 的长文本行为。不要把 Letta 对 passage 写入的 8192 token 上限
误当成 embedding 模型的上下文长度：两者是不同限制。

这不是对论文 DMR/连续对话 Recall 路径的完整复现，而是为了适配预先给定 context、独立 QA 和可接受的
运行成本所做的明确取舍。若未来研究 Recall 对历史消息的能力，需要另设 `chat`/`agentic_ingest` 路径，
让每条输入经过 `/messages`，并单独评估 FIFO、消息检索、摄入成本及上下文管理；不把当前 archival-only
结果解释为 Recall 评测。当前仓库实现过小规模 `agentic_ingest` smoke（10 chunks 的 GraphRAG-Bench
Novel，以及 MAB-LME context 的前 2 chunks），但正式 benchmark 未采用该模式。

对当前 benchmark 而言，Recall 语料的边际价值也有限：评测 context 已经是预先给定的文档，直接写入
archival 更符合其数据形态；若再让每个输入经过 `/messages` 以构建 Recall，还会为每个 chunk 增加
agent/LLM 处理成本，并把输入阶段的 FIFO 管理问题引入评测。因此“放弃 Recall 输入路径”是有意的
效率与任务语义取舍，不是遗漏了 `conversation_search` 的实现。

### QA 之间的 message buffer 语义与评测决策（2026-09-14）

这里的 **message buffer** 不是 adapter 自己维护的一个 Python 列表，而是 Letta agent 的
in-context message 状态：`agent_state.message_ids` 指向当前 FIFO 中的 system message、用户消息、
agent 的 inner-monologue、tool call、tool return 和最终 `send_message`。这些事件同时会写入
Letta 的 message/recall storage；仍在 `message_ids` 中的部分会在下一次 `/messages` 请求中重新
装入 prompt。

在隔离改动之前，同一 context 的前一个 QA 会进入后一个 QA：runner 为一个 sample 创建一个
agent，随后循环调用 `method.answer()`；`_answer_with_agent_loop()` 每次只新增当前问题，但
Letta 0.16.8 的默认 `message_buffer_autoclear=false` 会让新请求加载既有 message buffer。
前一题的答案、搜索结果和工具调用可能因此成为后一题的上下文；这不是 archival memory 的
再次检索，而是 FIFO/in-context history 的直接携带。当前实现已显式设置
`message_buffer_autoclear=true`，并在每题前调用 `reset-messages`，所以正式 QA 不再采用该语义。

#### 论文语义

MemGPT 论文把 FIFO queue 设计成连续对话的滚动历史：每个新消息到来时，queue manager 将输入
和 agent 输出追加到 FIFO，并把它们写入 recall storage；接近上下文上限时才通过 memory-pressure
warning、eviction 和 recursive summary 管理队列。换句话说，如果多个问题确实是同一段连续对话，
前序 QA 进入后续 prompt 是论文方法的一部分；但论文的 document-QA 实验只要求把整个文档集合
放入 archival storage，再让 agent 为每个问题进行自主检索，没有规定评测中的多个独立问题必须
共享彼此的问答历史。论文强调的是单个问题内部可以多次检索/翻页，而不是让前一个 benchmark 答案
成为后一个问题的证据。

#### Letta 源码语义

Letta 0.16.8 的 `_prepare_in_context_messages_no_persist_async()` 在
`third_party/letta/letta/agents/helpers.py` 中按 `message_buffer_autoclear` 选择：

- `false`：读取完整的 `agent_state.message_ids`，所以前序 QA 的消息进入本次 LLM prompt；
- `true`：通常只读取第一个 system message，再加上当前请求消息。消息仍可保留在
  message/recall storage，若仍开放 `conversation_search`，agent 理论上仍可能主动搜到历史 QA。

`LettaAgentV2.step()` 在每次 `/messages` 后会更新 message ids；其 v2 summarizer 只有在达到/超过
上下文限制时才尝试压缩，且源码明确标记为 deprecated。当前 smoke 中第二个 LOCOMO QA 请求
达到 36,131 input tokens 后由 8012 的 32k 模型拒绝，正是该共享 buffer 语义的直接证据。

#### Token 截断/压缩并不能替代 QA 隔离

Letta/adapter 确实有几类 token 控制，但作用范围不同：

- `max_archival_tokens` 只限制单条 archival passage 的写入大小（当前 adapter 默认 8192），不限制
  agent QA 时 system prompt、tool schema、tool return 和当前问题的总长度；
- `answer_request_input_budget_tokens` 只用于 `retrieval_prompt` 的 adapter-side 外部 answer LLM，
  不会截断 Letta `/v1/agents/{id}/messages` 的 agent-loop 请求；
- Letta v2 的 `summarize_conversation_history()` 会在非 autoclear 模式下尝试压缩历史，但它是
  post-loop 的 deprecated summarizer，不是每次请求前的硬预算。Letta 的普通 tool executor 默认有
  `return_char_limit=50000` 字符的返回上限，但 V2 对 `conversation_search` /
  `archival_memory_search` 显式使用 `truncate=False`，所以该通用上限对当前搜索工具实际不生效。
  即使生效，它也只是单个 tool return 的字符上限，不是整个 agent request 的 token budget；多次检索
  仍可能累积到 context window。

另外，adapter 的 `tool_return_max_chars=2000` 只截断 trace 中保存的 tool-call/tool-return 展示，
不会截断实际发给 Letta 模型的内容。我们没有额外加入“每次检索结果”或“单次
`/messages` 内所有检索结果累计 token”截断：这不是 Letta 源码或 MemoryData 的既有机制，
而且后者会让后续检索按剩余预算被截断，改变方法的检索语义。当前没有对搜索 tool return 设置
有效的 Letta 原生截断；已有的上下文管理逻辑也不是
整个 agent request 的严格 token budget。因此，如果未来确实发生 context overflow，应先记录
单次请求的实际上下文组成，再单独设计并报告一种显式的预算/截断变体。

所以 token 压缩只能降低部分 overflow 风险，不能替代 QA 隔离。当前实现
固定启用 autoclear + reset，并移除跨题检索/写入工具；单题内部的多步 tool return 仍由 Letta 自己
管理，这也是保留 agentic answer loop 所必需的最小 message buffer。

#### MemoryData 的实际规避方式

MemoryData 并没有对每次 `archival_memory_search` 的中间返回做 token-aware 截断。它主要通过几层
工程约束降低风险：`letta_mode='insert'` 使输入构建阶段不调用 agent loop；配置使用
`agent_chunk_size=2048` 和 `letta_retrieval_page_size=3`，让单次搜索只返回较少的 passage；其
vendored Letta 0.7.0 对 `archival_memory_search` 同样设置 `truncate=False`，依赖分页而不是字符截断。
如果整个 message context 仍然溢出，旧版 Letta 的 V1 agent 会执行 summarizer/eviction 后重试。

本项目当前也将 Letta 0.16.8 的 `RETRIEVAL_QUERY_DEFAULT_PAGE_SIZE` 从默认 5 调为 3，作为与
MemoryData 对齐的粗粒度保护；它位于 `third_party/letta/letta/constants.py`，修改后必须重启 REST
server 才会生效。虽然名字保留了 `PAGE_SIZE`，在当前 0.16.8 中它实际是
`archival_memory_search(top_k=None)` 的单次默认返回上限，不是总 context 的 token budget。
当前 0.16.8 的工具签名没有 MemoryData 旧版所带的 `page/start` 分页参数，因此一次工具调用不会
自动分页；agent 只能在后续 step 中再次调用搜索（可换 query，或由模型显式传更大的 `top_k`）。
这里不要把它与 adapter 配置中的 `top_k=10` 混淆：在当前 `agent_loop` 路径中，agent 实际调用的
`archival_memory_search` 在未显式传 `top_k` 时每次默认返回 3 条；`top_k=10` 主要用于 agent loop 结束后通过
`/v1/passages/search` 重建 trace 的 `retrieved_docs`，不进入 agent 的 reasoning prompt。一个 QA
仍可能跨多个 agent step 多次调用搜索（甚至重复同一 query），所以一次 QA 的累计 tool-return 数量
仍可能大于 3。

这与当前 Letta 0.16.8 V2 不同：V2 对搜索结果也跳过通用 `return_char_limit`，而本项目创建 agent
时启用 `message_buffer_autoclear=true`，因此正常循环结束后的 summarization 不执行。V2 只有在
provider 错误被识别为 `ContextWindowExceededError` 时，才会尝试 deprecated summarizer 并重试；
本次 8010 的 500/422 错误没有进入这条 fallback，最终直接失败。因此 MemoryData 的 page size=3
可以作为基线，但不能解决我们当前的根本问题。当前已在 vendored Letta V2 的每次 provider 请求前
加入 token-aware 的 hard eviction（见下文），作为不依赖 provider 错误分类的上下文保护。

#### Memory-in-the-LLM-Era 的区别

`Memory-in-the-LLM-Era` 没有真正面对 Letta agent loop 中“上一轮 tool return 被带入下一轮 reasoning”
的问题，因为它不调用 Letta `/messages`。它的 QA 流程是独立的
`decision LLM → HTTP archival search → fresh answer LLM`；必要时再执行一次独立的 fallback answer。
每次 LLM 调用都重新组装 prompt，不会自动携带前一轮的 tool call/tool return。它通过
`retrieve_k` 限制 HTTP 搜索返回条数，但 `answer_question()` 本身没有严格的 tokenizer-based 总预算，
所以它只是避免了 agent-loop 累积，不代表实现了通用的 context budget 管理。

因此我们保留 agentic answer loop 时，正确的保护位于 Letta 每次下一轮 LLM 请求之前：根据完整的
system prompt、tool schema、当前 message、已有 tool returns 和输出预留，使用实际 tokenizer 计算
剩余预算；当前实现优先按完整的 assistant/tool 交互组从前往后驱逐较早的 response messages，
不截断单次搜索结果，也不删除 system prompt/当前问题。单独限制 `top_k/page_size` 只能作为粗粒度的
辅助措施，不能保证多轮检索不超出 context window。

#### 两个参考仓库

- `Memory-in-the-LLM-Era/code/Method/memgpt/letta_workflow.py` 不调用 Letta `/messages`，每题
  是独立的 decision → archival/recall search → answer 流程；它虽然在每题答案后用 curator
  抽取一条事实写入本地 JSON “recall”文件，后题最多通过显式 keyword search 读到这条派生事实，
  并不是 Letta FIFO message buffer。
- `all_mem/MemoryData/utils/agent.py` 在 `letta_mode='insert'` 下直接插入 archival；回答仍可
  调用 Letta `send_message`，但 `_reload_letta_query_runtime()` 会在每道 query 前恢复
  memorization-only baseline。因此前一题的 message/core/query-time 状态不会带入后一题，
  而共享的 archival corpus 保留。

#### 当前评测取舍与实现

我们的 QA 数据虽然按 context 分组，但问题本身是独立评测项，不应把前一个答案当作后一个问题
的证据。因此正式评测暂定采用：

```text
同一 context：共享 archival corpus
不同 query：从干净的 post-ingestion query state 开始
             不携带前一题的 FIFO、recall、core 修改或 query-time archival 写入
```

这会放弃连续对话场景中的“前序 QA 可影响后续 QA”，但保留每一道题内部的 agentic loop、工具自主
选择和多步 archival 检索。切换前的同 context 多 QA 结果只能视为共享状态 smoke，不能作为正式
结果。若未来要评测论文式持续对话，再单独开启共享
message buffer 的模式，并配套真正的 FIFO 水位线/summary/eviction。

该策略现已固定为 benchmark 的唯一运行口径，不再提供 `shared` 配置分支。实现包含三层保护：

1. 创建 agent 时设置 `message_buffer_autoclear=true`，并在每道题前调用 Letta 的
   `PATCH /v1/agents/{id}/reset-messages`；
2. ingestion 完成后卸载 `conversation_search`，避免从持久化 recall storage 搜到前题；
3. 卸载 core-memory/archival-insert 等会跨题修改状态的工具，只保留
   `archival_memory_search` 和用于结束 agent loop 的 `send_message`。

因此这里的“隔离”不是删除 Letta 数据库中的历史消息，而是保证历史消息既不进入下一题 prompt，
也没有可用工具路径成为下一题的证据；同一 context 的 archival corpus 仍然共享。agentic
ingestion 若作为实验路径运行，会在隔离配置下完成 ingestion 后再切换为上述只读 QA 工具面。

实现后的最小 live smoke（8012 Qwen2.5-7B、8283 Letta、1 个 LOCOMO context、连续 2 道题）中，
两道题均成功完成，均只产生 `archival_memory_search` 工具调用；两道 trace 都记录
`qa_message_buffer_isolated=true`，且每道 agent loop 都只有自己的 8 条响应消息。此前 shared
buffer smoke 的第二题会因 36,131 input tokens 被 32k 模型拒绝；隔离版本未再出现该错误。
该 smoke 只证明状态隔离和请求可完成，不代表当前 7B agent 的答案质量已经足够稳定。

随后用 8010 的 Qwen2.5-7B-Instruct 对最终的 `archival_prefill + agent_loop` 路径做了更新 smoke
（Letta 8283、embedding 7999）：

- LOCOMO `conv-26`：19 个 chunk 直接插入耗时 7.25 秒，输入阶段 0 次 LLM；2 道 QA 均成功，
  分别执行 1 次和 3 次 `archival_memory_search`，没有 context overflow。两条原始答案都没有
  与 gold string 精确匹配，说明当前主要风险已经从链路故障转为 7B 的检索后答案抽取/日期推理质量。
- MAB-LME `memoryagentbench_longmemeval_s_17`：258 个 chunk 直接插入耗时 71.8 秒，输入阶段
  0 次 LLM；1 道 QA 执行 2 次 archival search、3 个 agent step，正确回答 `50`，没有 overflow。

随后在 Letta 重启并加载 page size=3 后重跑同一 MAB-LME sample 的 1 道题：258 个 chunk 插入耗时
72.7 秒，总耗时 81.8 秒；QA 执行 3 次 archival search、4 个 agent step，成功回答且没有出现
32768 上下文错误。这个 smoke 只说明 page size=3 在该样例上可运行，不能抵消 direct insert 本身
随 chunk 数增长的耗时，也不能保证更长 context 或更多问题不溢出。

这两个 smoke 支持正式采用 direct archival construction：插入成本近似随 chunk 数线性增长，而不
会产生逐 chunk 的 agentic LLM 成本；QA 侧仍保留 Letta 的多步 agent loop。它们只验证链路、隔离、
检索调用和规模趋势，不代表完整 benchmark 的最终准确率。

因此正式 benchmark 的组合固定为：

```text
prepare_sample / prepare_corpus
  → 按 2048-token 左右切分
  → 直接调用 Letta archival-memory insert（无摄入阶段 LLM loop）
  → 保留 chunk/session tags 和 source_ids provenance

answer(query)
  → 调用 Letta /v1/agents/{agent_id}/messages
  → 由 AgentLoop 自主选择 archival_memory_search 和 send_message
```

也就是说，当前实现保留了 MemGPT/Letta 的**agentic answer**核心，但不再声称摄入阶段完整复现
“逐条输入、agent 自主判断是否写入 core/archival memory”的论文流程。`agentic_ingest` 仍保留为
研究和小规模 smoke 的实验路径；正式方法配置 `memgpt_letta.yaml` 与
`memgpt_letta_14b.yaml` 均使用 `ingestion_mode: archival_prefill`，并保持
`answer_mode: agent_loop`。

这里的 chunking 仍然存在，但只是 adapter 侧的 archival passage 切分和 provenance 控制，
不是“每个 chunk 触发一次 agent”。同一个 context 的 query 共享 archival namespace；正式评测
让每个 query 从干净的 post-ingestion query state 开始。不同 context 仍通过不同 agent 隔离。

## 正式串行运行命令（8010，2026-09-14）

正式运行前保持以下服务在线：Letta REST `8283`（其 PostgreSQL/pgvector 后端为 `5437`）、Qwen2.5-7B
tool-call LLM `8010`，以及本地 `all-MiniLM-L6-v2` embedding API `7999`。embedding 是通过
OpenAI-compatible HTTP API 由 Letta 服务端调用，不是 runner 内部加载模型。

MAB-LME 和 LOCOMO 使用同一套方法配置，串行执行以避免两个任务同时争用 Letta/LLM/embedding 服务。
命令中显式覆盖 `8000` 默认值到 8010；MAB-LME 的输入路径使用 MemoryAgentBench 的 JSONL：

```bash
cd /home/lhz/code/LLM-KnowledgeArena
PYTHONUNBUFFERED=1 .venv-letta/bin/python -u scripts/run_memgpt_letta_longmemeval.py \
  --config configs/experiments/memgpt_letta_longmemeval.yaml \
  --data-path /raid5/zhiyangli/benchmark/MemoryAgentBench/data/longmemeval_s.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id memgpt_letta__mab-lme__qwen25-7b__llm8010__archival-agentic-qa__20260914 \
  --letta-base-url http://127.0.0.1:8283 \
  --memory-llm-base-url http://127.0.0.1:8010/v1 \
  --memory-llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct \
  --llm-base-url http://127.0.0.1:8010/v1 \
  --llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

PYTHONUNBUFFERED=1 .venv-letta/bin/python -u scripts/run_memgpt_letta_locomo.py \
  --config configs/experiments/memgpt_letta_locomo.yaml \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id memgpt_letta__locomo__qwen25-7b__llm8010__archival-agentic-qa__20260914 \
  --letta-base-url http://127.0.0.1:8283 \
  --memory-llm-base-url http://127.0.0.1:8010/v1 \
  --memory-llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct \
  --llm-base-url http://127.0.0.1:8010/v1 \
  --llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

以上两条命令在同一个 tmux session 中依次执行；第一条完成后才启动第二条。正式配置会处理完整
的 MAB-LME/LOCOMO 数据，不加 smoke 用的 `--n-samples` 或 `--max-questions` 限制。

## 本次实际运行（8011 + GPU7 embedding，2026-09-14）

本轮将 7999 上的 MiniLM embedding 服务绑定到物理 GPU7，并使用 8011 的 Qwen2.5-7B tool-call
服务。embedding 服务在独立 tmux session `letta-paper-embedding-7999` 中启动：

```bash
CUDA_VISIBLE_DEVICES=7 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 \
.venv-zep/bin/python -u scripts/serve_openai_embeddings.py \
  --model /raid5/zhiyangli/model/all-MiniLM-L6-v2 \
  --host 127.0.0.1 --port 7999 --device cuda:0
```

MAB-LME 当前在独立 tmux session `memgpt-letta-serial-8011` 中运行，run ID 为
`memgpt_letta__mab-lme__qwen25-7b__llm8011__archival-agentic-qa__20260914`；完成后再启动对应的
LOCOMO run，两个任务不并发占用 8011/7999。

首次串行启动后发现，MAB-LME 的长 context 会系统性触发 8010 的 32k 上下文上限，任务已在
MAB-LME 完成部分后中止，LOCOMO 尚未启动。停止前已有 33 条 trace，其中 23 条的 agent-loop
累计 prompt token 超过 32768，最高约 133k；8010 服务端实际报错示例为单次请求 `42286 > 32768`。
这些结果不作为正式 benchmark 结果，只作为 context-budget 失败诊断。

源码层面的原因是错误分类没有覆盖本次 vLLM 返回路径。Letta 的
`is_context_window_overflow_message()` 能匹配 vLLM 的
`This model's maximum context length is ...` 文本，但 `OpenAIClient.handle_llm_error()` 在
`UnprocessableEntityError (422)` 分支直接返回 `LLMUnprocessableEntityError`，在 `500` 分支直接
返回 `LLMServerError`，没有再次检查该文本。V2 agent loop 只对 `ContextWindowExceededError` 进入
summarizer/retry，因此本次 8010 的 500/422 被直接当作普通 LLM 错误处理。

### 2026-09-14：V2 单个 QA 的 hard eviction 修复

为降低 agentic QA 的失败率，在 `third_party/letta/letta/agents/letta_agent_v2.py` 的每次
`_step()` provider 请求前加入了实际模型 tokenizer 的 preflight 计数。预算按
`context_window - output_reserve - 512` 计算（未配置输出上限时预留 1024 tokens，最多预留 4096），
并对完整 request 的 system prompt、tool schema、当前问题和已有 response messages 一起计数。

如果超预算，按时间从前往后删除最早的完整 assistant/tool 交互组，并将删后的
`self.response_messages` 写回 agent loop，确保下一轮不会重新带回已驱逐的 tool return。system prompt
和当前 QA 输入不删除；单次 `archival_memory_search` 的返回也不做额外 token 截断。若 provider 仍返回
vLLM 的 `maximum context length` 400/422/500 文本，则将其识别为 context overflow，执行同一套驱逐后
重试，而不是等待原有 deprecated summarizer。

这和 Letta 原有 summarizer 的方向一致，都是保留较新的尾部、处理较早的前缀；区别是原有 summarizer
会调用 summary LLM 把旧前缀压缩成摘要，而本修复在请求前直接丢弃旧交互，避免再次调用 LLM，代价是
被驱逐的中间 reasoning/tool return 不再作为当前 QA 的证据。该保护只针对**单个 `/messages` QA 内部**
的多步循环；QA 之间仍由 `reset-messages` 隔离。

已完成源码 lint、编译检查，以及使用 Qwen2.5-7B tokenizer 的最小 eviction 测试。对应的可重复 patch
保存在 `patches/third_party/letta-hard-eviction.patch`；在 Letta submodule 根目录可用
`git apply ../../patches/third_party/letta-hard-eviction.patch` 应用，回滚前先确认没有覆盖其他改动。

之前的 8011 长跑已停止，旧 partial artifacts 不作为正式结果。重启 Letta server 后完成了一个短 smoke：
MAB-LME 的 `memoryagentbench_longmemeval_s_17`、1 个 QA，使用 8011 Qwen2.5-7B 和 8283 Letta；
摄入 69.7 秒、QA 成功，答案为 `50`，prompt tokens 为 16,215，prediction error 为 `null`，Letta 日志中
未出现新的 `maximum context length`/422/500。该样例没有强制触发 eviction，但证明新服务路径可正常完成；
后续仍应保留更长多步 QA 的 overflow 监控。

### 2026-09-14：8011 LOCOMO/MAB-LME pilot

在重启后的 Letta `8283`、Qwen2.5-7B tool-call LLM `8011` 和 GPU7 embedding `7999` 上，两个
benchmark 串行执行小规模 pilot：每个命令配置 `n_samples=3`、`max_questions=5`，但
`max_questions` 是全局问题上限，因此实际上每个 pilot 都处理了第一个 context/sample 的 5 道 QA。

| benchmark | QA | ingestion | QA errors | hard eviction | 备注 |
|---|---:|---:|---:|---|---|
| LOCOMO (`conv-26`) | 5 | 19 chunks，6.6 s | 0/5 | 已触发 | 累计 prompt tokens 约 498k；单题最高约 444k |
| MAB-LME (`memoryagentbench_longmemeval_s_17`) | 5 | 258 chunks，69.2 s | 0/5 | 已触发 | 累计 prompt tokens 约 321k；单题最高约 123k |

这里的 prompt token 是一个 QA 内所有 agent steps 的累计 usage，不是某一次请求的最大 context；
Letta 日志同时显示 hard eviction 将单次请求从约 33--34k tokens 驱逐到约 23--29k，低于当前
`31232` 的安全预算。因此本次 pilot 证明：此前的 400/422 context overflow 已能在 agent loop
内部被主动处理，QA 不再直接失败；但模型仍可能连续执行很多次重复搜索，造成较高 latency/token
成本，不能据此直接批准全量 MAB-LME。

### 2026-09-14：8011 全量串行运行

pilot 后启动完整运行，使用独立 tmux session `memgpt-letta-full-8011`。不设置
`--n-samples` 或 `--max-questions`；LOCOMO 完成后再启动 MAB-LME，避免同时占用 8011、7999
和 Letta 8283：

```bash
cd /home/lhz/code/LLM-KnowledgeArena
PYTHONUNBUFFERED=1 .venv-letta/bin/python -u scripts/run_memgpt_letta_locomo.py \
  --config configs/experiments/memgpt_letta_locomo.yaml \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id memgpt_letta__locomo__qwen25-7b__llm8011__archival-agentic-qa-full__20260914 \
  --letta-base-url http://127.0.0.1:8283 \
  --memory-llm-base-url http://127.0.0.1:8011/v1 \
  --memory-llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct \
  --llm-base-url http://127.0.0.1:8011/v1 \
  --llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

PYTHONUNBUFFERED=1 .venv-letta/bin/python -u scripts/run_memgpt_letta_longmemeval.py \
  --config configs/experiments/memgpt_letta_longmemeval.yaml \
  --data-path /raid5/zhiyangli/benchmark/MemoryAgentBench/data/longmemeval_s.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id memgpt_letta__mab-lme__qwen25-7b__llm8011__archival-agentic-qa-full__20260914 \
  --letta-base-url http://127.0.0.1:8283 \
  --memory-llm-base-url http://127.0.0.1:8011/v1 \
  --memory-llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct \
  --llm-base-url http://127.0.0.1:8011/v1 \
  --llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

## Tier 1 论文对齐 agent loop（2026-09-12 实施）

以下开关仍保留代码级默认值以兼容旧调用；paper 身份的两个正式方法配置
（`configs/methods/memgpt_letta.yaml`、`memgpt_letta_14b.yaml`）显式开启论文式 answer loop，
并使用下文记录的 `archival_prefill` 摄入策略。

| 配置 | 默认 | 说明 |
|------|------|------|
| `system_prompt_mode` | `letta_default` | `memgpt_paper` 时用论文式 system prompt 整体替换 Letta 的 `memgpt_v2_chat`（后者已删掉 archival memory 段、加入 files/directories）。只在 agent_loop 生效；backend 模式不会重写 prompt（agent 反正不被 message）。 |
| `paper_system_prompt` | `null` | 覆盖内置的论文提示词。 |
| `core_memory_blocks` | `false` | 显式创建 persona/human core memory 块。历史实现通过裸 HTTP 创建 agent 且不传 `memory_blocks`，而 Letta 在缺省时**不创建任何 block**，所以 core memory 实际为空；开启后论文的 working context 才真正存在。 |
| `agent_loop_user_prefix` | `""` | 追加在问题前的指令，把论文 DOC-QA 的"答案永远在 archival memory，找不到就继续搜"注入。弱工具模型下明显提高 `archival_memory_search` 触发率。 |
| `agent_loop_reconstruct_retrieval` | `false` | agent loop 响应不含 passage id，`retrieved_docs` 原本恒为空、recall 不可算。开启后用 `archival_memory_search` 的 query 重放 `/v1/passages/search`，重建 `retrieved_docs` 与 turn 级 `source_ids`。属近似（真实 tool call 可能带 tag/时间过滤），trace 以 `agent_loop_retrieval_*` 字段标注。 |
| `max_steps` | `10` | paper 配置提到 30，给多跳检索留步数（Letta 默认 50，论文靠 yield 终止）。 |

## Tier 2 摄入与检索保真（2026-09-12 实施）

| 配置 | 默认 | 说明 |
|------|------|------|
| `ingestion_granularity` | `session` | `chunk` 按近似 token 切分（turn 边界 + 超长 turn 内句子边界），避免整段 session 被 8192 静默截断；每个 chunk 带 `chunk:{session}:{i}` tag，`source_ids` 细化到 turn 级。 |
| `ingestion_chunk_tokens` | `2048` | chunk 上限（近似 token，沿用 Letta `ceil(bytes/4)` 口径）。**出处**：MemGPT 0.2.1 的 `ArchivalMemory.insert` 就用 LlamaIndex `SimpleNodeParser(chunk_size=embedding_chunk_size)` 切分（`memgpt/memory.py:682-700`，默认 300，`memgpt/config.py:74`），Letta 一直保留到 commit `fd7c8193f` "remove chunking for archival memory [LET-6080] (#5997)"（0.14.0 起才移除，0.16.8 的 `passage_manager.py` 是 `text_chunks=[text]`）。所以 **adapter 侧重新切分是在复刻被移除的 Letta 行为**，不是新发明；2048 取自 MemoryData 的 `agent_chunk_size`（`config/hybrid_letta.yaml`），那是它的有效 passage 粒度。 |
| `retrieval_score_mode` | `letta` | `rank` 时用名次分（top=n … 末位=1）替换 Letta SQL/pgvector 恒为 0.0 的 score，trace 才可分析。 |

**注意**：`ingestion_granularity` / `ingestion_chunk_tokens` 这两个**参数名**是本项目自定的，源码/论文/参考仓库里没有同名配置；有出处的只是"要 chunk"这个行为和历史默认值 300、以及 MemoryData 的 2048。


**对历史结果的影响**：以上改动只影响新 run。`memgpt_letta.yaml` / `memgpt_letta_14b.yaml` /
`letta_retrieval.yaml` 已开启 archival prefill、chunk + rank（paper 配置另开启 Tier 1 全部开关），因此这些方法配置的
**未来重跑与历史 `memgpt_letta__...` run 不再逐字等价**：passage 粒度、`source_ids` 粒度、
`retrieved_docs.score` 都会变化。历史 RID 与已归档结果不受影响。

**仍无法对齐的部分**：论文 C5（0.75 预警 / token 截断 / recursive summary）在 Letta 0.16.8 的
`/messages` 路径不可达（见上节）；`llm_config`/`embedding_config` 在 0.16.8 已标记 deprecated
（应迁移到 `model`/`embedding` handle），迁移需要连上 Letta server 验证，暂未做。因此只能做到
"论文语义尽量恢复 + 明确声明边界"，而非逐位复现。

## 接入边界

Letta formerly MemGPT 以 git submodule 形式放在：

```text
third_party/letta
```

第一版通过 Letta REST server + Python client / HTTP API 接入。Letta server 地址由 `letta_base_url` 配置，例如：

```text
http://127.0.0.1:8283
```

`letta_base_url` 是 Letta REST API 地址，不是 LLM API 地址。默认正式模式调用 Letta agent message API，由 Letta 原生 `AgentLoop` 使用自己的 prompt、core/recall/archival memory tools 和 `send_message` 生成答案。

如果不修改 Letta 源码，submodule 可以直接指向官方 `https://github.com/letta-ai/letta.git` 的固定 commit；superproject 只记录 gitlink，不需要向官方仓库 push。若后续为了暴露 retrieval score、修 bug 或加兼容 patch 而修改 Letta 源码，则必须切到有 push 权限的 fork，并在 `patches/third_party/` 与本文档中记录 patch 原因。

## 方法名

本框架方法名使用：

```text
memgpt_letta
```

原因是 benchmark 和论文语境中常称为 MemGPT，但当前开源项目名和 Python 包名是 Letta。

## Archival Memory

MemGPT / Letta 的 memory 体系中，`archival memory` 是 agent 绑定的长期外部记忆层，可通过工具或 API 显式 insert/search。它适合保存大量对话历史，不直接塞进当前 prompt。

**插入粒度**由 adapter 配置控制。当前正式配置为 `chunk`：每个 session 按约 2048 token
切成多个 passage，通过一次 `POST /v1/agents/{agent_id}/archival-memory` 写入一个 passage；
`archival_prefill` 不触发输入阶段的 LLM。`session` 模式才是整段 session 一次写入。

> **注意（2026-08-02 修正）**：Letta **不会自动 chunking**。`passage_manager.insert_passage()`（`letta/services/passage_manager.py:567`）中 `text_chunks = [text]`，一条文本就是一个 passage；`server.insert_archival_memory_async()`（`server.py:856-877`）只做上限检查，超过 `archival_memory_token_limit`（默认 8192）直接 400 拒绝、不切分。因此本 adapter 在写入前按 8192 预截断是必要的，passage 粒度 = 写入时的拼接 + 截断结果。

Letta API 中对应接口为：

```text
POST /v1/agents/{agent_id}/archival-memory
GET  /v1/agents/{agent_id}/archival-memory/search
POST /v1/passages/search
```

当前 `memgpt_letta` 有两种 answer 模式（通过 `answer_mode` 配置切换）：

### `answer_mode=agent_loop`（Letta/MemGPT 原生范式）

```text
prepare_sample(sample): 按 chunk 将 conversation sessions 直接写入当前 sample agent 的 archival memory
answer(query): 通过 /v1/agents/{agent_id}/messages 触发 Letta AgentLoop 的 message API
```

在当前正式配置中，第一行是 `archival_prefill`，不会为每个 chunk 调用 AgentLoop；只有第二行
是 agentic 的。正式 QA 工具面只保留 archival search 和 `send_message`，不会在回答过程中修改
memory。若显式选择 `ingestion_mode=agentic_ingest` 并额外挂上 `archival_memory_insert`，第一行
才会逐 chunk 调用 `/messages`，让 agent 自己决定是否写入 memory。

该模式下 LLM 每步被强制选择工具（`tool_choice="required"`），但具体用什么工具由 LLM 自行决定，包括：

- `archival_memory_search` — 检索 agent 的 archival memory（存放 LOCOMO/LongMemEval 数据的仓库）
- `conversation_search` — 检索当前对话历史（仅限该 agent 的 message history）
- `send_message` — 返回最终答案
- `core_memory_*` — 读写 core memory 区域
- `archival_memory_insert` — 写入新的 archival memory

原论文 (MemGPT) 使用 GPT-3.5-turbo+，模型能力足够自主选择 `archival_memory_search` 来查找外部记忆。当使用较小的本地模型时（如 7B），可能出现模型只调用 `conversation_search`（只搜了当轮对话消息而没搜 archival memory）甚至完全不调用搜索工具的情况。此时建议切换到 `retrieval_prompt` 模式。

`agent_type` 控制底层 agent loop 的具体实现：

- `memgpt_agent` — 原始 MemGPT 风格工具集（带 heartbeat 和 forced tool calls），最贴近原论文
- `letta_v1_agent` — simplified MemGPT loop（无 heartbeats/forced tool calls），作为降级方案

### `answer_mode=retrieval_prompt`（Memory-in-the-LLM-Era 风格）

```text
prepare_sample(sample): 同上，写入 archival memory
answer(query): 框架显式调用 POST /v1/passages/search 检索 archival passages
                将结果拼入 answer prompt 模板，再由框架 answer_llm 生成最终答案
```

该模式下**不由** Letta AgentLoop 自主决定工具调用，而是由我们在 Python adapter 中固定调用 archival search API，再用 prompt 模板把检索结果喂给 answer LLM。这是 Memory-in-the-LLM-Era 论文的做法——它的 Letta agent 仅作为 archival memory 容器 + embedding search backend，QA 回答过程由外部 decision/search/answer prompt 组织。

与 `agent_loop` 的对比：

| 维度 | agent_loop | retrieval_prompt |
|------|-----------|-----------------|
| 工具选择 | LLM 自主决定 | 框架固定调用 archival search |
| 是否走 Letta message API | 是 | 否 |
| 最终 answer LLM | Letta agent 内部 LLM | 框架外部 answer_llm |
| token 口径 | Letta response usage 累计 | 仅最终 answer LLM |
| 对 LLM 工具能力要求 | 高（需自主调用正确工具） | 低（只需理解检索结果） |
| 最贴近 | MemGPT 完整复现 | Memory-in-the-LLM-Era 复现 |

当前正式 benchmark 仍采用 `agent_loop` 作为回答口径；7B/14B 的工具选择质量（尤其是否正确调用
`archival_memory_search`）是已知风险，应通过 smoke 和 trace 检查。若某个模型无法稳定选择检索工具，
`retrieval_prompt` / `workflow` 仍可作为可控的对照或降级路径。

两种模式通过 YAML 中 `answer_mode` 字段或 CLI `--answer-mode` 参数快速切换，无需改代码。

## Sample 隔离

第一版采用：

```text
one Sample / conversation -> one Letta agent
```

原因：

```text
LOCOMO 的隔离单位是 conversation-level Sample
Letta archival search API 是 agent-scoped
一个 agent 处理多个 sample 需要强依赖 tags/filter，漏掉 filter 会造成跨 sample 泄漏
Letta 当前按 agent vector search 时多 archive 场景仍有限制
```

因此，不把多个 sample 写入同一个 agent。每个 sample 的 agent name 应包含 run id 和 sample id，方便排查和清理。

## Agent 清理

`delete_agent_on_finish` 控制 sample 结束后是否删除对应 Letta agent：

```text
true: 跑完 sample 后删除 agent，避免 Letta server DB 堆积
false: 保留 agent，方便 debug 和事后检查 archival memory
```

第一版默认应为：

```text
delete_agent_on_finish = true
```

如果某次 smoke/debug 需要手动检查 Letta agent，可在 YAML 中覆盖为 `false`。

## 与 Memory-in-the-LLM-Era 的差异

参考实现位置：

```text
/home/lhz/code/Memory-in-the-LLM-Era/code/Method/memgpt/letta_workflow.py
/home/lhz/code/Memory-in-the-LLM-Era/code/Config/memgpt.yaml
```

参考实现包含：

```text
创建 Letta agent
写入 archival memory
QA 前决策 search_archival / search_recall / direct
本地 recall memory 文件
回答后 memory curator 写 recall
bad answer fallback
```

这些 decision、local recall write 和 fallback 是 `Memory-in-the-LLM-Era` workflow 脚本额外组织出来的流程，不是 Letta REST archival search API 自动完成的行为。Letta 源码本身确实有 `send_message`、`conversation_search`、`archival_memory_search`、`archival_memory_insert`、core memory 等工具；如果调用 Letta agent message API，agent 可以通过自己的 tool-loop 使用这些能力。

本框架默认优先复现 Letta 原生 agent-loop，而不是 `Memory-in-the-LLM-Era` 的外部 workflow。`Memory-in-the-LLM-Era` 创建 Letta agent 主要是为了获得 sample-local archival memory namespace、embedding indexing 和 archival search backend；它的 QA 回答过程由外部 decision/search/answer/fallback/recall-curator prompt 组织，没有调用 Letta `/v1/agents/{agent_id}/messages` 让 AgentLoop 自己决定 tool calls。

若目标是单独对齐 `Memory-in-the-LLM-Era` 的 MemGPT workflow，应再加入：

```text
mode = "workflow"
decision LLM: search_archival / search_recall / direct
local recall memory file
bad answer fallback to archival search
answer 后 memory curator 写 recall
```

该 workflow 会引入额外 LLM stages。`Memory-in-the-LLM-Era` 的 token tracker 会分别记录 decision、answer、fallback、memory_write 等 stage。若本框架后续实现 workflow mode，`Trace.token_usage` 需要明确是只统计最终 answer LLM，还是像 Adaptive-RAG multi-step 一样累计 decision/answer/memory_write 的外部 LLM token。

## LLM 与 Embedding

需要区分三类地址：

```text
letta_base_url: Letta REST server，例如 http://127.0.0.1:8283
memory_llm_base_url: Letta agent 内部 LLM endpoint，用于 Letta agent loop
answer_llm_base_url: 仅 answer_mode=retrieval_prompt 时用于框架外部最终 answer LLM
```

默认 `answer_mode=agent_loop` 时，最终答案由 Letta agent 通过 `send_message` 返回，`Trace.token_usage` 使用 Letta response 的 usage，包含 agent step 的 prompt/completion token 和 step_count。

对照 `answer_mode=retrieval_prompt` 时，最终答案不通过 Letta agent message API 生成，而是复用框架 `LocalVLLMClient`：

```text
retrieved archival memories -> answer prompt -> answer_llm.complete(...)
```

该对照模式的 `Trace.token_usage` 和 Mem0 一样只统计最终 answer LLM。

Memory-in-the-LLM-Era 创建 Letta agent 时使用 `llm_config` 和 `embedding_config`，其中 embedding 配置为：

```text
embedding_model_name: your/embedding/model/path
embedding_base_url: http://localhost:7999/v1
embedding_endpoint_type: openai
embedding_dim: 384
```

也就是说，它不是直接在 Letta 进程内 `SentenceTransformer(local_path)`，而是把本地 embedding 模型部署成 OpenAI-compatible 服务后，由 Letta 通过 endpoint 调用。本框架第一版沿用这个方式：模型是本地模型，调用形式是本地服务 URL。

## Trace 字段说明

顶层字段遵循框架通用 `Trace`：

```text
sample_id: LOCOMO conversation-level sample id
qid: 当前 QA id
retrieved_docs: agent_loop 模式为空；retrieval_prompt 模式为 Letta archival search 返回 passages
reasoning_steps: agent_loop 模式记录 Letta reasoning_message；retrieval_prompt 模式记录 archival search 简述
tool_calls: agent_loop 模式记录 Letta tool_call_message；retrieval_prompt 模式通常为空
prompt: agent_loop 模式为用户问题；retrieval_prompt 模式为最终 answer LLM prompt
raw_completion: agent_loop 模式为 send_message / assistant_message 抽取出的最终答案；retrieval_prompt 模式为外部 answer LLM 原始输出
token_usage: agent_loop 模式为 Letta response usage；retrieval_prompt 模式为最终 answer LLM token
latency_ms: 当前 query 的 agent loop 或 archival search + answer 总耗时，不包含 prepare_sample
extra: Letta 专属 agent、insert、search 信息
```

`retrieved_docs` 映射规则：

```text
Document.doc_id <- Letta passage/search result id
Document.text <- passage content/text
Document.title <- "archival_memory"
Document.score <- /v1/passages/search 返回的 score
Document.metadata.source <- "letta"
Document.metadata.agent_id <- 当前 sample agent id
Document.metadata.timestamp <- Letta memory timestamp / created_at
Document.metadata.tags <- Letta memory tags
Document.metadata.search_metadata <- /v1/passages/search 返回的 metadata
```

注意：`/v1/agents/{agent_id}/archival-memory/search` 的 response schema 只声明 `id`、`timestamp`、`content`、`tags`，不保证返回 score。为保留检索分数，第一版 adapter 应优先使用 `/v1/passages/search`，该 endpoint 的 response schema 明确包含 `passage`、`score`、`metadata`。

`score` 的含义取决于 Letta 后端路径：Turbopuffer/hybrid search 路径中 metadata 可能包含 `combined_score`、`vector_rank`、`fts_rank`；默认 SQL/SQLite fallback 路径虽然按 cosine distance 排序，但当前代码返回 `(passage, 0.0, {})`。因此 smoke 必须检查实际 `score` 是否有区分度。如果默认本地 SQLite 返回全 0，而 score 是正式分析硬指标，则需要 patch Letta 或配置支持返回真实 distance/score 的后端。

agent_loop 主口径不强求 `retrieved_docs.score`。原因是 agent loop 中检索由 Letta agent 自己通过 `archival_memory_search` tool 发起，返回给 adapter 的是 `tool_return_message`，不保证包含原始 passage score。为了一个 score patch Letta 源码会改变方法边界，并增加维护成本；当前端到端结果、token、latency 和 agent tool behavior 更重要。因此 agent_loop 下优先记录轻量 `tool_calls` 和 `extra.tool_returns`，用于分析 agent 是否检索、检索 query 和 tool return 摘要；`retrieved_docs` 保持为空。需要标准 `Document`/score 分析时使用 `retrieval_prompt` 对照模式。

`tool_returns` 只记录轻量截断版，而不保存完整 Letta response。当前统一 runner 对其它方法的 retrieved docs 也会把 `Document.text` 截断到 1000 字符；Letta tool return 可能包含多个 retrieved memory、工具状态或错误文本，完整保存会显著膨胀 trace。默认 `tool_return_max_chars=2000`，同时记录 `message_type`、`date`、`step_id`、`tool_call_id`、`status` 和截断后的 `tool_return`。

第一版不记录 core memory 最终状态。core memory 是 Letta/MemGPT 的内部长期状态之一，但 LOCOMO 当前评估关注每题 answer correctness、token、latency 和 tool behavior；每个 sample agent 跑完后默认删除，保存最终 core memory 会增加 trace 体积且不直接进入指标。若后续需要分析 memory edit 行为，可先从 `tool_calls` 中统计 `core_memory_*` / `memory_*` 工具调用，再决定是否额外导出 agent memory state。

## Letta 检索 API 对比

Letta 源码中与 memory retrieval 相关的接口主要有以下几类：

```text
GET /v1/agents/{agent_id}/archival-memory?search=...&limit=...
    list/search 当前 agent 的 archival passages
    Memory-in-the-LLM-Era 使用这个接口
    返回 Passage 列表，便于取 text，但没有明确 score 字段

GET /v1/agents/{agent_id}/archival-memory/search?query=...&top_k=...
    agent-scoped archival semantic search
    与 agent tool archival_memory_search 共用底层 search_agent_archival_memory_async
    response schema 是 id/timestamp/content/tags，不保证暴露 score

POST /v1/passages/search
    passage-level search，可传 agent_id / archive_id / tags / limit
    response schema 明确包含 passage、score、metadata
    第一版 adapter 采用这个接口，便于记录检索分数

POST /v1/messages/search
    recall/message search，面向 agent/conversation message history
    更接近 Letta 的 recall memory，不是 archival memory
    源码注释标注为 cloud-only feature，第一版不依赖它

Letta agent tool-loop
    agent 通过 send_message、conversation_search、archival_memory_search、archival_memory_insert、core_memory_append/replace 等工具自己决定检索和写记忆
    如果用 agent message API 跑完整 MemGPT，需要解析 tool calls、assistant messages 和多步 token/latency
```

因此当前实现有两个模式：默认 `agent_loop` 更接近 Letta/MemGPT 原生行为；`retrieval_prompt` 是可控 retrieval adapter，用于排查 archival storage/search score 和与普通 RAG-style answer prompt 对照。

`extra` 建议字段：

```text
letta_base_url
agent_id
agent_name
delete_agent_on_finish
agent_type
answer_mode
max_steps
tool_return_max_chars
prepare_latency_ms
archival_insert_call_count
archival_insert_latency_ms
archival_search_latency_ms
n_archival_memories
answer_llm_latency_ms
tool_returns
agent_loop_message_count
prepare_token_usage_available = false
```

`prepare_latency_ms` 表示本方法处理当前 sample memory 的时间开销，包括创建 agent、写入 archival memory、等待 server 返回等。所有有 ingestion/index/memory 写入阶段的 memory 方法都应记录类似 sample-level prepare latency；没有 prepare 阶段的方法可以不记录或记录为 0。`prepare_latency_ms` 和 insert counters 会随该 sample 的 QA trace 一起记录，便于只看单条 trace 时也能定位 ingestion 成本。

## Token 与 Runtime 口径

默认 agent_loop metrics 中：

```text
prompt_tokens_total / completion_tokens_total: Letta response usage 汇总
avg_latency_ms: 每题 Letta agent loop 平均耗时
wall_clock_s: 整次 run 总耗时，包含 prepare_sample / archival insert / 所有 QA / 文件写入
```

`retrieval_prompt` 模式中，`prompt_tokens_total / completion_tokens_total` 只代表框架外部 answer LLM token。

`prepare_sample` 的 agent 创建和 archival memory 写入只发生在 sample/conversation 级别，不平摊进单题 `latency_ms`。每题 `latency_ms` 固定记录 answer 部分：`agent_loop` 模式为一次 Letta `/v1/agents/{agent_id}/messages` 完整调用耗时；`retrieval_prompt` 模式为 archival search + 外部 answer LLM 耗时。sample-level ingestion 成本写入 `extra.prepare_latency_ms` 和 `extra.archival_insert_latency_ms`。

Embedding 请求不记录 token。若需要成本分析，应由 embedding server 记录 request count、batch size、input 条数/字符数和 latency。

Letta server 内部 embedding、数据库写入和 agent 管理开销暂不折算 token，只记录 latency 和 call count。后续如果需要端到端系统成本，需要单独补 Letta server/provider trace 或 provider usage 读取。

## 运行命令与实验结果

### LOCOMO

```bash
cd /home/lhz/code/LLM-KnowledgeArena

# 运行
.venv-letta/bin/python scripts/run_memgpt_letta_locomo.py \
    --config configs/experiments/memgpt_letta_locomo.yaml \
    --memory-llm-base-url http://localhost:8005/v1 \
    --answer-mode retrieval_prompt \
    --llm-base-url http://localhost:8005/v1

# 评估
RID=memgpt_letta__locomo__qwen2.5-7b-instruct__seed42__top10__20260608-1044
CUDA_VISIBLE_DEVICES=0 bash scripts/eval_memory_predictions.sh \
    --benchmark locomo \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/${RID}.jsonl \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --semantic-model /raid5/zhiyangli/model/Qwen3-Embedding-0.6B \
    --simplify \
    --simplify-base-url http://localhost:8005/v1 \
    --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

### LOCOMO (workflow)

```bash
cd /home/lhz/code/LLM-KnowledgeArena

# 运行
.venv-letta/bin/python scripts/run_memgpt_letta_locomo.py \
    --config configs/experiments/memgpt_letta_workflow_locomo.yaml \
    --memory-llm-base-url http://localhost:8006/v1 \
    --llm-base-url http://localhost:8006/v1

# 评估
RID=memgpt_letta__locomo__qwen2.5-7b-instruct__seed42__top10__20260611-1505
CUDA_VISIBLE_DEVICES=0 bash scripts/eval_memory_predictions.sh \
    --benchmark locomo \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/${RID}.jsonl \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --semantic-model /raid5/zhiyangli/model/Qwen3-Embedding-0.6B \
    --simplify \
    --simplify-base-url http://localhost:8006/v1 \
    --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

### LongMemEval (全量)

```bash
cd /home/lhz/code/LLM-KnowledgeArena

# 运行
.venv-letta/bin/python scripts/run_memgpt_letta_longmemeval.py \
    --config configs/experiments/memgpt_letta_longmemeval.yaml \
    --memory-llm-base-url http://localhost:8005/v1 \
    --answer-mode retrieval_prompt \
    --llm-base-url http://localhost:8005/v1

# 评估
RID=memgpt_letta__longmemeval-s__qwen2.5-7b-instruct__seed42__top10__20260609-0433
CUDA_VISIBLE_DEVICES=0 bash scripts/eval_memory_predictions.sh \
    --benchmark longmemeval \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/${RID}.jsonl \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --semantic-model /raid5/zhiyangli/model/Qwen3-Embedding-0.6B \
    --simplify \
    --simplify-base-url http://localhost:8005/v1 \
    --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

### LongMemEval (sample100)

```bash
cd /home/lhz/code/LLM-KnowledgeArena

# 运行
.venv-letta/bin/python scripts/run_memgpt_letta_longmemeval.py \
    --config configs/experiments/memgpt_letta_longmemeval_sample100.yaml \
    --memory-llm-base-url http://localhost:8005/v1 \
    --answer-mode retrieval_prompt \
    --llm-base-url http://localhost:8005/v1

# 评估
RID=memgpt_letta__longmemeval-sample100__qwen2.5-7b-instruct__seed42__top10__20260608-1536
CUDA_VISIBLE_DEVICES=0 bash scripts/eval_memory_predictions.sh \
    --benchmark longmemeval \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/${RID}.jsonl \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --semantic-model /raid5/zhiyangli/model/Qwen3-Embedding-0.6B \
    --simplify \
    --simplify-base-url http://localhost:8005/v1 \
    --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

| 指标 | 值 |
|---|---|
| TODO | eval 后填写 |

常用 CLI 覆盖参数：

| 参数 | 作用 |
|------|------|
| `--n-samples N` | 只跑前 N 个 sample |
| `--max-questions N` | 共跑 N 题后停止 |
| `--answer-mode agent_loop\|retrieval_prompt` | 切换 answer 模式 |
| `--memory-llm-base-url URL` | Letta agent 内部 LLM endpoint |
| `--llm-base-url URL` | 外部 answer LLM（仅 retrieval_prompt） |
| `--run-id NAME` | 自定义 run id |

## 检索召回率支持（source_ids 传递）

### 问题

Letta adapter 在 ingest 时按 session/turn 边界和近似 token 上限切成多个 chunk，再逐个直接插入 archival memory。
Letta **不会**在服务端自动 chunking（`passage_manager.py:567` 的 `text_chunks = [text]`），因此每次
adapter 写入对应一个 passage；passage 的 `doc_id` 是 Letta 内部 uuid（`passage-{uuid}`），而
`chunk:{session}:{i}` tag 和 turn 级映射负责恢复原始 provenance。这样也避免超过
`archival_memory_token_limit`（8192）时整段 session 被截断。

### 方案

利用 Letta archival insert 已有的 **tags 机制**：`prepare_sample` 在插入 chunk 时同时写入
`session_id` 和 `chunk:{session}:{i}`，并维护 chunk → turn_id、session → turn_id 映射。检索时从
passage tags 反查对应映射，恢复原始 provenance。

### 粒度

在当前 `ingestion_granularity=chunk` 配置下，source_ids 通常细化到**chunk 包含的 turn 级**；
一个超长 turn 被拆成多个 chunk 时，这些 chunk 共享同一个 turn_id。若使用历史
`ingestion_granularity=session`，则退化为 session 级映射。

```
Session 1, turns = [D1:0, D1:1, D1:2, D1:3]
  → insert chunk-1 with tags=[..., "session_1", "chunk:session_1:0"]
  → insert chunk-2 with tags=[..., "session_1", "chunk:session_1:1"]
  → _chunk_source_map["chunk:session_1:0"] = ["D1:0", "D1:1"]

search → passage-aaa (tags includes "chunk:session_1:0")
  → _result_to_doc: lookup _chunk_source_map["chunk:session_1:0"]
  → Document.metadata["source_ids"] = ["D1:0", "D1:1"]
```

### 改动点（均在 `letta.py`）

1. **`__init__`**：新增 `_session_turn_ids_map` 与 `_chunk_source_map`。
2. **`prepare_sample`**：遍历 `sample.conversation_turns`，构建 session/turn 映射，并为每个 chunk
   写入 chunk tag 和对应的 turn ids。
3. **`_result_to_doc`**：优先按 chunk tag、再按 session tag 反查 source ids，写入
   `Document.metadata["source_ids"]`。
4. **`cleanup_sample`**：清空两个映射。

### answer_mode 影响

- **`retrieval_prompt`** 和 **`workflow`** 模式：使用 `_search_passages` → `_result_to_doc`，source_ids 会出现在 trace 的 `retrieved_docs` 中，recall 可计算。
- **`agent_loop`** 模式：`retrieved_docs=[]`，agent 内部通过 tool call 检索，不经过 `_result_to_doc`，source_ids 不可用。recall 不可计算（与其他 trace 字段一样，agent_loop 模式的检索行为不透明）。

### 与 mem0 / memorybank 的对比

| 方面 | mem0 | memorybank | letta |
|------|------|------------|-------|
| 映射存储 | `_source_map: dict[memory_id, list]` | `_memory_doc_source_ids: list[list]` | `_chunk_source_map` + `_session_turn_ids_map` |
| 映射建立 | `memory.add()` 返回后 | 构建 memory_docs 时 | `prepare_sample` 开始时 |
| 反查方式 | memory_id → source_map | doc index → source_ids list | tags 中的 chunk/session_id → map |
| 粒度 | batch 级 | QA pair（turn 级）/ summary（session 级） | chunk 级（超长 turn 可多个 chunk） |
| 失真程度 | 高（LLM extraction） | QA pair 低 / summary 高 | 中（chunk 级，超长 turn 仍共享 turn_id） |

### 不需要改动的部分

- **dataloader**：`conversation_turns[i].turn_id` 已是 dia_id（LoCoMo）或 `{session_id}:{turn_index}`（LongMemEval）。
- **tags 机制**：`prepare_sample` 已在 insert 时写入 session_id tag，无需改动。
- **runner**：已序列化整个 `Document.metadata`，`source_ids` 会自动出现在 trace 中。

### agent_loop 召回评估推迟

agent_loop 模式下**不计算检索召回率**，原因如下：

1. **模型能力不足**：7B / 14B Qwen2.5 均为弱工具调用模型，agent_loop 下几乎不调用 `archival_memory_search`（14B retry2 278 traces 中 0 次调用），而是反复调用 `conversation_search`（搜当前对话历史而非记忆库），导致检索不到任何 archival passage。
2. **retrieved_docs 为空**：agent_loop 内部检索结果不经过 adapter 的 `_result_to_doc`，trace 中 `retrieved_docs=[]`，无 passage 可映射 source_ids。
3. **MemoryData 同样不计算**：MemoryData 将 letta 排除在 `_supports_locomo_recall()` 之外，是唯一不参与召回率计算的方法。两个仓库面临同样问题。

**已知的 1 份 agent_loop 结果**（14B LoCoMo retry2，278/1540 traces 未跑完）确认 `archival_memory_search` 调用次数为 0，印证了模型能力瓶颈。

此外，`_extract_agent_answer` 在解析 `send_message` tool call 的 arguments 时只提取 `"message"` key，而 MemoryData 的 `_extract_letta_response_text` 同时尝试 `"message"`、`"content"`、`"assistant_message"` 三个 key（见 `agent.py:2822`）。当前 7B/14B 不跑 agent_loop 模式，暂不阻塞。

**后续计划**：等待 72B（Qwen2.5-72B-Instruct）复现时重新评估 agent_loop 召回率。如果 72B 能正确调用 `archival_memory_search`，届时需要额外 patch 以捕获 agent_loop 内部的 passage id 并将其关联到 adapter 中构建的 `_session_turn_ids_map`。同时需要把 `_extract_agent_answer` 的 arguments key 解析改为兼容 `message`/`content`/`assistant_message` 三个 key。

`retrieval_prompt` 和 `workflow` 模式不受影响——框架显式调用 Letta search API，passage 结果经过 `_result_to_doc`，source_ids 正常工作。

## 最小验收标准

```text
1. .venv-letta 可 import letta_client 和 ragbench
2. Letta server 可在 http://127.0.0.1:8283 启动并响应
3. prepare_sample 可创建 agent 并写入 archival memory
4. answer 可通过 Letta agent message API 返回非空答案
5. predictions 非空，traces 包含 tool_calls / prompt / raw_completion / token_usage / latency_ms / extra
6. delete_agent_on_finish=true 时 sample agent 能被清理
7. smoke 结果、warning 和限制写回本文档
```

## 14B 实验

Qwen2.5-14B-Instruct, FP16, TP=2。**vLLM 需开启 tool-call 支持**（`--enable-auto-tool-choice --tool-call-parser hermes`，见 `start_llm_14b_tool.sh`），因为 Letta agent 内部消息管线需要 tool call。**和 7B 一样，`agent_loop` 模式不可用**——14B 在 agent_loop 下会选择 `conversation_search` 而非 archival memory search，导致检索不到记忆（F1=0.016 vs 7B retrieval_prompt 的 0.369）。必须显式指定 `--answer-mode retrieval_prompt` 或 `--answer-mode workflow`。

```bash
# retrieval_prompt 模式（推荐）
.venv-letta/bin/python scripts/run_memgpt_letta_locomo.py \
    --config configs/experiments/memgpt_letta_locomo_14b.yaml \
    --answer-mode retrieval_prompt \
    --llm-base-url http://localhost:8009/v1 \
    --memory-llm-base-url http://localhost:8009/v1

# workflow 模式
.venv-letta/bin/python scripts/run_memgpt_letta_locomo.py \
    --config configs/experiments/memgpt_letta_workflow_locomo_14b.yaml \
    --llm-base-url http://localhost:8009/v1 \
    --memory-llm-base-url http://localhost:8009/v1
```

> simplify 评估统一用 7B (`--simplify-base-url http://localhost:8006/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct`)。
> 完整串行脚本见 `run_14b_experiments.sh`。

### LongMemEval sample100 运行命令

```bash
# retrieval_prompt
.venv-letta/bin/python scripts/run_memgpt_letta_longmemeval.py \
    --config configs/experiments/memgpt_letta_longmemeval_sample100_14b.yaml \
    --memory-llm-base-url http://localhost:8009/v1 \
    --answer-mode retrieval_prompt \
    --llm-base-url http://localhost:8009/v1

# workflow
.venv-letta/bin/python scripts/run_memgpt_letta_longmemeval.py \
    --config configs/experiments/memgpt_letta_workflow_longmemeval_sample100_14b.yaml \
    --memory-llm-base-url http://localhost:8009/v1 \
    --llm-base-url http://localhost:8009/v1
```

> simplify 评估统一用 7B (`--simplify-base-url http://localhost:8008/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct`)。

### LongMemEval 全量运行命令

```bash
# retrieval_prompt
.venv-letta/bin/python scripts/run_memgpt_letta_longmemeval.py \
    --config configs/experiments/memgpt_letta_longmemeval_14b.yaml \
    --memory-llm-base-url http://localhost:8009/v1 \
    --answer-mode retrieval_prompt \
    --llm-base-url http://localhost:8009/v1

# workflow
.venv-letta/bin/python scripts/run_memgpt_letta_longmemeval.py \
    --config configs/experiments/memgpt_letta_workflow_longmemeval_14b.yaml \
    --memory-llm-base-url http://localhost:8009/v1 \
    --llm-base-url http://localhost:8009/v1
```

> simplify 评估统一用 7B (`--simplify-base-url http://localhost:8008/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct`)。

### 评估命令

```bash
bash scripts/eval_memory_predictions.sh \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/memgpt_letta__locomo__qwen2.5-14b-instruct__seed42__top10__20260626-0500.jsonl \
    --benchmark locomo \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8008/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

bash scripts/eval_memory_predictions.sh \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/memgpt_letta_wf__locomo__qwen2.5-14b-instruct__seed42__top10__20260621-1101.jsonl \
    --benchmark locomo \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8008/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

```bash
# LME sample100 retrieval_prompt
bash scripts/eval_memory_predictions.sh \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/memgpt_letta__longmemeval-sample100__qwen2.5-14b-instruct__seed42__top10__20260627-0707.jsonl \
    --benchmark longmemeval \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8008/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# LME sample100 workflow
bash scripts/eval_memory_predictions.sh \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/memgpt_letta_wf__longmemeval-sample100__qwen2.5-14b-instruct__seed42__top10__20260627-0712.jsonl \
    --benchmark longmemeval \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8008/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# LME full retrieval_prompt
bash scripts/eval_memory_predictions.sh \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/memgpt_letta__longmemeval__qwen2.5-14b-instruct__seed42__top10__20260627-0718.jsonl \
    --benchmark longmemeval \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8008/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# LME full workflow
bash scripts/eval_memory_predictions.sh \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/memgpt_letta_wf__longmemeval__qwen2.5-14b-instruct__seed42__top10__20260627-0938.jsonl \
    --benchmark longmemeval \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8008/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

## Llama 3 70B-Instruct LOCOMO（正式运行）

使用隔离的 Letta REST server `8284`、PostgreSQL `5433` 和 embedding API `7999`；配置固定为
`retrieval_prompt`。Llama-3-70B-Instruct 原生 context 为 8192，因此仅此 70B 配置启用
`answer_request_input_budget_tokens=7500`。

```bash
CUDA_VISIBLE_DEVICES='' PYTHONUNBUFFERED=1 .venv-letta/bin/python scripts/run_memgpt_letta_locomo.py --config configs/experiments/memgpt_letta_locomo_llama3_70b_instruct.yaml
```

## Llama 3 70B-Instruct MAB-LME（正式运行）

与 70B LOCOMO 使用同一组隔离服务：Letta REST `8284`、PostgreSQL `5433`、embedding API `7999`，以及
Llama answer / agent endpoint `8010`；固定使用 `retrieval_prompt`、`top_k=10`，并启用
`answer_request_input_budget_tokens=7500`。运行 ID 由 runner 自动生成。

```bash
CUDA_VISIBLE_DEVICES='' PYTHONUNBUFFERED=1 .venv-letta/bin/python scripts/run_memgpt_letta_longmemeval.py --config configs/experiments/memgpt_letta_mab_lme_llama3_70b_instruct.yaml
```

## Llama 3 70B-Instruct workflow（正式运行）

workflow 对齐 Memory-in 的 decision / recall / fallback / curator 流程。其结果以
`memgpt_letta_wf__...` 命名，和 retrieval-prompt 的 `memgpt_letta__...` 明确区分。两项必须串行，
复用 Letta REST `8284`、embedding API `7999` 与 Llama endpoint `8010`：

```bash
CUDA_VISIBLE_DEVICES='' TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 .venv-letta/bin/python scripts/run_memgpt_letta_locomo.py --config configs/experiments/memgpt_letta_workflow_locomo_llama3_70b_instruct.yaml

CUDA_VISIBLE_DEVICES='' TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 .venv-letta/bin/python scripts/run_memgpt_letta_longmemeval.py --config configs/experiments/memgpt_letta_workflow_mab_lme_llama3_70b_instruct.yaml
```

### 2026-08-06：70B `BadRequestError` 最小复现（非正式实验）

使用当前 adapter、隔离 Letta `8284`/PostgreSQL `5433` 和 70B Llama endpoint `8010`，分别选取历史
失败的 LOCOMO `conv-26` 三题与 MAB-LME context 19 三题，并各跑一次 `retrieval_prompt` 和
`workflow`。四个切片共 **12/12** 题均复现 `BadRequestError`。

vLLM 的原始 400 已确认原因：模型最大 context 是 **8,192 tokens**，而失败请求的输入分别为
**31,948–34,231 tokens**（LOCOMO 示例含 32,228；MAB 示例含 34,231）。因此 70B LOCOMO 的
654/1540 空 prediction 并非模型随机生成或 Letta 服务故障，而是 retrieval answer prompt 把 top-10
archival passages原样拼接后严重超窗。`workflow` 的短 decision / curator 调用可以成功，但其走
archival retrieval 后的 answer 调用同样超窗，不能作为规避方案。

诊断 artifacts 位于 `/tmp/letta70b-diagnosis/`，不纳入正式结果。诊断后为 Letta 70B 增加了**方法专属**
的 `answer_request_input_budget_tokens=7500`：它以 answer LLM 的实际 `model` 参数加载 tokenizer，并对
完整的 chat request（含 Llama chat template、固定指令、question 和 memories）计数；不改变
`top_k=10` 或 `retrieved_docs` 的 semantic top-10 记录。trace 会额外记录完整 request / memory block 的
budget 前后 token 数、实际送入的 document ranks/ids、partial passage 与 dropped ranks。默认值为 `null`，
所以所有旧配置和既有结果行为不变。
## Llama 3 70B-Instruct 结果评估

对任一 70B LOCOMO 或 MAB-LME run，填写实际的 `RID` 与 `BENCHMARK`（`locomo` 或 `mab_lme`）后运行：

```bash
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; RID=<run_id>; BENCHMARK=<locomo|mab_lme>; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' bash scripts/eval_memory_predictions.sh --benchmark "$BENCHMARK" --predictions "$R/predictions/$RID.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8009/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

### 2026-08-10：已选 70B run 的 simplified 重评估

retrieval 对照的 LoCoMo（C1--C4）/ MAB-LME RID 分别为 `memgpt_letta__locomo__meta-llama-3-70b-instruct__seed42__top10__20260806-0750`、`memgpt_letta__mab_lme__meta-llama-3-70b-instruct__seed42__top10__20260806-0852`；两者现已移至 `archive/20260817_additional_superseded_runs/`。workflow 正式口径分别为 `memgpt_letta_wf__locomo__meta-llama-3-70b-instruct__seed42__top10__20260806-1021`、`memgpt_letta_wf__mab_lme__meta-llama-3-70b-instruct__seed42__top10__20260806-1128`。均用 8009 Qwen2.5-7B-Instruct 的 `--simplify` 重评估；两条 LoCoMo 命令加 `--categories 1,2,3,4`。
## 2026-08-16：Qwen2.5-14B workflow 刷新结果评估

MAB-LME 使用 Qwen2.5-7B-Instruct @ `8006`，LoCoMo 使用 `8007` 做 simplified 评估：

```bash
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; M=/raid5/zhiyangli/model/Qwen2.5-7B-Instruct; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 bash scripts/eval_memory_predictions.sh --benchmark mab_lme --predictions "$R/predictions/memgpt_letta_wf__mab_lme__qwen2.5-14b-instruct__seed42__top10__20260813-1318.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8006/v1 --simplify-model "$M"
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; M=/raid5/zhiyangli/model/Qwen2.5-7B-Instruct; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 bash scripts/eval_memory_predictions.sh --benchmark locomo --predictions "$R/predictions/memgpt_letta_wf__locomo__qwen2.5-14b-instruct__seed42__top10__20260813-1347.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8007/v1 --simplify-model "$M"
```
