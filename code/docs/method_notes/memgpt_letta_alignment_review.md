# MemGPT / Letta 对齐审查（2026-09-12）

审查对象：`src/ragbench/methods/memory/letta.py`、`letta_document_qa.py`、`configs/methods/memgpt_letta*.yaml`、
`configs/experiments/memgpt_letta*.yaml`、`third_party/letta`（tag `0.16.8`，commit `113153571`）。

参照物：

- 论文 *MemGPT: Towards LLMs as Operating Systems*（arXiv:2310.08560）v1/v2；
- Letta 源码（`third_party/letta`，0.16.8）及历史 tag；
- 参考仓库 `Memory-in-the-LLM-Era/code/Method/memgpt/letta_workflow.py`；
- 参考仓库 `all_mem/MemoryData`（vendored Letta `0.7.0`）。

结论先行：**当前实现仍不足以称为完整的 MemGPT 复现**。问题的主因不是 submodule 版本，而是
(a) 论文式的逐 chunk agentic ingestion 在 benchmark 规模上不可接受；(b) 即使走 agent_loop，
0.16.8 的 `memgpt_agent` 也已偏离论文；两个参考仓库各自只覆盖了论文的一部分。当前采用的
工程折中是：输入直接 archival prefill，回答走 Letta agent loop。换 submodule 版本既非必要、
也不足以解决全部对齐问题。

---

## 1. 论文到底要求什么

论文的机制可以拆成 5 个可检验组件（引用见 v2 §2、§2.2、§2.4，v1 §2.2、§5.1）：

| # | 组件 | 论文定义 |
|---|------|----------|
| C1 | main context 三段式 | system instructions（只读）+ working/core memory（可写、固定大小）+ FIFO queue（滚动消息历史，含 memory warning、函数输入输出） |
| C2 | external context | **recall storage**（queue manager 自动写入的完整历史，`conversation_search` 文本/时间检索）+ **archival storage**（LLM 自己决定写入的无限长语义检索库） |
| C3 | self-directed function calls | LLM 输出被解析为函数调用并执行，结果（含报错）回灌 context；函数集 = `send_message` / `core_memory_append` / `core_memory_replace` / `conversation_search` / `conversation_search_date` / `archival_memory_insert` / `archival_memory_search` / `pause_heartbeats` |
| C4 | yield + function chaining | 每个函数带 `request_heartbeat` 布尔参数；带则立即再推理（链式多跳检索），不带即 yield；`send_message` 结构上必然 yield（它是唯一对用户可见的输出） |
| C5 | queue manager / memory pressure | 超过 warning token count（论文举例 70%）→ 注入 memory pressure 系统警告；超过 flush token count（举例 100%）→ 驱逐一批消息 + 生成 recursive summary；被驱逐消息仍永久留在 recall storage |

论文实测（DMR，即 Deep Memory Retrieval；MSC sessions 1–5 历史 + session 6 提问）：GPT-4 + MemGPT 92.5% / ROUGE-L 0.814，
baseline 32.1% / 0.296。关键点：**DMR 的历史对话走 recall storage + working context，题目靠
`conversation_search` + core memory 回答**；只有 document-QA/KV 任务才把全部文档放进 archival storage，
并用 DOC-QA persona（"答案永远在你的 archival memory 里，找不到就继续搜"）通过函数调用检索。

补充事实（影响对齐判断）：

- 论文正文**从未点名任何函数**，函数 schema 只存在于代码（paper-era 实现 = tag `0.2.1`），
  `Memory-in-the-LLM-Era/appendix.pdf` 不是 MemGPT 的附录（是 LongMemEval 综述自己的附录）。
- 论文里的 70%/100%/50% 都带 "e.g."，属于举例；paper-era 代码是 `MESSAGE_SUMMARY_WARNING_FRAC=0.75`、
  **没有 100% 水位线**（flush 是对 provider 的 "maximum context length" 报错做反应式处理）、
  截断目标是"把非 system 消息按 token 砍到 75%"，并保留最后 3 条。
- 论文**没有** memory editing / memory warning / heartbeat 的消融实验；唯一组件消融是 v1 Table 3
  （working context only ≈ full；recall only 明显变差）。
- 论文自陈限制（v1 §5.1，v2 删除）：合理性能只在 GPT-4 级别函数调用模型上取得，GPT-3.5/Llama-2-70B
  会大量生成错误函数调用。→ 这直接决定本项目能否用 7B/14B 本地模型跑出"真 MemGPT"。

---

## 2. 当前实现实际在跑什么

`answer_mode` 有三条路径（`letta.py:613-620`）；当前 paper identity 的正式配置使用
`agent_loop`，而历史实验和非 MemGPT identity 仍包含 `retrieval_prompt` / `workflow`：

| 模式 | 实现位置 | 是否调用 Letta agent loop | 是否 MemGPT |
|------|----------|--------------------------|-------------|
| `agent_loop` | `letta.py:622-687`（`POST /v1/agents/{id}/messages`） | 是 | 唯一可能对齐 |
| `retrieval_prompt` | `letta.py:689-734`（`POST /v1/passages/search` + 外部 answer LLM） | 否 | 否，是 archival RAG |
| `workflow` | `letta.py:792-902`（decision/search/fallback/curator，抄 Memory-in） | 否 | 否 |

当前 paper identity 的正式方法配置使用 `ingestion_mode: archival_prefill` +
`answer_mode: agent_loop`；历史 retrieval/workflow 结果仍分别归入 `letta_retrieval` /
`memgpt_letta_wf`。因此当前正式口径触发了回答侧的 C1/C3/C4，但摄入侧没有复现“每条输入由
agent 自主决定写入哪层”，C5 仍不在 benchmark 范围内。

---

## 3. 逐条对齐差距

### 3.1 架构级（最严重）

- **A1 · 历史结果的身份曾经混淆。** `retrieval_prompt`/`workflow` 不调用 `/messages`，
  没有工具自选、链式检索或 core memory 编辑；它们现在已通过 `letta_retrieval` /
  `memgpt_letta_wf` 与 paper identity 分开。当前 `memgpt_letta` 的回答路径走 agent loop。
- **A2 · 对话存放位置与论文 DMR 不同。** 当前按 chunk 直接写入 **archival** memory，回答时由
  agent loop 自主检索；论文 DMR 则更强调 recall storage + working context。
  若把 LoCoMo/LongMemEval 视为 DMR 类任务，则 recall + core memory + 驱逐机制才是对齐对象；
  若视为 document-QA 类任务，则 archival + agent loop + DOC-QA persona 才是对齐对象。
  当前选择后者作为 benchmark 的工程口径，并明确不覆盖 C5 的压力驱动流转。
- **A3 · `letta_docqa` 是第二条非 MemGPT 管线。** 它 = workflow + 外部 answer LLM +
  curator/recall 关闭（`letta_document_qa.py:34-44,183-284`），同样不走 agent loop，
  与论文 DOC-QA 的"持续检索直到找到"范式不符。

### 3.2 Letta 0.16.8 源码级

- **B1 · `memgpt_agent` 实际走 `LettaAgentV2`，不是文档说的 V1。**
  `agents/agent_loop.py`：非 `letta_v1_agent` 且无 sleeptime → `LettaAgentV2`。
  `docs/method_notes/letta_source_analysis.md` 的 "memgpt_agent → LettaAgent (v1)" 是错的
  （已在同文档 §4.6 标注修正）。
- **B2 · 系统提示词已换掉。** `services/helpers/agent_manager_helper.py:193-204`：
  `memgpt_agent` 用 `memgpt_v2_chat`；该提示词**完全删掉了 archival memory 段**、新增 files/directories 段
  （对比原版 `letta/prompts/system_prompts/memgpt_chat.py`）。
  当前 adapter 用 `</memory>` 注入自写的 archival 说明（`letta.py:160-171`）来补洞，
  属于"打补丁恢复论文语义"，但注入文本不是论文/原版提示词。
- **B3 · 默认工具集不再含 archival 工具。** `constants.py:115-116`：`DEPRECATED_LETTA_TOOLS` 把
  `archival_memory_insert/search` 从 `calculate_base_tools`（`agent_manager_helper.py:1298-1302`）里扣掉。
  adapter 用 `additional_tools` 显式加回来（`letta.py:205-206`，经 `agent_manager.py:390,456-463` 名称解析，生效）。
  → 这是对的做法，但也说明"当前 Letta 默认已经不是一个 MemGPT agent"。
- **B4 · memory pressure 警告在 0.16.8 的 agent loop 里不存在。**
  `settings.py:100-103`：`memory_warning_threshold=0.75`（与论文一致）但
  `send_memory_warning_message=False`；且 `in_context_memory_warning` 只出现在 legacy
  `letta/agent.py:957`（仅被 `/v1/{agent_id}/chat/completions` SSE 路由使用），
  `LettaAgentV2/V3` 均无此逻辑。→ 论文 C5 的 warning 半部分在 `/messages` 路径上不可用。
- **B5 · V2 的摘要器是"deprecated + 反应式"。** `agents/letta_agent_v2.py:1352-1361` 明写
  "Running deprecated v2 summarizer"；触发条件是 `total_tokens > context_window` 后 `force=True, clear=True`
  （`:1373-1384`），即已经溢出了才清空——不是论文的 0.75 预警 + 砍到 0.75 + recursive summary。
- **B6 · V3 的 compaction 才是现代实现，但会牺牲 heartbeat。** `constants.py:83`
  `SUMMARIZATION_TRIGGER_MULTIPLIER=0.9`，V3 每步后检查、超 90% 触发 `sliding_window` 压缩、
  保留比例 `summarizer_config.py:84-88` 默认 0.30。这比 V2 更接近论文的"主动上下文管理"，
  但 V3（`letta_v1_agent`）按设计**关闭 `request_heartbeat`**（`letta_agent_v3.py:2071`），
  改用 tool rules，且不用 `send_message`。→ 论文的 C4（heartbeat 链式）对应 V2，C5（主动压缩）对应 V3，
  **0.16.8 里没有一个 agent 同时满足 C4 和 C5**。
- **B7 · 检索分数恒为 0。** SQL/pgvector 回退路径 `agent_manager.py:2527,2530` 一律返回
  `(passage, 0.0, {})`（语义排序仍生效）。trace 里 `retrieved_docs.score` 全是 0.0
  （已抽查 workflow trace 确认），任何基于 score 的分析无效。
- **B8 · Letta 不做 chunking。** `services/passage_manager.py:567` `text_chunks = [text]`，
  超 `archival_memory_token_limit=8192`（`settings.py:463`）直接 400。当前 adapter 按
  "session 拼一条 + 超 8192 字节截断"（`letta.py:356-369`）写入，**长 session 会被静默截掉尾部**，
  直接损伤召回。
- **B9 · 弃用字段风险。** adapter 仍用 `llm_config`/`embedding_config`（`letta.py:192-203`）与
  `use_assistant_message=True`；0.16.8 已分别改为 `model`/`embedding` handle 与"V3 起弃用"
  （`schemas/agent.py:249-259`、`schemas/letta_request.py:47-51`）。目前可用，但后续版本会破。
- **B10 · agent_loop 答案抽取偏窄。** `letta.py:258-276` 只看 `send_message.arguments["message"]`；
  MemoryData 同时尝试 `message`/`content`/`assistant_message`（`utils/agent.py:2822-2825`）。

### 3.3 参数 / 口径级

- `max_steps=10`（`letta.py:98`）远低于 Letta 默认 50（`constants.py:75`）。
  论文靠 yield 终止，多跳检索需要更多步；10 步会过早截断 agent 链式检索。
- 每 sample 一个 agent + `delete_agent_on_finish=true`（合理，与 Memory-in 一致）。
- agent 的 persona/human block 用 Letta 默认（"Sam" 角色扮演），未按论文 DMR/DOC-QA persona 设置。
- `workflow` 的 recall 是内存里的 Python list + 关键词子串匹配（`letta.py:751-774`），
  既不写 Letta recall storage，也在 sample 结束即丢；benchmark 每题独立，curator 写入基本不产生收益。
  它只是 Memory-in 脚本的复刻，不构成 MemGPT 机制。

---

## 4. 参考仓库的问题（用户直觉是对的）

- **Memory-in-the-LLM-Era 不是 MemGPT。** `letta_workflow.py` 全程**从不**调用
  `/v1/agents/{id}/messages` / `agents.messages.create`；只调用 `agents.create`、
  `POST/GET /v1/agents/{id}/archival-memory`、`agents.delete`。三次直连 LLM 的 prompt
  （decision → 检索 → answer）+ 一个本地 JSON recall 文件 + bad-answer fallback。
  没有工具循环、没有 core memory、没有 heartbeat、没有驱逐。把它当 MemGPT 基准是源头性的偏差。
- **MemoryData 更接近论文，但版本停在 0.7.0 且仍缺 C5。** 它确实走 `send_message` agent loop
  （`utils/agent.py:2762-2765`）、自定义 MemGPT system prompt、human/persona block、
  per-2048-token chunk 写入 archival、tool page size=3（`config/hybrid_letta.yaml`）。
  但 vendored Letta `0.7.0` 的摘要器已经是 **message-count 静态缓冲**（`services/summarizer/summarizer.py`），
  没有 token 水位线也没有 memory warning——论文 C5 在 0.7.0 已经不在了。
  它同样把 Letta 排除在 LoCoMo recall 计算之外（`utils/agent.py:505-520`，按 omission）。

---

## 5. submodule 版本问题：要不要换？

**不建议换运行时版本。** 依据是源码历史：

| 机制 | 存在的最后 tag | 消失于 |
|------|----------------|--------|
| `MESSAGE_SUMMARY_WARNING_FRAC` + token 截断（论文 C5） | `0.6.13`（2025-01-22） | commit `1d35a5295` "feat: Rework summarizer (#654)"，`0.6.14` 起无 |
| `memgpt_agent` 用原版 `memgpt_chat` 提示词 | `0.7.29`（2025-06-01） | `0.8.0`（2025-07-01 前后）改为 `memgpt_v2_chat` |
| BASE_TOOLS 默认含 archival 工具 | `0.7.0` 仍含 | 更晚版本把 archival 标记为 deprecated 并从 base 扣除 |
| 单 agent 走 LettaAgent (V1) | `0.7.x` | 之后引入 AgentLoop/V2、V3 |

含义：

1. **没有任何现代版本同时满足论文 C1–C5。** 最接近的代码是 `0.6.13` 及更早，但即便如此，
   paper-era 代码的 flush 也是"报错后反应式"，不是论文写的 100% 水位线；core memory 参数名、
   summary 的 role 等都与论文正文有出入。换版本只能买到"更像"，买不到"一致"。
2. **换到 ≤0.6.13 的代价很大**：需要重建 `.venv-letta`、确认 Python/依赖、
   PostgreSQL+pgvector/REST 端点和现有 openapi/runner/trace 口径的兼容性，
   而 benchmark（每题独立、上下文很短）根本不会触发 queue manager。投入产出比很低。
3. **`0.7.0`（MemoryData 的 pin）也不是答案**：C5 已经没了。
4. 真正该做的是**把论文当规范、把 Letta 当后端**：要么在当前版本上补出 C3/C4（以及可选 C5 的最小复刻），
   要么明确声明哪些组件不在本 benchmark 的评测范围内。版本号不是主要矛盾。

如果只是想要一份"论文时代代码"作为阅读/对照物，建议**不改运行时**，而是
`git worktree add` 或直接 `git archive` 出 `0.6.13` / `0.3.17`（paper-era）作为只读参考，
在 `patches/` 或文档里记录引用 commit。

---

## 6. 建议的修改方案（按优先级）

### Tier 0 — 先厘清方法身份（零/低成本，必做）

- 把 `memgpt_letta` 拆成两个明确命名的方法：
  - `memgpt_letta`（或 `memgpt_agentloop`）：唯一走 agent loop，对齐论文 C1/C3/C4，作为 MemGPT 主口径；
  - `letta_retrieval`（或 `letta_memoryin`）：retrieval_prompt/workflow，明确标注为
    "Letta 作为 archival+embedding 后端，回答由外部 RAG/workflow 组织，非 MemGPT"。
- 在 `MEMORY_SUMMARY.md` 与 `memgpt_letta.md` 里统一主口径，消除 retrieval/workflow 混用。
- 若本地 7B/14B 无法驱动 agent loop，应如实写"该模型不具备论文要求的函数调用能力"（论文 v1 §5.1 自陈），
  而不是用 RAG 管线替代后仍叫 MemGPT。要么补 GPT-4 级/更大模型，要么把结果降级为
  "Letta-as-memory 适配"。

### Tier 1 — 让 agent_loop 真正可用（中等成本，核心）

1. **系统提示词**：不再注入自写片段，改为把仓库里现成的原版 `memgpt_chat` 提示词
   （`letta/prompts/system_prompts/memgpt_chat.py`）作为 agent system，或写一个精简的
   paper-faithful 提示词（memory hierarchy + 函数说明 + inner monologue + heartbeat）。
   复用现有 `_augment_archival_system_prompt` 的注入机制即可。
2. **persona/human block**：按论文 appendix 的 DMR / DOC-QA persona 显式设置，而非 Letta 默认。
3. **工具与步数**：保留 `additional_tools` 的 archival 工具；`max_steps` 提到 30–50；
   可选：用 ContinueToolRule/强制首个 tool call 让弱模型至少执行一次 `archival_memory_search`。
4. **答案抽取**：兼容 `message`/`content`/`assistant_message` 三个 key（对齐 MemoryData）。
5. **召回可测**：解析 agent 的 `archival_memory_search` tool_return（或加一个返回 passage id 的
   Letta tool），把 agent_loop 内部命中的 passage id 关联到 `_session_turn_ids_map`，
   否则 agent_loop 的 recall 永远不可算。
6. **C5 的取舍**：本 benchmark 每题独立、上下文极短，queue manager 不会被触发。
   建议明确写"eviction/memory pressure 不在本 benchmark 评测范围"，另设 MSC 式多轮任务再测；
   若一定要测，需 fork Letta 并在 `patches/third_party/` 记录一个让 V2 在 0.75 发警告 +
   token 截断保留末 3 条的最小 patch（成本高，不建议现在做）。

### Tier 2 — 摄入与检索保真（与模式无关，建议做）

7. **按 chunk 写入**（如 512–2048 token、句子边界），替代"per-session 拼一条 + 8192 截断"，
   消除长 session 静默丢内容；tags 带上 `session_id` + `turn_ids`，让 `source_ids` 从 session 级细化到 turn 级。
   已在 adapter 中完成，正式配置采用直接 archival prefill；不再为每个 chunk 触发 agent loop。
8. **score 问题**：`/v1/passages/search` 在 pgvector 路径恒返回 0.0。要么用返回顺序当 rank，
   在 adapter 侧自行算 cosine，要么在 trace/分析中明确弃用 score。
9. **迁移弃用字段**：`llm_config`/`embedding_config` → `model`/`embedding` handle，
   降低未来 Letta 升级破坏面。

### Tier 3 — 文档修正（低成本）

10. 修正 `docs/method_notes/letta_source_analysis.md` 的 Agent 类型表：`memgpt_agent` → `LettaAgentV2`，
    并说明 V2/V3 在 heartbeat 与 compaction 上的取舍（C4 vs C5 不可兼得）。
11. 修正 `memgpt_letta.md` 中"Letta 会自动 chunking"一节（同文件 2026-08-02 已修正过，
    但 514 行仍写"Letta 内部会自动 chunking"——与 `passage_manager.py:567` 矛盾）。
12. 记录 submodule 精确 tag/commit，并把版本历史（0.6.13 / 0.7.x / 0.8.0 / 0.16.8 的机制变化）
    写进 `letta_source_analysis.md`，避免后人再问"要不要换版本"。

---

## 7. 一句话回答

- **是否足够对齐？** 不够。历史结果中有 archival RAG/workflow；当前 paper identity 已切到
  `archival_prefill + agent_loop`，但仍缺论文式 agentic ingestion 和 memory pressure，
  且 0.16.8 的 V2 摘要器还是"deprecated + 反应式"。
- **怎么改？** 先拆分方法身份，再把 agent_loop 做成 paper-faithful 且对弱模型可用
  （提示词、persona、步数、答案抽取、召回可测），摄入改 chunk 级；C5 在本题型声明为不评测。
- **要不要换 submodule？** 不必要，也不充分。论文级 C5 的最后版本是 `0.6.13`，
  但换了仍不一致、代价大、本 benchmark 不触发；建议保持 `0.16.8`，把 paper-era 代码作为只读参考归档。

---

## 8. Tier 0 实施记录（2026-09-12）

已落地的"拆分方法身份 + 统一文档口径"，未改动任何算法行为：

**代码**

- `src/ragbench/methods/memory/letta.py`：新增模块级身份定义
  （`MEMGPT_PAPER_MODES`、`LETTA_MEMORY_BACKEND_MODES`）、`method_family()`、
  `_identity_trace_fields()`；三条 answer 路径与 `letta_document_qa.py` 的 `Trace.extra`
  现在都带 `method_family` / `paper_aligned` / `paper_components` / `identity_note`。
- 当 `method_name=memgpt_letta` 与非 agent-loop 模式组合时，`__init__` 会打一条
  `logging.warning`，提示应改用 `letta_retrieval` / `memgpt_letta_wf`，防止再次误标。
- 新增测试 `tests/unit/test_methods/test_letta_method_identity.py`（4 项，含告警守卫）。

**配置**

- 新增 `configs/methods/letta_retrieval.yaml`（`method_name=letta_retrieval`，
  `answer_mode=retrieval_prompt`），作为非 MemGPT 身份的正式方法配置。
- `configs/methods/memgpt_letta.yaml` / `memgpt_letta_14b.yaml`：补身份说明；
  14B 配置补上 `additional_tools`（archival insert/search），否则其 agent_loop 无 archival 工具。
- 3 个 retrieval 实验配置改用 `letta_retrieval.yaml`，run id 前缀将由
  `memgpt_letta__` 变为 `letta_retrieval__`；2 个 workflow 配置补齐
  `method_name=memgpt_letta_wf`。历史 `memgpt_letta__*` / `memgpt_letta_wf__*` RID 语义不变。

**文档**

- 本文 + `memgpt_letta.md`（新增"方法身份"与"C5 评测边界"）+ `letta_source_analysis.md`
  （修正 `memgpt_agent → LettaAgentV2`；新增 4.7 版本对齐边界；改写 3.5 的 V3 推荐）。

**未做 / 边界**

- 论文 C5（0.75 预警 / token 截断 / recursive summary）在 Letta 0.16.8 的 `/messages` 路径不可达，
  已按决策声明为不在本 benchmark 评测范围；MSC 式多轮任务尚未搭建。
- `llm_config` / `embedding_config` 仍是弃用字段（0.16.8 推荐 `model` / `embedding` handle）。
  迁移需要连上 Letta server 验证 handle 解析，本轮未做，避免在无法验证的情况下破坏现有链路。

---

## 9. Tier 1 + Tier 2 实施记录（2026-09-12）

在 Tier 0 基础上继续落地；paper 身份的方法配置已开启。摄入的 agentic 路径曾作为论文复现
实验路径保留，后续规模 smoke 表明它不适合作为正式 benchmark 默认。

**Tier 1：让 agent_loop 贴近论文且对弱模型可用**（`letta.py`）

- `system_prompt_mode: memgpt_paper`：整体替换 Letta `memgpt_v2_chat`，恢复 memory hierarchy /
  函数说明 / inner monologue / heartbeat 链式检索（`MEMGPT_PAPER_SYSTEM_PROMPT`）。仅在 agent_loop
  生效，backend 模式不重写 prompt。
- `core_memory_blocks`：显式创建 persona/human 块。**发现并修复**：历史实现裸 HTTP 创建 agent、
  不传 `memory_blocks`，而 Letta 缺省不创建任何块 → core memory 为空，论文 working context 缺失。
- `agent_loop_user_prefix`：把论文 DOC-QA 的"答案在 archival，继续搜"注入问题前。
- `agent_loop_reconstruct_retrieval`：用 `archival_memory_search` 的 query 重放
  `/v1/passages/search`，重建 `retrieved_docs` 与 turn 级 `source_ids`，解决 agent-loop recall
  不可测；近似性在 trace 的 `agent_loop_retrieval_*` 字段标注，搜索失败不阻断回答。
- `max_steps` paper 配置 10 → 30。
- `_extract_agent_answer` 兼容 `message` / `content` / `assistant_message`（对齐 MemoryData）。

**Tier 2：摄入与检索保真**（`letta.py`）

- `ingestion_granularity: chunk` + `ingestion_chunk_tokens: 2048`：turn 边界切分 + 超长 turn 内
  句子边界切分，`chunk:{session}:{i}` tag、turn 级 `source_ids`，消除整段 session 的 8192 静默截断。
  出处：MemGPT 0.2.1 的 `ArchivalMemory.insert` 用 `SimpleNodeParser(chunk_size=embedding_chunk_size)`
  切分（`memgpt/memory.py:682-700`，默认 300），Letta 直到 `fd7c8193f`（0.14.0）才移除；
  2048 取自 MemoryData 的 `agent_chunk_size`。参数名是本项目自定的。
- `retrieval_score_mode: rank`：替换 Letta SQL/pgvector 恒为 0.0 的检索 score。

**测试**：`tests/unit/test_methods/test_letta_paper_alignment.py`（22 项：prompt/core-memory、
chunk 切分与 turn/句子级 provenance、超长单 turn 的句子切分与硬切、rank 打分、答案抽取、
retrieval 重建、以及 mocked HTTP 的整条 agent_loop 路径）。连同 Tier 0 的 identity 测试共 30 项通过；
`tests/unit` 全量 99 项通过（排除既有缺依赖的 raptor/zep 两项）；ruff 对改动文件全绿。

**真机 smoke（2026-09-12，Letta 0.16.8 @ 127.0.0.1:8283，embedding @ 7999）**：

- Tier 1：用 paper 配置 `_create_agent` → 读回 `system` 即论文提示词、`memory.blocks` 含
  persona/human、compiled in-context system message 同时含论文提示词与 persona block
  （证明 PATCH + recompile 生效）；随后删除 agent。
- Tier 2：`prepare_sample` 以 `ingestion_granularity=chunk` 写入 7 个 chunk（session_1 拆 6 段、
  session_2 1 段）；`/v1/passages/search` 返回的 passage **确实带 `chunk:{session}:{i}` tag**
  （`chunk_hit=True`），`source_ids` 为 turn 级（如 `['D1:0','D1:1']`）；`retrieval_score_mode=rank`
  得到 5/4/3… 名次分；`cleanup_sample` 正常清理。
- Tier 2（2048 默认 + 句子切分）：单个 3723-token 的 turn 被切成 2 个 chunk
  （`chunk:session_1:1`、`chunk:session_1:2`，都映射回 `D1:0`），**无 8192 截断 warning**；
  检索回两个 passage、provenance 均为 `['D1:0']`。证明超长单 turn 不会再整体截断。

即 Tier 1/Tier 2 的 HTTP 契约已在真实 server 上验证，而不只是单测。

**明确的影响**：`memgpt_letta.yaml` / `memgpt_letta_14b.yaml` / `letta_retrieval.yaml` 已开启
archival prefill、chunk + rank（paper 配置另开启 Tier 1 全部开关），因此这些方法配置的**未来重跑与历史
`memgpt_letta__...` run 不再逐字等价**（passage 粒度、`source_ids` 粒度、score 都会变）；
历史 RID 与已归档结果不受影响。详见 `memgpt_letta.md`。

---

## 10. 实际 benchmark 运行策略（2026-09-13）

最终决定采用“**输入 archival prefill，回答 agentic loop**”的工程折中：

- 输入构建：adapter 按约 2048-token 切分后，直接调用 Letta archival-memory insert；保留
  `chunk:{session}:{i}` tags 与 turn-level provenance，但不为每个 chunk 调用一次 LLM。
- 回答：继续调用 Letta `/v1/agents/{agent_id}/messages`，由 AgentLoop 在正式 QA 工具面中自主选择
  `archival_memory_search` 和 `send_message`；跨题 conversation/core-memory 写入被隔离。
- 实验边界：这保留了 MemGPT 的回答侧 C1/C3/C4 行为，但不是完整的论文式流式 ingestion；
  `agentic_ingest` 仅作为小规模研究/smoke 路径保留。论文 C5 的 queue pressure、eviction 和
  recursive summary 仍不在当前 benchmark 中实现/评测。

放弃 agentic ingestion 是基于规模 smoke，而不是功能不可行：

- GraphRAG-bench novel：10 chunks 摄入 141.2 秒，10 次 LLM call、28 steps、18 次工具调用；
  全 corpus 约 3264 chunks，粗略线性外推约 12.8 小时。
- MAB-LME 首个 context：前 10 turns 打包为 2 chunks 摄入 34.8 秒；完整 context 约 258 chunks，
  粗略外推约 75 分钟。

因此 `configs/methods/memgpt_letta.yaml` 与 `memgpt_letta_14b.yaml` 的默认组合现在是
`ingestion_mode: archival_prefill`、`answer_mode: agent_loop`。上述时间是小规模 smoke 的
规模预警，实际成本还可能受 FIFO/message buffer 累积、重试和工具选择影响。
