# 交叉验证任务书：MemGPT/Letta 适配器对齐改动

> 交给另一个（独立）agent 执行。目标不是"再跑一遍测试确认它是对的"，而是**主动证伪**：
> 找出实现与 MemGPT 论文 / Letta 源码不符之处、被夸大或错误的结论、以及引入的回归。
> 默认怀疑，逐条找反例。找不到反例时必须给出你实际执行过的证据，而不是复述本任务书。

---

## 0. 环境与边界

- 仓库：`/home/lhz/code/LLM-KnowledgeArena`
- Python：`/home/lhz/code/LLM-KnowledgeArena/.venv/bin/python`（单测）；`.venv-letta/bin/python`（有 pdfminer/letta 依赖）
- Letta 源码 submodule：`third_party/letta`，tag `0.16.8`（commit `113153571`）
- 活着的 Letta server：`http://127.0.0.1:8283`（health 返回 `0.16.8`）；embedding OpenAI-compatible endpoint：`http://127.0.0.1:7999/v1`。`8284/8285/8286` 当前关闭。
- 参考仓库：
  - `/home/lhz/code/Memory-in-the-LLM-Era/code/Method/memgpt/letta_workflow.py`
  - `/home/lhz/code/all_mem/MemoryData`（vendored Letta `0.7.0`，主适配器 `utils/agent.py`）
- 已有分析产物（**均视为待验证的主张，不是证据**）：
  - `docs/method_notes/memgpt_letta_alignment_review.md`
  - `docs/method_notes/memgpt_letta.md`
  - `docs/method_notes/letta_source_analysis.md`
  - `/home/lhz/code/memgpt_reference_spec.md`
  - `/home/lhz/code/.memgpt_extract/MemGPT_paper_mechanism_report.md`（含 paper v1/v2 文本与 paper-era 0.2.1 代码）
  - 论文抽取文本：`/home/lhz/code/.memgpt_extract/memgpt_paper.txt`、`memgpt_v1.txt`

**硬性约束**

1. 不要修改 `third_party/**`。只读。
2. 不要删除或修改别人的 Letta agent。你只能创建/删除名字以 `xv_validate_` 开头的 agent，并在结束前删掉自己创建的全部 agent。
3. 不要跑全量 benchmark。最多跑 ≤5 个 sample 的 smoke。
4. 仓库里有大量**与本任务无关的既有未提交改动**（mem0_g / raptor / graphrag_ms / zep 等）。不要评价、不要回滚它们；只审查下文列出的 letta 相关文件。
5. 结论必须带 `文件:行号` 或命令输出。无法验证的，明确写 "unverified"，不要猜。

---

## 1. 待验证的改动范围（先确认范围本身是否属实）

本任务只涉及这些文件：

- `src/ragbench/methods/memory/letta.py`
- `src/ragbench/methods/memory/letta_document_qa.py`
- `configs/methods/memgpt_letta.yaml`、`memgpt_letta_14b.yaml`、`letta_retrieval.yaml`
- `configs/experiments/memgpt_letta_locomo_llama3_70b_instruct.yaml`、`memgpt_letta_mab_lme.yaml`、`memgpt_letta_mab_lme_llama3_70b_instruct.yaml`、`memgpt_letta_workflow_locomo.yaml`、`memgpt_letta_workflow_longmemeval.yaml`
- `tests/unit/test_methods/test_letta_paper_alignment.py`、`test_letta_method_identity.py`
- `docs/method_notes/memgpt_letta*.md`、`letta_source_analysis.md`

**V0 — 范围主张的证伪点**：改动声称"Tier 1（论文 prompt / core memory / user prefix / 召回重建）
只对 `agent_loop` 生效，`answer_mode=workflow`/`retrieval_prompt` 的 docqa 变体行为不变；
Tier 2 的 chunk 摄入**不适用于** docqa（docqa 自己重写了 `prepare_sample`，一个文档一个 passage）。
请用代码逐条确认或推翻，尤其是：docqa 是否真的拿不到论文 prompt？docqa 是否真的不走 chunk 摄入？
docqa 的 `retrieval_score_mode` 默认是否仍为 `letta`（即 score 仍是 0.0）？

---

## 2. 需要独立复核的"事实性主张"（逐条给 VERIFIED / REFUTED / UNVERIFIED）

每条都要求你自己看源码或跑命令，不许引用本任务书或既有文档作为证据。

### A. 关于 MemGPT 论文本身

- **A1** 论文的 queue manager：warning token count 是**举例** 70%，paper-era 代码是 `MESSAGE_SUMMARY_WARNING_FRAC=0.75`；**没有** 100% 水位线；flush 是对 provider 报错的反应式处理；截断目标是"非 system 消息按 token 砍到 75%"并保留最后 3 条。→ 用 paper v1/v2 文本 + paper-era 代码（`0.2.1`/`0.3.17`）核对。
- **A2** 论文 DMR 任务用的是 **recall storage（conversation_search）+ working/core memory**，不是 archival；只有 document-QA/KV 任务把内容放进 archival。→ 核对论文 §2.2(v1)、§6.1(v2) 与 `memgpt_paper.txt`。
- **A3** 论文正文（v2）**从未**点名 `core_memory_append` 等函数名；函数 schema 只存在于 paper-era 代码。→ `grep -c` 论文文本。
- **A4** 论文没有"memory editing / memory warning / heartbeat"的消融实验；唯一组件消融是 v1 Table 3（working-context-only ≈ full；recall-only 明显差）。

### B. 关于 Letta 0.16.8 源码事实

- **B1** `AgentType.memgpt_agent`（无 sleeptime）由 `AgentLoop.load()` 路由到 `LettaAgentV2`，不是 `LettaAgent`(v1)。→ `third_party/letta/letta/agents/agent_loop.py`。
- **B2** `memgpt_agent` 的 system prompt 由 `derive_system_message()` 选为 `memgpt_v2_chat`，该提示词**不含 archival memory 段**、且含 files/directories。→ `services/helpers/agent_manager_helper.py` + `prompts/system_prompts/memgpt_v2_chat.py`。
- **B3** `calculate_base_tools(is_v2=False)` 会扣掉 `DEPRECATED_LETTA_TOOLS = [archival_memory_insert, archival_memory_search]`，所以 `memgpt_agent` 默认没有 archival 工具。→ `constants.py` + `agent_manager_helper.py`。
- **B4** **关键主张**：通过裸 `POST /v1/agents/` 创建 agent 且不传 `memory_blocks` 时，Letta **不会**创建任何 core memory block（因此历史适配器的 core memory 是空的）。→ 核对 `services/agent_manager.py` 的 block 创建路径，并**用活 server 实测**：创建一个不传 `memory_blocks` 的 agent，读回 `memory.blocks`，确认是否为空，然后删除。这是最容易翻车的一条，务必实测。
- **B5** 0.16.8 的 `/v1/agents/{id}/messages` 路径（V2/V3）**没有** memory-pressure 警告逻辑；`in_context_memory_warning` 只在 legacy `letta/agent.py`（被 `/v1/{agent_id}/chat/completions` 使用）。`send_memory_warning_message` 默认 False。
- **B6** `LettaAgentV2.summarize_conversation_history` 自述 "deprecated"，且仅在 `total_tokens > context_window` 时 `force=True, clear=True`；V3 每步后超 `SUMMARIZATION_TRIGGER_MULTIPLIER=0.9` 触发 `sliding_window` 压缩，且 V3 关闭 `request_heartbeat`。→ 结论"0.16.8 里没有一个 agent 同时满足 heartbeat 链式与主动压缩"是否成立？
- **B7** `/v1/passages/search` 在 SQL/pgvector 路径对每条结果返回 `score=0.0`。→ `services/agent_manager.py`。
- **B8** Letta 的 `insert_passage` 不 chunking（`text_chunks = [text]`），超过 `archival_memory_token_limit=8192` 直接 400。→ `services/passage_manager.py`、`settings.py`。

### C. 关于版本历史与"是否需要换 submodule"

- **C1** `MESSAGE_SUMMARY_TRUNC_TOKEN_FRAC`（论文式 token 截断）在 tag `0.6.13` 仍存在、`0.6.14` 起消失（commit `1d35a5295` "feat: Rework summarizer (#654)"）。→ `git grep -l ... <tag>` 逐 tag 验证。
- **C2** `memgpt_agent` 用原版 `memgpt_chat` 提示词的最后 tag 是 `0.7.29`；`0.8.0` 起改为 `memgpt_v2_chat`。
- **C3** MemoryData vendored 的是 `0.7.0`，其摘要器已是 message-count 静态缓冲，**没有** token 水位线/memory warning。
- **C4** 结论"不需要换 submodule 版本，因为没有现代版本能同时满足 C1–C5，且本 benchmark 不触发 queue manager"是否站得住？请给出你的独立判断（可以反驳）。
- **C5** **archival 写入的 chunking 历史**（本轮新引入的实现依据，重点核查）：
  - MemGPT `0.2.1`（论文时代）`ArchivalMemory.insert` 用 LlamaIndex `SimpleNodeParser(chunk_size=embedding_chunk_size)` 切分（`memgpt/memory.py:682-700`），默认 `embedding_chunk_size = 300`（`memgpt/config.py:74`）。
  - Letta 一直保留：`0.7.0` 的 `PassageManager.insert_passage` 调 `parse_and_chunk_text(text, embedding_chunk_size)` → `SentenceSplitter`（`letta/services/passage_manager.py:90,101`；`letta/embeddings.py:13-20`），默认仍 300（`letta/constants.py:36`）。
  - 移除于 commit `fd7c8193f` "feat: remove chunking for archival memory [LET-6080] (#5997)"（2025-11-13），首个含它的 tag 是 `0.14.0`；因此 `0.16.8` 的 `passage_manager.py` 是 `text_chunks = [text]`。
  - **结论待判**："adapter 侧重新 chunk 是在复刻被 0.14.0 移除的 Letta 行为，而非新增发明" 是否成立？
- **C6** **数值选择的出处**：当前 `ingestion_chunk_tokens` 默认 **2048**，取自 MemoryData 的 `agent_chunk_size`（`all_mem/MemoryData/config/hybrid_letta.yaml`）。请独立判断：2048 是否是合理的对齐目标？还是应该用 paper-era/Letta 默认的 300？给出理由（提示：MemoryData 的 `embedding_chunk_size = agent_chunk_size × 2 = 4096`，所以其 Letta 侧几乎不再切，有效粒度≈2048）。
- **C7** `ingestion_granularity` / `ingestion_chunk_tokens` 这两个**参数名**是项目自定的，源码/论文/参考仓库没有同名配置。请确认文档已如实声明这一点，而不是把它包装成"源码配置"。

### D. 关于两个参考仓库

- **D1** `Memory-in-the-LLM-Era` 的 letta 实现**从不**调用 Letta agent loop（没有 `/v1/agents/{id}/messages` / `agents.messages.create`），只做 agents.create + archival 读写 + 三个直连 LLM 的 prompt。→ 全仓 grep 验证。
- **D2** `MemoryData` 的 letta 实现**确实**走 `send_message` agent loop，且 per-2048-token chunk 写入、page size=3。→ `all_mem/MemoryData/utils/agent.py`。
- **D3** 两者都把 Letta 排除在 LoCoMo retrieval-recall 计算之外（MemoryData 是 `_supports_locomo_recall` 按 omission）。

---

## 3. 需要验证的"实现正确性"

### E. 论文对齐实现（`letta.py`）

- **E1** `system_prompt_mode=memgpt_paper` 时，agent 的**编译后 in-context system message** 真的包含论文提示词（不只是 `AgentState.system` 字段被改了）。→ 活 server 实测：用该配置建 agent，读 `/v1/agents/{id}/context` 的第一条消息内容，grep 关键短语；删除 agent。
- **E2** `core_memory_blocks=true` 真的产生 persona/human block，且内容/limit 与配置一致。
- **E3** `_resolve_system_prompt` 在 `answer_mode` 属于 backend（`retrieval_prompt`/`workflow`）时**不**应用论文 prompt；仅在 `additional_tools` 非空时做历史 archival 注入。请构造这几个组合验证（无网络即可）。
- **E4** `agent_loop_user_prefix` 真的进入发给 `/messages` 的 `messages[0].content`，且 trace 的 `prompt` 与之一致。
- **E5** `agent_loop_reconstruct_retrieval`：
  - 会从 `archival_memory_search` 的 tool_call 参数中抽取 query（去重、忽略别的工具）；
  - 重放 `/v1/passages/search` 并把 passage 的 tag 映射回 **turn 级** `source_ids`；
  - `_search_passages` 抛异常时**不**让回答失败，且 error 写进 trace；
  - 注意检查：tool_call 的 `arguments` 既可能是 dict 也可能是 JSON string，两种都要覆盖。
- **E6** `_extract_agent_answer` 对 `message`/`content`/`assistant_message` 三个 key 都能取到答案，且 assistant_message 优先级正确。
- **E7** **回归**：默认配置（`answer_mode=agent_loop`、`system_prompt_mode=letta_default`、无 `additional_tools`）下，`_create_agent` 不发 PATCH/recompile，行为与改动前一致。

### F. 摄入与检索（`letta.py`）

- **F1** `ingestion_granularity=session`（默认）时，每个 session **恰好一个**插入单元，`turn_ids` 是该 session 全部 turn，`tag is None`。
- **F2** `ingestion_granularity=chunk` 时：不丢 turn（所有 turn_id 至少出现一次、首次出现顺序不变）；每个 chunk 有唯一 `chunk:{session}:{i}` tag；`source_ids` 是 turn 级而非 session 级。
- **F3** 活 server 实测 chunk tag 真的**持久化在 passage 上**（不要只看 adapter 内部 map；要读回 passage 的 `tags`，确认 `chunk:*` 在 tags 里，否则会静默退化成 session 级 provenance）。
- **F4** `retrieval_score_mode=rank` 得到单调名次分（top=n…末位=1）；`letta`（默认）保持原值（当前实测为 0.0）。
- **F5** **回归**：默认配置下 chunk 逻辑不得改变历史行为（session 模式 + `letta` score）。
- **F6** `prepare_sample` 的 `_last_prepare_stats` 字段与 trace 的 `extra` 是否自洽（`archival_insert_call_count`、`ingestion_chunk_count`、`ingestion_chunk_tokens` 等）。
- **F7** **超长单 turn 的句子切分**（本轮补充的行为）：
  - `_split_oversized_line`：预算内原样返回；超预算时按句子边界贪心打包；**单句本身超预算时按字节硬切**（保证每片 ≤ 预算）。
  - 句子切分不丢词：`set(line.split()) == set(" ".join(pieces).split())`；CJK 终止符（`。！？`）无需空格也能切；ASCII 的 `U.S.A` 不应被切开（要求终止符后跟空白）。
  - 一个超长 turn 被切成多个 chunk 时，**每个 chunk 的 `turn_ids` 都包含该 turn_id 且去重**（因为一次 turn 可能横跨多个 chunk）。
  - 活 server 实测：构造一个 ≈3700-token 的单 turn，确认被切成多个 chunk、**没有 `archival_truncation_warnings`**、检索回的每个 passage 的 `source_ids` 都指向该 turn。
  - 反面检查：是否存在"切分把一句话劈成两半导致语义/答案被破坏"的现实风险？请给出一个具体构造尝试证伪。


### G. 方法身份（Tier 0）

- **G1** `agent_loop` → `method_family=memgpt_paper_agentloop`、`paper_aligned=true`；`retrieval_prompt`/`workflow` → `letta_memory_backend`、`false`。三条 answer 路径的 trace 都要带这些字段（含 `letta_document_qa`）。
- **G2** `method_name=memgpt_letta` + 非 agent-loop 时确有 warning；改成 `letta_retrieval` 后不 warning。
- **G3** `paper_components` 是否**如实**反映配置（例如 `core_memory_blocks` 未开启时应为 false，不能被硬编码成 true）。

---

## 4. 需要验证的"隔离性 / 无回归"

- **R1** `letta_document_qa.py` 的改动是否**只有**：trace 加 identity/score 字段、把两处 `[self._result_to_doc(r) for r in results]` 换成 `_results_to_docs`、`prepare_sample` 重置 `_chunk_source_map`。确认没有引入 chunk 摄入或论文 prompt。
- **R2** 用 `LettaDocumentQAConfig` 构造对象，确认 `answer_mode=workflow`、`system_prompt_mode=letta_default`、`core_memory_blocks=False`、`ingestion_granularity=session`、`retrieval_score_mode=letta`，因此 docqa 行为与改动前一致。
- **R3** `configs/methods/letta_docqa.yaml` 未被改动。
- **R4** 三个被改名的 retrieval 实验配置：`method_name` 是否变为 `letta_retrieval`、`answer_mode` 是否仍解析为 `retrieval_prompt`；两个 workflow 配置是否补齐 `method_name=memgpt_letta_wf`。确认历史 RID 语义未被改写（只是新 run 前缀变化）。
- **R5** 跑单测：
  ```
  cd /home/lhz/code/LLM-KnowledgeArena
  .venv/bin/python -m pytest tests/unit -q \
    --ignore=tests/unit/test_methods/test_zep_edge_schema.py \
    --ignore=tests/unit/test_methods/test_raptor.py
  ```
  期望：全通过（其中 letta 相关 25 项）。注意 `test_zep_edge_schema.py`（缺 `graphiti_core`）和
  `test_raptor.py`（缺 `tiktoken`）在本 venv 是**既有**失败，不属于本次改动；请独立确认它们在改动前也失败。
- **R6** `ruff`：
  ```
  .venv/bin/ruff check src/ragbench/methods/memory/letta.py \
    src/ragbench/methods/memory/letta_document_qa.py \
    tests/unit/test_methods/test_letta_paper_alignment.py \
    tests/unit/test_methods/test_letta_method_identity.py
  ```
  期望 All checks passed。

---

## 5. 端到端行为验证（最重要，允许推翻结论）

这一节要回答："**改了之后，agent_loop 是不是真的会去检索，并给出一个可测的 MemGPT 数字？**"

- **B1** 用 `configs/experiments/memgpt_letta_locomo.yaml`（agent_loop + Tier1/2 全开）跑 **≤3 个 sample / ≤5 题**的 smoke（Letta 8283，answer LLM 需要你自行确认可用的 vLLM endpoint；若没有可用 LLM endpoint，就明确报告"无法端到端验证"并在静态层面给出判断，**不要伪造结果**）。
- **B2** 从 trace 里统计并给出原始证据（qid + 计数）：
  - `extra.tool_calls` 中 `archival_memory_search` 的调用次数（历史 7B/14B 是 **0**，这是本次改动的核心目标）；
  - `extra.stop_reason`、`extra.agent_loop_message_count`、`usage.step_count`；
  - `retrieved_docs` 是否非空、`source_ids` 是否 turn 级、`score` 是否为名次分；
  - `extra.agent_loop_retrieval_reconstructed` 与 `agent_loop_retrieval_error`。
- **B3** 结论要直接回答：
  1. Tier 1 是否真的提高了弱模型的 archival 检索触发率？（用数据，不要用"设计上应该"）
  2. agent_loop 的 recall 现在可算了吗？算出来的值是否可信（对照 `retrieved_docs` 的 `source_ids`）？
  3. 这些数字与 retrieval_prompt/workflow 的历史结果相比，是否构成"真正的 MemGPT 口径"？
- **B4** 如果 7B/14B 仍然不检索，请如实说明，并判断这是模型能力问题（论文 v1 §5.1 自陈）还是实现问题。

---

## 6. 必须报告为"不是 bug"的已知边界

如果验证者把这些当缺陷上报，视为无效发现（但如果你认为这些边界声明本身是错的，可以反驳）：

- 论文 C5（0.75 预警 / token 截断 / recursive summary）在 0.16.8 的 `/messages` 路径不可达，已声明"不在本 benchmark 评测范围"。
- `llm_config`/`embedding_config` 仍是弃用字段，未迁移到 `model`/`embedding` handle。
- 改名的 retrieval 配置会让**未来** run id 前缀从 `memgpt_letta__` 变 `letta_retrieval__`；历史 RID 不变。
- 方法配置开启 chunk+rank 后，未来重跑与历史 run 不再逐字等价。
- `ingestion_granularity`/`ingestion_chunk_tokens` 是本项目自定的参数名；`ingestion_chunk_tokens=2048` 是**选择**（来源 MemoryData），不是从 Letta 照搬的默认值。可以质疑这个选择是否合理（见 C6），但"这个名字/数值不是从源码抄来的"本身不算 bug。
- 仓库中 mem0_g/raptor/graphrag_ms/zep 的未提交改动与本任务无关。
- `letta_document_qa.py` 里 `ruff --fix` 顺带整理了一处导入空行。

---

## 7. 交付格式（必须）

按下面结构输出，每条给 VERIFIED / REFUTED / UNVERIFIED + 证据：

```
## 结论摘要
（3-5 行：整体是否站得住，最严重的 1-3 个问题）

## A 论文事实
A1 ... A4
## B Letta 源码事实
B1 ... B8（B4 必须含实测输出）
## C 版本历史
C1 ... C4
## D 参考仓库
D1 ... D3
## E 实现正确性
E1 ... E7
## F 摄入与检索
F1 ... F6
## G 方法身份
G1 ... G3
## R 隔离性/回归
R1 ... R6
## 5 端到端
（数据表 + 3 个问题的直接回答；或说明为何无法执行）

## 新发现的问题（按严重度排序）
| # | 严重度 | 文件:行 | 现象 | 证据 | 建议 |

## 我无法验证的项
（列出行号/命令，说明缺什么）

## 对原结论的独立判断
（是否同意"只能做到尽量满足、不必换 submodule 版本"？给出你的理由）
```

**自检**：提交前确认 (a) 你创建的所有 Letta agent 都已删除（`GET /v1/agents/` 中不再有 `xv_validate_` 前缀），(b) 没有修改 `third_party/**`，(c) 每条结论都有可复现的命令或文件行号。
