# Letta 源码分析与复现指南

本文是对 Letta (formerly MemGPT) 项目的源码深度分析，从框架层面理解其核心机制，并给出在统一框架下复现/迁移该方法的建议。接入层面的配置、trace 口径、sample 隔离等见 `docs/method_notes/memgpt_letta.md`。

---

## 一、项目整体架构

### 1.1 目录结构概览

```
letta/
├── letta/                          # 主包
│   ├── agents/                     # 核心 Agent Loop
│   │   ├── base_agent.py           # V1 base (legacy)
│   │   ├── base_agent_v2.py        # V2/V3 base (当前主抽象)
│   │   ├── letta_agent.py          # V1 agent (heartbeat 链式)
│   │   ├── letta_agent_v2.py       # V2 agent (~1500行)
│   │   ├── letta_agent_v3.py       # V3 agent (~2100行, 当前推荐)
│   │   ├── agent_loop.py           # 工厂类: 根据 AgentType 选择 AgentLoop 版本
│   │   └── helpers.py              # 共享辅助函数
│   ├── adapters/                   # LLM 调用适配器 (策略模式)
│   │   ├── letta_llm_adapter.py         # 抽象基类
│   │   ├── letta_llm_request_adapter.py # V2 阻塞调用
│   │   ├── letta_llm_stream_adapter.py  # V2 流式调用
│   │   ├── simple_llm_request_adapter.py# V3 阻塞调用
│   │   ├── simple_llm_stream_adapter.py # V3 流式调用
│   │   └── sglang_native_adapter.py     # SGLang RL 训练适配器
│   ├── llm_api/                    # 多 Provider 客户端 (20+ provider)
│   │   ├── llm_client.py           # 工厂
│   │   ├── llm_client_base.py      # 抽象客户端
│   │   ├── openai_client.py / anthropic_client.py / google_ai_client.py / ...
│   ├── groups/                     # 多 Agent 编排
│   │   ├── sleeptime_multi_agent_v4.py  # V3 base 的 sleeptime 多 Agent
│   │   ├── sleeptime_multi_agent_v3.py  # V2 base 的 sleeptime 多 Agent
│   │   └── dynamic_multi_agent.py / round_robin_multi_agent.py / supervisor_multi_agent.py
│   ├── schemas/                    # Pydantic 数据模型 (~55 文件)
│   │   ├── agent.py, message.py, memory.py, block.py, tool.py
│   │   ├── enums.py                # 所有枚举: AgentType, ProviderType, JobStatus 等
│   │   ├── letta_message.py        # LettaMessage 层级: user/assistant/reasoning/tool_return
│   │   └── letta_response.py, letta_stop_reason.py
│   ├── services/                   # 业务逻辑/管理器 (~49 模块)
│   │   ├── agent_manager.py, message_manager.py, block_manager.py
│   │   ├── summarizer/             # 上下文压缩子系统
│   │   │   ├── compact.py          # 压缩主入口
│   │   │   ├── summarizer_config.py, thresholds.py
│   │   │   └── summarizer_sliding_window.py
│   │   ├── tool_executor/          # 工具执行沙箱
│   │   └── mcp/                    # MCP (Model Context Protocol) 客户端
│   ├── prompts/                    # System prompt 生成
│   │   ├── prompt_generator.py     # 记忆块编译为 system prompt
│   │   └── gpt_system.py           # 加载系统 prompt 模板
│   └── server/                     # REST API 服务 (FastAPI)
│       ├── server.py               # SyncServer 中央编排器 (~2000+行)
│       └── rest_api/               # FastAPI app + 路由
├── conf.yaml                       # 主配置文件
└── pyproject.toml
```

### 1.2 关键抽象层级

```
┌─────────────────────────────────────────────────────┐
│  REST API Layer  (FastAPI routers)                  │
│  /v1/agents/{id}/messages, /v1/chat/completions     │
├─────────────────────────────────────────────────────┤
│  SyncServer  中央编排: 调度 manager, 创建 run/step   │
├─────────────────────────────────────────────────────┤
│  AgentLoop.load()  工厂: 根据 AgentType 选择实现     │
│    ├── LettaAgentV3  (默认, 简化循环)               │
│    ├── LettaAgentV2  (adapter-based 循环)           │
│    └── SleeptimeMultiAgentV4/V3  (多 Agent 模式)    │
├─────────────────────────────────────────────────────┤
│  Adapter Layer  (策略模式)                           │
│    ├── SimpleLLMRequestAdapter  (V3 blocking)       │
│    ├── SimpleLLMStreamAdapter   (V3 streaming)      │
│    ├── LettaLLMRequestAdapter   (V2 blocking)       │
│    ├── LettaLLMStreamAdapter    (V2 streaming)      │
│    └── SGLangNativeAdapter      (RL training)       │
├─────────────────────────────────────────────────────┤
│  LLM Client Layer  (provider clients)               │
│    OpenAI / Anthropic / Google / Azure / vLLM / ... │
├─────────────────────────────────────────────────────┤
│  Service Layer  (managers)                          │
│    AgentManager / MessageManager / BlockManager      │
│    Summarizer / ToolExecutionManager                │
└─────────────────────────────────────────────────────┘
```

---

## 二、核心 Agent Loop 详解

### 2.1 整体流程

Letta 的核心是一个 **工具调用驱动的多步 Agent 循环 (tool-calling loop)**。每次用户请求的处理流程如下：

```
用户消息 → REST API → SyncServer → AgentLoop.load() → LettaAgentV2/V3
                                                        │
    ┌───────────────────────────────────────────────────┤
    │  step() / stream()                                │
    │    ├── 初始化状态 (_initialize_state)              │
    │    ├── 准备 in-context messages                   │
    │    │     ├── 从 DB 加载 message_ids               │
    │    │     ├── 编译 system prompt (memory blocks)   │
    │    │     └── 拼接历史消息 + 新输入                 │
    │    │                                               │
    │    for i in range(max_steps=50):                  │
    │    │   ├── _step():  单步核心                      │
    │    │   │   ├── 1. 加载上次 function response       │
    │    │   │   ├── 2. 获取 valid_tools (过滤后)        │
    │    │   │   ├── 3. 刷新消息 (scrub inner thoughts) │
    │    │   │   ├── 4. 检查审批 / 取消                  │
    │    │   │   ├── 5. 编译 system prompt               │
    │    │   │   ├── 6. 构建 LLM 请求 (messages+tools)   │
    │    │   │   ├── 7. LLM Adapter → 调用大模型         │
    │    │   │   ├── 8. 提取 tool_call(s)                │
    │    │   │   ├── 9. ToolExecutionManager → 执行工具  │
    │    │   │   ├── 10. 持久化消息                       │
    │    │   │   ├── 11. 评估 ToolRules → should_continue│
    │    │   │   └── 12. 检查上下文窗口 → 必要时压缩     │
    │    │   │                                             │
    │    │   ├── 如果 !should_continue → break            │
    │    │   ├── 如果 cancelled → break                   │
    │    │   └── 如果达到 max_steps → 设置 stop_reason    │
    │    │                                                 │
    │    └── 构造 LettaResponse                          │
    │         ├── messages: 汇总所有 LettaMessage         │
    │         ├── stop_reason: 停止原因                    │
    │         ├── usage: token 统计                        │
    │         └── logprobs / turns (RL training)           │
    └───────────────────────────────────────────────────┘
```

**入口:** `letta/agents/letta_agent_v3.py:222 step()`
**单步核心:** `letta/agents/letta_agent_v3.py:895 _step()`

### 2.2 AgentLoop 工厂路由

`letta/agents/agent_loop.py:15 AgentLoop.load()`:

```python
class AgentLoop:
    """Factory class for instantiating the agent execution loop based on agent type"""

    @staticmethod
    def load(agent_state: AgentState, actor: "User") -> BaseAgentV2:
        # V3 类型 (letta_v1_agent / sleeptime_agent)
        if agent_state.agent_type in [AgentType.letta_v1_agent, AgentType.sleeptime_agent]:
            if agent_state.enable_sleeptime:
                return SleeptimeMultiAgentV4(...)  # 多 Agent + V3 base
            return LettaAgentV3(...)               # 纯 V3

        # 其他类型 + sleeptime
        elif agent_state.enable_sleeptime:
            return SleeptimeMultiAgentV3(...)       # 多 Agent + V2 base

        # 默认
        return LettaAgentV2(...)                    # 纯 V2
```

路由规则总结：

| 条件 | 使用类 |
|---|---|
| `AgentType.letta_v1_agent` + sleeptime | `SleeptimeMultiAgentV4` |
| `AgentType.letta_v1_agent` 无 sleeptime | `LettaAgentV3` |
| 其他 AgentType + sleeptime | `SleeptimeMultiAgentV3` |
| 其他 AgentType 无 sleeptime | `LettaAgentV2` |

---

## 三、Agent 版本对比: V2 vs V3

### 3.1 总体差异

| 特性 | LettaAgentV2 | LettaAgentV3 (当前推荐) |
|---|---|---|
| **Base class** | `BaseAgentV2` | `LettaAgentV2` (继承) |
| **Heartbeat 机制** | 支持 `request_heartbeat` 参数链式调用 | 无，仅靠 tool call 结果决定是否继续 |
| **inner_thoughts** | 在 kwargs 中的 `INNER_THOUGHTS_KWARG` | 不在 kwargs 中 |
| **Tool Rules** | 完整支持 (所有类型) | 部分支持 |
| **Conversation 隔离** | 不支持 | 支持 `conversation_id` 作用域 |
| **Client-side tools** | 忽略 `client_tools` | 支持暂停循环等待客户端返回工具结果 |
| **LLM Adapter** | `LettaLLMRequestAdapter` / `LettaLLMStreamAdapter` | `SimpleLLMRequestAdapter` / `SimpleLLMStreamAdapter` |
| **SGLang RL 训练** | 不支持 | 支持 `SGLangNativeAdapter` (返回 token IDs + logprobs) |
| **上下文压缩时机** | 循环后 (post-loop summarization) | 循环内主动压缩 (proactive compaction) |
| **并行工具调用** | 单 tool call | 多 tool calls (parallel) |
| **LLM 路由/异常回退** | 无 | 支持 auto mode + fallback handles |
| **动态 tool_return 截断** | 无 | 基于 context window 百分比 |
| **代码规模** | ~1500 行 | ~2100 行 |

### 3.2 V2 `_step()` 核心逻辑

`letta/agents/letta_agent_v2.py:445`

```
_step():
  1. _load_last_function_response(messages)     # 加载上次工具返回
  2. _get_valid_tools()                          # 获取当前可用工具列表
  3. _maybe_get_approval_messages(messages)      # 检查是否有审批消息
  4. 分支:
     a. [审批] 直接使用审批请求中的 tool_call 和 reasoning
     b. [正常] 编译 system prompt → build_request_data →
               LettaLLMRequestAdapter.invoke_llm() →
               (context overflow → summarize_conversation_history → retry)
  5. _handle_ai_response(tool_call, ...)         # 处理 LLM 返回
     - 执行工具
     - 评估 tool_rules → should_continue
     - persist_messages
  6. 返回生成的 LettaMessages
```

### 3.3 V3 `_step()` 核心逻辑

`letta/agents/letta_agent_v3.py:895`

V3 的 `_step()` 比 V2 更复杂，新增了以下关键能力：

```
_step():
  1. _load_last_function_response(messages)
  2. _get_valid_tools()
  3. 根据 approval / normal 分支
  4. [正常分支]:
     a. 确定 LLM adapter (SGLang/Simple blocking/Simple streaming)
     b. LLM 路由解析 (auto mode → fallback handles)
     c. build_request_data (支持 parallel tool calls)
     d. retry loop:
        - adapter.invoke_llm()
        - (LLMRateLimitError → 尝试 fallback handle)
        - (ContextWindowExceededError → compact() → retry)
     e. 提取 tool_calls (多工具) + logprobs (RL)
     f. 并行工具调用截断 (parallel_tool_calls=false → 只取第一个)
  5. _handle_ai_response(tool_calls, ...)       # 统一处理 (支持 multi-tool)
     - 执行所有 tool calls
     - 评估 tool_rules → should_continue
  6. _checkpoint_messages(..., in_context_messages)  # 持久化
  7. 上下文检查: context_token_estimate > threshold → compact()
     - V3 关键特性: 循环内主动压缩
```

### 3.4 Heartbeat 机制 (V2 only)

V1/V2 的 heartbeat 机制用于**强制 LLM 调用某个工具**——当 `tool_rules` 规定某些工具必须在退出循环前调用时，系统会在 prompt 中插入一条系统消息提示 LLM 必须调用该工具。

V3 **移除了** heartbeat 机制，改为通过 `should_require_tool_call()` 和 tool_rules_solver 直接在请求参数中控制（如 `force_tool_call` 参数）。这使得 V3 的循环逻辑更简洁，也更容易预测行为。

### 3.5 V2 vs V3 的选择：取决于要对齐论文的哪个组件

**不要无条件选 V3。** 论文的两个控制流组件在 0.16.8 里被拆到了不同 agent：

- 论文的 **function chaining / heartbeat**（C4）在 **V2**（`memgpt_agent`）里保留；
  V3 按设计关闭了它（`letta_agent_v3.py:2071` `request_heartbeat=False`），改用 tool rules。
- 论文的 **主动上下文管理**（C5）在 **V3**（`letta_v1_agent`）里才有现代实现
  （每步后检查，超 `SUMMARIZATION_TRIGGER_MULTIPLIER=0.9` 触发 `sliding_window` 压缩，
  保留比例默认 0.30）；V2 的摘要器已被标记 deprecated 且是反应式（溢出后才清空）。

因此：**0.16.8 里没有任何一个 agent 同时满足 C4 和 C5**。本项目的 conversation-memory
benchmark 用 `memgpt_agent`（V2）对齐 C3/C4；C5 在本 benchmark 不触发，声明为不评测
（见 `memgpt_letta.md` 的"C5 评测边界"）。若未来把主目标换成"上下文管理"，才应切 V3 并接受
heartbeat 缺失。V3 的其它优势（conversation 隔离、client-side tools、parallel tool calls、
SGLang RL）与论文复现无关。

V3 的通用优点（代码更清晰、conversation 隔离、client-side tools、parallel tool calls、
主动压缩、RL 训练）依然成立，但那是 Letta 产品能力，不等于论文对齐。

---

## 四、关键子系统

### 4.1 记忆系统 (Memory Blocks)

Letta 的记忆系统基于"Block"概念，分为三类：

```
┌─────────────────────────────────────────────────┐
│  Memory Blocks 体系                              │
│                                                  │
│  ┌─────────────┐  ┌──────────────┐              │
│  │ Human Block  │  │ Persona Block │  Core Blocks│
│  │ (用户信息)   │  │ (Agent 人设) │  (始终在    │
│  └─────────────┘  └──────────────┘   context)   │
│                                                  │
│  ┌──────────────────────┐                        │
│  │ Conversation Summary  │  Core Block           │
│  │ (对话摘要, 可压缩)     │  (可被总结更新)      │
│  └──────────────────────┘                        │
│                                                  │
│  ┌──────────────────────────────────────────┐   │
│  │  Archival Memory (长期记忆)               │   │
│  │  - 通过 agent tool INSERT/SEARCH 访问    │   │
│  │  - 存储在 vector store / SQLite          │   │
│  │  - 不在 system prompt 中，需要主动检索    │   │
│  └──────────────────────────────────────────┘   │
│                                                  │
│  ┌──────────────────────────────────────────┐   │
│  │  Recall Memory (对话历史)                 │   │
│  │  - messages 表中的对话记录                │   │
│  │  - 可通过 conversation_search tool 检索   │   │
│  │  - message_ids 追踪当前 in-context 消息   │   │
│  └──────────────────────────────────────────┘   │
└─────────────────────────────────────────────────┘
```

**Block 编译为 System Prompt**: `letta/prompts/prompt_generator.py:22 PromptGenerator.compile_memory_metadata_block()`

该函数生成一个 XML 风格的 `<memory_metadata>` 块，包含：
- `AGENT_ID` 和 `CONVERSATION_ID`
- System prompt 最后编译时间戳
- 存储在 recall memory 中的历史消息数
- Archival memory 中的记忆总数和可用标签

然后和 memory blocks 的内容拼接，作为 system prompt 的第一条消息。

### 4.2 LLM Adapter 层 (策略模式)

`letta/adapters/letta_llm_adapter.py:16 LettaLLMAdapter`

核心接口：

```python
class LettaLLMAdapter(ABC):
    # 适配器内部状态
    message_id: str | None       # 生成的 assistant message ID
    tool_call: ToolCall | None   # 单工具调用
    tool_calls: list[ToolCall]   # 多工具调用 (V3)
    content: list[...]           # 文本/推理内容
    usage: LettaUsageStatistics  # token 统计
    logprobs: ChoiceLogprobs | None  # RL 训练用
    output_ids: list[int] | None     # SGLang 原生 token IDs

    @abstractmethod
    async def invoke_llm(
        self, request_data, messages, tools,
        use_assistant_message, requires_approval_tools,
        step_id, actor
    ) -> AsyncGenerator[LettaMessage | None, None]:
        """调用 LLM，通过 async generator 返回结果"""
```

**4 种具体适配器**：

| 适配器 | 用途 | 模式 |
|---|---|---|
| `SimpleLLMRequestAdapter` | V3 阻塞调用 | 等待 LLM 返回完整结果 |
| `SimpleLLMStreamAdapter` | V3 token 流式 | 逐 token 流式返回 |
| `LettaLLMRequestAdapter` | V2 阻塞调用 | V2 版本的调用方式 |
| `LettaLLMStreamAdapter` | V2 token 流式 | V2 版本的流式 |
| `SGLangNativeAdapter` | V3 RL 训练 | 返回 token IDs + logprobs |

### 4.3 上下文压缩 (Compaction/Summarization)

`letta/services/summarizer/compact.py`

当 `context_token_estimate > compaction_trigger_threshold` (默认为 context_window 的某个百分比) 时触发。

**两种模式**：

| 模式 | 行为 | 配置 |
|---|---|---|
| `partial_evict_message_buffer_mode` (默认) | 按百分比驱逐旧消息，可选总结 | `partial_evict_summarizer_percentage` |
| `static_message_buffer_mode` | 固定缓冲区大小 | Voice agent 专用 |

**压缩流程** (`compact()` 方法)：
1. 计算当前 token 使用量
2. 确定需要压缩的消息范围
3. 调用 summarizer LLM (通常使用更轻量的模型，如 Claude Haiku) 生成摘要
4. 用摘要消息替换被驱逐的消息
5. 重新编译 system prompt
6. 持久化摘要消息

**压缩触发时机**：
- **V2**: 循环结束后检查
- **V3**: 每次 `_step()` 结束后主动检查 + LLM 请求时的 `ContextWindowExceededError` 捕获

### 4.4 工具规则 (Tool Rules)

`letta/helpers/__init__.py ToolRulesSolver`

Tool rules 控制系统如何决定：
- 哪些工具**必须**在退出循环前调用 (required before exit)
- 哪些工具需要**用户审批** (requires_approval)
- 是否**强制** LLM 返回工具调用 (force_tool_call)

```python
tool_rules_solver = ToolRulesSolver(tool_rules=agent_state.tool_rules)
should_force_tool_call = tool_rules_solver.should_force_tool_call()
requires_approval_tools = tool_rules_solver.get_requires_approval_tools(valid_tool_names)
uncalled_required = tool_rules_solver.get_uncalled_required_tools(available_tools)
```

### 4.5 多 Agent 模式 (Sleeptime)

`sleeptime_multi_agent_v4.py:24 SleeptimeMultiAgentV4(LettaAgentV3)`

```python
class SleeptimeMultiAgentV4(LettaAgentV3):
    async def step(self, ...):
        # 1. 运行主 Agent
        response = await super().step(...)
        # 2. 后台运行 sleeptime agent 做记忆管理
        run_ids = await self.run_sleeptime_agents(...)
        response.usage.run_ids = run_ids
        return response
```

Sleeptime agent 每隔 `sleeptime_agent_frequency` 次主 Agent 交互运行一次，自动执行记忆整理、总结、归档。

### 4.6 Agent 类型

| AgentType | 描述 | 使用类 | 工具集 |
|---|---|---|---|
| `letta_v1_agent` | 默认。简化循环，无 heartbeat | `LettaAgentV3` | base |
| `memgpt_agent` | 原始 MemGPT 工具集（0.16.8 实际走 V2，系统提示词为 `memgpt_v2_chat`） | `LettaAgentV2` | memgpt（archival 工具已从 base 扣除，需 `additional_tools` 加回） |
| `memgpt_v2_agent` | 刷新版 MemGPT 工具 | `LettaAgentV2` | memgpt_v2 |
| `react_agent` | 纯 ReAct 模式，无记忆工具 | `LettaAgentV2` | react |
| `workflow_agent` | 自动清空 message buffer | `LettaAgentV2` | workflow |
| `split_thread_agent` | 分裂线程 | `LettaAgentV2` | split_thread |
| `sleeptime_agent` | 后台记忆管理 Agent | `LettaAgentV3` (group) | sleeptime |
| `voice_convo_agent` | 语音对话低延迟 | `LettaAgentV2` (group) | voice |

> **修正（2026-09-12）**：早期文档写 `memgpt_agent → LettaAgent` (v1) 是错的。
> 0.16.8 的 `AgentLoop.load()` 只对 `letta_v1_agent`/`sleeptime_agent` 返回 V3，其余（含
> `memgpt_agent`）一律返回 `LettaAgentV2`；`LettaAgent` (v1) 只被多 agent group / voice 路径使用。
> 另注：`memgpt_agent` 的系统提示词由 `derive_system_message()`（`agent_manager_helper.py:193-204`）
> 指定为 `memgpt_v2_chat`，该提示词**不含 archival memory 段**，需要 adapter 自行补回。

### 4.7 版本与论文机制的对齐边界（重要）

论文的 queue manager（0.75 预警 + token 截断 + recursive summary，C5）在 Letta 历史里只存在到
`0.6.13`：commit `1d35a5295` "feat: Rework summarizer (#654)" 之后（`0.6.14` 起）被移除，
改为 message-count 静态缓冲；`0.16.8` 的 V2 摘要器明写 "deprecated" 且是反应式。
`memgpt_agent` 的原版 `memgpt_chat` 系统提示词也只用到 `0.7.29`，`0.8.0` 起换成 `memgpt_v2_chat`。

| 机制 | 存在的最后 tag | 之后 |
|------|----------------|------|
| `MESSAGE_SUMMARY_WARNING_FRAC` + token 截断（C5） | `0.6.13` | `0.6.14` 起无 |
| `memgpt_agent` 用原版 `memgpt_chat` 提示词 | `0.7.29` | `0.8.0` 起用 `memgpt_v2_chat` |
| BASE_TOOLS 默认含 archival 工具 | `0.7.0` 仍含 | 更晚版本把 archival 标记 deprecated 并从 base 扣除 |
| 单 agent 走 `LettaAgent` (V1, heartbeat 链式) | `0.7.x` | 之后引入 AgentLoop/V2、V3 |

**结论：不需要为了对齐论文而更换 submodule 运行时版本。**
没有任何现代版本同时满足论文 C1–C5；最接近的 `0.6.13` 也只是"更像"（且其 flush 是报错后反应式，
与论文写的 100% 水位线不一致），换版本还需重建 venv、验证 PostgreSQL/pgvector 与 REST 兼容性，
而本 benchmark 根本不触发 queue manager。保持 `0.16.8`，通过 adapter 恢复论文语义
（原版提示词、paper persona、archival 工具、可测召回），并把 paper-era 代码（`0.6.13` / `0.3.17`）
用 `git worktree`/`git archive` 作为**只读参考**归档即可。完整论证见
`docs/method_notes/memgpt_letta_alignment_review.md` 第 5 节。

---

## 五、API 与交互模式

### 5.1 三种调用模式

| 模式 | API 端 | 描述 |
|---|---|---|
| `step()` | `POST /v1/agents/{id}/messages` | 非流式，返回完整 `LettaResponse` |
| `stream(stream_tokens=False)` | SSE endpoint | Step 级流式: 每个完整 step 一个 chunk |
| `stream(stream_tokens=True)` | SSE endpoint | Token 级流式: 逐 token 返回，最低延迟 |
| OpenAI Compatibility | `POST /v1/chat/completions` | 标准 OpenAI 格式，`model=agent-{id}` |

### 5.2 Conversation 模式 (V3 only)

当提供 `conversation_id` 时：
- Messages 按 conversation 作用域隔离
- Memory blocks 可以按 conversation 重写
- 一个 agent 可以参与多个独立的对话线程

### 5.3 Client-side Tools (V3 only)

当 `client_tools` 不为空时，agent 在调用这些工具时会暂停循环，返回 `requires_approval` 停止原因，等待客户端提供工具返回后继续。

---

## 六、在统一框架下复现/迁移的建议

### 6.1 核心模块拆解

要在统一框架中复现 Letta 的 Agent Loop，需要实现以下模块：

```
┌───────────────────────────────────────────────────────┐
│           统一 Agent Loop 框架                         │
│                                                        │
│  ┌────────────┐  ┌─────────────────┐                  │
│  │ Memory      │  │ Prompt          │                  │
│  │ Manager     │→ │ Compiler        │→ System Prompt   │
│  └────────────┘  └─────────────────┘                  │
│       ↑              ↑          ↓                      │
│  Blocks (Persona/   Templates   LLM Call              │
│  Human/Summary)                (via Adapter)           │
│                               ↓                        │
│  ┌────────────────┐ ← LLM Response                    │
│  │ Tool Executor  │    with tool_calls                 │
│  │ + Tool Rules   │                                    │
│  └────────────────┘                                    │
│       ↓                                                │
│  ┌────────────────┐                                    │
│  │ Message Store  │ 持久化消息 + Token 计数            │
│  │ + Compaction   │ 上下文压缩                          │
│  └────────────────┘                                    │
│       ↓                                                │
│  should_continue? → 下一轮 _step()                     │
└───────────────────────────────────────────────────────┘
```

### 6.2 推荐的最小复现路径

**Phase 1: 核心单步**
- 实现 `AgentStep(messages, tools, llm_config) -> (new_messages, tool_results, usage)`
- 单步完成即结束，不做循环
- 重点：system prompt 编译 + LLM 调用 + tool call 解析 + 工具执行

**Phase 2: 多步循环**
- 实现 `AgentLoop(messages, max_steps) -> (all_messages, stop_reason, usage)`
- 支持 `should_continue` 判断
- 支持多个 stop_reason: `end_turn`, `max_steps`, `tool_rule`, `no_tool_call`, `error`

**Phase 3: 记忆系统**
- 定义 Block 模型 (human, persona, summary blocks)
- 实现 `compile_system_prompt(blocks, metadata) -> str`
- 实现 Block CRUD
- Message 持久化与加载

**Phase 4: 上下文压缩**
- 实现 Token 计数 (基于 tiktoken / model-specific tokenizer)
- 滑动窗口驱逐
- LLM 总结压缩
- 压缩触发逻辑 (threshold + ContextWindowExceededError 捕获)

**Phase 5: 多 Agent / Sleeptime**
- 实现 Agent Group 模型
- 后台 Agent 异步调度
- 共享 message_ids 管理

### 6.3 关键设计决策

1. **选择 V3 模型**：V3 是当前主推版本，代码更清晰，无 heartbeat 复杂逻辑，功能更完整
2. **Adapter 模式**：通过 adapter 抽象统一 blocking/streaming/RL-training 三种 LLM 调用模式
3. **Message-centric**: 所有状态通过 messages 表管理，`message_ids` 追踪 in-context 消息
4. **Memory Blocks 与 Message Buffer 分离**: Blocks (慢变) + Conversation messages (快变)
5. **上下文压缩内联到 loop**: 每次 step 后检查，而非 loop 结束后，这是 V3 的重要改进
6. **Tool Rules 外置**: 不硬编码到 agent loop，而是在 solver 中统一处理

### 6.4 与现有框架的映射

| Letta 概念 | 统一框架对应 |
|---|---|
| `AgentState` | MethodConfig + AgentStore |
| `Message` / `MessageCreate` | 框架统一 Message 类型 |
| `Memory Block` | Method-specific memory store |
| `Tool` / `ToolRule` | 方法内部工具系统 |
| `Summarizer` | Memory compression module |
| `LLMClient` / `LLMAdapter` | 框架统一 LLMClient |
| `AgentLoop.load()` | Method registry / factory |
| `SyncServer` | Runner + experiment config |
| `LettaResponse` / `LettaMessage` | 框架统一 Answer / Trace |

### 6.5 最小运行依赖

复现 Letta 的核心 loop 不依赖完整的 Letta server，只需要：
- 一个 LLM provider client (OpenAI-compatible 即可)
- Message 存储 (SQLite / JSONL 均可)
- Tokenizer (tiktoken / HuggingFace)
- 一个轻量 summarizer LLM (可选，用于上下文压缩)

---

## 七、关键文件索引

| 文件 | 行数 | 主要内容 |
|---|---|---|
| `letta/agents/agent_loop.py` | 63 | AgentLoop 工厂，根据 AgentType 选择实现类 |
| `letta/agents/base_agent_v2.py` | 105 | 抽象基类，定义 `step()/stream()/build_request()` 接口 |
| `letta/agents/letta_agent_v3.py` | 2134 | V3 agent: `step()` (`:222`), `_step()` (`:895`), `_handle_ai_response()` (`:1595`) |
| `letta/agents/letta_agent_v2.py` | 1487 | V2 agent: `step()` (`:191`), `_step()` (`:445`) |
| `letta/adapters/letta_llm_adapter.py` | 131 | Adapter 抽象基类 |
| `letta/adapters/simple_llm_request_adapter.py` | - | V3 阻塞调用适配器 |
| `letta/prompts/prompt_generator.py` | 224 | 将 memory blocks 编译为 system prompt |
| `letta/services/summarizer/compact.py` | 472 | 上下文压缩主入口 |
| `letta/helpers/__init__.py` | - | `ToolRulesSolver` |
| `letta/schemas/enums.py` | 297 | `AgentType`, `ProviderType` 等枚举 |
| `letta/schemas/agent.py` | - | `AgentState` 数据模型 |
| `letta/groups/sleeptime_multi_agent_v4.py` | 289 | V4 sleeptime 多 Agent |
| `letta/llm_api/llm_client.py` | - | LLM 客户端工厂 |
| `letta/server/server.py` | ~2000+ | `SyncServer` 中央编排器 |
