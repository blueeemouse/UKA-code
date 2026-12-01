# mem0_g 与 Meta-Llama-3-70B-Instruct：tool-call 兼容性与适配方案

**状态：讨论记录，尚未决定或实施 JSON-compatible 变体。**

本文记录为补齐 Meta-Llama-3-70B-Instruct（Llama 3.0）上的 `mem0_g` 实验而发现的
tool-call 兼容性问题，以及不破坏既有 `mem0_g` 实验复现路径的候选方案。

## 1. 起因与范围

当前 70B 实验中，`mem0_g` 是唯一要求 native OpenAI tool calling 的方法。其图记忆路径会让
LLM 为实体抽取、关系抽取（以及图关系删除）返回结构化调用；图结果作为 vector retrieval 结果的
补充上下文使用。

本地 answer/memory 模型为：

```text
/raid5/zhiyangli/model/Meta-Llama-3-70B-Instruct
```

它是 **Llama 3.0**，不是 Llama 3.1/3.2/3.3。其 checkpoint 自带 chat template 仅渲染普通
`messages`，不渲染 OpenAI 请求中的 `tools` schema。vLLM 的 `llama3_json` parser 官方文档列出的
支持对象从 Llama 3.1 开始；没有 Llama 3.0 专用 parser 或 tool template。

这不代表服务一定无法工作，但代表“给 Llama 3.0 套 Llama 3.1 tool protocol”只能视为兼容性尝试，
不能先验当作模型原生、稳定的 function-calling 支持。

参考：

- vLLM tool-calling 文档：<https://docs.vllm.ai/en/stable/features/tool_calling/>
- Meta-Llama-3-70B-Instruct 模型卡：<https://huggingface.co/meta-llama/Meta-Llama-3-70B-Instruct>

## 2. vLLM native tool-call 的工作方式

Tool calling 不是模型直接执行工具。实际链路如下：

```text
mem0_g / OpenAI client
  └─ tools=[function schema], tool_choice=...
       ↓
vLLM chat template：将 schema 与格式指令写进模型 prompt
       ↓
LLM：生成函数名和参数的结构化文本
       ↓
vLLM tool parser：将模型文本解析成 OpenAI tool_calls
       ↓
mem0_g：读取 tool_calls，写入/检索图数据库
```

对于 Llama，启动参数需要同时包括：

```text
--enable-auto-tool-choice
--tool-call-parser llama3_json
--chat-template <tool-aware Jinja template>
```

其中 `llama3_tool_json.jinja` 是 **Jinja chat template，不是 JSON 文件**。它负责把请求中的
函数 schema 写入 prompt，并规定模型应生成例如：

```json
{
  "name": "extract_entities",
  "parameters": {
    "entities": [{"entity": "Alice", "entity_type": "person"}]
  }
}
```

`llama3_json` parser 位于输出端：它将该 JSON 文本转成 OpenAI response 的
`message.tool_calls` 字段。parser 与 template 只能处理协议输入/输出，**不能赋予未接受该协议训练
的模型稳定的工具调用能力**。

## 3. 当前 mem0_g 的实际依赖位置

本框架的 `src/ragbench/methods/memory/mem0_g.py` 主要负责：配置、逐 batch 调用
`Memory.add()`、`Memory.search()`、以及把结果映射成统一的 `Document`/`Trace`。它本身**不**解析
`response.choices[0].message.tool_calls`。

相关 native tool-call 实现在 submodule 中：

```text
third_party/mem0-g/mem0/memory/graph_memory.py
```

其中 `MemoryGraph` 的下列方法会：

1. `self.llm.generate_response(..., tools=...)`；
2. 从返回的 `result["tool_calls"]` 取 arguments；
3. 将其用于图节点/边的写入或删除。

| 图流程 | 当前方法 |
|---|---|
| 实体抽取 | `_retrieve_nodes_from_data()` |
| 关系抽取 | `_establish_nodes_relations_from_data()` |
| 旧关系删除判断 | `_get_delete_entities_from_search_output()` |

**重要区分**：普通 vector-memory 路径不依赖 native tool calls。`Memory._add_to_vector_store()`
已经使用普通 JSON response：

```python
generate_response(..., response_format={"type": "json_object"})
```

它处理 facts 与 memory-update JSON。因此若只替换图抽取协议，不需要重写整个 mem0_g。

## 4. 可否完全不修改 submodule？

可以，但不能只写一个新的方法入口后继续直接使用原始 `MemoryGraph`。新入口仍会进入 upstream
的 `tools=... → tool_calls` 逻辑。

上游存在一个可利用的创建边界：

```python
# third_party/mem0-g/mem0/memory/main.py
self.graph = GraphStoreFactory.create(provider, self.config)
```

`GraphStoreFactory` 在 `mem0.utils.factory` 中维护 `provider_to_class` 映射。现有
`graph_provider: neo4j` 没有专门的映射，默认使用 `mem0.memory.graph_memory.MemoryGraph`。

但是 `GraphStoreConfig` 的 Pydantic validator 只允许既有 provider 名称（如 `neo4j`、`kuzu`）；
不能直接在 YAML 中声明全新的：

```yaml
graph_provider: ragbench_json  # 会被上游配置校验拒绝
```

可行的非侵入方式是在**新方法自己的 Python 进程**、且调用 `Memory.from_config()` 前，临时注册：

```python
from mem0.utils.factory import GraphStoreFactory

GraphStoreFactory.provider_to_class["neo4j"] = (
    "ragbench.methods.memory.mem0_g_json_graph.JsonPromptMemoryGraph"
)
```

配置仍是合法的 `graph_provider: neo4j`，但该 run 会创建我们的图类。这个映射仅存在于该
Python 进程；原始 `mem0_g` 实验不导入新入口，仍使用上游默认类。

## 5. 候选方案

### A. Llama 3.1 JSON protocol compatibility smoke

保留原始 `mem0_g`，以：

```text
--enable-auto-tool-choice
--tool-call-parser llama3_json
--chat-template llama3_tool_json.jinja
```

尝试运行 Llama 3.1 风格 JSON tool protocol。

优点：不修改方法实现，最接近现有 mem0_g 路径。

风险：Llama 3.0 没有该协议的官方训练/支持保证；即使 vLLM 成功解析，也可能出现空调用、字段缺失、
参数格式错误或抽取质量异常。正式全量实验前必须做真实 mem0_g batch 的 smoke，而非只测一个玩具函数。

建议统计：tool-call 解析成功率、entity/entity_type/relationship 字段有效率、JSON/schema 失败率、
Neo4j 写入失败率，以及与已有 Qwen run 的抽取数量分布。

### B. 新增独立 `mem0_g_json` 变体（不改 submodule）

新增而非替换原方法：

```text
src/ragbench/methods/memory/mem0_g.py
  原 native-tool 方法，保持不动

src/ragbench/methods/memory/mem0_g_json.py
  新方法入口；运行时注册 Neo4j → 自定义 graph class

src/ragbench/methods/memory/mem0_g_json_graph.py
  class JsonPromptMemoryGraph(MemoryGraph)
```

`JsonPromptMemoryGraph` 继承 upstream `MemoryGraph`，只重写第 3 节的三个图抽取方法：

```text
messages + 明确 JSON schema prompt
  → generate_response(..., tools=None)
  → message content / string
  → JSON/Pydantic validation
  → 与原逻辑等价的 entities / relations Python objects
```

其余部分继续复用父类：Neo4j 查询/写入、embedding matching、图检索，以及本框架已有的 graph
failure fallback 和 per-batch isolation。

优点：

- 旧 `mem0_g` 代码、配置、run ID 语义和历史复现路径都不变；
- Llama 3.0 可使用更自然的“按 JSON schema 输出”任务；
- 新变体可清楚报告为 `mem0_g_json`，不会误称为官方 native-tool path。

风险与待设计项：

- 这是兼容实现，不再是 upstream 原始 tool-call 路径，不能静默混入 `mem0_g` 主结果；
- 需要定义严格 schema、无效 JSON 的一次修复/重试策略和空结果语义；
- 需确认 JSON 约束（若使用 vLLM structured output）只保证格式，不保证实体/关系语义正确；
- 继承 upstream private method 会带来上游版本变动的维护成本；
- factory 映射是进程级可变状态，新方法测试应确认不会在同一进程与原方法混用。

### C. 直接在 submodule 中增加 `graph_extraction_mode`

在 upstream `MemoryGraph` 中增加：

```text
native_tools  # 默认，保留现有行为
json_prompt   # 普通 JSON 抽取
```

优点：实现集中、逻辑更少重复，也可成为长期维护的兼容 patch。

风险：即使默认行为不变，submodule 工作树/commit 已改变；历史复现必须固定该 patch 和默认值。
协作或论文中也更容易被理解为“修改了官方方法”。

### D. 抽取模型与答案模型分离

```text
Qwen（native tool-call）→ memory / graph extraction
Llama 3.0 70B → final answer
```

优点：最稳定，可快速诊断图抽取是否是瓶颈。

风险：这是 hybrid system，不再是“所有 LLM 调用均为 Llama 70B”；应明确单列为诊断/补充结果，
不宜与纯 70B 方法结果混为主表。

### E. 更换为原生 function-calling Llama

Llama 3.1/3.3 Instruct 可使用官方推荐的 `llama3_json` 路径，是协议层面最直接的解决方案，但需要
重新获取/部署模型，不在本次“保持 Llama 3.0”的适配范围内。

## 6. 推荐决策顺序

1. 先做方案 A 的真实抽取 smoke，确认 Llama 3.0 是否已经足够稳定；
2. 若失败率或字段异常率不可接受，讨论是否接受方案 B 的显式 `mem0_g_json` 兼容变体；
3. 若必须保持官方 native-tool path，则只能使用具备该能力的模型（方案 E），或不报告 Llama 3.0 的
   mem0_g 主结果；
4. 方案 D 可作为诊断，不应替代纯 70B 的主结果。

## 7. 尚未实施的事项

- 未新增 `mem0_g_json` 方法、配置、factory registration 或 graph class；
- 未修改 `third_party/mem0-g` 的 tool-call 路径；
- 未以 Llama 3.0 做真实 mem0_g graph extraction smoke；
- 不应在获得 smoke 数据前假定 Llama 3.0 的 Llama-3.1-style template 可用于正式 run。
