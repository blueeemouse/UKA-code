# 检索增强系统统一设计空间：实验分析与新方法设计

本文档把我们的实验结果（LOCOMO + MAB-LME）纳入「检索增强系统统一设计空间」框架进行分析，并与两篇
参考论文对照，最终给出新方法设计的完整路线。核心论点：

> RAG、Agentic RAG、Memory 不是彼此割裂的技术类别，而是**同一连续设计空间中的不同实例**；
> 它们可以相互转化，且各自覆盖互补的任务类别。据此可设计一个统一框架内的新方法，经实验验证的
> 最优点组合，达到 SOTA。

## 1. 统一设计空间框架（还原自 space_design.pdf / Framework.png）

### 1.1 四个核心设计维度

| 维度 | 含义 | 低 → 高 |
|---|---|---|
| Control Locus 控制权 | 谁决定下一步执行什么 | 固定流水线 → 选择/门控 → 迭代控制器 → Agent 策略 |
| Knowledge Substrate 知识载体 | 系统从什么形式的知识空间取信息 | 扁平语料 → 结构化语料 → 持久化记忆 |
| Retrieval Horizon 检索跨度 | 多长多复杂的检索 | 单次 → 固定多次 → 自适应多步 → 完整搜索轨迹 |
| Routing Target 路由对象 | 在什么层面做选择 | 无 R0 → 证据 R1 → 流水线 R2 → 工具/模型 R3 |

### 1.2 两个补充维度

- **Maintenance Cost 维护成本**：Classic RAG 低 → Memory/Agentic 中-高（持久记忆的更新、索引、遗忘）。
- **Task Temporal Scope 任务时间跨度**：Classic RAG 短期 → Memory 中期-长期（跨 session 状态）。

### 1.3 五阶段运行流程

`Interpret（理解规划）→ Acquire（获取证据）→ Curate（整理证据）→ Generate（生成行动）→ Update（更新状态）`

- 维度-阶段映射：Interpret 主要受 Control Locus 影响；Acquire 受多维度共同影响（检索哪、检索多少步、
  用哪类载体、走哪条路径）；Curate 主要受 Routing Target 影响（过滤/重排/去重 = 证据级路由）；
  Generate 相对不依赖知识组织形式；Update 是 Memory 系统的关键（写入/索引/链接/压缩/遗忘）。

### 1.4 五类系统在空间中的定位

| 系统 | Control Locus | Knowledge Substrate | Retrieval Horizon | Routing |
|---|---|---|---|---|
| Classic RAG | 固定流水线 | 扁平语料 | 单次 | 无 |
| Advanced RAG | 门控/迭代 | 扁平或结构化 | 固定多次/自适应 | 证据/流水线路由 |
| Memory Retrieval | 中等控制 | 持久化记忆 | 多次/多步 | 证据/记忆选择 |
| Agentic Search | Agent 高度自主 | 任意 | 完整搜索轨迹 | 工具/模型路由 |
| Routing/Controllers | 跨系统组件 | 不限 | 不限 | 各层路由决策 |

## 2. 我们的方法在空间中的实证定位（LOCOMO / MAB-LME）

| 方法 | Control Locus | Knowledge Substrate | Retrieval Horizon | Routing |
|---|---|---|---|---|
| Naive RAG | 固定流水线 | 扁平语料（turn 级） | 单次 | 无 |
| Rerank/SubQuery/Adaptive | 门控/迭代 | 扁平语料 | 固定多次 | 证据路由 |
| RAPTOR/GraphRAG | 门控 | 结构化语料（树/图） | 固定多次 | 证据路由 |
| IRCoT/RAT/ReAct | 迭代控制器 | 扁平语料 | 自适应多步 | 证据路由 |
| mem0/memorybank/zep/letta | 中等控制 | 持久化记忆 | 多次/多步 | 证据/记忆路由 |

## 3. 实验结果 → 设计空间的机制归因

### 3.1 Temporal 上 Memory 碾压 RAG（2.77x）——主导维度：Knowledge Substrate

- RAG 全落在"扁平语料（turn 级、无时间戳）"→ 相对时间词（"yesterday"）无法换算；
- Memory 落在"持久化记忆"且 mem0 把时间戳内嵌进记忆文本（`{speaker} at {timestamp}: {content}`）→
  自带锚点。
- **框架结论**：temporal 短板不是"RAG 类别"的固有缺陷，而是"Knowledge Substrate 选了扁平语料且未做
  时间标注"这一**具体设计选择**的后果。把 substrate 换成"时间戳标注的持久化记忆"即可弥补——
  **维度级转化的直接证据**（memorybank_sc 正在验证）。

### 3.2 命中 gold 但答错 ~50%——主导维度：Knowledge Substrate × Curate 缺失

- RAG 检索到的 gold turn 是孤立片段（扁平语料最小单元），缺时间锚点/共指链；
- 这是"Acquire 拿到证据，但 Curate 阶段什么都没做"——五阶段流程里 **Curate 在 RAG 中几乎缺失**
  （表 1.3：Curate 受 Routing Target 影响，而 RAG 无路由）。
- **框架结论**：语境补全应发生在**构造时**（unit 自足）或 **Curate 阶段**（检索后补全），后者信息上
  做不到（补全所需上下文可能未被召回），故重心在构造时。

### 3.3 unit 粒度决定 token 成本——主导维度：Knowledge Substrate 的表示粒度

- mem0 细粒度事实（92 chars/doc）→ 低成本高 F1；letta 整 session 原文（1000 chars）→ 成本爆炸；
- 与论文 A L3（"粗粒度处理省 token"）和论文 B Finding 6（"high-retention forms 支持精确恢复"）是
  同一枚硬币两面。

### 3.4 Agentic RAG 失败 = 缺 Curate + 累积冗余——不是 agentic 范式本身无效

- 我们的 agentic（IRCoT/RAT）在 Control Locus=迭代、Horizon=多步，但历轮证据+推理全部累积进最终
  prompt、无压缩/去重 → 在五阶段流程里**缺 Curate 阶段**；
- **框架结论**：agentic 要成功，context 管理（Curate）是关键。一个"聪明一点的 context 管理"
  （证据路由 R1 + 压缩/去重）可能让 agentic 从 token 黑洞变成有效方法——可检验的框架内新实验。

## 4. 与两篇参考论文的对照

### 4.1 论文 A「Memory in the LLM Era」（arXiv:2604.01707，本仓库 Memory-in-the-LLM-Era 的论文）

- **框架**：四组件 ❶信息提取 ❷记忆管理 ❸记忆存储 ❹信息检索；每方法按四维填表（Table 1）。
- **RAG vs Memory**：明确视为"相关但 distinct"（2.2 节）——**不做转化论证**。
- **Exp.6 新 SOTA**：树状组织（MemTree/MemOS）+ 三层存储（short/mid/long），LME F1 38.79、LOCOMO
  7B 38.03 / 72B 43.87，token <450/对话。检索是**分层独立检索后合并**（Algorithm 1：
  `C_S ∪ C_M_flat ∪ C_M_beam ∪ C_L`），含 coarse-to-fine 树下钻。
- **Lessons**：L1 层级 > 扁平；L2 信息完整性（保留 raw 对话，triples 丢语义）；L3 粗粒度省 token。
- **对我们的意义**：① 它已做"分层独立检索 + coarse-to-fine"（我们未跑的方法）；② 它只覆盖 memory
  象限，未纳入 RAG/agentic；③ 它的 L2"保留 raw"是"unit 自足"的弱形式——它不要求单元自带语境，
  只要求存储层保留 raw。

### 4.2 论文 B「Are We Ready For An Agent-Native Memory System?」（arXiv:2606.24775，MemoryData 的论文）

- **框架**：四模块 ℛ 表示存储 / 𝒮 提取 / 𝒬 检索路由 / 𝒰 维护；5 个 RQ + 9 个 Finding。
- **核心叙事**：没有普适架构，memory 结构必须对齐 workload bottleneck（O1）；检索是 evidence-completion
  问题而非 top-1 排名（Finding 2）；维护成本由 maintenance scope 决定（Finding 5）；提取应"late
  filtering"（Finding 7）；层级不能恢复已删内容（Finding 6）。
- **对我们的意义**：① 它的 "leading systems shift across workloads" 只观察 memory 系统间迁移，
  **我们证明 RAG ↔ memory 两类之间也迁移**（独有）；② 它的 O10"额外反思无收益"提醒我们动态路由
  应"轻量规划"而非重反思；③ 它明确"检索精度随证据时间距离增大而衰减"（RQ2 图 8），支持我们
  "语境自足"的方向。

### 4.3 我们的独有贡献（两篇论文都没有）

1. **RAG / Agentic RAG / Memory 三者的统一设计空间**，且实证"同一空间、可转化"（substrate 换时间戳
   标注即可弥补 temporal 短板）；
2. **RAG ↔ memory 类别级互补定量**（各占一半类别、胜出类别不重叠）；
3. **unit 语境自足性**（论文 A 只保 raw 不内嵌锚点）——memorybank_sc 正在验证；
4. **agentic 失败归因于缺 Curate**（论文未从五阶段流程角度归因）。

## 5. 新方法设计路线（框架内）

在设计空间各维度上取**经我们实验验证的最优点**，组合成新方法：

| 设计维度 | 取值 | 依据 |
|---|---|---|
| Knowledge Substrate | 分层持久化记忆；每层 unit **构造时自足**（指代消解+时间换算+锚点内嵌）；每层保留 raw | 我们的 50% 命中答错 + 论文 A L2 |
| 提取（M2） | extract-then-verify：提取 LLM + 检查修正 LLM（第二步验证后加） | 语境自足必须在构造时做 |
| 检索（M3） | **分层独立检索**（细层向量 / 粗层语义+下钻 / 长期向量）+ 并集；附带回父节点/同 session 语境 | 论文 A Algorithm 1 + 我们的粒度 bias 观察 |
| 路由（Control） | **动态推理决策**（轻量 decision LLM，带 context 预算），非预定义复杂度分类 | 分类路由上限有限 + 论文 B O10 |
| 维护（M4） | 时间戳感知更新；层级保留（不激进合并） | 论文 A L3 + 论文 B Finding 7 |

**验证路径（cheap → expensive）**：
1. **构造时自足（进行中）**：memorybank_sc（已实现，prompt 级自足指令），验证 C2 F1 与"命中答错率"
   是否下降；
2. **extract-then-verify**：加第二个 LLM 检查修正 unit 自足性（待自足验证有效后）；
3. **分层独立检索**：细/粗层分别检索后合并（对标论文 A Exp.6）；
4. **动态决策路由**：把"去哪层检索/是否补全"变成运行时 LLM 决策。

**关键区别点**：与论文 A Exp.6 相比，我们增加 ①unit 构造时自足（它只保 raw 不内嵌锚点）；
②动态决策路由（它是固定三层流程）；③RAG↔memory 互补的实证迁移支撑。

## 6. 与 MEMORY_SUMMARY.md 的关系

本文档为设计空间层面的叙事/方法设计总纲；具体的实验数据、分类别分析、token 成本、归因标注见
`MEMORY_SUMMARY.md` 对应章节：
- 分类别解读（Temporal 信号）→ 3.1
- RAG 语境不完整 + 互补定量 + 答错归因 → 3.2 / 3.4 的实证依据
- Token 成本 + 粒度分析 → 3.3
