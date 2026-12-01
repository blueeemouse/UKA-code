# I11：MemoryBank 中的有界永久遗忘与检索强化

> **状态：实验协议草案，尚未包含 I11 的正式结果。**
>
> 本文件定义新的 MemoryBank I11。它与仓库中其他同编号的历史实验文件
> 不共享实验含义；运行 ID、配置和结果必须使用 `memorybank_forgetting` 前缀。

## 研究问题

在保持 MemoryBank 的 context ingestion、summary/personality 构建、embedding、
cosine top-k 检索和 answer prompt 不变的条件下，研究一种**有界的永久遗忘**与
**检索强化**维护策略是否影响：

- 长期记忆的问答质量；
- active memory 的规模和检索候选噪声；
- 不同记忆年龄、strength 和检索频率下的保留率；
- LoCoMo 中同一 conversation 包含大量 QA 时，维护过程是否会过度删除记忆。

主要对照为：

```text
MemoryBank baseline: enable_forgetting = false
I11 variant:         bounded permanent forgetting = true
```

除遗忘策略及其必要的状态追踪外，两者使用相同的数据、模型、embedding、
top-k、prompt、temperature、max tokens、seed 和 QA 顺序。

## 与现有 benchmark protocol 的关系

I11 保留当前项目的 batch protocol：

1. 一个 sample 先完整执行一次 `prepare`；
2. 将该 sample 的全部可见 context 构造成 memory docs；
3. 随后按现有 runner 的 QA 顺序回答问题；
4. 不按每道题的 `question_date` 截断 history，也不引入 online history cutoff。

因此，I11 研究的是在**完整 context 已被写入 memory 后**，维护策略如何改变
后续 memory 的可访问性。该协议不应被表述为严格的因果在线 replay。

时间锚点使用该 sample 中可解析的最后一个 session 日期，而不是机器的系统日期。
这样可避免历史数据因当前墙钟时间而被整体判定为极老。LoCoMo 的 turn 继承其
所属 session 的 timestamp；MAB-LME 的细粒度 question timestamp 不用于 history
截断，以保持两项 benchmark 的共同 batch protocol。

## Memory 状态

对每个 memory doc 维护：

| 状态 | 含义 |
|---|---|
| `doc_date` | doc 所属 session 的日期 |
| `memory_strength` | 初始为 1；被检索后增加 1 |
| `source_last_recall_date` | 初始遗忘阶段使用的来源日期；初始为 `doc_date` |
| `logical_last_recall_time` | prepare 完成后使用的逻辑时间；初始统一为 `T0`，被检索后更新为当前逻辑时间 |
| `active` | 是否仍存在于当前 sample 的 active memory 中 |

`initial_doc_count` 在 prepare 完成后固定。被永久删除的 doc 不重新加入当前
sample 的 active memory，也不再参与后续 embedding 检索。

## 维护流程

### 1. Prepare 后的初始遗忘

```text
prepare 完成
→ 为每个 doc 初始化 strength=1、source_last_recall_date=doc_date
→ 计算一次遗忘概率并随机选择初始删除项
→ 从 active memory 中永久移除选中的 docs
→ 对剩余 docs 建立检索矩阵
```

### 2. Prepare 后初始化逻辑时间

初始遗忘完成后，把所有幸存 docs 视为在同一时刻上线：

```text
T0 = prepare 完成时刻
logical_last_recall_time(doc) = T0  # 对所有幸存 docs
```

这意味着较老的 doc 如果在 prepare 阶段幸存，query 阶段不再继续携带其原始
session 年龄；它们从统一的 memory-bank 上线时刻开始参与后续维护。初始历史年龄
只影响 prepare 阶段能否进入 active memory。

### 3. 每个 query 后的强化与遗忘

令第 $q$ 个 query 的逻辑时钟为：

\[
T_q = T_0 + q\Delta,
\]

其中 Δ 是固定的 `query_interval_days`，q 从 0 开始。query 阶段的年龄为：

\[
t_i^{(q)} = \max(T_q - logical\_last\_recall\_time_i, 0).
\]

流程为：

```text
第 q 个 query 在 active docs 中检索
→ 对被召回 docs: strength += 1
→ 对被召回 docs: logical_last_recall_time = Tq
→ 根据更新后的状态执行一次有界永久遗忘
→ 使用保存的检索 context 生成答案
→ 删除项从 active memory 中移除，后续不再出现
```

先强化、后遗忘，使刚被成功召回的 memory 获得维护收益，不会因为同一轮
刚刚被使用而立即按旧年龄删除。第一道 query 对应 $T_0$，因此 query 阶段的
连续老化从后续 query 之间开始；prepare 阶段已经承担了历史年龄的初始遗忘。

## 遗忘概率

采用修正后的 Ebbinghaus retention：

\[
R_i = \exp\left(-\frac{t_i}{5S_i}\right).
\]

prepare 阶段使用：

\[
t_i^{init} = \max(\text{reference\_date} - \text{doc\_date}_i, 0),
\]

query 阶段使用上文定义的逻辑时间年龄 $t_i^{(q)}$。两个阶段不混用日期字段。

对候选 doc 抽取 `u ~ Uniform(0,1)`：

```text
u >= R_i  → 该 doc 成为本轮遗忘候选
u <  R_i  → 该 doc 本轮保留
```

这不是原始源码公式 `exp(-t / 5*S)` 的字面复现。原式存在 Python 括号优先级
问题；I11 使用 `exp(-t / (5*S))`，使更高的 strength 对应更慢的衰减。

## 删除预算

永久删除必须受到 sample 级和 query 级预算约束。第一轮 pilot 建议使用以下
预注册式默认值；正式分析前应固定并记录，不应根据结果临时调整：

```yaml
initial_forget_ratio: 0.10       # prepare 阶段最多删除初始 docs 的 10%
lifetime_forget_ratio: 0.30      # 一个 sample 生命周期最多删除初始 docs 的 30%
max_forget_ratio_per_query: 0.01 # 每个 query 最多删除初始 docs 的 1%
min_active_docs: top_k           # active docs 不低于检索所需的最低数量
```

令 `N0 = initial_doc_count`：

```text
initial_budget = floor(0.10 * N0)
lifetime_budget = floor(0.30 * N0)
query_budget = ceil(0.01 * N0)
```

实际删除数取以下约束的最小值：

```text
候选数量
剩余 lifetime_budget
当前 initial/query budget
删除后仍可保留 min_active_docs 的数量
```

若候选超过预算，不按 doc 列表顺序删除；从遗忘倾向较高的候选中随机抽取，
以避免 session 或 doc 构造顺序带来的系统性偏差。删除事件至少记录：sample、
query index、doc index、doc date、source last recall date、logical last recall time、
strength、retrievability 和删除原因。

I11 保留原始实现的独立 Bernoulli 语义：每个 doc 先独立地以 `1 - R` 概率成为
候选；只有候选数超过当前预算时，才从候选集合中按 `1 - R` 加权无放回抽样。
当前适配将 pair、session summary 和 personality 视为三个独立的 active memory
doc，不做同一 session 的联动删除。原始 SiliconFriend 主要对 history pair 独立
删除、对 summary 单独保留；本项目将 summary/personality 也作为可检索 doc，因而
明确采用 doc-level 独立维护，并记录这一适配差异。

这里的删除粒度必须与来源区分：**pair 独立删除**直接参考原始源码；
summary 保留、personality 不作为普通检索 doc 是原始实现的行为；将 summary 和
personality 也纳入独立删除，是本项目三类 memory doc 适配后的额外选择，不应写成
“完全复现原始源码”。

以 LoCoMo 一个约 243 个 memory docs 的 sample 为例，上述上限意味着：

- prepare 阶段最多删除约 24 个；
- 整个 sample 最多删除约 72 个；
- 单个 query 最多删除约 3 个；
- 不会因数百道 QA 逐题执行维护而把 memory 清空。

这些比例是维护强度的协议参数，不是已验证的最优值；应通过固定的敏感性实验
（例如 10%、30%、50% lifetime cap）评估稳健性。

### Batch protocol 下的两阶段模拟时间

I11 不使用机器系统日期。每个 sample 的最后一个可解析 session 日期只作为
prepare 阶段的 `reference_date`，用于计算历史 memory 的初始年龄。初始遗忘完成后，
memory bank 在统一的逻辑时刻 (T_0) 上线；随后 query 按现有 QA 顺序推进逻辑时钟，
相邻 query 相隔 `query_interval_days`。

因此，该协议模拟的是：先把完整 context 构造成 memory bank 并进行一次历史遗忘，
再让这个 bank 经历一段可控的离线交互维护。它仍然是 batch snapshot protocol，
不应解释成数据集原始对话的严格在线 replay。

`query_interval_days` 是实验假设，不是数据集提供的真实时间。正式实验应在运行前
固定主设置，并通过预先指定的间隔敏感性实验（例如 0、1 小时、1 天）评估结论是否
依赖该假设。query 阶段不应把实际机器运行耗时当作时间间隔。

## 为什么 I11 不采用每 query 临时屏蔽

当前旧 adapter 的 `answer()` 会对每个 query 临时设置 candidate mask。被屏蔽的
doc 仍存在于 memory，下一道题可能重新出现。这更准确地称为 stochastic access
gating，而不是永久遗忘。

新 I11 中，遗忘后的 doc 从当前 sample 的 active memory 中删除，不重新出现；
因此 strength 的作用是实际改变后续删除概率，而不是只改变一次 query 的候选
mask。删除状态只在当前 sample/run 内维护，不写回共享 benchmark 原始文件，避免
不同实验相互污染。

## 结果与诊断指标

除现有 EM/F1 或 benchmark 主指标外，I11 至少记录：

- prepare 初始删除数；
- 每个 query 的删除数和累计删除数；
- active docs 数量曲线；
- `n_forgotten_docs` 与删除原因；
- doc 年龄分桶下的保留率；
- strength 分桶下的保留率；
- 被召回次数与最终保留率；
- 多随机 seed 下的均值、标准差和置信区间。

主要解释边界是：I11 可以支持“有界永久遗忘与检索强化在该 batch protocol 下的
效果”这一结论，不能直接推广为所有在线记忆系统或真实用户时间线中的遗忘规律。

## 来源与实现边界

- 论文与原始实现：MemoryBank 论文及 `MemoryBank-SiliconFriend` 的
  `memory_retrieval/forget_memory.py`。
- 基础 benchmark pipeline：Memory-in-the-LLM-Era 的 session pair、summary、
  personality、embedding 和 cosine retrieval pipeline。
- Memory-in-the-LLM-Era 本身不实现 Ebbinghaus forgetting；I11 的永久删除、
  strength、last-recall 和删除预算是本项目为研究维护过程定义的适配协议。
- 当前项目的 `memorybank.py` 基线默认 `enable_forgetting=false`；I11 必须使用
  独立的 variant runner/config，避免改变 baseline 行为。

## 当前状态与待确认项

本文件记录的是新的 I11 协议，不代表正式实验已经完成。当前实现已固定：候选按
独立 Bernoulli 规则生成，预算超限时按 `1-R` 加权无放回抽样；pair/summary/
personality 按 doc 独立维护；prepare 使用 session 日期做初始遗忘，prepare 后
统一初始化逻辑时间，并按 `query_interval_days` 推进 query clock。仍需固定的正式
运行事项是：

1. 是否运行 3–5 个随机 seeds；
2. 主 `query_interval_days` 及其敏感性设置；
3. deletion trace 和 active-memory state 的具体 artifact 格式。
