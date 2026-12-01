# MemoryBank-SC（Self-Contained）方法笔记

## 目标

验证「构造时语境自足（construct-time context self-sufficiency）」假设：

> memory 构建的 unit 应尽量独立、语境完整——在无法保证检索时能取回补全语境所需上下文的情况下，
> 若检索回的 unit 含义不明（孤立相对时间词 / 未消解的指代 / 缺锚点），既答不对又白费 token。

**对照问题**：RAG/memory 存在「检索命中 gold 却答错 ~50%」（LOCOMO C1-C4，5 个 RAG 方法一致，答错中
~85% 的 gold doc 含相对时间词/指代词），根因之一是**检索回的单元是孤立片段、缺换算/消解所需的语境**。

本方法不改检索、不改存储结构，只改**提取（summary/personality）阶段的 prompt**，要求生成出的每个记忆
单元自带语境：消解指代、换算相对时间、内嵌锚点（speaker/session/日期）。这是最便宜、最干净的
「语境自足」单旋钮验证。

## 实现方式（完全独立，不动 memorybank 源码）

为不影响 memorybank 的可复现性，**不修改任何现有文件**，新增一个独立方法 + 独立运行脚本：

- **新增方法文件**：`src/ragbench/methods/memory/memorybank_sc.py`，类 `MemoryBankSCMemoryMethod`
  （`name = "memorybank_sc"`）。实现基于 memorybank 逻辑复制并改造：
  - `summary_prompt_template` / `personality_prompt_template` 默认值换成**自足版**（含
    `{session_timestamp}` 占位符，要求消解指代、换算相对时间、内嵌锚点）；
  - `_generate_session_summary` / `_generate_personality_analysis` 接受 `session_timestamp` 参数并传给
    `format()`（`prepare_sample` 调用时传入）；
  - 与 `memorybank.py` **无任何 import 依赖**（完全独立）。
- **新增方法 config**：`configs/methods/memorybank_sc.yaml`，`class` 指向
  `ragbench.methods.memory.memorybank_sc:MemoryBankSCMemoryMethod`，`method_name: memorybank_sc`。
- **新增实验**：`configs/experiments/memorybank_sc_locomo.yaml`，
  run_id 形如 `memorybank_sc__locomo__qwen2.5-7b-instruct__seed42__top10__...`，与 vanilla 不冲突。
- **新增运行脚本**：`scripts/run_memorybank_sc_locomo.py`（基于 `run_memorybank_locomo.py`，
  仅改 import 与实例化为 `MemoryBankSCMemoryMethod`；runtime 目录用 `memorybank_sc`）。

> 说明：`str.format` 对多余关键字参数直接忽略，因此即便把自足模板换回默认模板也不会报错；
> 默认模板不含 `{session_timestamp}` 时该占位符缺省为空串，行为与 vanilla 一致（已渲染验证）。

## 自足指令要点（summary prompt）

1. **消解指代**：所有代词/引用（it/they/he/she/that...）必须还原为显式实体/人名；
2. **换算相对时间**：用注入的 session 时间戳为锚点，把 "yesterday/last week/next month" 换算为具体日期；
3. **内嵌锚点**：保留关键实体、角色与必要上下文，使语句脱离原对话可独立理解；
4. **忠实原文**：不虚构。

personality prompt 同理，额外要求始终用 `{speaker_a}` 名字指称、区分两位 speaker 的特质。

## 运行命令（LOCOMO 7B）

```bash
# 训练/推理（memory LLM + answer LLM 用同一个 vLLM 服务）
.venv-mem0/bin/python scripts/run_memorybank_sc_locomo.py \
    --config configs/experiments/memorybank_sc_locomo.yaml \
    --llm-base-url http://localhost:8005/v1 \
    --memory-llm-base-url http://localhost:8005/v1
```

> 端口以当前环境实际 vLLM 服务为准（memorybank 默认 memory_llm_base_url 见 config）。

## 评估命令

```bash
# simplified 评估（与其他方法同一口径，simplify 用 7B）
bash scripts/eval_memory_predictions.sh \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/memorybank_sc__locomo__qwen2.5-7b-instruct__seed42__top10__<TS>.jsonl \
    --benchmark locomo \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8006/v1 \
    --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

## 验证设计（关键指标）

对比 **memorybank_sc vs vanilla memorybank**（对照 run：`memorybank__locomo__qwen2.5-7b-instruct__seed42__top10__20260708-1814`）：

| 指标 | 预期 |
|---|---|
| C2 (Temporal) F1 | 若假设成立，自足版应提升（摘要不再丢 "last Saturday" 之类相对时间） |
| 「命中 gold 但答错率」 | 应下降（黄金信号：检索命中但解读失败被自足单元缓解） |
| C1 (Multi-hop) F1 | 可能提升（消解指代利于跨 turn 连接） |
| token 成本 | 摘要变长（更详细），token 略增属预期，需权衡 |

「命中 gold 但答错率」计算脚本见 MEMORY_SUMMARY.md「RAG 的语境不完整问题」节的定性分析，
可用同样口径对 memorybank_sc 重算（source_ids 命中 gold）。

## 后续步骤（未做）

- **extract-then-verify**：加第二个 LLM 检查/修正生成的 unit 是否自足（本次未实现，先验证纯 prompt 效果）；
- **分层独立检索**：若自足验证有效，再叠加「不同粒度分层分别检索 + 并集」（对标论文 A Exp.6）；
- **动态决策路由**：把"去哪层检索/是否补全"变成运行时 LLM 决策（论文 B O10：轻量规划有效）。

## 与参考论文的关系

- 论文 A「Memory in the LLM Era」L2（保留 raw 对话防语义丢失）：本方法是其「unit 可独立解读」方向的
  增强——不仅保留 raw，还要求**生成单元自带语境**（时间换算/指代消解内嵌）；
- 论文 A Exp.6（树+三层存储）：其 coarse-to-fine 检索靠"父子一起取回"补语境；本方法尝试在**构造时**
  就把语境内嵌进单元，检索时无需依赖父节点补全；
- 论文 B「Agent-Native Memory」O10：额外反思无收益——故本方法第一步只做 prompt 级自足，不加验证 LLM。
