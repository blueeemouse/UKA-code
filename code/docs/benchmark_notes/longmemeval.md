# LongMemEval 接入设计

本文记录 LongMemEval 在本框架中的数据映射、运行粒度、隔离策略和第一版实现边界。Memory benchmark 的通用接口与评估口径见 `docs/benchmark_notes/memory_benchmarks_plan.md`。

## 原始数据形态

LongMemEval 的 raw JSON 是 question-level 记录。每条记录自带回答该问题所需的 history scope：

```text
question_id
question_type
question
answer
question_date
haystack_dates[]
haystack_session_ids[]
haystack_sessions[]
answer_session_ids[]
```

其中 `haystack_sessions` 是该问题对应的候选历史上下文，每个 session 是多轮 `{role, content}` 消息。

这与 LOCOMO 不同：

```text
LOCOMO: 一个 conversation sample 下挂多个 QA
LongMemEval: 一个 question record 自带自己的 haystack history
```

因此 LongMemEval 更接近普通 QA dataset，只是每个 QA 仍带有长历史上下文，需要通过 memory benchmark runner 的 `prepare_sample -> answer` 流程来保证 memory 方法和 RAG 方法口径一致。

## 内部 Sample 映射

第一版 loader 直接读取 raw JSON，不生成 processed JSONL：

```text
src/ragbench/data/loaders/longmemeval.py
```

映射规则：

```text
一个 raw question record -> 一个 Sample
sample_id = question_id
Sample.question = question
Sample.answers = [answer]
Sample.supporting_doc_ids = answer_session_ids
Sample.qa_items = [当前问题]
Sample.conversation_turns = 当前问题的 haystack_sessions 展平后的 turn 列表
Sample.context_docs = 当前问题的 haystack turn 文档
```

`qa_items[0]` 中保存：

```text
qid = question_id
question = question
answers = [answer]
category = question_type
supporting_doc_ids = answer_session_ids
metadata.question_type = question_type
metadata.question_date = question_date
metadata.haystack_session_ids = haystack_session_ids
metadata.haystack_dates = haystack_dates
```

`conversation_turns` 中每条 turn 保存：

```text
turn_id = {haystack_session_id}:{turn_index}
content = raw content
speaker = role
role = role
session_id = haystack_session_id
timestamp = haystack_dates[session_index]
metadata.haystack_session_index
metadata.haystack_turn_index
```

## 检索范围与隔离

LongMemEval 的检索范围天然由每条 question record 的 `haystack_sessions` 限定。

本框架第一版遵循：

```text
一个 LongMemEval question -> 一个 Sample
每个 Sample 调一次 prepare_sample
只把该 Sample 的 haystack_sessions 写入 memory/index
回答该 Sample 的唯一 QA
不同 question_id 之间不共享 memory/index namespace
```

这样避免把不同问题的 haystack 混合到同一个 memory store 中，也避免使用不属于该问题检索范围的历史。

## 与 Mem0 的 speaker 映射

LongMemEval 的 turn role 通常是：

```text
user
assistant
```

为了复用当前 Mem0 adapter 的双视角 ingestion，loader 在 `Sample.metadata` 中设置：

```text
speaker_a = user
speaker_b = assistant
```

因此 Mem0 会为每个 `question_id` 生成两个 user_id：

```text
{question_id}::speaker_a
{question_id}::speaker_b
```

真实 role 同时保存到 turn 和 document metadata 中，方便 trace 和后续分析。

## 配置与运行入口

数据配置：

```text
configs/datasets/longmemeval.yaml
```

实验配置：

```text
configs/experiments/mem0_longmemeval.yaml
configs/experiments/mem0_longmemeval_demo.yaml
```

运行入口单独保留为 LongMemEval 专用脚本，不和 LOCOMO 混在同一个文件里：

```bash
.venv-mem0/bin/python scripts/run_mem0_longmemeval.py \
  --config configs/experiments/mem0_longmemeval_demo.yaml
```

如果 raw 数据尚未放到默认路径，可临时覆盖：

```bash
.venv-mem0/bin/python scripts/run_mem0_longmemeval.py \
  --config configs/experiments/mem0_longmemeval_demo.yaml \
  --data-path /path/to/longmemeval.json
```

默认正式数据路径为：

```text
/raid5/zhiyangli/benchmark/LongMemEval/data/longmemeval_s_cleaned.json
```

固定 benchmark 目录当前包含三份官方 cleaned JSON：

| 文件 | 问题数 | history 规模 | 用途 |
| --- | --- | --- | --- |
| `longmemeval_s_cleaned.json` | 500 | 每题约 40-60 个 sessions | paper 中 LongMemEval_S；默认使用，用于对齐现有复现项目 |
| `longmemeval_m_cleaned.json` | 500 | 每题约 460-490 个 sessions | paper 中 LongMemEval_M；作为更难的扩展设置 |
| `longmemeval_oracle.json` | 500 | 只包含 evidence sessions | oracle retrieval / reader 上限分析，不作为默认 memory 方法输入 |

官方 README 中说明 `_s`/`_m` 的 `haystack_session_ids` 已按时间排序，`oracle` 不保证排序。

第一版正式配置默认使用 `_s_cleaned`，原因是当前主要目标是和已有 memory benchmark 复现项目对齐，先保证方法、评测和结果口径可比。`_m_cleaned` 更能检验大规模 history 下的 ingestion 和 retrieval 能力，但成本更高，先作为后续扩展或 robustness 设置。

第三方项目观察：

```text
Memory-in-the-LLM-Era/code/Dataset/LONGMEMEVAL/transform.py 默认 longmemeval_s.json
MemOS/evaluation/scripts/longmemeval 默认 data/longmemeval/longmemeval_s.json
```

这些项目默认使用 `_s`，因此本框架默认也使用 `_s_cleaned`。需要跑 LongMemEval_M 时，可以通过 `--data-path` 或 dataset config override 切换到：

```text
/raid5/zhiyangli/benchmark/LongMemEval/data/longmemeval_m_cleaned.json
```

loader smoke 也可以使用第三方 demo：

```text
/home/lhz/code/Memory-in-the-LLM-Era/code/Dataset/LONGMEMEVAL/longmemeval_demo.json
```

## 第一版边界

第一版只做 raw loader 和 Mem0 运行入口接入：

```text
不把 LongMemEval 转成 LOCOMO-like processed JSON
不跨 question 合并 haystack
不新增独立 MemorySample 数据类
不在生成阶段计算质量指标
```

生成阶段仍输出统一产物：

```text
predictions/{run_id}.jsonl
traces/{run_id}.jsonl
metrics/{run_id}.json
logs/{run_id}.config.json
```

后处理评估复用 memory NLP eval 脚本，并通过 `category = question_type` 做 task-wise 聚合。

## Mem0 运行观察

LongMemEval_S 单题虽然只有约 40-60 个 sessions，但展平后仍可能有数百个 turns。当前 Mem0 adapter 会按 session 和 `batch_size` 调用 `memory.add`，因此 `infer=true` 时会触发大量 memory extraction LLM 调用。

已验证的 smoke 结论：

| 配置 | 1 题耗时 | 结果 | 说明 |
| --- | ---: | --- | --- |
| `infer=false`, `batch_size=100` | 约 35 秒 | 链路跑通，首题答对 | 仅用于快速验证 loader、runtime、search、answer 和落盘，不作为可比 Mem0 设置 |
| `infer=true`, `batch_size=100` | 约 8 分钟 | 链路跑通，首题未答对 | 仅用于定位运行成本；该 batch 设置不对齐参考实现，不能作为正式结果 |

因此第一版配置约定：

```text
mem0_longmemeval_demo.yaml: infer=false，用于快速 pipeline smoke，不作为正式方法结果
mem0_longmemeval.yaml: infer=true，并继承 Mem0 默认 batch_size=2，用于正式 Mem0 方法语义
```

正式跑 LongMemEval 前需要预估成本。参考实现默认 `batch_size=2`，该设置会显著增加 Mem0 extraction 调用次数；如果目标是先检查端到端评估流程，可以先用 demo 配置或小样本 `infer=false` 跑通后处理指标。

## 派生采样集

固定 benchmark clone 中没有现成的 100 题短 history 版本。当前只发现官方三份 cleaned/oracle JSON：

```text
LongMemEval/data/longmemeval_s_cleaned.json
LongMemEval/data/longmemeval_m_cleaned.json
LongMemEval/data/longmemeval_oracle.json
```

为降低 Mem0 这类 ingestion-heavy 方法的调试成本，本框架提供一个可复现采样脚本。这个派生设置参考 LongMemEval 原论文 pilot 中的低成本评估思路：随机采样 100 题，并对每个问题的 distractor history 做裁剪；同时跳过不适合当时人工/系统评估设置的题型。

需要注意，pilot 中提到的是跳过跨度过长的 temporal-reasoning，而不是完全删除所有 temporal-reasoning。因此本脚本默认保留短跨度 temporal 题，只过滤 `haystack_dates` 跨度超过 45 天的 temporal 题。

```text
scripts/create_longmemeval_sample.py
```

默认生成：

```text
/raid5/zhiyangli/LLM-KnowledgeArena-Results/derived_datasets/longmemeval/longmemeval_s_sample100_seed42.json
/raid5/zhiyangli/LLM-KnowledgeArena-Results/derived_datasets/longmemeval/longmemeval_s_sample100_seed42.meta.json
```

生成命令：

```bash
/home/lhz/code/LLM-KnowledgeArena/.venv-mem0/bin/python \
  scripts/create_longmemeval_sample.py
```

默认采样规则：

```text
source: longmemeval_s_cleaned.json
seed: 42
n_questions: 100
sessions per question: 3-6
保留所有 answer_session_ids 对应 evidence sessions
从非 evidence sessions 中随机补 distractor sessions
按原始时间顺序写回 haystack arrays
排除 question_id 以 _abs 结尾的 abstention 题
排除 single-session-assistant
保留 temporal-reasoning 中跨度较短的题，默认只排除 haystack_dates 跨度超过 45 天的 temporal-reasoning
```

当前生成结果：

| question_type | count |
| --- | ---: |
| `multi-session` | 31 |
| `knowledge-update` | 22 |
| `temporal-reasoning` | 20 |
| `single-session-user` | 19 |
| `single-session-preference` | 8 |

session 数分布：

| sessions per question | count |
| --- | ---: |
| 3 | 24 |
| 4 | 29 |
| 5 | 23 |
| 6 | 24 |

对应 dataset config：

```text
configs/datasets/longmemeval_sample.yaml
```

对应 Mem0 实验配置：

```text
configs/experiments/mem0_longmemeval_sample100.yaml
```

该采样集是本框架派生数据，不修改官方 benchmark clone。正式报告应明确标注它不是官方完整 LongMemEval_S/M，只用于小成本方法调试和初步比较。
