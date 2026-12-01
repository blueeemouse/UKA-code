# MemoryBank Score Pruning 方法笔记

## 目标

`memorybank_score_pruning` 是一个独立的 MemoryBank 推理时证据裁剪变体。
它不路由到不同 LLM，也不改变原始 MemoryBank 的记忆构建、embedding 或最终 answer LLM；
它只根据**当前 query 的检索相似度分布**，决定原本 top-k 候选中有多少条送入 answer prompt。

研究假设是：若少数候选的相似度显著高于其余候选，则这些证据已经覆盖了大部分检索质量，
向 LLM 输入其余低权重证据只会增加 prompt token 与 prefill latency。反之，分数平坦时应保留更多证据。

该设计借鉴 SkewRoute 的「retrieval-score distribution 可作为轻量决策信号」视角，但目标不同：

```text
SkewRoute:          score distribution → 选择 small / large LLM
本方法:              score distribution → 选择送入同一 answer LLM 的证据数
```

本方法是**训练无关**的：默认策略不使用 benchmark 标签、训练集或测试集调参。

## 实现与隔离

原始 `memorybank` 方法不修改。新增两套适配器，分别复用原有的 conversation 和 Document-QA ingestion：

| 输入类型 | 方法类 | 配置 |
|---|---|---|
| LOCOMO / LongMemEval 等会话记忆 | `ragbench.methods.memory.memorybank_score_pruning:MemoryBankScorePruningMemoryMethod` | `configs/methods/memorybank_score_pruning.yaml` |
| HotpotQA / NQ-REAR / 2Wiki 等 Document-QA | `ragbench.methods.memory.memorybank_score_pruning_document_qa:MemoryBankScorePruningDocumentQAMethod` | `configs/methods/memorybank_score_pruning_docqa.yaml` |

共享 selector 与 snapshot 逻辑分别位于：

```text
src/ragbench/methods/memory/memorybank_score_pruning.py
src/ragbench/methods/memory/memorybank_score_pruning_document_qa.py
src/ragbench/methods/memory/memorybank_snapshot.py
```

`enable_forgetting: true` 不允许与会话版本方法混用；遗忘是独立 ablation，不能被静默忽略。

## 检索与证据选择

记忆库共有 $N$ 条 doc，先计算完整的 cosine similarity 向量 $s \in \mathbb{R}^N$。配置中的
`raw_top_k`（默认 10；未设置时沿用 `top_k`）是候选池大小，而不是最终 prompt 的条数。

```text
query embedding
→ 与全部 memory embeddings 一次矩阵–向量乘法得到 scores
→ 取 raw_top_k 个候选并按 score 降序排序
→ 用 score distribution 选择最短前缀 k(q)
→ 仅将前 k(q) 条拼入 answer prompt
```

### 默认 cumulative 策略

因为 cosine similarity 可以为负，不能直接按 score 求和作为概率。对已排序的 $K=raw\_top\_k$
个 score 使用 temperature-softmax：

\[
p_i=\frac{\exp((s_i-\max_j s_j)/\tau)}
{\sum_{j=1}^{K}\exp((s_j-\max_j s_j)/\tau)}.
\]

选择满足下式的最小 $k$：

\[
\sum_{i=1}^{k}p_i \ge \rho,
\]

其中默认 `score_temperature: 0.05`、`cumulative_mass: 0.85`，再以
`min_evidence_k` 与 `max_evidence_k` 截断。高集中度分布会选择较小 $k$；平坦分布会选择较大 $k$。

可选 `selection_method`：

| 值 | 最终证据预算 |
|---|---|
| `cumulative`（默认） | 达到 `cumulative_mass` 的最短前缀 |
| `entropy` | score 权重熵对应的有效支持集大小 `ceil(exp(H))` |
| `gini` | 根据权重不均衡程度决定保留比例 |
| `fixed` | `fixed_evidence_k`，用于同预算对照 |

## 效率实现

- 相似度计算为 NumPy 的一次矩阵–向量运算；不逐 doc 调用 Python 函数。
- 对全部 $N$ 个 doc 使用 `np.argpartition` 找出候选（$O(N)$），再只排序 `raw_top_k` 个候选，避免全量 `argsort` 的 $O(N\log N)$ 成本。
- softmax、累计质量、entropy、Gini 均只在小候选池上以 NumPy 向量化计算。
- memory doc 的 embedding 在 prepare 阶段对整个 doc list 批量编码；artifact load 时连摘要调用和编码都跳过。

最终性能报告必须分别记录 answer LLM 的 prompt token、`llm_latency_ms`、端到端 latency，而非只报告 selector 时间。

## 可复用 prepare artifact

为避免每一次 selector ablation 都重复调用 memory LLM 和 embedding，本方法支持保存 MemoryBank prepare 状态。
artifact 由 JSON metadata 与压缩 `.npz` embedding matrix 组成，保存：

- `memory_docs`、`source_ids`；
- embedding matrix（`float32`）；
- session dates、strength；
- DocQA 的 `document` / `summary` 类型；
- 输入 fingerprint 和 ingestion recipe。

recipe 会验证 embedding 模型、memory LLM、temperature、summary/personality prompt、summary token limit
和 DocQA ingest budget。输入或上述 ingestion 配置不一致时，`load` 会报错，避免误复用。
selector 参数（如 `cumulative_mass`、`score_temperature`、`selection_method`）**不属于 recipe**，可复用同一 artifact。

生命周期严格只有三种模式：

| 模式 | 行为 |
|---|---|
| `off` | 默认；每次执行完整 prepare |
| `save` | 完整 prepare 后保存/覆盖 artifact |
| `load` | 只加载 artifact；artifact 缺失或不匹配立即报错 |

本项目该方法的常规推理是单 worker，故**不提供** `build_or_load`、锁或多 worker 协调。推荐正式流程为：

```text
一次 artifact-build run（save）
→ 若干固定 selector 配置的 inference run（load）
→ 比较质量、prompt token 与 latency
```

## 运行命令

### Document-QA：HotpotQA / NQ-REAR / 2Wiki

先构建 artifact（以 HotpotQA 为例）：

```bash
PYTHONPATH=src .venv-mem0/bin/python scripts/run_document_qa_memory.py \
  --config configs/experiments/memorybank_score_pruning_docqa_hotpotqa.yaml \
  --memory-snapshot-mode save \
  --memory-snapshot-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results/artifacts/memorybank_score_pruning/hotpotqa
```

后续复用：

```bash
PYTHONPATH=src .venv-mem0/bin/python scripts/run_document_qa_memory.py \
  --config configs/experiments/memorybank_score_pruning_docqa_hotpotqa.yaml \
  --memory-snapshot-mode load \
  --memory-snapshot-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results/artifacts/memorybank_score_pruning/hotpotqa
```

将 experiment config 分别替换为以下文件即可：

```text
configs/experiments/memorybank_score_pruning_docqa_nq_rear.yaml
configs/experiments/memorybank_score_pruning_docqa_twowikimultihopqa.yaml
```

### LOCOMO

```bash
PYTHONPATH=src .venv-mem0/bin/python scripts/run_memorybank_score_pruning_locomo.py \
  --config configs/experiments/memorybank_score_pruning_locomo.yaml \
  --memory-snapshot-mode save \
  --memory-snapshot-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results/artifacts/memorybank_score_pruning/locomo
```

将 `save` 改为 `load` 即为复用 run。LongMemEval 对应 runner 为
`scripts/run_memorybank_score_pruning_longmemeval.py`。

## Trace 与实验分析

每道 query 的 trace 包含：

```text
n_raw_candidates, n_selected_memories,
candidate_doc_indices, selected_doc_indices,
raw_scores, normalized_score_weights, cumulative_score_mass,
selected_cumulative_mass, normalized_entropy, gini,
memory_search_latency_ms, llm_latency_ms
```

prepare trace 还含 `memory_snapshot_mode`、`memory_snapshot_path`、
`memory_snapshot_input_fingerprint`。DocQA 额外记录选中的原始 document 与 summary 数量。

最低限度的比较组应为：原始 MemoryBank 固定 `top_k=10`、固定证据预算（与本方法平均
`n_selected_memories` 匹配）、以及 cumulative / entropy / Gini。所有 selector 超参数应在正式
结果前固定；没有训练集时，不应使用同一测试集上的最终 QA 分数事后挑选阈值。

## 已记录结果（2026-10-08）

以下结果均使用 Qwen2.5-7B-Instruct，`selection_method: cumulative`、
`score_temperature: 0.05`、`cumulative_mass (rho): 0.85`。这里的 $\rho$ 与
LOCOMO、NQ-REAR 保持一致；每个 benchmark 只将 raw candidate budget 对齐其自己的
MemoryBank baseline。表中的百分点变化统一由表内已展示、已四舍五入的数值相减得到，
以保证读者可以直接复核；原始全精度指标保留在对应的 results JSON 中。

### 八项统一汇总（展示值先四舍五入，再计算变化）

下表是本方法的规范性汇总：百分比、F1 和 latency 均先按展示精度四舍五入到两位小数，
然后才计算“变化”；prompt token 是整数，直接相减/相除。LoCoMo 与 MAB-LME 使用
**simplified F1**，其余六项使用 raw lexical F1。Latency rank 比较
`latex-ustc/tables/main_result.tex` 的 20 个既有 7B 方法加 MB-SR（共 21 个）。

| Benchmark | F1（Baseline → MB-SR） | Prompt tokens（Baseline → MB-SR） | Avg inference latency（Baseline → MB-SR） | Latency rank |
|---|---:|---:|---:|---:|
| HotpotQA | 55.45% → 48.08% (-7.37 pp) | 754,391 → 456,704 (-39.46%) | 124.30 → 109.81 ms (-11.66%) | **#1 / 21** |
| NQ-REAR | 57.75% → 57.27% (-0.48 pp) | 843,684 → 686,310 (-18.65%) | 156.08 → 139.76 ms (-10.46%) | **#1 / 21** |
| GraphRAG-Bench Medical | 28.20% → 28.05% (-0.15 pp) | 1,580,831 → 1,232,091 (-22.06%) | 284.50 → 208.27 ms (-26.79%) | #2 / 21 |
| GraphRAG-Bench Novel | 22.96% → 22.04% (-0.92 pp) | 1,438,033 → 1,024,642 (-28.75%) | 300.50 → 260.53 ms (-13.30%) | **#1 / 21** |
| 2WikiMultihopQA-dev | 41.66% → 32.81% (-8.85 pp) | 1,001,610 → 598,241 (-40.27%) | 160.90 → 136.99 ms (-14.86%) | #2 / 21 |
| MSRS-Story | 25.56% → 25.04% (-0.52 pp) | 490,828 → 370,734 (-24.47%) | 1,656.16 → 1,612.76 ms (-2.62%) | #2 / 21 |
| LoCoMo C1--C4 | 35.07% → 33.06% (-2.01 pp) | 2,779,446 → 1,853,542 (-33.31%) | 184.99 → 142.37 ms (-23.04%) | **#1 / 21** |
| MAB-LME | 36.03% → 31.55% (-4.48 pp) | 1,376,637 → 771,856 (-43.93%) | 411.53 → 245.56 ms (-40.33%) | #2 / 21 |

这张表优先于下方按 benchmark 展开的历史展示表；后者保留额外指标、artifact 和 evidence-budget
细节，但不应用于重新计算上表变化值。

### LOCOMO（raw top-10）

| 指标 | 固定 top-10 MemoryBank | Score pruning | 变化 |
|---|---:|---:|---:|
| 平均 inference latency | 185.0 ms | 142.4 ms | **-23.0%** |
| prompt tokens | 2,779,446 | 1,853,542 | **-33.3%** |
| Raw EM | 13.96% | 12.73% | -1.23 pp |
| Raw F1 | 34.81% | 32.85% | -1.96 pp |
| Simplified EM | 15.65% | 14.35% | -1.30 pp |
| Simplified F1 | 35.07% | 33.06% | -2.01 pp |

- baseline: `memorybank__locomo__qwen25-7b-instruct__mem0-repeat__8008__seed42__top10`；
- score-pruning: `memorybank_score_pruning__locomo__qwen25-7b-instruct__artifact_save_8008_20261008`；
- LOCO artifact 已保存于
  `/raid5/zhiyangli/LLM-KnowledgeArena-Results/artifacts/memorybank_score_pruning/locomo`；
- 该 run 的 QA 质量存在约 2 个 F1 点损失，但 input token 和 answer-stage latency 显著下降。
  它表明默认 $\rho=0.85$ 能实现有效压缩，但需要在质量敏感场景进一步做 $\rho$ 敏感性分析。

LOCOMO 的 lexical raw/simplified 评测已完成。语义 embedding 指标未在该 run 上计算：评测时
semantic embedding 模型与 8008 的 vLLM 服务争抢同一 GPU 而 OOM，故不能将 baseline 报告中的
BERT-F1 / similarity 与该 run 直接并列。

### NQ-REAR（修正后 raw top-5）

NQ-REAR 的原始 MemoryBank DocQA baseline 使用固定 top-5。因此 score-pruning 的 NQ experiment
显式覆盖为 `top_k=5`、`raw_top_k=5`、`max_evidence_k=5`；selector 只允许从这五个候选中裁剪。

| 指标 | 固定 top-5 MemoryBank | Score pruning，$\rho=0.85$ | 变化 |
|---|---:|---:|---:|
| EM | 45.60% | 45.20% | -0.40 pp |
| F1 | 57.75% | 57.27% | -0.48 pp |
| ROUGE-L | 46.24% | 46.23% | -0.01 pp |
| 平均 inference latency | 156.1 ms | 139.8 ms | **-10.5%** |
| prompt tokens | 843,684 | 686,310 | **-18.7%** |

实际 evidence budget（1,000 个 query）：

```text
mean = 3.953, median = 4, P95 = 5
2 docs:  23 queries
3 docs: 114 queries
4 docs: 750 queries
5 docs: 113 queries
```

- baseline: `memorybank_docqa__nq_rear__qwen25-7b__full__8009__20260909`；
- 正确的 selector run:
  `memorybank_score_pruning_docqa__nq_rear__qwen25-7b-instruct__top5_rho85_load_8008_20261008`；
- 它用 `memory_snapshot_mode=load` 复用了 shared-corpus artifact，prepare 为 437 ms，
  1,000 题总 wall-clock 为 140.8 s；
- artifact:
  `/raid5/zhiyangli/LLM-KnowledgeArena-Results/artifacts/memorybank_score_pruning/nq_rear/nq_rear--corpus__88003b2edede236d.{json,npz}`。

此处是当前最干净的效率–质量证据：在相同 raw top-k=5 下，平均只向 answer LLM 发送 3.953 条
evidence，减少约 19% prompt token、降低约 10% answer-stage latency，而 F1 只下降 0.48 个点。

### HotpotQA（raw top-5）

HotpotQA 使用同一份 cumulative selector（`tau=0.05`、`rho=0.85`）和固定 raw top-5
候选池。完整 run 为 1,000/1,000、`n_errors=0`：

| 指标 | 固定 top-5 MemoryBank | Score pruning | 变化 |
|---|---:|---:|---:|
| EM | 43.60% | 35.90% | -7.70 pp |
| F1 | 55.45% | 48.08% | -7.37 pp |
| 平均 inference latency | 124.3 ms | 109.8 ms | **-11.7%** |
| prompt tokens | 754,391 | 456,704 | **-39.5%** |
| completion tokens | 5,710 | 6,391 | +11.9% |
| inference total time | 124.3 s | 109.8 s | **-14.5 s** |

实际 evidence budget 为 mean=2.822、median=3、P95=4（1/2/3/4/5 条证据分别为
16/463/222/281/18 个 query）。本次 artifact 为
`memorybank_score_pruning_docqa__hotpotqa__qwen25-7b-instruct__top5_rho85_load_8011_clean_20261010`。
该 run 以 `memory_snapshot_mode=load` 复用 prepare artifact（prepare=1.889 s）；artifact 保存于
`/raid5/zhiyangli/LLM-KnowledgeArena-Results/artifacts/memorybank_score_pruning/hotpotqa`。

本次 clean rerun 使用重启后无其它客户端的 8011，因此上述 latency 可用于 answer-stage 对比：
相较当前主表 7B 方法的最快记录 Mem0（118.4 ms），MB-SR 的 109.8 ms 为最低记录。

### 2WikiMultihopQA-dev（raw top-5）

运行 `memorybank_score_pruning_docqa__2wikimultihopqa-dev__qwen25-7b-instruct__top5_rho85_save_8010_20261010`
完成 1,000/1,000 个 query（0 error），并将每题的 prepare state 保存到
`artifacts/memorybank_score_pruning/2wikimultihopqa-dev/`。

| 指标 | 固定 top-5 MemoryBank | Score pruning | 变化 |
|---|---:|---:|---:|
| EM | 35.50% | 27.60% | -7.90 pp |
| F1 | 41.66% | 32.81% | -8.85 pp |
| prompt tokens | 1,001,610 | 598,241 | **-40.3%** |
| completion tokens | 7,844 | 8,240 | +5.0% |
| 平均 inference latency | 160.9 ms | 137.0 ms | **-14.9%** |

### GraphRAG-Bench（raw top-5）

两项均为 shared-corpus 1,000/1,000（0 error），并分别保存 corpus artifact 到
`artifacts/memorybank_score_pruning/graphrag_bench_{medical,novel}/`。性能保持接近固定
top-5 MemoryBank，同时 prompt 与 answer-stage latency 均下降。

| 子集 | F1（baseline → MB-SR） | ROUGE-L（baseline → MB-SR） | Prompt tokens（baseline → MB-SR） | Avg latency（baseline → MB-SR） |
|---|---:|---:|---:|---:|
| Medical | 28.20% → 28.05% | 26.83% → 26.76% | 1,580,831 → 1,232,091 (-22.1%) | 284.5 → 208.3 ms (**-26.8%**) |
| Novel | 22.96% → 22.04% | 21.29% → 20.26% | 1,438,033 → 1,024,642 (-28.7%) | 300.5 → 260.5 ms (**-13.3%**) |

对应 completion token 总量为 Medical `12,594`、Novel `18,106`（baseline 分别为
`12,544`、`18,034`）。运行 RID 分别为
`memorybank_score_pruning_docqa__graphrag_bench_medical__qwen25-7b-instruct__top5_rho85_save_8010_20261010`
与 `memorybank_score_pruning_docqa__graphrag_bench_novel__qwen25-7b-instruct__top5_rho85_save_8010_20261010`。

### MSRS-Story（raw top-5，long-form）

MSRS 使用与 baseline 相同的 `answer_max_tokens=1024`。运行
`memorybank_score_pruning_docqa__msrs_story__qwen25-7b-instruct__top5_rho85_save_8010_20261010`
完成 260/260（0 error），并保存 shared-corpus artifact。

| 指标 | 固定 top-5 MemoryBank | Score pruning | 变化 |
|---|---:|---:|---:|
| F1 | 25.56% | 25.04% | -0.52 pp |
| ROUGE-L | 15.13% | 15.04% | -0.09 pp |
| prompt tokens | 490,828 | 370,734 | **-24.5%** |
| completion tokens | 37,873 | 37,451 | -1.1% |
| 平均 inference latency | 1,656.2 ms | 1,612.8 ms | **-2.6%** |

### MAB-LME（raw top-10）

运行 `memorybank_score_pruning__mab_lme__qwen25-7b-instruct__top10_rho85_save_8010_20261010`
完成 5 个 context 的 300/300 个问题；artifact 保存到
`artifacts/memorybank_score_pruning/mab_lme/`。随后以 8010 Qwen2.5-7B-Instruct 完成
answer simplification；语义指标未计算。

| 指标 | 固定 top-10 MemoryBank | Score pruning | 变化 |
|---|---:|---:|---:|
| Raw EM / F1 | — | 18.33% / 31.79% | — |
| Simplified EM / F1 | 23.00% / 36.03% | 18.67% / 31.55% | -4.33 / -4.48 pp |
| prompt tokens | 1,376,637 | 771,856 | **-43.9%** |
| completion tokens | 1,912 | 1,381 | -27.8% |
| 平均 inference latency | 412 ms | 245.6 ms | **-40.4%** |

### 失分机制的 trace 核查：低 query-similarity 的关键证据会被裁掉

对掉点较大的 HotpotQA 与 2Wiki，逐题对齐了固定 top-5 baseline 与 MB-SR 的 prediction，
并把 MB-SR trace 中的候选索引回查至 snapshot artifact。这里的 `supporting_doc_ids` 是数据集
给出的 gold supporting title；因而“support 被裁掉”是可直接验证的事实，而非仅由答案变化推断。

| 集合（各 1,000 题） | gold support 进入 raw top-5 | 至少一个 gold support 被 MB-SR 裁掉 | MB-SR 答错且发生裁剪 | baseline 答对、MB-SR 答错且发生裁剪 |
|---|---:|---:|---:|---:|
| HotpotQA | 960 | 479 | 288 | 101 / 124 |
| 2WikiMultihopQA-dev | 979 | 395 | 255 | 81 / 134 |

最后一列尤其直接：在 HotpotQA 中，124 个从 baseline 正确变为 MB-SR 错误的样本里有 101 个
（81.5%）的 raw top-5 本来包含、但被裁去了 gold support；2Wiki 对应为 81/134（60.4%）。
这不是全部失分的因果归因（其余还可能来自原始检索、生成随机性或摘要质量），但足以佐证该
selector 的主要风险：**query 相似度并不等价于多跳问题中证据的条件必要性。**

两个可复核的具体 trace 如下；分数是 cosine similarity，权重是对 raw top-5 在
`tau=0.05` 下的 softmax，`rho=0.85` 决定保留到累计权重首次达到阈值的前缀：

- **HotpotQA `5a8ef2a75542995a26add583`**：问题问 *Seven Brief Lessons on Physics*
  的作者何时开始在法国工作，gold 为 `2000`。前两条（书本正文/摘要）的分数为
  `0.7914/0.7906`，softmax 权重已合计 `0.9889`，故只保留它们；含有“since 2000, in
  France”的 `Carlo Rovelli` 正文和摘要排第 4/3，分数仅 `0.5396/0.5727`，权重
  `0.0032/0.0063`，均被裁掉。固定 top-5 的答案为 `2000`，MB-SR 为 `2008`。
- **2Wiki `c3c94d0a0bdc11eba7f7acde48001122`**：问题问电影 *La Leona* 导演的孩子，gold
  为 `Víctor Bó`。`La Leona` 的正文与摘要排前二（`0.7892/0.7039`；累计权重 `0.9949`）
  因而被保留；关键的 `Armando Bó` 条目排第 5（`0.4602`、权重 `0.0012`）被裁掉，然而它明确
  写着 “Bó's son is the actor Víctor Bó”。固定 top-5 答 `Víctor Bó`，MB-SR 输出
  “Not provided in the context.”

这些 trace 位于
`/raid5/zhiyangli/LLM-KnowledgeArena-Results/traces/memorybank_score_pruning_docqa__{hotpotqa,2wikimultihopqa-dev}__*.jsonl`；
候选文本及 source mapping 可由同目录结构下的 snapshot artifact 复查。它们也说明温度过低时
softmax 会把两个近重复的高分条目放大，较低分但承担第二跳的实体页几乎没有机会通过 `rho=0.85`。

### 主表范围内的 answer-stage latency 排名

以下 rank 的对照集是 `latex-ustc/tables/main_result.tex` 中的 20 个既有 7B 方法（该主表
明确排除 ETC 与 ReAct）再加入 MB-SR，故分母为 21。比较的是各 benchmark 的 answer-stage
平均 inference latency，不含一次性 prepare/ingestion；主表历史结果与 MB-SR 的端口不同，
因此将其作为现有 artifact 的记录性比较，而非跨机绝对性能结论。

| Benchmark | MB-SR latency | 主表中原最快方法 | MB-SR rank（21） |
|---|---:|---|---:|
| HotpotQA | 109.8 ms | Mem0, 118.4 ms | **#1** |
| NQ-REAR | 139.8 ms | Mem0, 142.7 ms | **#1** |
| GraphRAG-Bench Medical | 208.3 ms | Mem0, 199.9 ms | #2 |
| GraphRAG-Bench Novel | 260.5 ms | Mem0, 280.0 ms | **#1** |
| 2WikiMultihopQA-dev | 137.0 ms | Mem0, 129.9 ms | #2 |
| MSRS-Story | 1,612.8 ms | Mem0, 1,254.2 ms | #2 |
| LOCOMO C1--C4 | 142.4 ms | Mem0, 158.1 ms | **#1** |
| MAB-LME | 245.6 ms | Mem0, 205 ms | #2 |

因此 MB-SR 在 8 个已跑 benchmark 中取得 4 个主表范围的最低 answer-stage latency（HotpotQA、
NQ-REAR、GraphRAG-Bench Novel、LOCOMO）；其余四项均是第二快。上述主表参照的 token/latency
行来自 `SUMMARY.md`（Document-QA）和 `MEMORY_SUMMARY.md`（conversation memory）。

> 历史备注：首次 NQ score-pruning run 错误沿用了通用方法 config 的 raw top-10，平均发送
> 6.401 条 evidence，导致其 token 和 latency 均高于固定 top-5 baseline。该 run
> `memorybank_score_pruning_docqa__nq_rear__qwen25-7b-instruct__artifact_save_8008_20261008`
> 只保留为 artifact-build / 调试记录，不能作为效率对照或主结果引用。
