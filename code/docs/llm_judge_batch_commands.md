# LLM-Judge 批量评估命令记录

本文记录当前项目的批量 LLM-judge 入口、artifact 来源、输出目录和实际运行命令。
评估均为对已有 prediction JSONL 的 post-hoc 评估，不会重新生成答案。

> **当前有效方案（2026-09-29）**：本文前面旧批次的命令和结果均已作废，
> 不能用于正式汇报。当前统一使用 8014 的 `qwen25-32b-judge` 和
> `unified_llm_score`。GraphRAG-Bench、NQ-REAR、MSRS-Story、LoCoMo 和
> MAB-LME 均排除 ETC；LoCoMo/MAB-LME 使用已经导出的 simplified prediction，
> 不重新调用简化模型。当前有效的串行队列脚本是
> `scripts/queue_post_graphrag_unified_20260929.sh`。

## 统一配置

- Judge endpoint：'http://127.0.0.1:8014/v1'
- Judge model：'qwen25-32b-judge'（本地 Qwen2.5-32B-Instruct）
- 并发数：当前串行队列使用 `'4'` 个 judge worker，避免 8014 过载
- 超时/重试：'180s' / '2'
- 空 prediction 或 generation error：计入分母，直接记为 '0'，不发送 LLM 请求
- 断点续跑：统一加 '--resume'
- 主要入口：'scripts/run_llm_judge_suite.py'
- 统一汇总：'scripts/summarize_llm_judge_suite.py'

每个 suite 的输出结构为：

~~~text
results/llm_judge/<suite>/
├── manifest.normalized.json
├── suite_summary.json
└── <benchmark>/<method>.jsonl
~~~

结果文件的层级含义如下：

- 逐样本结果：`<benchmark>/<method>.jsonl`。每行对应一个 QA 样本，保存 question、gold、prediction、judge score/label/reason、原始模型响应、usage、cache key 和错误信息。
- 方法级结果：`<benchmark>/<method>.summary.json`。保存该方法的样本数、有效 judge 数、空答案数、错误数、总分、类别分数和逐样本 JSONL 路径。
- suite 级结果：`suite_summary.json`。汇总该 suite 内所有 benchmark/method 的方法级结果，并记录 artifact manifest、judge model、endpoint 和参数。
- 规范化输入清单：`manifest.normalized.json`。记录本次实际读取的 prediction 文件，便于审计 artifact 选择。

历史 short-QA / memory suite 的具体位置（均作废，仅保留审计）是：

- HotpotQA/2Wiki（已作废，仅保留审计）：`results/llm_judge/hotpotqa_2wiki_7b/hotpotqa/` 和 `results/llm_judge/hotpotqa_2wiki_7b/twowikimultihopqa/`
- NQ-REAR：`results/llm_judge/nq_rear_7b/nq_rear/`
- MAB-LME：`results/llm_judge/mab_lme_7b/mab_lme/`
- LoCoMo：`results/llm_judge/locomo_7b/locomo/`

历史 HotpotQA/2Wiki 的统一 judge 重跑输出（作废）为：

- `results/llm_judge/hotpotqa_2wiki_unified_8013_v1/hotpotqa/`
- `results/llm_judge/hotpotqa_2wiki_unified_8013_v1/twowikimultihopqa/`

上述历史目录以及旧的 `hotpotqa_2wiki_7b` 结果都不得再作为正式 LLM-Judge 指标使用。

跨 benchmark 的汇总文件是：

~~~text
results/llm_judge/llm_judge_results.json
~~~

## 当前有效的串行批次

当前 GraphRAG-Bench Medical/Novel 使用正式 artifact index：

```text
/raid5/zhiyangli/LLM-KnowledgeArena-Results/graphrag_bench_7b_artifacts.md
```

它包含 21 个主表方法；当前命令通过 `--methods` 排除 ETC，评估其余 20 个方法，
每个 benchmark 1,000 条。输出目录为：

```text
results/llm_judge/graphrag_unified_qwen25_32b/
```

GraphRAG-Bench 完成后，以下命令会继续串行执行 NQ-REAR、MSRS-Story、LoCoMo simplified
和 MAB-LME simplified；它不会打断前面的 GraphRAG 进程：

```bash
# CURRENT_GRAPHRAG_JUDGE_PID 替换为当前 GraphRAG judge 进程的 PID
bash scripts/queue_post_graphrag_unified_20260929.sh \
  CURRENT_GRAPHRAG_JUDGE_PID
```

队列中的 artifact 和输入口径固定如下：

| 阶段 | 输入 | 样本数/方法 | 输出目录 |
| --- | --- | ---: | --- |
| NQ-REAR | `/raid5/zhiyangli/LLM-KnowledgeArena-Results/nq_rear_7b_artifacts.md` 的 `Prediction` | 1,000 | `results/llm_judge/post_graphrag_unified_qwen25_32b_20260929/nq_rear/` |
| MSRS-Story | `/raid5/zhiyangli/LLM-KnowledgeArena-Results/msrs_story_7b_artifacts.md` 的 `Prediction` | 260 | `results/llm_judge/post_graphrag_unified_qwen25_32b_20260929/msrs_story/` |
| LoCoMo | `results/llm_judge_inputs_existing_simplified_20260929/locomo/` | 1,540 | `results/llm_judge/post_graphrag_unified_qwen25_32b_20260929/simplified/locomo/` |
| MAB-LME | `results/llm_judge_inputs_existing_simplified_20260929/mab_lme/` | 300 | `results/llm_judge/post_graphrag_unified_qwen25_32b_20260929/simplified/mab_lme/` |

LoCoMo/MAB-LME 的 manifest 是：

```text
results/llm_judge/post_graphrag_unified_qwen25_32b_20260929/simplified_manifest.json
```

它包含每个 benchmark 的 20 个方法，不包含 ETC；其中 `prediction` 字段就是已有的
simplified answer，`prediction_raw` 仅作为审计保留。

所有阶段均使用：

```text
--judge-protocol unified_llm_score
--base-url http://127.0.0.1:8014/v1
--model qwen25-32b-judge
--resume
```

统一分数保留 raw 1–5，并报告归一化后的 0–1 / 0–100；方法级分数是题目平均分，
不是题目分数求和。

## Qwen3.5-27B 简化输入准备

27B LoCoMo/MAB-LME 的 LLM-J 输入沿用 7B 的 artifact 整理流程：从已生成的
`reports/<prediction-stem>.memory_eval.json` 中读取 `records[].prediction_simplified`，
按 qid 与 artifact index 选定的 prediction 对齐，然后导出独立 JSONL。导出过程不调用
简化模型；输出中的 `prediction` 是简化答案，`prediction_raw` 留作审计。LoCoMo 仅保留
C1–C4，分别验证 1,540 和 300 个 qid。

运行方式：

```bash
.venv-eval/bin/python scripts/export_existing_simplified_predictions.py \\
  --result-root /raid5/zhiyangli/LLM-KnowledgeArena-Results \\
  --out-dir results/llm_judge_inputs_qwen35_27b_simplified/memory \\
  --locomo-table results/memory_27b_artifacts.md \\
  --mab-table results/memory_27b_artifacts.md

.venv-eval/bin/python scripts/build_simplified_llm_judge_manifest.py \\
  --export-dir results/llm_judge_inputs_qwen35_27b_simplified/memory \\
  --output results/llm_judge_inputs_qwen35_27b_simplified/memory/simplified_manifest.json
```

输出位于 `results/llm_judge_inputs_qwen35_27b_simplified/memory/{locomo,mab_lme}/`，
manifest 为同目录下的 `simplified_manifest.json`。2026-10-13 核验结果：memory 的
LoCoMo 8/8、MAB-LME 8/8 方法均成功导出，分别为每方法 1,540/300 行。
替换 raw manifest 的上述两个 benchmark 后，完整 memory manifest 为
`results/memory_27b_unified_manifest.json`。启动 memory-only 批次的命令为：

```bash
./.venv/bin/python scripts/run_llm_judge_suite.py \\
  --manifest results/memory_27b_unified_manifest.json \\
  --output-dir results/llm_judge/qwen35_27b_unified_8014_memory \\
  --base-url http://127.0.0.1:8014/v1 \\
  --model qwen25-32b-judge \\
  --judge-protocol unified_llm_score \\
  --workers 4 --timeout 180 --retries 2 --max-tokens 512 --resume
```

本批次只包含 memory 方法；RAG 的简化输入齐备后再单独启动或并入后续队列。

27B RAG 原始输入清单 `results/rag_27b_artifacts.md` 中，LoCoMo 和 MAB-LME 各有 9 个方法。
这些 run 先前没有 simplified 报告，因此本批次沿用 `eval_memory_predictions.py --simplify`
和 7B 一致的 Qwen2.5-7B-Instruct 答案简化流程，在端口 8008 生成简化字段。评估环境为
`.venv-eval`；显式设置 `NLTK_DATA`，并使用 `--no-semantic` 跳过 embedding 指标。18 个
单 artifact 命令从 RAG manifest 顺序执行，实际参数模板为：

```bash
.venv-eval/bin/python -u scripts/eval_memory_predictions.py \\
  --benchmark <locomo|mab_lme> \\
  --predictions <27B-RAG-prediction.jsonl> \\
  --output-dir results/llm_judge_inputs_qwen35_27b_simplified/rag_simplification_8008 \\
  --no-semantic --simplify \\
  --simplify-base-url http://127.0.0.1:8008/v1 \\
  --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

评估报告写入上述目录的 `reports/`。随后复用 7B 整理器导出独立 LLM-J JSONL 并生成
简化 manifest：

```bash
.venv-eval/bin/python scripts/export_existing_simplified_predictions.py \\
  --result-root results/llm_judge_inputs_qwen35_27b_simplified/rag_simplification_8008 \\
  --out-dir results/llm_judge_inputs_qwen35_27b_simplified/rag \\
  --locomo-table results/rag_27b_artifacts.md \\
  --mab-table results/rag_27b_artifacts.md

.venv-eval/bin/python scripts/build_simplified_llm_judge_manifest.py \\
  --export-dir results/llm_judge_inputs_qwen35_27b_simplified/rag \\
  --output results/llm_judge_inputs_qwen35_27b_simplified/rag/simplified_manifest.json
```

导出结果为 LoCoMo 9/9、MAB-LME 9/9 方法有效；每份分别 1,540/300 行，且 qid 与原始
artifact 一一匹配。最终简化 JSONL 位于
`results/llm_judge_inputs_qwen35_27b_simplified/rag/{locomo,mab_lme}/`。替换原始 manifest
这两个 benchmark 后，完整 RAG LLM-J manifest 为 `results/rag_27b_unified_manifest.json`。
简化评估 tmux session 为 `qwen35-27b-rag-simplify-8008`，日志为
`results/llm_judge_inputs_qwen35_27b_simplified/rag_simplification_8008/run.log`。

## 历史命令（全部作废，仅供审计）

以下命令来自旧批次，不能重新执行，也不能将其结果与当前批次混用。

### MAB-LME

MAB-LME 使用 artifact index 中的 21 个主表方法，题型从 MAB source 中恢复，不能把
它当作官方 LongMemEval evaluator 运行。

~~~bash
.venv/bin/python scripts/run_llm_judge_suite.py \
  --artifact-index /raid5/zhiyangli/LLM-KnowledgeArena-Results/mab_lme_7b_artifacts.md \
  --benchmark mab_lme \
  --output-dir results/llm_judge/mab_lme_7b \
  --base-url http://127.0.0.1:8014/v1 \
  --model qwen25-32b-judge \
  --workers 8 \
  --timeout 180 \
  --retries 2 \
  --max-tokens 16 \
  --resume
~~~

### HotpotQA + 2WikiMultihopQA（统一 LLM-Judge，当前运行）

旧命令使用的是 `shortqa_semantic_match_v1`，仅作为历史结果保留。当前重跑改用统一的
`unified_llm_score`，评分为 1–5，并归一化到 0–100。两个 benchmark 共用一个 artifact
文件，通过 '--benchmark' 的逗号列表按 Markdown 二级标题拆分。

注意：启动时用户指定 8013，但实际 Qwen2.5-32B judge 监听在 8014，因此本次实际命令
使用 8014；8013 没有监听。

~~~bash
.venv/bin/python scripts/run_llm_judge_suite.py \
  --artifact-index /raid5/zhiyangli/LLM-KnowledgeArena-Results/hotpotqa_2wiki_7b_artifacts.md \
  --benchmark hotpotqa,twowikimultihopqa \
  --output-dir results/llm_judge/hotpotqa_2wiki_unified_8013_v1 \
  --base-url http://127.0.0.1:8014/v1 \
  --model qwen25-32b-judge \
  --judge-protocol unified_llm_score \
  --workers 8 \
  --timeout 180 \
  --retries 2 \
  --max-tokens 128 \
  --resume
~~~

本次任务挂在 tmux session `hotpotqa_2wiki_unified_8014`，日志为：

~~~text
results/llm_judge/hotpotqa_2wiki_unified_8013_v1/run.log
~~~

### NQ-REAR

NQ-REAR 使用同一套 short-QA judge，但单独输出，避免与 HotpotQA/2Wiki 的并行进程
竞争同一个 suite_summary.json。

~~~bash
.venv/bin/python scripts/run_llm_judge_suite.py \
  --artifact-index /raid5/zhiyangli/LLM-KnowledgeArena-Results/nq_rear_7b_artifacts.md \
  --benchmark nq_rear \
  --output-dir results/llm_judge/nq_rear_7b \
  --base-url http://127.0.0.1:8014/v1 \
  --model qwen25-32b-judge \
  --workers 8 \
  --timeout 180 \
  --retries 2 \
  --max-tokens 512 \
  --resume
~~~

### LoCoMo（当前运行）

LoCoMo 使用 `locomo_7b_artifacts.md` 中登记的 21 个主表方法，采用默认的
`locomo_refined_style_judge_v1`。配置只保留 C1–C4，因此 RAPTOR、RAT、Zep 的 1,986
行 prediction 会被过滤为 1,540 条协议样本。

~~~bash
.venv/bin/python scripts/run_llm_judge_suite.py \
  --artifact-index /raid5/zhiyangli/LLM-KnowledgeArena-Results/locomo_7b_artifacts.md \
  --benchmark locomo \
  --output-dir results/llm_judge/locomo_7b \
  --base-url http://127.0.0.1:8014/v1 \
  --model qwen25-32b-judge \
  --workers 8 \
  --timeout 180 \
  --retries 2 \
  --max-tokens 256 \
  --resume
~~~

### MSRS-Story（当前运行）

MSRS-Story 使用 artifact index 中的 21 个主表方法和官方参考风格的 relevance G-Eval。
每条 prediction 会与 4 个 reference summary 分别评估，judge 输出 1–5 的 raw score；
suite 中的 `score` 是 `(mean(raw_score_1_5) - 1) / 4`，`score_percent` 是其百分比。
当前 vLLM endpoint 支持 logprobs，因此优先使用 1–5 token 的概率加权。

~~~bash
.venv/bin/python scripts/run_llm_judge_suite.py \
  --artifact-index /raid5/zhiyangli/LLM-KnowledgeArena-Results/msrs_story_7b_artifacts.md \
  --benchmark msrs_story \
  --output-dir results/llm_judge/msrs_story_7b \
  --base-url http://127.0.0.1:8014/v1 \
  --model qwen25-32b-judge \
  --workers 8 \
  --timeout 180 \
  --retries 2 \
  --max-tokens 32 \
  --resume
~~~

MSRS-Story 当前挂在 tmux session `msrs_story_llm_judge`，日志为：

~~~text
results/llm_judge/msrs_story_7b/run.log
~~~

### GraphRAG-Bench Medical + Novel（已完成）

此前结果使用 `arag_llm_acc_v2`，即旧版 A-RAG-style pointwise binary LLM-Acc，
不是 `factuality_f1`；由于旧版 prompt 未实际传入 question，这批结果作废。修正版
协议为 `arag_llm_acc_v3`，重新评估时必须使用新输出目录，不要复用旧结果。

~~~bash
.venv/bin/python scripts/run_llm_judge_suite.py \
  --artifact-index /raid5/zhiyangli/LLM-KnowledgeArena-Results/graphrag_bench_7b_artifacts.md \
  --benchmark graphrag_bench_medical \
  --output-dir results/llm_judge/graphrag_bench_medical_7b \
  --base-url http://127.0.0.1:8015/v1 \
  --model qwen25-32b-judge \
  --judge-protocol arag_llm_acc \
  --workers 8 \
  --timeout 180 \
  --retries 2 \
  --max-tokens 16 \
  --resume
~~~

Novel 使用相同命令，将 `--benchmark` 改为
`graphrag_bench_novel`，并将输出目录改为
`results/llm_judge/graphrag_bench_novel_7b`。

旧版 HotpotQA/2Wiki 和 NQ-REAR 曾挂在 tmux session `shortqa_llm_judge`；HotpotQA/2Wiki
的当前统一协议重跑改用 `hotpotqa_2wiki_unified_8014`。

旧 session 的窗口包括：

~~~text
hotpot_2wiki
nq_rear
progress_hotpot_2wiki
progress_nq_rear
aggregate
~~~

查看实时进度：

~~~bash
tmux attach -t shortqa_llm_judge
~~~

LoCoMo 当前运行在 `locomo_llm_judge`，可用下面命令查看：

~~~bash
tmux attach -t locomo_llm_judge
~~~

LoCoMo 日志文件：

~~~text
results/llm_judge/locomo_7b/run.log
~~~

日志文件分别为：

~~~text
results/llm_judge/hotpotqa_2wiki_7b/run.log
results/llm_judge/nq_rear_7b/run.log
~~~

## 历史完成状态（作废，不作为当前批次结果）

本批次已经完成并登记：

| Suite | 方法数 | 逐样本结果行数 | INVALID/ERROR judge 行 |
| --- | ---: | ---: | ---: |
| MAB-LME | 21 | 6,300 | 0 |
| HotpotQA | 21 | 21,000 | 0 |
| 2WikiMultihopQA | 21 | 21,000 | 0 |
| NQ-REAR | 21 | 21,000 | 0 |
| LoCoMo C1–C4 | 21 | 32,340 | 0 |
| MSRS-Story | 21 | 5,460 | 0 |
| GraphRAG-Bench Medical | 21 | 21,000 | 0 |
| GraphRAG-Bench Novel | 21 | 21,000 | 0 |

LoCoMo 中有 1 条 StepSearch 和 44 条 MemGPT prediction generation error，按统一规则
作为 0 分计入分母；它们不是 judge INVALID/ERROR。

MSRS-Story 中有 43 条 StepSearch 和 21 条 MemGPT prediction generation error，按统一规则
作为 0 分计入分母；其余 21,584 次 reference-level G-Eval 均使用 logprobs 成功完成。

统一结果文件目前包含 8 个 benchmark、168 个方法结果：
results/llm_judge/llm_judge_results.json。

LoCoMo 的 EM/F1 与 refined-style LLM-judge 的方法级趋势对照如下（均为 21 个主表方法）：

| 对照指标 | Pearson | Spearman | Kendall |
| --- | ---: | ---: | ---: |
| EM vs. LLM-judge | 0.926 | 0.919 | 0.780 |
| F1 vs. LLM-judge | 0.959 | 0.957 | 0.856 |

因此 LoCoMo 的 LLM-judge 与 EM/F1 总体趋势一致，且与 F1 的一致性更强。Zep 在两种
评价中均为第一，MemoChat 均为最后；主要差异是 LLM-judge 对 DRAG、MemoryBank 的
相对排序比 lexical F1 更乐观。

## 统一汇总命令

每个 suite 完成后，将其 suite_summary.json 作为一个参数传入。命令可以重复执行，
它会按 benchmark 重建排名，不会重新请求 LLM。

以下是历史批次的汇总命令，仅用于审计；它不包含当前串行批次的新输出：

~~~bash
.venv/bin/python scripts/summarize_llm_judge_suite.py \
  --suite-summary results/llm_judge/mab_lme_7b/suite_summary.json \
  --suite-summary results/llm_judge/hotpotqa_2wiki_7b/suite_summary.json \
  --suite-summary results/llm_judge/nq_rear_7b/suite_summary.json \
  --suite-summary results/llm_judge/locomo_7b/suite_summary.json \
  --suite-summary results/llm_judge/msrs_story_7b/suite_summary.json \
  --suite-summary results/llm_judge/graphrag_bench_medical_7b/suite_summary.json \
  --suite-summary results/llm_judge/graphrag_bench_novel_7b/suite_summary.json \
  --output results/llm_judge/llm_judge_results.json
~~~

后续新增 suite 时，只需继续增加对应的
--suite-summary .../suite_summary.json；同一个 benchmark 不能在多个输入 summary 中
重复出现。

## Artifact 清单

| Benchmark | Artifact index |
| --- | --- |
| MAB-LME | /raid5/zhiyangli/LLM-KnowledgeArena-Results/mab_lme_7b_artifacts.md |
| HotpotQA / 2Wiki | /raid5/zhiyangli/LLM-KnowledgeArena-Results/hotpotqa_2wiki_7b_artifacts.md |
| NQ-REAR | /raid5/zhiyangli/LLM-KnowledgeArena-Results/nq_rear_7b_artifacts.md |
| LoCoMo | /raid5/zhiyangli/LLM-KnowledgeArena-Results/locomo_7b_artifacts.md |
| MSRS-Story | /raid5/zhiyangli/LLM-KnowledgeArena-Results/msrs_story_7b_artifacts.md |
| GraphRAG-Bench Medical / Novel | /raid5/zhiyangli/LLM-KnowledgeArena-Results/graphrag_bench_7b_artifacts.md |

nq_open 和 nq_html 当前不在这批已执行命令中。
