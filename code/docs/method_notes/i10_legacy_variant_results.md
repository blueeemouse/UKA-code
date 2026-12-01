# I10 Legacy Mem0 结果与数据集依赖分析

日期：2026-09-25

## 研究条件

本文件整理三个系统在两个 memory benchmark 上的结果：

1. 当前 V3 Mem0 baseline；
2. 官方 legacy Mem0，`infer=true`，包含 ADD/UPDATE/DELETE/NONE action；
3. 官方 legacy Mem0，`infer=false`，原始消息 ADD-only。

Legacy 两组使用同一个 `third_party/mem0-legacy` commit
`57f944e18ad8ec3186297ea2caf7ff8e47ec3ec0`。四个 legacy run 使用五路并行
prepare/answer，answer 与 memory LLM 为 Qwen2.5-7B，embedding 为本地
`all-MiniLM-L6-v2`。简化评估使用 Qwen2.5-7B `--simplify`，并关闭 semantic
metrics（`--no-semantic`）。

## Run 与报告索引

| 系统 | 数据集 | run ID | prediction |
|---|---|---|---|
| legacy baseline | LoCoMo | `i10_legacy_baseline_locomo_retry1` | `predictions/i10_legacy_baseline_locomo_retry1.jsonl` |
| legacy baseline | MAB-LME | `i10_legacy_baseline_mab_lme_retry1` | `predictions/i10_legacy_baseline_mab_lme_retry1.jsonl` |
| legacy `infer=false` | LoCoMo | `i10_legacy_variant_locomo_retry1` | `predictions/i10_legacy_variant_locomo_retry1.jsonl` |
| legacy `infer=false` | MAB-LME | `i10_legacy_variant_mab_lme_retry1` | `predictions/i10_legacy_variant_mab_lme_retry1.jsonl` |
| current V3 baseline | LoCoMo | `mem0__locomo__qwen2.5-7b-instruct__seed42__top10__20260708-1132` | existing V3 prediction |
| current V3 baseline | MAB-LME | `mem0__mab_lme__qwen2.5-7b-instruct__seed42__top10__20260728-1041` | existing V3 prediction |

逐题评估报告位于：

```text
/raid5/zhiyangli/LLM-KnowledgeArena-Results/reports/<run_id>.memory_eval.json
```

## 总体结果

以下为简化答案后的 lexical metrics：

| 数据集 | 方法 | n questions | EM | F1 | METEOR | ROUGE-L |
|---|---|---:|---:|---:|---:|---:|
| LoCoMo | current V3 Mem0 | 1540 | 0.1214 | 0.3192 | 0.2354 | 0.3230 |
| LoCoMo | legacy `infer=true` | 1540 | 0.0740 | 0.1938 | 0.1401 | 0.1982 |
| LoCoMo | legacy `infer=false` | 1540 | **0.1325** | 0.3175 | **0.2411** | 0.3193 |
| MAB-LME | current V3 Mem0 | 300 | 0.1433 | 0.2630 | 0.1745 | 0.2479 |
| MAB-LME | legacy `infer=true` | 300 | 0.1900 | **0.3576** | **0.2450** | **0.3444** |
| MAB-LME | legacy `infer=false` | 300 | **0.2000** | 0.3238 | 0.2187 | 0.3150 |

未简化 raw answer 的 EM/F1：

```text
LoCoMo:  legacy baseline 0.0688/0.1951; infer=false 0.1130/0.3174
MAB-LME: legacy baseline 0.1833/0.3642; infer=false 0.1967/0.3269
```

## 证据一：MAB-LME 的 context 确实长很多

统计本次实际送入 memory runtime 的 worker input，而不是只引用 benchmark 的
名义规模。长度使用 whitespace word count 和 raw character count 作为稳定近似：

| 数据集 | samples | sessions/sample（均值） | turns/sample（均值） | words/sample（均值） | chars/sample（均值） | QA/sample（均值） |
|---|---:|---:|---:|---:|---:|---:|
| LoCoMo | 10 | 27.2 | 588.2 | 13,377 | 73,263 | 198.6 |
| MAB-LME | 5 | 111.0 | 1,288.0 | 250,840 | 1,562,234 | 60.0 |

因此本次实际 MAB-LME 相对于 LoCoMo 约为：

```text
sessions: 4.1x
turns:     2.2x
words:    18.7x
characters: 21.3x
```

这支持“更长、多 session 的历史使 memory maintenance 更重要/更容易触发”的
结构性猜测，但长度本身不能证明 maintenance 一定带来收益。

## 证据二：legacy baseline 确实执行了大量维护 action

从各 worker 的 `history.db` 汇总得到：

| 数据集 | ADD | UPDATE | DELETE | UPDATE+DELETE / all history |
|---|---:|---:|---:|---:|
| LoCoMo legacy baseline | 2,697 | 1,031 | 61 | 28.8% |
| MAB-LME legacy baseline | 16,817 | 7,362 | 687 | 32.4% |
| LoCoMo `infer=false` | 6,244 | 0 | 0 | 0% |
| MAB-LME `infer=false` | 12,880 | 0 | 0 | 0% |

`infer=true` 的 prepare memory-LLM 调用数为 LoCoMo 8,986、MAB-LME 12,663；
`infer=false` 两者均为 0。两个 legacy baseline 的 worker 日志还各出现 135 次
`UPDATE skipped: LLM returned unknown id`，说明 action 输出和候选 memory ID
不一致的情况确实发生过。

## 证据三：MAB-LME 的子题类型并不支持“更新题一定受益”的简单结论

MAB 原始 `qa_items.metadata.question_type` 被 loader 统一映射成了
`longmemeval_s`，因此默认 report 看不到子类型。这里按照原始 qid 重新 join
question type 后，得到以下简化 F1/ROUGE-L：

| MAB question type | n | legacy baseline F1 / RL | `infer=false` F1 / RL | variant - baseline F1 |
|---|---:|---:|---:|---:|
| knowledge-update | 45 | 0.4124 / 0.3990 | **0.4395 / 0.4529** | +0.0271 |
| multi-session | 75 | 0.2915 / 0.3143 | 0.2850 / 0.2825 | -0.0065 |
| single-session-assistant | 30 | 0.3323 / 0.2991 | **0.4181 / 0.4185** | +0.0858 |
| single-session-preference | 30 | 0.2659 / 0.2423 | **0.2839 / 0.2744** | +0.0180 |
| single-session-user | 45 | **0.4301 / 0.4171** | 0.3703 / 0.3603 | -0.0598 |
| temporal-reasoning | 75 | **0.3943 / 0.3570** | 0.2435 / 0.2126 | -0.1508 |

所以 MAB-LME 总体上 legacy baseline F1 更高，主要不是因为它在
`knowledge-update` 子题上更好：该子题反而由 `infer=false` 获胜。baseline 的
总体优势主要来自 `temporal-reasoning`，并部分来自 `single-session-user`。

## 当前可支持的结论

1. **MAB-LME context 确实显著更长**，而且 legacy baseline 执行了更多 UPDATE/
   DELETE 维护；这使得 maintenance 在 MAB 上更有机会影响结果。
2. **LoCoMo 上旧 legacy action pipeline 明显有损**：raw-message ADD-only 在
   C1--C4 均不低于 baseline，整体 F1 从 0.1938 提升到 0.3175；C4 是主要贡献
   来源。
3. **不能简单表述为“LoCoMo 不适合更新、MAB-LME 适合更新”**。更准确的是：
   - LoCoMo 的旧抽取/action 维护整体损失了可回答细节；
   - MAB-LME 中 maintenance 对 temporal-reasoning 可能有帮助，但对
     knowledge-update 本身并没有帮助，反而是 raw ADD-only 更好。
4. 与 V3 的差异同样是数据集相关，但 V3 改变了 SDK、抽取和 search pipeline，
   所以不能把 V3 与 legacy 的差异单独归因于 `infer`。

## 下一步验证

最重要的控制组是同一 legacy 版本的 **extract-then-ADD-only**：保留事实抽取，
但禁用 UPDATE/DELETE/NONE。这样才能把“抽取/压缩造成的信息损失”和“维护 action
造成的信息损失”分开。随后应按 LoCoMo 类别和 MAB question type 做 paired
question-level delta，并把 retrieved memory IDs、action、被更新/删除的旧事实
和最终答案一起审计。
