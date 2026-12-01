# LoCoMo Mem0 per-speaker rerank-6

`mem0_rerank` is the conversation-memory counterpart of the DocQA rerank ablation. It preserves the ordinary Mem0 ingestion and retrieval candidate set, then reranks each speaker independently.

```text
speaker A: Mem0 dense top-10 -> BGE rerank -> top-6
speaker B: Mem0 dense top-10 -> BGE rerank -> top-6
answer context: at most 20 memories -> at most 12 memories
```

The reranker is `/raid5/zhiyangli/model/bge-reranker-v2-m3`, shared with Rerank RAG and the Mem0 DocQA ablation. Each candidate pair includes the speaker and timestamp text exposed to the answer prompt. Independent selection preserves evidence from both conversation participants.

The LoCoMo build experiment uses `state_mode: build` and writes one Mem0 FAISS/history/source-map snapshot per conversation beneath `/raid5/zhiyangli/LLM-KnowledgeArena-Results/mem0_rerank_snapshots/locomo/qwen25-7b-instruct`. The MAB-LME build configuration `mem0_rerank_mab_lme_qwen25_7b_snapshot_build_8010.yaml` follows the same policy and saves one snapshot per context beneath `/raid5/zhiyangli/LLM-KnowledgeArena-Results/mem0_rerank_snapshots/mab_lme/qwen25-7b-instruct`. Later answer-only experiments can set `state_mode: load` with the same directory and configuration.

The completed LoCoMo run used Qwen2.5-7B-Instruct at 8008; the MAB-LME run uses the same model at `http://localhost:8010/v1`. With `CUDA_VISIBLE_DEVICES=4`, both the local MiniLM query embedder and `reranker_device: cuda:0` resolve to physical GPU4. Trace retains total latency and answer LLM token usage, and adds per-speaker candidate/final counts plus rerank latency.

## Direct truncation control

No new method class is needed for the control. The RSR conversation rerank run searches each speaker's dense top-10 and retains six after reranking. Its direct-truncation counterpart uses the existing `Mem0MemoryMethod` with `top_k: 6`; dense search returns the same six highest-similarity items in their original order. It uses `method_name: mem0_rerank_truncate` for separate run artifacts and `storage_method_name: mem0_rerank` to load the existing snapshots.

Ready-to-run configs are `configs/experiments/mem0_rerank_truncate_locomo_qwen25_7b_snapshot_load_8008.yaml` and `configs/experiments/mem0_rerank_truncate_mab_lme_qwen25_7b_snapshot_load_8010.yaml`. They reuse `/raid5/zhiyangli/LLM-KnowledgeArena-Results/mem0_rerank_snapshots/locomo/qwen25-7b-instruct` and `/raid5/zhiyangli/LLM-KnowledgeArena-Results/mem0_rerank_snapshots/mab_lme/qwen25-7b-instruct`, respectively. The prepare stage is not repeated.

## 已完成结果（Qwen2.5-7B-Instruct）

LoCoMo 与 MAB-LME 的 EM/F1 均采用简化评估（lexical normalization、关闭 semantic matching）作为主指标。`Inference prompt tokens` 是发送给 answer LLM 的输入 token 总数，括号中为每题平均值；`Avg. inference latency` 是每题端到端延迟（retrieval + rerank + answer），不含离线 snapshot 构建。

| Benchmark | Questions | EM | F1 | Avg. inference latency | Inference prompt tokens | Run ID |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| LoCoMo | 1,540 | 13.18% | 33.20% | 171.55 ms | 1,049,979 (681.80/question) | `mem0_rerank__locomo__qwen25-7b__snapshot-build__8008__20261008` |
| MAB-LME | 300 | 15.67% | 25.99% | 222.21 ms | 264,497 (881.66/question) | `mem0_rerank__mab_lme__qwen2.5-7b-instruct__seed42__top10__20261009-2228` |

LoCoMo 的质量指标来自简化评估；该 run 的未简化 lexical EM/F1 为 12.53% / 33.38%。五个 MAB-LME context 都已成功准备；供交叉核对，其未简化的 runner 指标为 15.00% EM、26.34% F1。MAB-LME artifact 位于 `/raid5/zhiyangli/LLM-KnowledgeArena-Results/mem0_rerank_snapshots/mab_lme/qwen25-7b-instruct`。

MAB-LME 相对普通 Mem0（14.33% / 26.30%、1,282.58 input token/题、205.00 ms）的变化为：EM **+1.34 pp**、F1 **-0.31 pp**、平均输入 token **-31.26%**（1,282.58 → 881.66）、平均延迟 **+17.21 ms**（205.00 → 222.21 ms）。简化评估报告为 `/raid5/zhiyangli/LLM-KnowledgeArena-Results/reports/mem0_rerank__mab_lme__qwen2.5-7b-instruct__seed42__top10__20261009-2228.memory_eval.json`。

## 7B 主表方法的输入 token 对比

使用 `results/locomo_7b_artifacts.md` 与 `results/mab_lme_7b_artifacts.md` 中登记的 21 个 7B 主表方法比较每题 answer-stage prompt token。历史 metrics 未汇总 token 的方法，按其正式 trace 的逐题 `token_usage.prompt_tokens` 汇总后再除以题数。

| Benchmark | Mem0 per-speaker rerank-6 | 主表最低值（方法） | 结论 |
| --- | ---: | ---: | --- |
| LoCoMo | 681.80 | 689.38 (Mem0_g) | 最低 |
| MAB-LME | 881.66 | 815.24 (Mem0_g) | 非最低；高 66.42/题（8.1%） |

该变体在 LoCoMo 为主表 7B 方法中的最低输入 token，但 MAB-LME 的最低主表方法是 Mem0_g；合并八个已完成 benchmark 后，Mem0 rerank 在 7/8 个 benchmark 最低。该比较只计 answer-stage 输入 token，不包含 snapshot 构建或 retrieval/rerank 的额外计算开销。

## Baseline 对比与舍入口径

下列变化均是普通 Mem0 baseline 相对 rerank run 的 answer 阶段比较。为让表中前后值、变化值和变化率能直接复算，使用与 DocQA rerank 相同的展示规则：F1 先四舍五入到 4 位小数，再计算 pp 并显示到 2 位；latency 先四舍五入到 1 位 ms，再由这些已显示值计算差值和变化率，变化率显示到 1 位；input token 为整数，变化率由整数 token 计算并显示到 1 位。换言之，变化率不会从未展示的高精度 latency 或 F1 数值计算。

| Benchmark | F1（baseline → rerank） | Input tokens（baseline → rerank） | Avg total latency（baseline → rerank） |
|---|---:|---:|---:|
| LoCoMo C1–C4 | 0.3192 → 0.3320 | 1,507,069 → 1,049,979 | 158.1 → 171.6 ms |
| MAB-LME | 0.2630 → 0.2599 | 384,775 → 264,497 | 205.0 → 222.2 ms |

| Benchmark | F1 change | Input-token change | Avg total-latency change |
|---|---:|---:|---:|
| LoCoMo C1–C4 | +1.28 pp | -457,090 (-30.3%) | +13.5 ms (+8.5%) |
| MAB-LME | -0.31 pp | -120,278 (-31.3%) | +17.2 ms (+8.4%) |
