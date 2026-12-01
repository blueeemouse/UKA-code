# Mem0 DocQA rerank-3 消融

`mem0_docqa_rerank` 评估对 Mem0 原始 top-5 检索结果 rerank 并筛选，是否能减少最终 answer 阶段的输入 token，同时尽量保持 Mem0 DocQA 的效果与端到端推理延迟。

## 固定方法定义

该方法继承 `Mem0DocumentQAMethod`，不修改 `third_party/mem0`，也不改变 document ingestion、FAISS index、snapshot 或 answer prompt。

```text
已有 Mem0 DocQA snapshot
  -> Mem0 dense search: candidate_top_k = 5（与 baseline 相同）
  -> BGE cross-encoder rerank
  -> rerank_top_k = 3
  -> 原有 Document-QA answer prompt / answer LLM
```

基线 `mem0_docqa` 维持 `top_k=5`。因此该消融的唯一检索结果变化是将同一批最多 5 条 dense memory 重新排序并筛至最多 3 条；不会扩大候选池，最终 context 比 baseline 至少少两条 memory。

## 实现和复用边界

- 方法：`src/ragbench/methods/memory/mem0_rerank_document_qa.py:Mem0RerankDocumentQAMethod`
- 配置：`configs/methods/mem0_docqa_rerank.yaml`
- reranker：已有 `CrossEncoderReranker`，默认模型为 `/raid5/zhiyangli/model/bge-reranker-v2-m3`。
- 现有 NQ-REAR、GraphRAG-Bench Medical、GraphRAG-Bench Novel、MSRS-Story 的 `mem0_docqa` snapshots 均可直接以 `state_mode: load` 复用。新方法的 run identity 为 `mem0_docqa_rerank`，但 `storage_method_name: mem0_docqa` 固定读取旧 FAISS collection 和 manifest；query 的 `candidate_top_k` 和 rerank 不参与 snapshot 完整性校验。
- 已完成的 NQ-REAR、GraphRAG-Bench Medical、GraphRAG-Bench Novel、MSRS-Story 复用 `/raid5/zhiyangli/LLM-KnowledgeArena-Results/mem0_snapshots/<benchmark>/qwen25-7b-instruct`，answer LLM 为 8008。MSRS-Story 因长答案任务单独设 `answer_max_tokens: 1024`，其余三个 benchmark 保持 128。
- HotpotQA 与 2WikiMultihopQA-dev 没有兼容的 7B snapshot，配置 `mem0_docqa_rerank_hotpotqa_qwen25_7b_snapshot_build_8010.yaml` 与 `mem0_docqa_rerank_twowikimultihopqa_qwen25_7b_snapshot_build_8010.yaml` 会以 `state_mode: build` 新建并保留 artifacts，分别在 `/raid5/zhiyangli/LLM-KnowledgeArena-Results/mem0_rerank_snapshots/hotpotqa/qwen25-7b-instruct` 和 `/raid5/zhiyangli/LLM-KnowledgeArena-Results/mem0_rerank_snapshots/2wikimultihopqa-dev/qwen25-7b-instruct`。两者的 answer 与 memory LLM 都固定为 Qwen2.5-7B-Instruct `http://localhost:8010/v1`。

## 计量口径

现有的正式指标不变：每题 `Trace.latency_ms` 是 search、rerank 与 answer 的总推理延迟；`Trace.token_usage.prompt_tokens` 和 `completion_tokens` 是 answer LLM 返回的实际 usage，runner 继续汇总为 `inference_prompt_tokens_total`、`inference_completion_tokens_total` 和 `inference_total_tokens`。

为解释总延迟变化，trace 的 `extra` 额外保存 `memory_search_latency_ms`、`rerank_latency_ms`、`llm_latency_ms`、候选数和最终 memory 数。reranked `retrieved_docs` 的 `score` 为 cross-encoder 分数，`metadata.dense_score` 保留 Mem0 原始分数。

运行时应将 reranker 与 answer 服务的 GPU 归属记录在 run 命令和结果说明中；同卡竞争会反映在总 latency 中，不能被当作 rerank 算法本身的固定开销。

Mem0 在此配置使用 HuggingFace `all-MiniLM-L6-v2` 本地 embedder，而非 OpenAI embedding API；load 阶段仍需要为 query 计算本地 embedding。若以 `CUDA_VISIBLE_DEVICES=4` 启动 runner，则 MiniLM 和配置为 `cuda:0` 的 reranker 都会使用物理 GPU4，无需另起 embedding API。

## 已完成结果（Qwen2.5-7B-Instruct）

下表汇总最终采用的 top-3 rerank run 的 answer 阶段指标：`Inference prompt tokens` 是发送给 answer LLM 的输入 token 总数，括号中为每题平均值；`Avg. inference latency` 是每题端到端延迟（dense search + rerank + answer），不含一次性的 snapshot 构建。

| Benchmark | Questions | EM | F1 | Avg. inference latency | Inference prompt tokens | Run ID |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| NQ-REAR | 1,000 | 18.40% | 25.19% | 168.58 ms | 198,816 (198.82/question) | `mem0_docqa_rerank_top3__nq_rear__qwen25-7b__snapshot-load__8008__20261008` |
| GraphRAG-Bench Medical | 1,000 | 0.10% | 16.35% | 256.43 ms | 188,452 (188.45/question) | `mem0_docqa_rerank_top3__graphrag_bench_medical__qwen25-7b__snapshot-load__8008__20261008` |
| GraphRAG-Bench Novel | 1,000 | 0.90% | 15.42% | 339.10 ms | 219,115 (219.12/question) | `mem0_docqa_rerank_top3__graphrag_bench_novel__qwen25-7b__snapshot-load__8008__20261008` |
| MSRS-Story | 260 | 0.00% | 20.53% | 1,217.42 ms | 47,766 (183.72/question) | `mem0_docqa_rerank_top3__msrs_story__qwen25-7b__snapshot-load__8008__20261008` |
| HotpotQA | 1,000 | 29.90% | 38.89% | 135.84 ms | 203,620 (203.62/question) | `mem0_docqa_rerank__hotpotqa__qwen2.5-7b-instruct__n1000__seed42__top3__20261009-0840` |
| 2WikiMultihopQA-dev | 1,000 | 26.60% | 31.44% | 138.05 ms | 202,397 (202.40/question) | `mem0_docqa_rerank__2wikimultihopqa-dev__qwen2.5-7b-instruct__n1000__seed42__top3__20261009-1628` |

六次运行均没有 preparation 或 inference error。NQ-REAR、两个 GraphRAG-Bench 与 MSRS-Story 复用 baseline `mem0_docqa` snapshots；HotpotQA 与 2WikiMultihopQA-dev 的可复用 rerank snapshots 路径已在上文记录。

新构建的两组相对普通 Mem0 的变化为：HotpotQA 的 EM/F1 分别为 -1.40/-1.86 pp，平均输入 token 为 -23.65%（266.68 → 203.62），平均延迟为 +17.84 ms（118.00 → 135.84 ms）；2Wiki 的 EM/F1 为 -1.60/-1.21 pp，平均输入 token 为 -23.89%（265.93 → 202.40），平均延迟为 +8.05 ms（130.00 → 138.05 ms）。因此这两组以约 24% 的 answer 输入压缩换取了小幅性能与延迟代价。

## 7B 主表方法的输入 token 对比

使用各 benchmark 的 7B 主表 artifact registry（`results/nq_rear_7b_artifacts.md`、`results/hotpotqa_2wiki_7b_artifacts.md`、`results/graphrag_bench_7b_artifacts.md` 与 `results/msrs_story_7b_artifacts.md`）所登记的 21 个主表方法进行比较。比较量为每题 answer-stage prompt token；历史 metrics 缺少聚合 token 时，按其正式 trace 中逐题 `token_usage.prompt_tokens` 求和。因此所有方法均以同一问题数归一化。

| Benchmark | Mem0 DocQA rerank-3 | 主表最低值（方法） | 结论 |
| --- | ---: | ---: | --- |
| NQ-REAR | 198.82 | 262.87 (Mem0) | 最低 |
| HotpotQA | 203.62 | 266.68 (Mem0) | 最低 |
| GraphRAG-Bench Medical | 188.45 | 246.01 (Mem0) | 最低 |
| GraphRAG-Bench Novel | 219.12 | 296.47 (Mem0) | 最低 |
| 2WikiMultihopQA-dev | 202.40 | 265.93 (Mem0) | 最低 |
| MSRS-Story | 183.72 | 249.65 (Mem0) | 最低 |

该变体在全部六个已完成的 DocQA benchmark 上均为主表 7B 方法中推理输入 token 最少者。该比较只计 answer-stage 输入 token，不包含离线 snapshot 构建或检索/重排所用的非 answer-LLM 输入。

## Baseline 对比与舍入口径

下列变化均是普通 Mem0 baseline 相对最终 top-3 rerank run 的 answer 阶段比较。为让表中前后值、变化值和变化率能逐项复算，统一采用以下顺序，**不使用隐藏的多位原始浮点数再计算变化率**：

1. F1 先四舍五入到 4 位小数，再相减并乘 100 得到百分点（pp），最后显示到 2 位 pp。
2. 平均总 latency 先四舍五入到 1 位 ms；变化值为两个已显示 latency 的差；变化率为该差值除以已显示 baseline latency，最后四舍五入到 1 位百分比。
3. 输入 token 为整数，不做额外舍入；变化值为整数差；变化率为该差值除以 baseline token，最后四舍五入到 1 位百分比。

| Benchmark | F1（baseline → rerank top-3） | Input tokens（baseline → rerank top-3） | Avg total latency（baseline → rerank top-3） |
|---|---:|---:|---:|
| NQ-REAR | 0.2471 → 0.2519 | 262,080 → 198,816 | 146.5 → 168.6 ms |
| MSRS-Story | 0.2100 → 0.2053 | 64,409 → 47,766 | 1290.3 → 1217.4 ms |
| GraphRAG-Bench Medical | 0.1511 → 0.1635 | 243,917 → 188,452 | 208.9 → 256.4 ms |
| GraphRAG-Bench Novel | 0.1555 → 0.1542 | 287,285 → 219,115 | 291.3 → 339.1 ms |
| HotpotQA | 0.4075 → 0.3889 | 266,682 → 203,620 | 118.0 → 135.8 ms |
| 2WikiMultihopQA-dev | 0.3265 → 0.3144 | 265,927 → 202,397 | 130.0 → 138.1 ms |

| Benchmark | F1 change | Input-token change | Avg total-latency change |
|---|---:|---:|---:|
| NQ-REAR | +0.48 pp | -63,264 (-24.1%) | +22.1 ms (+15.1%) |
| MSRS-Story | -0.47 pp | -16,643 (-25.8%) | -72.9 ms (-5.6%) |
| GraphRAG-Bench Medical | +1.24 pp | -55,465 (-22.7%) | +47.5 ms (+22.7%) |
| GraphRAG-Bench Novel | -0.13 pp | -68,170 (-23.7%) | +47.8 ms (+16.4%) |
| HotpotQA | -1.86 pp | -63,062 (-23.6%) | +17.8 ms (+15.1%) |
| 2WikiMultihopQA-dev | -1.21 pp | -63,530 (-23.9%) | +8.1 ms (+6.2%) |

## Direct top-3 truncation control

该对照不需要新增方法类：使用现有 `Mem0DocumentQAMethod`，把 `top_k` 设为 3，即按 Mem0 原始 dense 相似度顺序直接取前三条，不做 cross-encoder rerank。它与 rerank-3 的保留数量一致，且可复用同一批 prepare snapshots。独立的 run identity 为 `mem0_docqa_truncate`，snapshot 的 `storage_method_name` 保持 `mem0_docqa`。

六个可直接加载 snapshot 的配置：

- NQ-REAR：`configs/experiments/mem0_docqa_truncate_nq_rear_qwen25_7b_snapshot_load_8008.yaml`
- MSRS-Story：`configs/experiments/mem0_docqa_truncate_msrs_story_qwen25_7b_snapshot_load_8008.yaml`
- GraphRAG-Bench Medical：`configs/experiments/mem0_docqa_truncate_graphrag_bench_medical_qwen25_7b_snapshot_load_8008.yaml`
- GraphRAG-Bench Novel：`configs/experiments/mem0_docqa_truncate_graphrag_bench_novel_qwen25_7b_snapshot_load_8008.yaml`
- HotpotQA：`configs/experiments/mem0_docqa_truncate_hotpotqa_qwen25_7b_snapshot_load_8010.yaml`
- 2WikiMultihopQA-dev：`configs/experiments/mem0_docqa_truncate_twowikimultihopqa_qwen25_7b_snapshot_load_8010.yaml`
