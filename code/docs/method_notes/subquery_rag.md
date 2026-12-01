# SubQuery RAG 方法笔记

## 2026-09-17：时间戳输入的 7B controller 命令

普通方法直接使用原始 runner，一次加载完整数据集；LLM 使用 `8006`，本地 embedding 使用 GPU7：

```bash
CUDA_VISIBLE_DEVICES=7 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 .venv/bin/python -u scripts/run_subquery_rag_locomo.py --config configs/experiments/subquery_rag_locomo.yaml --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results --run-id subquery_rag__locomo__qwen25-7b__ctx-ts-v1__20260917-single-gpu --llm-base-url http://127.0.0.1:8006/v1 --device cuda:0
CUDA_VISIBLE_DEVICES=7 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 .venv/bin/python -u scripts/run_subquery_rag_longmemeval.py --config configs/experiments/subquery_rag_mab_lme.yaml --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results --run-id subquery_rag__mab_lme__qwen25-7b__ctx-ts-v1__20260917-single-gpu --llm-base-url http://127.0.0.1:8006/v1 --device cuda:0
```

## MAB LME（7B 正式运行）

```bash
.venv/bin/python scripts/run_subquery_rag_longmemeval.py \
    --config configs/experiments/subquery_rag_mab_lme.yaml
```

端口：8010，与其它快速方法串行复用。结果输出到 `/raid5/zhiyangli/LLM-KnowledgeArena-Results`，不手动指定 `run_id`。

### MAB-LME 评测

```bash
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
bash scripts/eval_memory_predictions.sh --benchmark mab_lme --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/subquery_rag__mab_lme__qwen2.5-7b-instruct__seed42__top10__20260728-1046.jsonl --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results --simplify --simplify-base-url http://localhost:8006/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

## 来源

基于 main 分支 commit `975e27dd` 的实现（`src/ragbench/methods/process/subquery_rag.py`）。

## 核心思路

将问题分解为子问题 → 每个子问题独立检索 → 合并去重 → 生成回答：

1. **分解阶段**：LLM 将原始 question 分解为 2-4 个子问题（`DECOMPOSE_SYSTEM` / `DECOMPOSE_TEMPLATE`，temperature=0.0）。若分解失败则回退为 `[original_question]`。
2. **检索阶段**：每个子问题用 dense retriever 检索 `top_k=10` 个文档。
3. **合并阶段**：按 `doc_id` 去重（同一文档被多个子查询命中时保留最高 dense score），按 score 降序排序后取 `rerank_top_k=10` 个作为最终上下文。
4. **回答阶段**：使用 memory-aware prompt 生成最终答案。

## 参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `top_k` | 10 | 每个子问题的检索数 |
| `rerank_top_k` | 10 | 合并去重后的最终 top-k |
| `chunk_mode` | `"paragraph"` | 使用 loader 提供的 turn-level `context_docs` |
| `max_tokens` | 128 | 最终回答最大 token 数 |
| `temperature` | 0.0 | 最终回答温度 |
| `decompose_temperature` | 0.0 | 分解 LLM 温度 |

### `rerank_top_k` ≠ 真正的 rerank

SubQuery RAG 的 `rerank_top_k` 并**不是** cross-encoder 重排序。它只是一个参数名借用（来自 main 原始代码），实际做的是：把所有子查询的结果拼在一起 → `doc_id` 去重（保留最高 score）→ 按 dense retrieval score 排序 → 截取 top-k。整个过程没有引入额外的 reranker 模型，因此 YAML 中不需要 `reranker` section。

### `top_k=10` per sub-query 的理由

`top_k=10`（而非 main 原始的 `top_k=5`）是为了应对分解失败场景：当 LLM 无法将问题分解为子问题时会回退为单个原始查询 → 单一查询检索 10 篇文档 → 最终上下文仍有 10 篇，与 naive_rag 的 `top_k=10` 对齐。正常分解场景下（3 个子查询），3×10=30 篇候选 → 去重后取 top 10，候选池充足。

## Memory Bench 迁移适配

- 回答 prompt 替换为 memory-aware 版本（与 naive_rag / rerank_rag / adaptive_rag 统一使用 `Conversation history context:`）
- 分解 prompt（`DECOMPOSE_SYSTEM` / `DECOMPOSE_TEMPLATE`）照搬不做修改（纯逻辑分解，不涉及 context 语义）

## 运行命令

```bash
source .venv/bin/activate

# LOCOMO
python scripts/run_subquery_rag_locomo.py \
  --config configs/experiments/subquery_rag_locomo.yaml

# LongMemEval sample100
python scripts/run_subquery_rag_longmemeval.py \
  --config configs/experiments/subquery_rag_longmemeval_sample100.yaml

# LongMemEval 全量
python scripts/run_subquery_rag_longmemeval.py \
  --config configs/experiments/subquery_rag_longmemeval.yaml
```

## 评估命令

```bash
# LME sample100 (run_id: ...20260615-1218)
bash scripts/eval_memory_predictions.sh \
  --benchmark longmemeval \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/subquery_rag__longmemeval-sample100__qwen2.5-7b-instruct__seed42__top10__20260618-1118.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --semantic-model /raid5/zhiyangli/model/Qwen3-Embedding-0.6B \
  --simplify --simplify-base-url http://localhost:8006/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# LME full (run_id: ...20260615-1219)
bash scripts/eval_memory_predictions.sh \
  --benchmark longmemeval \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/subquery_rag__longmemeval__qwen2.5-7b-instruct__seed42__top10__20260618-1119.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --semantic-model /raid5/zhiyangli/model/Qwen3-Embedding-0.6B \
  --simplify --simplify-base-url http://localhost:8006/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# LOCOMO (run_id: ...20260615-1219)
bash scripts/eval_memory_predictions.sh \
  --benchmark locomo \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/subquery_rag__locomo__qwen2.5-7b-instruct__seed42__top10__20260618-1127.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --semantic-model /raid5/zhiyangli/model/Qwen3-Embedding-0.6B \
  --simplify --simplify-base-url http://localhost:8006/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

## 评估结果

运行日期：2026-06-15；answer LLM：Qwen2.5-7B-Instruct @ localhost:8006。

| Benchmark | F1 (simplified) | EM | BERT_F1 |
|-----------|----|------|---------|
| LME sample100 | 0.501 | 0.380 | 0.647 |
| LME full (500) | 0.390 | 0.248 | 0.514 |
| LOCOMO (1540 QA) | 0.217 | 0.107 | 0.307 |

与 Naive RAG 对比：

| Benchmark | SubQuery RAG | Naive RAG | Δ |
|-----------|-------------|----------|-----|
| LME sample100 | 0.501 | 0.476 | +2.5pp |
| LME full (500) | 0.390 | 0.405 | -2.1pp |
| LOCOMO (1540 QA) | 0.217 | 0.263 | -4.5pp |

子问题分解在采样小样本上有正向效果，但全量上分解失败或引入冗余噪声损害性能，尤其在 LOCOMO 多轮对话场景（分解出的子问题可能脱离对话上下文，并行检索不如 iterative refinement 精准）。

## 14B 实验

Qwen2.5-14B-Instruct, FP16, TP=2, port 8008。

```bash
.venv/bin/python scripts/run_subquery_rag_locomo.py --config configs/experiments/subquery_rag_locomo_14b.yaml
.venv/bin/python scripts/run_subquery_rag_longmemeval.py --config configs/experiments/subquery_rag_longmemeval_14b.yaml
.venv/bin/python scripts/run_subquery_rag_longmemeval.py --config configs/experiments/subquery_rag_longmemeval_sample100_14b.yaml
```

> simplify 评估统一用 7B (`--simplify-base-url http://localhost:8006/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct`)。
> 完整串行脚本见 `run_14b_experiments.sh`。

### 评估命令

```bash
bash scripts/eval_memory_predictions.sh \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/subquery_rag__locomo__qwen2.5-14b-instruct__seed42__top10__20260621-0531.jsonl \
    --benchmark locomo \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8008/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# LME full
bash scripts/eval_memory_predictions.sh \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/subquery_rag__longmemeval__qwen2.5-14b-instruct__seed42__top10__20260621-0546.jsonl \
    --benchmark longmemeval \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8008/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# LME sample100
bash scripts/eval_memory_predictions.sh \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/subquery_rag__longmemeval-sample100__qwen2.5-14b-instruct__seed42__top10__20260621-0556.jsonl \
    --benchmark longmemeval \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8008/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

## Llama 3 70B-Instruct LOCOMO（正式运行）

```bash
CUDA_VISIBLE_DEVICES='' PYTHONUNBUFFERED=1 .venv/bin/python scripts/run_subquery_rag_locomo.py --config configs/experiments/subquery_rag_locomo_llama3_70b_instruct.yaml
```

## Llama 3 70B-Instruct MAB LME（正式运行）

```bash
CUDA_VISIBLE_DEVICES='' PYTHONUNBUFFERED=1 .venv/bin/python scripts/run_subquery_rag_longmemeval.py --config configs/experiments/subquery_rag_mab_lme_llama3_70b_instruct.yaml
```
## Llama 3 70B-Instruct 结果评估

对任一 70B LOCOMO 或 MAB-LME run，填写实际的 `RID` 与 `BENCHMARK`（`locomo` 或 `mab_lme`）后运行：

```bash
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; RID=<run_id>; BENCHMARK=<locomo|mab_lme>; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' bash scripts/eval_memory_predictions.sh --benchmark "$BENCHMARK" --predictions "$R/predictions/$RID.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8009/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

### 2026-08-10：已选 70B run 的 simplified 重评估

LoCoMo（C1--C4）RID：`subquery_rag__locomo__meta-llama-3-70b-instruct__seed42__top10__20260730-1601`；MAB-LME RID：`subquery_rag__mab_lme__meta-llama-3-70b-instruct__seed42__top10__20260801-1933`。用 8009 Qwen2.5-7B-Instruct 的 `--simplify` 重新评估；仅 LoCoMo 加 `--categories 1,2,3,4`。

## 2026-08-14：Qwen2.5-14B 刷新（MAB-LME + LoCoMo）

answer LLM 为 Qwen2.5-14B-Instruct @ `8007`；本地 embedding 固定 GPU 0；LoCoMo 仅 C1--C4。

```bash
CUDA_VISIBLE_DEVICES=0 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 .venv/bin/python scripts/run_subquery_rag_longmemeval.py --config configs/experiments/subquery_rag_mab_lme_14b.yaml --device cuda:0
CUDA_VISIBLE_DEVICES=0 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 .venv/bin/python scripts/run_subquery_rag_locomo.py --config configs/experiments/subquery_rag_locomo_14b.yaml --device cuda:0
```

正式 RID：MAB-LME `subquery_rag__mab_lme__qwen2.5-14b-instruct__seed42__top10__20260814-0726`；LoCoMo `subquery_rag__locomo__qwen2.5-14b-instruct__seed42__top10__20260814-0730`。

```bash
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 bash scripts/eval_memory_predictions.sh --benchmark mab_lme --predictions "$R/predictions/subquery_rag__mab_lme__qwen2.5-14b-instruct__seed42__top10__20260814-0726.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8009/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 bash scripts/eval_memory_predictions.sh --benchmark locomo --predictions "$R/predictions/subquery_rag__locomo__qwen2.5-14b-instruct__seed42__top10__20260814-0730.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8009/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```
