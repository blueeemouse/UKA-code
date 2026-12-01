# Adaptive RAG 方法笔记

## 2026-09-17：时间戳输入的 7B controller 命令

普通方法直接使用原始 runner，一次加载完整数据集；LLM 使用 `8006`，本地 embedding 使用 GPU7：

```bash
CUDA_VISIBLE_DEVICES=7 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 .venv/bin/python -u scripts/run_adaptive_rag_locomo.py --config configs/experiments/adaptive_rag_locomo.yaml --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results --run-id adaptive_rag__locomo__qwen25-7b__ctx-ts-v1__20260917-single-gpu --llm-base-url http://127.0.0.1:8006/v1 --device cuda:0
CUDA_VISIBLE_DEVICES=7 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 .venv/bin/python -u scripts/run_adaptive_rag_longmemeval.py --config configs/experiments/adaptive_rag_mab_lme.yaml --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results --run-id adaptive_rag__mab_lme__qwen25-7b__ctx-ts-v1__20260917-single-gpu --llm-base-url http://127.0.0.1:8006/v1 --device cuda:0
```

## MAB LME（7B 正式运行）

```bash
.venv/bin/python scripts/run_adaptive_rag_longmemeval.py \
    --config configs/experiments/adaptive_rag_mab_lme.yaml
```

端口：8010，与其它快速方法串行复用。结果输出到 `/raid5/zhiyangli/LLM-KnowledgeArena-Results`，不手动指定 `run_id`。

### MAB-LME 评测

```bash
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
bash scripts/eval_memory_predictions.sh --benchmark mab_lme --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/adaptive_rag__mab_lme__qwen2.5-7b-instruct__seed42__top10__20260728-1042.jsonl --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results --simplify --simplify-base-url http://localhost:8006/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

## 来源

- 原始论文: [Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large Language Models through Question Complexity (Jeong et al., NAACL 2024)](https://arxiv.org/abs/2403.14403)
- 原始实现使用 T5 分类器判断复杂度；本实现使用 LLM 做复杂度分类（简化版）。
- 本迁移基于 main 分支 commit `975e27dd` 的实现（`src/ragbench/methods/process/adaptive_rag.py`）。

## 核心思路

对于每个 question，先用 LLM 判断其复杂度（`simple` / `moderate` / `complex`），然后路由到三种策略：

| 分类 | 策略 | 行为 |
|------|------|------|
| `simple` | No-Retrieval | 不检索，直接凭参数知识回答 |
| `moderate` | Single-step | 单次 dense 检索 → 拼接 context → 回答 |
| `complex` | Multi-step iterative | 多步检索：检索 → 提取证据 → 用证据生成新 query → 再检索 → ... |

理想情况下 LLM 能自主判断是否需要检索及程度，但本实现用固定的分类器 prompt 做一次性的路由决策。

## 实现细节

### 分类器

`CLASSIFY_SYSTEM` / `CLASSIFY_TEMPLATE` 做一次性分类判断，`_parse_classification()` 解析输出为 `ComplexityLevel` enum。

若 LLM 输出无法解析，默认 fallback 为 `MODERATE`。

### Single-step（moderate）

与 naive_rag 相同：dense retrieval → 拼接 context → answer。

### Multi-step iterative（complex）

迭代流程（`multi_step_max_steps=2`）：

1. 用原始 question 检索 → 拼接当前累计 docs → 提取证据句（`EVIDENCE_SYSTEM` / `EVIDENCE_TEMPLATE`）
2. 用证据句生成下一个检索 query（`NEXT_QUERY_SYSTEM` / `NEXT_QUERY_TEMPLATE`）
3. 用新 query 再检索 → 追加到累计 docs → 继续提取证据
4. 任一步返回 `[DONE]` 或达到 `multi_step_max_steps` 则终止
5. 用所有不重复 docs 做最终回答

### No-Retrieval（simple）

不检索，直接回答（`NO_RETRIEVAL_SYSTEM` / `NO_RETRIEVAL_TEMPLATE`）。若分类误判（如 memory question 被判为 simple），则答案缺少对话上下文，这属于方法本身的弱点。

## 参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `top_k` | 10 | 单次检索返回文档数 |
| `chunk_mode` | `"paragraph"` | 使用 loader 提供的 turn-level `context_docs` |
| `max_tokens` | 128 | 最终回答最大 token 数 |
| `temperature` | 0.0 | 最终回答温度 |
| `classify_temperature` | 0.0 | 分类器温度 |
| `multi_step_max_steps` | 2 | 多步迭代最大步数 |

## Memory Bench 迁移适配

迁移到 memory benchmark 时做了以下 prompt 适配：

| Prompt | 适配 |
|--------|------|
| `ANSWER_SYSTEM` / `ANSWER_TEMPLATE` | 替换为 memory-aware 版本（与 naive_rag / rerank_rag / subquery_rag 统一使用 `Conversation history context:`） |
| `CLASSIFY_SYSTEM` / `CLASSIFY_TEMPLATE` | `"external information"` → `"conversation history"`；`"document"` → `"conversation turn"`；强调 memory questions 更可能是 MODERATE/COMPLEX |
| `NO_RETRIEVAL_SYSTEM` / `NO_RETRIEVAL_TEMPLATE` | 不改（无 context 输入，纯参数知识回答） |
| `NEXT_QUERY_SYSTEM` / `NEXT_QUERY_TEMPLATE` | 不改（检索 query 规划，不涉及 conversation 语义） |
| `EVIDENCE_SYSTEM` / `EVIDENCE_TEMPLATE` | 不改（从检索文档提取证据，不涉及 conversation 语义） |

## 运行命令

```bash
source .venv/bin/activate

# LOCOMO
python scripts/run_adaptive_rag_locomo.py \
  --config configs/experiments/adaptive_rag_locomo.yaml

# LongMemEval sample100
python scripts/run_adaptive_rag_longmemeval.py \
  --config configs/experiments/adaptive_rag_longmemeval_sample100.yaml

# LongMemEval 全量
python scripts/run_adaptive_rag_longmemeval.py \
  --config configs/experiments/adaptive_rag_longmemeval.yaml
```

## 评估命令

运行完成后，用 `scripts/eval_memory_predictions.sh` 评估（参考 [rag_on_memory_bench.md](rag_on_memory_bench.md#评估命令)）：

```bash
# LME sample100
bash scripts/eval_memory_predictions.sh \
  --benchmark longmemeval \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/adaptive_rag__longmemeval-sample100__qwen2.5-7b-instruct__seed42__top10__20260618-1142.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --semantic-model /raid5/zhiyangli/model/Qwen3-Embedding-0.6B \
  --simplify --simplify-base-url http://localhost:8006/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# LME full
bash scripts/eval_memory_predictions.sh \
  --benchmark longmemeval \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/adaptive_rag__longmemeval__qwen2.5-7b-instruct__seed42__top10__20260618-1142.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --semantic-model /raid5/zhiyangli/model/Qwen3-Embedding-0.6B \
  --simplify --simplify-base-url http://localhost:8006/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# LOCOMO
bash scripts/eval_memory_predictions.sh \
  --benchmark locomo \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/adaptive_rag__locomo__qwen2.5-7b-instruct__seed42__top10__20260618-1147.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --semantic-model /raid5/zhiyangli/model/Qwen3-Embedding-0.6B \
  --simplify --simplify-base-url http://localhost:8006/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

## 评估结果

运行日期：2026-06-16；answer LLM：Qwen2.5-7B-Instruct @ localhost:8006；embedding：all-MiniLM-L6-v2。

| Benchmark | F1 | EM | BERT_F1 | 运行时间 |
|-----------|-----|------|---------|---------|
| LME sample100 | 0.428 | 0.300 | 0.565 | ~47s |
| LME full (500) | 0.364 | 0.236 | 0.486 | ~132s |
| LOCOMO (1540 QA) | 0.262 | 0.118 | 0.341 | ~533s |

对比 baseline：

| Benchmark | Adaptive RAG | Naive RAG | SubQuery RAG |
|-----------|-------------|-----------|--------------|
| LME sample100 | 0.428 | 0.476 | **0.508** |
| LME full (500) | 0.364 | **0.405** | 0.397 |
| LOCOMO (1540 QA) | **0.262** | 0.263 | 0.225 |

Adaptive RAG 在 LME 上表现不如 naive_rag，额外的分类开销和可能的多步迭代未带来增益（大部分问题被分为 moderate 走 single-step 路径，但加了分类器的一轮 LLM 调用提高了延迟）。在 LOCOMO 上略好于 naive_rag（+0.8pp），可能得益于 multi-step 迭代在长对话中捕获了更多上下文。但整体来看，分类器路由策略在 memory benchmark 上的相对于 naive_rag 的提升有限。

### 分类分布

| Benchmark | simple | moderate | complex |
|-----------|--------|----------|---------|
| LME sample100 | 16 (16%) | 79 (79%) | 5 (5%) |
| LME full (500) | 70 (14%) | 402 (80%) | 28 (6%) |
| LOCOMO (1540 QA) | 2 (0.1%) | 1943 (98%) | 41 (2%) |

关键发现：LME 上 14-16% 的问题被误判为 `simple`（完全不检索），直接损害了性能——这说明 classifier prompt 虽然已做 conversation history 适配，但仍有相当比例的问题被误判为不需要上下文。LOCOMO 上几乎全部判 moderate，multi-step 迭代极少触发。

## 14B 实验

Qwen2.5-14B-Instruct, FP16, TP=2, port 8008。

```bash
.venv/bin/python scripts/run_adaptive_rag_locomo.py --config configs/experiments/adaptive_rag_locomo_14b.yaml
.venv/bin/python scripts/run_adaptive_rag_longmemeval.py --config configs/experiments/adaptive_rag_longmemeval_14b.yaml
.venv/bin/python scripts/run_adaptive_rag_longmemeval.py --config configs/experiments/adaptive_rag_longmemeval_sample100_14b.yaml
```

> simplify 评估统一用 7B (`--simplify-base-url http://localhost:8006/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct`)。
> 完整串行脚本见 `run_14b_experiments.sh`。

### 评估命令

```bash
bash scripts/eval_memory_predictions.sh \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/adaptive_rag__locomo__qwen2.5-14b-instruct__seed42__top10__20260621-0558.jsonl \
    --benchmark locomo \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8008/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# LME full
bash scripts/eval_memory_predictions.sh \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/adaptive_rag__longmemeval__qwen2.5-14b-instruct__seed42__top10__20260621-0606.jsonl \
    --benchmark longmemeval \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8008/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# LME sample100
bash scripts/eval_memory_predictions.sh \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/adaptive_rag__longmemeval-sample100__qwen2.5-14b-instruct__seed42__top10__20260621-0614.jsonl \
    --benchmark longmemeval \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8008/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

## Llama 3 70B-Instruct LOCOMO（正式运行）

```bash
CUDA_VISIBLE_DEVICES='' PYTHONUNBUFFERED=1 .venv/bin/python scripts/run_adaptive_rag_locomo.py --config configs/experiments/adaptive_rag_locomo_llama3_70b_instruct.yaml
```

## Llama 3 70B-Instruct MAB LME（正式运行）

```bash
CUDA_VISIBLE_DEVICES='' PYTHONUNBUFFERED=1 .venv/bin/python scripts/run_adaptive_rag_longmemeval.py --config configs/experiments/adaptive_rag_mab_lme_llama3_70b_instruct.yaml
```
## Llama 3 70B-Instruct 结果评估

对任一 70B LOCOMO 或 MAB-LME run，填写实际的 `RID` 与 `BENCHMARK`（`locomo` 或 `mab_lme`）后运行：

```bash
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; RID=<run_id>; BENCHMARK=<locomo|mab_lme>; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' bash scripts/eval_memory_predictions.sh --benchmark "$BENCHMARK" --predictions "$R/predictions/$RID.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8009/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

### 2026-08-10：已选 70B run 的 simplified 重评估

LoCoMo（C1--C4）RID：`adaptive_rag__locomo__meta-llama-3-70b-instruct__seed42__top10__20260730-1544`；MAB-LME RID：`adaptive_rag__mab_lme__meta-llama-3-70b-instruct__seed42__top10__20260801-1944`。用 8009 Qwen2.5-7B-Instruct 的 `--simplify` 重新评估；仅 LoCoMo 加 `--categories 1,2,3,4`。

## 2026-08-14：Qwen2.5-14B 刷新（MAB-LME + LoCoMo）

answer LLM 为 Qwen2.5-14B-Instruct @ `8007`；本地 embedding 固定 GPU 0；LoCoMo 仅 C1--C4。

```bash
CUDA_VISIBLE_DEVICES=0 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 .venv/bin/python scripts/run_adaptive_rag_longmemeval.py --config configs/experiments/adaptive_rag_mab_lme_14b.yaml --device cuda:0
CUDA_VISIBLE_DEVICES=0 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 .venv/bin/python scripts/run_adaptive_rag_locomo.py --config configs/experiments/adaptive_rag_locomo_14b.yaml --device cuda:0
```

正式 RID：MAB-LME `adaptive_rag__mab_lme__qwen2.5-14b-instruct__seed42__top10__20260814-0714`；LoCoMo `adaptive_rag__locomo__qwen2.5-14b-instruct__seed42__top10__20260814-0717`。

```bash
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 bash scripts/eval_memory_predictions.sh --benchmark mab_lme --predictions "$R/predictions/adaptive_rag__mab_lme__qwen2.5-14b-instruct__seed42__top10__20260814-0714.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8009/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 bash scripts/eval_memory_predictions.sh --benchmark locomo --predictions "$R/predictions/adaptive_rag__locomo__qwen2.5-14b-instruct__seed42__top10__20260814-0717.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8009/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```
