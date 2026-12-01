# RAT

## 2026-09-17：时间戳输入的 7B controller 命令

普通方法直接使用原始 runner，一次加载完整数据集；LLM 使用 `8006`，本地 embedding 使用 GPU7：

```bash
CUDA_VISIBLE_DEVICES=7 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 .venv/bin/python -u scripts/run_rat_locomo.py --config configs/experiments/rat_locomo.yaml --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results --run-id rat__locomo__qwen25-7b__ctx-ts-v1__20260917-single-gpu --llm-base-url http://127.0.0.1:8006/v1 --device cuda:0
CUDA_VISIBLE_DEVICES=7 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 .venv/bin/python -u scripts/run_rat_longmemeval.py --config configs/experiments/rat_mab_lme.yaml --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results --run-id rat__mab_lme__qwen25-7b__ctx-ts-v1__20260917-single-gpu --llm-base-url http://127.0.0.1:8006/v1 --device cuda:0
```

## MAB LME（7B 正式运行）

```bash
.venv/bin/python scripts/run_rat_longmemeval.py \
    --config configs/experiments/rat_mab_lme.yaml
```

端口：8010，与其它快速方法串行复用。结果输出到 `/raid5/zhiyangli/LLM-KnowledgeArena-Results`，不手动指定 `run_id`。

### MAB-LME 评测

```bash
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
bash scripts/eval_memory_predictions.sh --benchmark mab_lme --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/rat__mab_lme__qwen2.5-7b-instruct__seed42__top10__20260728-1058.jsonl --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results --simplify --simplify-base-url http://localhost:8009/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

RAT (Retrieval-Augmented Thoughts) is a process-style RAG method that drafts
an answer, generates a retrieval query for each accumulated thought, retrieves
local evidence, revises the draft, and produces a final answer.

## Source and Memory-Benchmark Adaptation

The implementation is migrated from the RAT implementation in the main
worktree:

```text
/home/lhz/code/LLM-KnowledgeArena-main/src/ragbench/methods/process/rat.py
```

The migration keeps RAT's internal control-flow parameters while aligning
retrieval parameters with the memory benchmark conventions.

## Parameter Conventions

| Parameter | Default | Description |
|---|---:|---|
| `top_k` | 10 | Documents retrieved per RAT step; aligned with memory methods |
| `chunk_mode` | `paragraph` | Use the loader-provided documents directly |
| `max_steps` | 4 | Maximum draft/retrieval/revision steps |
| `draft_tokens` | 384 | Maximum tokens for the initial draft |
| `query_tokens` | 64 | Maximum tokens for each generated retrieval query |
| `revise_tokens` | 512 | Maximum tokens for each draft revision |
| `answer_max_tokens` | 128 | Maximum tokens for the final answer |
| `final_answer_input_budget_tokens` | `null` | Optional maximum for the complete final chat input after applying the answer model's chat template; `null` preserves historical behavior |
| `temperature` | 0.0 | Temperature for query, revision, and final-answer calls |
| `draft_temperature` | 0.2 | Temperature for the initial draft |

The configuration is defined in `configs/methods/rat.yaml`. `answer_max_tokens`
uses the memory benchmark naming convention because it controls the final
answer generation. RAT-internal parameters retain the names used by the main
worktree implementation.

## Chunk Metadata

The main implementation only creates additional chunk metadata in
`sentence` mode:

```text
parent_doc_id: original document ID
sent_id: sentence index within the original document
```

In the default `paragraph` mode, the original `Document` objects are reused,
so their original `doc_id` and metadata are retained without extra handling.
The current memory configuration intentionally uses `paragraph` mode and does
not add a separate `source_ids` field.

If sentence mode is enabled in the future, its metadata behavior should be
reviewed separately because the upstream implementation reconstructs sentence
documents with only `parent_doc_id` and `sent_id`.

## Run Commands

7B 使用 port 8005 (`vllm2:0`)，14B 使用 port 8009 (`vllm:0`)。

```bash
# LOCOMO 7B
.venv/bin/python scripts/run_rat_locomo.py \
  --config configs/experiments/rat_locomo.yaml

# LOCOMO 14B
.venv/bin/python scripts/run_rat_locomo.py \
  --config configs/experiments/rat_locomo_14b.yaml

# LongMemEval 7B
.venv/bin/python scripts/run_rat_longmemeval.py \
  --config configs/experiments/rat_longmemeval.yaml

# LongMemEval 14B
.venv/bin/python scripts/run_rat_longmemeval.py \
  --config configs/experiments/rat_longmemeval_14b.yaml
```

## Evaluation Commands

Simplify 统一使用 7B (`http://localhost:8005/v1`)。评估前先设置 offline 环境变量避免 sentence-transformers 访问网络。

```bash
# LOCOMO 7B
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 && bash scripts/eval_memory_predictions.sh \
    --benchmark locomo \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/rat__locomo__qwen2.5-7b-instruct__seed42__top10__20260723-1320.jsonl \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8005/v1 \
    --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# LOCOMO 14B
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 && bash scripts/eval_memory_predictions.sh \
    --benchmark locomo \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/rat__locomo__qwen2.5-14b-instruct__seed42__top10__20260723-1320.jsonl \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8005/v1 \
    --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# LongMemEval 7B
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 && bash scripts/eval_memory_predictions.sh \
    --benchmark longmemeval \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/rat__longmemeval__qwen2.5-7b-instruct__seed42__top10__20260724-0627.jsonl \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8005/v1 \
    --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# LongMemEval 14B
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 && bash scripts/eval_memory_predictions.sh \
    --benchmark longmemeval \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/rat__longmemeval__qwen2.5-14b-instruct__seed42__top10__20260724-0627.jsonl \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8005/v1 \
    --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

## Results (2026-07-23 / 2026-07-24)

### LOCOMO

| Model | F1 | EM | BERT_F1 | Similarity |
|---|---:|---:|---:|---:|
| Qwen2.5-7B-Instruct | 0.294 | 0.131 | 0.354 | 0.673 |
| Qwen2.5-14B-Instruct | 0.299 | 0.131 | 0.336 | 0.660 |

### LongMemEval

| Model | F1 | EM | BERT_F1 | Similarity |
|---|---:|---:|---:|---:|
| Qwen2.5-7B-Instruct | 0.426 | 0.278 | 0.511 | 0.748 |
| Qwen2.5-14B-Instruct | 0.436 | 0.274 | 0.499 | 0.734 |

## Llama 3 70B-Instruct LOCOMO（正式重跑）

与 MAB-LME 一样，最终 answer 启用 `final_answer_input_budget_tokens=7500`；这次重跑使两套
70B RAT 结果使用同一份输入预算实现。

```bash
PYTHONUNBUFFERED=1 .venv/bin/python scripts/run_rat_locomo.py --config configs/experiments/rat_locomo_llama3_70b_instruct.yaml --device cpu
```

## Llama 3 70B-Instruct MAB LME（正式运行）

Llama-3-70B-Instruct 的 context window 为 8192。本配置仅对 final answer 启用
`final_answer_input_budget_tokens=7500`：每个 RAT step 仍检索 `top_k=10`、最多执行 4 step，
但最终将最多 40 篇候选证据按检索顺序裁剪到完整 chat request 的输入预算内，为 128-token 输出
及服务余量留出空间。trace 保留完整 `retrieved_docs`，并在 `extra` 中记录实际送入的 document ranks/ids、
partial document、丢弃 ranks 和 request token 数；其他配置默认 `null`，不改变既有实验行为。

```bash
PYTHONUNBUFFERED=1 .venv/bin/python scripts/run_rat_longmemeval.py --config configs/experiments/rat_mab_lme_llama3_70b_instruct.yaml --device cpu
```

两套 benchmark 需使用同一份输入预算实现时，按 MAB-LME 后 LoCoMo 串行运行：

```bash
cd /home/lhz/code/LLM-KnowledgeArena && export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 && .venv/bin/python scripts/run_rat_longmemeval.py --config configs/experiments/rat_mab_lme_llama3_70b_instruct.yaml --device cpu && .venv/bin/python scripts/run_rat_locomo.py --config configs/experiments/rat_locomo_llama3_70b_instruct.yaml --device cpu
```

### 70B MAB-LME 输入超窗诊断与修复（2026-08-12）

旧 run `rat__mab_lme__meta-llama-3-70b-instruct__seed42__top10__20260801-2020`
生成了 300 条预测，但其中 23 条为空；对应记录均为
`RetryError(... raised BadRequestError)`。失败分散在五个 context，说明不是某一个
conversation 文件损坏。

最小复现以五个 context 各一条历史失败 QA 运行原 RAT 流程，并保留原始 vLLM 400 body。4/5 条
稳定复现于**最终 answer call**（不是生成中途失败），其 input 分别为 10,203、10,167、9,796、
9,175 tokens，均超过 Llama 的 8,192 上限；另 1 条因 draft/retrieval 链路波动未复现。根因是
最多 4×10 篇检索文档在 final prompt 中累积拼接。故 70B MAB 配置新增 7,500-token 的完整 chat-input
budget；不降低每步 `top_k`，只限制最终实际送入模型的 evidence。该旧 run 后续已由完整重跑替代并清理。
修复后的正式 MAB-LME run 为
`rat__mab_lme__meta-llama-3-70b-instruct__seed42__top10__20260812-1615`，300/300 prediction 非空、0 error；
其中 30 题触发输入截断，最大请求从 12,252 tokens 压到 7,500。实现使用 answer LLM 本地 tokenizer 的
`apply_chat_template(..., tokenize=True)` 计数；已兼容 Transformers 返回的 `BatchEncoding`（必须读取其
`input_ids`，不能把两个 mapping 字段误作两个 token）。修复后对五条历史失败 QA 回归：5/5 成功，唯一
需要裁剪的一条从 8,030 tokens 精确压到 7,500（第 26 篇部分保留、27--28 篇不发送）。
## Llama 3 70B-Instruct 结果评估

对任一 70B LOCOMO 或 MAB-LME run，填写实际的 `RID` 与 `BENCHMARK`（`locomo` 或 `mab_lme`）后运行：

```bash
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; RID=<run_id>; BENCHMARK=<locomo|mab_lme>; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' bash scripts/eval_memory_predictions.sh --benchmark "$BENCHMARK" --predictions "$R/predictions/$RID.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8009/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

### 2026-08-12：输入预算修复后的 70B 正式结果

LoCoMo（C1--C4）正式 RID：`rat__locomo__meta-llama-3-70b-instruct__seed42__top10__20260812-1747`；
MAB-LME 正式 RID：`rat__mab_lme__meta-llama-3-70b-instruct__seed42__top10__20260812-1615`。
两者均启用 `final_answer_input_budget_tokens=7500` 并完成 simplified 评估；LoCoMo 为 1540/1540、MAB-LME
为 300/300 非空且 0 error。旧的 pre-budget 与中断 run 已清理。
## 2026-08-16：Qwen2.5-14B 刷新结果评估

MAB-LME 使用 Qwen2.5-7B-Instruct @ `8006`，LoCoMo 使用 `8007` 做 simplified 评估：

```bash
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; M=/raid5/zhiyangli/model/Qwen2.5-7B-Instruct; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 bash scripts/eval_memory_predictions.sh --benchmark mab_lme --predictions "$R/predictions/rat__mab_lme__qwen2.5-14b-instruct__seed42__top10__20260813-0944.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8006/v1 --simplify-model "$M"
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; M=/raid5/zhiyangli/model/Qwen2.5-7B-Instruct; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 bash scripts/eval_memory_predictions.sh --benchmark locomo --predictions "$R/predictions/rat__locomo__qwen2.5-14b-instruct__seed42__top10__20260813-1034.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8007/v1 --simplify-model "$M"
```
