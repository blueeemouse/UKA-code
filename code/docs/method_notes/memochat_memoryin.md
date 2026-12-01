# MemoChat Memory-in Style

## MAB LME（7B 正式运行）

```bash
.venv-amem/bin/python scripts/run_memochat_memoryin_longmemeval.py \
    --config configs/experiments/memochat_memoryin_mab_lme.yaml
```

端口：8010，与其它快速方法串行复用。结果输出到 `/raid5/zhiyangli/LLM-KnowledgeArena-Results`，不手动指定 `run_id`。

### MAB-LME 评测

```bash
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
bash scripts/eval_memory_predictions.sh --benchmark mab_lme --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/archive/20260817_additional_superseded_runs/predictions/memochat_memoryin__mab_lme__qwen2.5-7b-instruct__seed42__top10__20260728-1414.jsonl --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results --simplify --simplify-base-url http://localhost:8010/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

## 目的

`memochat_memoryin` 是独立 variant，不修改现有 `memochat`。它用于测试 Memory-in-the-LLM-Era 风格的 answer context 是否能缓解 MemoryData-style `combined_texts[:top_k]` 截掉 dialogs 的问题。

实现和 runner 均单独放在 `memochat_memoryin` 文件中；现有 `memochat` 代码路径和已完成结果不依赖该 variant。

## 与 memochat 的区别

`memochat` 对齐 MemoryData 的 retrieved evidence block：

```text
topic-summary blocks
topic-dialogs blocks
recent-dialog blocks
[:top_k]
```

`memochat_memoryin` 对齐 Memory-in 的 topic evidence：

```text
selected topic memory blocks
[:top_k topics]
```

每个 topic memory block 包含：

```text
Related Topic
Related Summary
Related Dialogs
```

因此 `top_k: 10` 表示最多取 LLM 选出的前 10 个 topics，而不是最多取 10 个 split evidence blocks。

## Source IDs 和 Recall

每个 retrieved doc 对应一个 selected topic memory，`metadata.source_ids` 是该 topic 覆盖 dialogs 的 source id 并集。LOCOMO 使用 turn id；LongMemEval 使用 session id。因此现有 `eval_retrieval_recall.py` 可以直接计算 recall。

## 运行命令

### LOCOMO-only

当前 LOCOMO-only 对比实验分别使用 `8006` 的 7B 和 `8007` 的 14B：

7B LOCOMO：

```bash
.venv-amem/bin/python scripts/run_memochat_memoryin_locomo.py \
  --config configs/experiments/memochat_memoryin_locomo.yaml \
  --llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct \
  --llm-base-url http://localhost:8006/v1 \
  --memory-llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct \
  --memory-llm-base-url http://localhost:8006/v1
```

14B LOCOMO：

```bash
.venv-amem/bin/python scripts/run_memochat_memoryin_locomo.py \
  --config configs/experiments/memochat_memoryin_locomo.yaml \
  --llm-model /raid5/zhiyangli/model/Qwen2.5-14B-Instruct \
  --llm-base-url http://localhost:8007/v1 \
  --memory-llm-model /raid5/zhiyangli/model/Qwen2.5-14B-Instruct \
  --memory-llm-base-url http://localhost:8007/v1
```

### LOCOMO + LongMemEval

7B：

```bash
.venv-amem/bin/python scripts/run_memochat_memoryin_locomo.py \
  --config configs/experiments/memochat_memoryin_locomo.yaml \
  --llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct \
  --llm-base-url http://localhost:8006/v1 \
  --memory-llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct \
  --memory-llm-base-url http://localhost:8006/v1 && \
.venv-amem/bin/python scripts/run_memochat_memoryin_longmemeval.py \
  --config configs/experiments/memochat_memoryin_longmemeval.yaml \
  --llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct \
  --llm-base-url http://localhost:8006/v1 \
  --memory-llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct \
  --memory-llm-base-url http://localhost:8006/v1
```

14B：

```bash
.venv-amem/bin/python scripts/run_memochat_memoryin_locomo.py \
  --config configs/experiments/memochat_memoryin_locomo.yaml \
  --llm-model /raid5/zhiyangli/model/Qwen2.5-14B-Instruct \
  --llm-base-url http://localhost:8007/v1 \
  --memory-llm-model /raid5/zhiyangli/model/Qwen2.5-14B-Instruct \
  --memory-llm-base-url http://localhost:8007/v1 && \
.venv-amem/bin/python scripts/run_memochat_memoryin_longmemeval.py \
  --config configs/experiments/memochat_memoryin_longmemeval.yaml \
  --llm-model /raid5/zhiyangli/model/Qwen2.5-14B-Instruct \
  --llm-base-url http://localhost:8007/v1 \
  --memory-llm-model /raid5/zhiyangli/model/Qwen2.5-14B-Instruct \
  --memory-llm-base-url http://localhost:8007/v1
```

## 评估命令

LOCOMO-only 跑完后，在 `eval` tmux session 中评估。answer simplification 使用 `8006` 的 7B endpoint。本地 semantic/bert-score 模型也会占 GPU；若 GPU 空间不足，14B eval 需要等待 7B eval 完成后串行执行。

7B LOCOMO eval：

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/eval_memory_predictions.sh \
  --benchmark locomo \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/memochat_memoryin__locomo__qwen2.5-7b-instruct__seed42__top10__20260719-0732.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --simplify \
  --simplify-base-url http://localhost:8006/v1 \
  --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct && \
CUDA_VISIBLE_DEVICES=0 .venv-amem/bin/python scripts/eval_retrieval_recall.py \
  --benchmark locomo \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/memochat_memoryin__locomo__qwen2.5-7b-instruct__seed42__top10__20260719-0732.jsonl \
  --traces /raid5/zhiyangli/LLM-KnowledgeArena-Results/traces/memochat_memoryin__locomo__qwen2.5-7b-instruct__seed42__top10__20260719-0732.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --data-path /raid5/zhiyangli/benchmark/locomo/data/locomo10.json
```

## LOCOMO 对比观察

`memochat_memoryin` 用于验证低分是否主要来自 MemoryData-style evidence block 顺序导致 dialogs 被 `top_k` 截掉。LOCOMO 结果显示，该改动没有带来显著改善。

7B：

```text
memochat:
  F1 = 0.0683
  EM = 0.0071
  ROUGE-L = 0.0619
  semantic similarity = 0.3998
  BERT-F1 = 0.1174
  Recall@10 = 0.0506

memochat_memoryin:
  F1 = 0.0722
  EM = 0.0097
  ROUGE-L = 0.0666
  semantic similarity = 0.4236
  BERT-F1 = 0.1361
  Recall@10 = 0.0426
```

7B 的 answer metrics 只有小幅提升，retrieval Recall@10 反而下降。

14B：

```text
memochat_memoryin:
  F1 = 0.0677
  EM = 0.0071
  ROUGE-L = 0.0571
  semantic similarity = 0.3763
  BERT-F1 = 0.0625
  Recall@10 = 0.0298
```

整体看，Memory-in style topic block 没有显著改善 LOCOMO 表现。因此当前低分不太可能主要由 `topic-summary` / `topic-dialogs` 分块顺序造成，更可能来自 LLM topic selection 召回不准、summary 阶段丢失细节、topic memory 粒度和 LOCOMO gold evidence 对齐较差等因素。

14B LOCOMO eval（GPU 不足时等待 7B eval 完成后用 GPU0 串行执行）：

```bash
while pgrep -f 'eval_memory_predictions.py.*memochat_memoryin__locomo__qwen2.5-7b' >/dev/null; do \
  date; echo 'waiting for 7B eval to free GPU0...'; sleep 60; \
done; \
CUDA_VISIBLE_DEVICES=0 bash scripts/eval_memory_predictions.sh \
  --benchmark locomo \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/memochat_memoryin__locomo__qwen2.5-14b-instruct__seed42__top10__20260719-0732.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --simplify \
  --simplify-base-url http://localhost:8006/v1 \
  --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct && \
CUDA_VISIBLE_DEVICES=0 .venv-amem/bin/python scripts/eval_retrieval_recall.py \
  --benchmark locomo \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/memochat_memoryin__locomo__qwen2.5-14b-instruct__seed42__top10__20260719-0732.jsonl \
  --traces /raid5/zhiyangli/LLM-KnowledgeArena-Results/traces/memochat_memoryin__locomo__qwen2.5-14b-instruct__seed42__top10__20260719-0732.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --data-path /raid5/zhiyangli/benchmark/locomo/data/locomo10.json
```
