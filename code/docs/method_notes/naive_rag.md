# Naive RAG 方法笔记

## 2026-09-17：时间戳输入的 7B controller 命令

普通方法直接使用原始 runner，一次加载完整数据集；LLM 使用 `8006`，本地 embedding 使用 GPU7：

```bash
CUDA_VISIBLE_DEVICES=7 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 .venv/bin/python -u scripts/run_naive_rag_locomo.py --config configs/experiments/naive_rag_locomo.yaml --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results --run-id naive_rag__locomo__qwen25-7b__ctx-ts-v1__20260917-single-gpu --llm-base-url http://127.0.0.1:8006/v1 --device cuda:0
CUDA_VISIBLE_DEVICES=7 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 .venv/bin/python -u scripts/run_naive_rag_longmemeval.py --config configs/experiments/naive_rag_mab_lme.yaml --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results --run-id naive_rag__mab_lme__qwen25-7b__ctx-ts-v1__20260917-single-gpu --llm-base-url http://127.0.0.1:8006/v1 --device cuda:0
```

## Llama 3 70B-Instruct（8 GPU）LoCoMo

启动 answer LLM（占用 GPU 0--7；instruction checkpoint 自带 chat template，**不要**传入
base-model 的外部 `--chat-template`）：

```bash
cd /home/lhz/code/LLM-KnowledgeArena
./start_llm_llama3_70b_instruct_8gpu.sh
```

正式 LoCoMo 运行。vLLM 已占满八张 GPU，因此 embedding 明确使用 CPU；不指定 `run_id`，结果写入
统一的 `/raid5/zhiyangli/LLM-KnowledgeArena-Results`：

```bash
cd /home/lhz/code/LLM-KnowledgeArena
source .venv/bin/activate
python scripts/run_naive_rag_locomo.py \
    --config configs/experiments/naive_rag_locomo_llama3_70b_instruct.yaml \
    --device cpu
```

已完成正式 run：`naive_rag__locomo__meta-llama-3-70b-instruct__seed42__top10__20260730-1330`。

## MAB LME（7B 正式运行）

```bash
.venv/bin/python scripts/run_naive_rag_longmemeval.py \
    --config configs/experiments/naive_rag_mab_lme.yaml
```

端口：8010，与其它快速方法串行复用。结果输出到 `/raid5/zhiyangli/LLM-KnowledgeArena-Results`，不手动指定 `run_id`。

### MAB-LME 评测

```bash
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
bash scripts/eval_memory_predictions.sh --benchmark mab_lme --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/naive_rag__mab_lme__qwen2.5-7b-instruct__seed42__top10__20260728-1041.jsonl --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results --simplify --simplify-base-url http://localhost:8006/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

## Llama 3 70B-Instruct MAB LME（正式运行）

```bash
CUDA_VISIBLE_DEVICES='' PYTHONUNBUFFERED=1 .venv/bin/python scripts/run_naive_rag_longmemeval.py --config configs/experiments/naive_rag_mab_lme_llama3_70b_instruct.yaml
```
## Llama 3 70B-Instruct 结果评估

对任一 70B LOCOMO 或 MAB-LME run，填写实际的 `RID` 与 `BENCHMARK`（`locomo` 或 `mab_lme`）后运行：

```bash
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; RID=<run_id>; BENCHMARK=<locomo|mab_lme>; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' bash scripts/eval_memory_predictions.sh --benchmark "$BENCHMARK" --predictions "$R/predictions/$RID.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8009/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

### 2026-08-10：已选 70B run 的 simplified 重评估

LoCoMo（仅 C1--C4）为 `naive_rag__locomo__meta-llama-3-70b-instruct__seed42__top10__20260730-1330`；MAB-LME 为 `naive_rag__mab_lme__meta-llama-3-70b-instruct__seed42__top10__20260801-1902`。两者此前仅有 raw report。以 8009 的 Qwen2.5-7B-Instruct 执行 `--simplify`：LoCoMo 追加 `--categories 1,2,3,4`，MAB-LME 不追加 category filter。

## 2026-08-14：Qwen2.5-14B 刷新（MAB-LME + LoCoMo）

本轮 Qwen2.5-14B-Instruct @ `8006`，本地 embedding 固定 GPU 0；LoCoMo prediction 已仅含 C1--C4。

```bash
CUDA_VISIBLE_DEVICES=0 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 .venv/bin/python scripts/run_naive_rag_longmemeval.py --config configs/experiments/naive_rag_mab_lme_14b.yaml --device cuda:0
CUDA_VISIBLE_DEVICES=0 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 .venv/bin/python scripts/run_naive_rag_locomo.py --config configs/experiments/naive_rag_locomo_14b.yaml --device cuda:0
```

正式 RID：MAB-LME `naive_rag__mab_lme__qwen2.5-14b-instruct__seed42__top10__20260814-1238`；LoCoMo `naive_rag__locomo__qwen2.5-14b-instruct__seed42__top10__20260814-1240`。

```bash
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 bash scripts/eval_memory_predictions.sh --benchmark mab_lme --predictions "$R/predictions/naive_rag__mab_lme__qwen2.5-14b-instruct__seed42__top10__20260814-1238.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8009/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 bash scripts/eval_memory_predictions.sh --benchmark locomo --predictions "$R/predictions/naive_rag__locomo__qwen2.5-14b-instruct__seed42__top10__20260814-1240.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8009/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```
