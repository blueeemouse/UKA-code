# RAPTOR

## 2026-09-17：时间戳输入的 7B controller 命令

RAPTOR 默认使用 `8006–8010`，每个 sample 由一个端口完整负责：

```bash
.venv/bin/python -u scripts/run_memory_parallel.py --method raptor --dataset locomo --config configs/experiments/raptor_locomo.yaml --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results --run-id raptor__locomo__qwen25-7b__ctx-ts-v1__20260917-single-gpu --input-version ctx-ts-v1 --worker-gpu 7
.venv/bin/python -u scripts/run_memory_parallel.py --method raptor --dataset mab_lme --config configs/experiments/raptor_mab_lme.yaml --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results --run-id raptor__mab_lme__qwen25-7b__ctx-ts-v1__20260917-single-gpu --input-version ctx-ts-v1 --worker-gpu 7
```

Tree artifacts: `artifacts/raptor/{dataset}/ctx-ts-v1/raptor-trees/`；merged rows contain stable `artifact_id`, e.g. `raptor__locomo__ctx-ts-v1__conv-26`。
最终有效 run 的两个可复用 tree 根目录为：

```text
/raid5/zhiyangli/LLM-KnowledgeArena-Results/artifacts/raptor/locomo/ctx-ts-v1/raptor-trees/
/raid5/zhiyangli/LLM-KnowledgeArena-Results/artifacts/raptor/mab_lme/ctx-ts-v1/raptor-trees/
```

本次 timestamped-input run 的 tree 也已完整保存：LOCOMO 为 `10/10` 棵、MAB-LME 为 `5/5` 棵，
每棵 tree 均有成对的 `.pkl` 和 `.json` 文件。对应的 prepare 开销（来自 run metrics）为：

| Dataset | Samples | Prepare latency | Prepare tokens | Prepare errors |
|---|---:|---:|---:|---:|
| LOCOMO | 10 | 1,203s（20.1min） | 529,085 | 0 |
| MAB-LME | 5 | 4,388s（73.1min） | 2,598,293 | 0 |

对应 metrics 为：

```text
/raid5/zhiyangli/LLM-KnowledgeArena-Results/metrics/raptor__locomo__qwen25-7b__ctx-ts-v1__20260917-single-gpu.json
/raid5/zhiyangli/LLM-KnowledgeArena-Results/metrics/raptor__mab_lme__qwen25-7b__ctx-ts-v1__20260917-single-gpu.json
```

## 当前实现口径（2026-09-14）

RAPTOR 已接入当前 memory benchmark runner，正式运行入口是：

```bash
.venv-raptor/bin/python scripts/run_raptor_memory.py --config configs/experiments/raptor_locomo.yaml
```

当前只准备在 LOCOMO 和 MAB-LME 上运行。两者都使用一个 sample 一棵 tree；LOCOMO
的一个 conversation 下多个 QA 复用同一棵 tree。最终回答仍由 memory benchmark
方法统一使用 `answer_max_tokens=128`、`temperature=0.0`。

## 与 main 的对齐结果

对齐依据是 main 当前 commit
`11d2a6ea654882068ec5ffba222fca6679b8260e` 的
`scripts/run_raptor_eval.py` 和 `vendor/raptor`，不是旧的外部 checkout 路径。
当前运行源为：

```text
vendor/raptor/
vendor/raptor/UPSTREAM.json
```

`UPSTREAM.json` 固定作者仓库 commit
`7da1d48a7e1d7dec61a63c9d9aae84e2dfaa5767`，并记录每个 vendored Python 文件的
SHA-256。adapter 在 import 前逐个校验这些哈希；文件被改动或缺失时直接失败。

main 当前 vendored 代码的有效默认值是 `reduction_dimension=10`，
`cluster_utils.py` 使用作者版本的 `n_neighbors` 计算。当前项目旧的
`third_party/raptor` submodule 及其未提交修改保留在工作区，但新 adapter 不从它
运行，也不把此前的 `reduction_dimension=2` 带入新实现。

当前配置如下：

| 参数 | 当前值 | 作用 |
|---|---:|---|
| `top_k` | `0` | 查询时先转换为 tree 的节点总数 |
| `retrieval_max_tokens` | `2000` | RAPTOR 检索上下文预算 |
| `tree_top_k` | `5` | tree builder 内部每层固定候选数上限 |
| `tree_max_tokens` | `100` | tree builder 的叶节点/构建 token 配置 |
| `summary_max_tokens` | `100` | 中间 summary LLM 输出上限 |
| `tree_num_layers` | `5` | 最大 tree 层数 |
| `tree_threshold` | `0.5` | tree builder 配置的阈值 |
| `answer_max_tokens` | `128` | 最终回答输出上限 |
| `temperature` | `0.0` | summary 和最终回答温度 |
| `preselect_top_docs` | `null` | 不在 RAPTOR 建树前预筛选文档 |

main 的 `top_k=0` 不是直接传给 upstream retriever。当前 adapter 在
`src/ragbench/methods/structure/raptor.py` 的 `answer()` 中执行：

```python
query_top_k = self.config.top_k or len(self._ra.tree.all_nodes)
self._ra.answer_question(
    question=query.question,
    top_k=query_top_k,
    max_tokens=self.config.retrieval_max_tokens,
    ...
)
```

因此 `top_k=0` 会变成所有 tree 节点作为候选，真正的节点选择仍由 upstream
`tree_retriever.py` 按距离排序，并在 `max_tokens=2000` 预算内逐个加入。若显式传入
非零 `top_k`，则同时受候选数量和 token budget 限制。

`tb_top_k=5` 与查询 `top_k` 分开设置：前者只影响 tree 构建，后者只影响问题查询。
当前 runner 的 `--top-k` 只覆盖查询 `top_k`，不会改变 tree builder 的 5。

## LLM 和 embedding

adapter 支持单独的 summary LLM：

```bash
--summary-model MODEL --summary-base-url http://127.0.0.1:PORT/v1
```

未指定时 summary 和 answer 共用同一个 client，但 summary 调用仍使用建树传入的
`max_tokens`，最终 QA 仍固定读取 `answer_max_tokens=128`。用户要求保留的现有
prompt 没有迁移 main 的 prompt 改动。

embedding 默认使用 GPU7 上独立的 OpenAI-compatible API；RAPTOR 内部线程调用加锁。每个 embedding
在送入 RAPTOR 前检查维度、有限值和零向量；失败会立即报错，避免 UMAP 静默接收
无效 embedding。

运行使用专用 `.venv-raptor`，不向通用 `.venv` 补装 RAPTOR 依赖。当前已确认的关键
版本是 Python 3.11、torch `2.12.0+cu130`、numpy `1.24.4`、numba `0.58.1`、
umap-learn `0.5.5`、scikit-learn `1.3.2`、tiktoken `0.7.0`。torch 只用于
SentenceTransformer embedding 推理，不进行训练。

## Tree cache

缓存位于结果目录下，并按实际 benchmark、answer model、summary model 隔离：

```text
/raid5/zhiyangli/LLM-KnowledgeArena-Results/raptor_cache/
  numba/
  tiktoken/
  trees/<dataset>__<answer-model>__<summary-model>/
```

每个 tree 同时保存 `.pkl` 和 `.json`。metadata 记录 tree digest、tree config、
构建耗时、token 使用量和 tree 文件 SHA-256。加载已有 tree 前会依次校验 metadata
配置、digest 和文件哈希；任一项不匹配都会失败并提示重新构建，不会把未知缓存当作
有效 tree 使用。

`numba` 和 `tiktoken` 是跨实验可共享的运行时缓存；tree 是按实验模型组合隔离的
实验产物。当前默认路径均为结果目录下的持久 `/raid5` 路径，只有显式配置的目录
无法写入时才尝试 `/tmp/raptor_numba_cache` 作为 Numba fallback。

## 8009 smoke 证据

使用 `.venv-raptor`、`CUDA_VISIBLE_DEVICES=7`、LLM
`http://127.0.0.1:8009/v1` 和 `/tmp/locomo-2turn-8009.json` 的一个 sample、一个
QA 验证：

```text
raptor__locomo__qwen25-7b__8009__migrated-build
raptor__locomo__qwen25-7b__8009__migrated-load
```

构建 run 的 `tree_cache_hit=false`，加载 run 的 `tree_cache_hit=true`；两次的
`effective_query_top_k=1`，因为该 smoke tree 有 1 个节点。两次最终回答请求都由
8009 返回 HTTP 200，`answer_max_tokens=128`、`temperature=0.0`，结果和 trace 已写入
`/raid5/zhiyangli/LLM-KnowledgeArena-Results`。构建出的 tree 文件和 metadata 文件
都存在，并且加载前的 SHA-256 校验通过。

## 正式运行结果（2026-09-14）

正式 run 已完成，两个 benchmark 均无 ingest error，predictions 和 traces 行数一致：

| benchmark | samples | questions | wall clock |
|---|---:|---:|---:|
| LOCOMO | 10 | 1986 | 1873.7 s |
| MAB-LME | 5 | 300 | 6308.5 s |

正式结果文件为：

```text
/raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/raptor__locomo__qwen25-7b__llm8011__embed8019__seed42__top0__20260914.jsonl
/raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/raptor__mab_lme__qwen25-7b__llm8011__embed8019__seed42__top0__20260914.jsonl
```

正式的 15 棵 tree 均有成对的 `.pkl`/`.json`，并已通过实际 pickle 反序列化、节点数
比对和 SHA-256 校验。LOCOMO tree 为 2 层，节点数 171--343；MAB-LME tree 为 4 层，
节点数 4292--4740。

## 2026-09-14：最新简化评估（8011）

下面的评估命令使用专用 `.venv-eval`，BERTScore 使用 GPU7，答案简化调用 8011 上的
Qwen2.5-7B-Instruct。LOCOMO 明确通过 `--categories 1,2,3,4` 排除 C5；虽然 RAPTOR
原始 prediction 含 1986 题，最终报告只统计 1540 个 C1--C4 问题。MAB-LME 统计
300 个问题。

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=7 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 \
  PYTHONUNBUFFERED=1 PYTHON_BIN=/home/lhz/code/LLM-KnowledgeArena/.venv-eval/bin/python

/home/lhz/code/LLM-KnowledgeArena/scripts/eval_memory_predictions.sh \
  --benchmark locomo \
  --categories 1,2,3,4 \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/raptor__locomo__qwen25-7b__llm8011__embed8019__seed42__top0__20260914.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --simplify \
  --simplify-base-url http://127.0.0.1:8011/v1 \
  --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

/home/lhz/code/LLM-KnowledgeArena/scripts/eval_memory_predictions.sh \
  --benchmark mab_lme \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/raptor__mab_lme__qwen25-7b__llm8011__embed8019__seed42__top0__20260914.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --simplify \
  --simplify-base-url http://127.0.0.1:8011/v1 \
  --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

LOCOMO raw EM/F1 为 `0.0468/0.2469`，simplified EM/F1 为 `0.1584/0.3476`；MAB-LME
raw EM/F1 为 `0.0967/0.2979`，simplified EM/F1 为 `0.2300/0.3847`。对应的 prediction、
metrics、trace 和简化评估报告分别为：

```text
/raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/raptor__locomo__qwen25-7b__llm8011__embed8019__seed42__top0__20260914.jsonl
/raid5/zhiyangli/LLM-KnowledgeArena-Results/metrics/raptor__locomo__qwen25-7b__llm8011__embed8019__seed42__top0__20260914.json
/raid5/zhiyangli/LLM-KnowledgeArena-Results/traces/raptor__locomo__qwen25-7b__llm8011__embed8019__seed42__top0__20260914.jsonl
/raid5/zhiyangli/LLM-KnowledgeArena-Results/reports/raptor__locomo__qwen25-7b__llm8011__embed8019__seed42__top0__20260914.memory_eval.json
/raid5/zhiyangli/LLM-KnowledgeArena-Results/reports/raptor__locomo__qwen25-7b__llm8011__embed8019__seed42__top0__20260914.memory_eval.md

/raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/raptor__mab_lme__qwen25-7b__llm8011__embed8019__seed42__top0__20260914.jsonl
/raid5/zhiyangli/LLM-KnowledgeArena-Results/metrics/raptor__mab_lme__qwen25-7b__llm8011__embed8019__seed42__top0__20260914.json
/raid5/zhiyangli/LLM-KnowledgeArena-Results/traces/raptor__mab_lme__qwen25-7b__llm8011__embed8019__seed42__top0__20260914.jsonl
/raid5/zhiyangli/LLM-KnowledgeArena-Results/reports/raptor__mab_lme__qwen25-7b__llm8011__embed8019__seed42__top0__20260914.memory_eval.json
/raid5/zhiyangli/LLM-KnowledgeArena-Results/reports/raptor__mab_lme__qwen25-7b__llm8011__embed8019__seed42__top0__20260914.memory_eval.md
```

## Memory benchmark 命令

LOCOMO 和 MAB-LME 使用同一套 runner，串行执行时分别运行：

```bash
CUDA_VISIBLE_DEVICES=7 .venv-raptor/bin/python scripts/run_raptor_memory.py --config configs/experiments/raptor_locomo.yaml --llm-base-url http://127.0.0.1:8011/v1 --embed-model /raid5/zhiyangli/model/all-MiniLM-L6-v2 --embed-base-url http://127.0.0.1:8019/v1

CUDA_VISIBLE_DEVICES=7 .venv-raptor/bin/python scripts/run_raptor_memory.py --config configs/experiments/raptor_mab_lme.yaml --llm-base-url http://127.0.0.1:8011/v1 --embed-model /raid5/zhiyangli/model/all-MiniLM-L6-v2 --embed-base-url http://127.0.0.1:8019/v1
```

正式运行使用两个独立 tmux session：

```bash
tmux new-session -d -s raptor-embed-8019 -c /home/lhz/code/LLM-KnowledgeArena
tmux send-keys -t raptor-embed-8019 'cd /home/lhz/code/LLM-KnowledgeArena && CUDA_VISIBLE_DEVICES=7 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 /home/lhz/code/LLM-KnowledgeArena/.venv-zep/bin/python -u /home/lhz/code/LLM-KnowledgeArena/scripts/serve_openai_embeddings.py --model /raid5/zhiyangli/model/all-MiniLM-L6-v2 --host 127.0.0.1 --port 8019 --device cuda:0 > /raid5/zhiyangli/LLM-KnowledgeArena-Results/logs/raptor_embedding_8019.log 2>&1' C-m

tmux new-session -d -s raptor-memory-8011 -c /home/lhz/code/LLM-KnowledgeArena
```

实验 session 中先执行 LOCOMO，成功后再执行 MAB-LME。两条正式命令使用
`.venv-raptor`，LLM 为 8011，embedding API 为 GPU7 上的 8019：

```bash
TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 .venv-raptor/bin/python -u scripts/run_raptor_memory.py --config configs/experiments/raptor_locomo.yaml --llm-base-url http://127.0.0.1:8011/v1 --embed-model /raid5/zhiyangli/model/all-MiniLM-L6-v2 --embed-base-url http://127.0.0.1:8019/v1 --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results --run-id raptor__locomo__qwen25-7b__llm8011__embed8019__seed42__top0__20260914

TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 .venv-raptor/bin/python -u scripts/run_raptor_memory.py --config configs/experiments/raptor_mab_lme.yaml --llm-base-url http://127.0.0.1:8011/v1 --embed-model /raid5/zhiyangli/model/all-MiniLM-L6-v2 --embed-base-url http://127.0.0.1:8019/v1 --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results --run-id raptor__mab_lme__qwen25-7b__llm8011__embed8019__seed42__top0__20260914
```


## 2026-11-20：HotpotQA Qwen3.5-27B 答案风格诊断

对 2026-10-19 的 Qwen2.5-7B 与 Qwen3.5-27B RAPTOR HotpotQA 重跑逐题核对后，1000 个 qid 的检索上下文和 prompt messages 均完全一致。两边均为 temperature 0、max_tokens=128；27B 请求另设 enable_thinking=false。因此，答案中更常见的解释句不能归因于 prompt wording/context 的变化，证据更支持它是 reader/model response style 的差异。

| Reader | 平均答案词数（空格分词） | 含句末标点答案 | EM | Token-F1 |
|---|---:|---:|---:|---:|
| Qwen2.5-7B | 2.32 | 116/1000 | 45.80% | 60.97% |
| Qwen3.5-27B | 4.72 | 702/1000 | 26.10% | 55.63% |

较长、完整句式会使部分本来可理解的答案与 HotpotQA 短 gold answer 在 EM/token-F1 上失配；但输出中也存在错误答案或无依据拒答，不能把全部 lexical 降幅归因于表达风格。此比较同时改变了模型家族和规模（Qwen2.5-7B 对 Qwen3.5-27B），所以只能记录为模型/推理配置相关的风格观察，不能单独识别参数规模的因果效应。

逐题证据：
- 7B predictions/traces：/raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/raptor__hotpotqa__qwen25-7b__n1000__unknown_all_portserial__7010-7013__20261019.jsonl；/raid5/zhiyangli/LLM-KnowledgeArena-Results/traces/raptor__hotpotqa__qwen25-7b__n1000__unknown_all_portserial__7010-7013__20261019.jsonl。
- 27B predictions/traces：/raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/raptor__hotpotqa__qwen35-27b__n1000__unknown_all_serial__8013__20261019.jsonl；/raid5/zhiyangli/LLM-KnowledgeArena-Results/traces/raptor__hotpotqa__qwen35-27b__n1000__unknown_all_serial__8013__20261019.jsonl。
