# RAG 类方法迁移到 Memory Benchmark 的约定

本文档记录把普通 RAG 方法迁移到 LOCOMO 和 LongMemEval 这两个 memory benchmark 时需要遵守的约定。目标是让 RAG baseline 和 memory 类方法在同一个 benchmark runner、同一套输出格式、同一套主要参数口径下可比较。

## 样本粒度

- LOCOMO：一条原始 conversation 对应一个 `Sample`，这个 `Sample` 下有多个 QA，存放在 `sample.qa_items`。
- LongMemEval：一个 question-specific haystack 对应一个 `Sample`，这个 `Sample` 下通常只有一个 QA，存放在 `sample.qa_items`。
- RAG 类方法必须使用 `run_memory_benchmark()`，不要使用普通 QA benchmark 的 `run_method()`。
- `run_memory_benchmark()` 的流程是：每个 `Sample` 调一次 `prepare_sample()`，然后回答该 `Sample` 下所有 `qa_items`。

## `conversation_turns` 和 `context_docs`

两个字段都由 loader 从同一段 history 构造出来，主要区别是接口语义：

- `sample.conversation_turns` 是 message/turn 表示，适合 memory 方法 ingest。
- `sample.context_docs` 是 retrieval/document 表示，适合 RAG 方法建索引和检索。

Memory 方法通常需要 speaker、role、session、timestamp、消息顺序、按 speaker 视角构造 user/assistant message 等信息，所以统一使用 `sample.conversation_turns`。

RAG 方法需要的是 `Document` 列表，用于 embedding、top-k 检索和 prompt context 拼接，所以统一使用 `sample.context_docs`。

约定如下：

```text
Memory methods ingest sample.conversation_turns.
RAG methods index sample.context_docs.
```

## Chunking 口径

第一阶段只迁移 `naive_rag`，不引入 session-level 或 sliding-window chunking。

`NaiveRAGConfig.chunk_mode="paragraph"` 在 memory benchmark 中表示：直接使用 loader 提供的 `sample.context_docs`，不额外切分。

当前 LOCOMO 和 LongMemEval loader 提供的是 turn-level `context_docs`，所以 `chunk_mode="paragraph"` 实际对应 turn-level retrieval。

这里保留 `paragraph` 这个名字是为了和 main worktree 中已有 RAG 方法兼容；不额外新增 `provided` 这类 alias，避免引入新的配置口径。

## Prompt 口径

迁移到 memory benchmark 的 RAG 方法应共享同一套 answer prompt，除非某个方法明确是在研究 prompting。

### 迁移背景：main 上三种 RAG 的 prompt 一致性

在 main 分支（commit `975e27dd`），`naive_rag.py`、`rerank_rag.py`、`subquery_rag.py` 的 answer prompt **完全相同**（变量名略有差异，子类为 `ANSWER_SYSTEM` / `ANSWER_TEMPLATE`，但内容一致）：

```
System: "You are a precise question-answering assistant. Use ONLY the provided
context to answer..."

Template: "Context:\n{context}\n\nQuestion: {question}\nAnswer:"
```

因此迁移到 memory benchmark 时，三者统一替换为同一套 memory-aware 版本（见下）。

### 同名 Prompt 迁移一致性准则

当多个 RAG 方法在 main 分支上共享相同的 prompt（不仅是相同的变量名，而是语义一致的 prompt），迁移到 memory benchmark 后它们也应保持相同的对应 prompt，适配方式也一致。例如 naive_rag、rerank_rag、subquery_rag、adaptive_rag 在 main 上的 answer prompt 完全相同，因此迁移后全部替换为同一套 memory-aware `DEFAULT_SYSTEM` / `DEFAULT_PROMPT_TEMPLATE`。

这个准则的意图是：**迁移不改方法间原有的可比性**。如果某方法引入了额外 prompt（如 subquery 的 decompose、adaptive 的 classify），这些额外 prompt 按各自职责分析是否需要适配，不受本准则约束。

### 迁移后：answer prompt

默认 system prompt 固定为：

```python
DEFAULT_SYSTEM = (
    "You are a precise question-answering assistant. Use ONLY the provided "
    "conversation history context to answer. If the answer is a named entity, "
    "date, number, or short phrase, reply with that span only. If the provided "
    "history does not contain enough information, answer as specifically as "
    "possible from the available history and do not introduce unrelated outside facts."
)
```

默认 prompt template 固定为：

```python
DEFAULT_PROMPT_TEMPLATE = """Conversation history context:
{context}

Question: {question}
Answer:"""
```

后续如果迁移 `rerank_rag`、`subquery_rag`、`adaptive_rag`，最终回答阶段也应遵守这个 prompt 口径。

### SubQuery RAG 的分解 prompt

SubQuery RAG 在回答前有一个额外的**问题分解阶段**，使用 `DECOMPOSE_SYSTEM` 和 `DECOMPOSE_TEMPLATE`（`subquery_rag.py:23-31`）。这两个 prompt 从 main 分支**原封不动照搬过来，未做任何改动**，因为它们的职责是纯逻辑分解（"Break a complex question into 2-4 simple sub-questions"），不涉及 context/conversation 语义，不需要适配。

### Rerank RAG 的 prompt

Rerank RAG 的 answer prompt 与 Naive RAG 完全一致（无额外 prompt），仅在检索阶段多了一个 cross-encoder reranker。

## 参数口径

为了和 memory 类方法同台比较，第一阶段 `naive_rag` 默认参数和 memory 方法主口径对齐：

- `top_k: 10`
- `max_tokens: 128`
- `temperature: 0.0`
- answer LLM 使用同一个 `configs/models/qwen25-7b-instruct-vllm.yaml`
- embedding model 使用同一个 `configs/models/all-minilm-l6-v2.yaml`

正式实验仍以 YAML 为准，CLI override 只用于临时调试。

## 运行脚本约定

Memory benchmark 的 RAG 运行脚本不能直接复用 main worktree 中面向 HotpotQA/NQ/TriviaQA 的普通 QA RAG 脚本，因为普通 QA runner 是“一 sample 一 question”，而 memory benchmark runner 是“一 sample/history 对应一批 QA”。

第一阶段新增两个 dataset 专用脚本：

- `scripts/run_naive_rag_locomo.py`
- `scripts/run_naive_rag_longmemeval.py`

它们遵循 memory 方法脚本的结构：

- 读取 experiment YAML
- resolve method/dataset/llm/embedder config
- 记录 run invocation、resolved config、git 信息
- 使用 `run_memory_benchmark()` 写出 predictions、traces、metrics
- run_id 遵守 `{method}__{dataset}__{model}__seed{seed}__top{top_k}__{timestamp}` 规范，除非 YAML 或 CLI 显式指定 `run_id`

## 环境记录

当前可用环境为：

```bash
source /home/lhz/code/LLM-KnowledgeArena/.venv/bin/activate
```

该环境使用 Python 3.11.15，已确认可导入 `tenacity`、`openai`、`sentence_transformers`、`yaml`、`numpy`。

RAG 基础环境至少需要：

- `numpy`
- `pyyaml`
- `tenacity`
- `openai`
- `sentence-transformers`
- `torch`

默认使用 `http://localhost:8006/v1` 作为 answer LLM endpoint；如运行时服务端口变化，可用 CLI 的 `--llm-base-url` 临时覆盖。

### 当前 vLLM / tmux 状态（2026-07-23）

- 主 7B 服务：`Qwen2.5-7B-Instruct`，端口 `8006`，GPU `4`；新的实验和评估默认使用此端点。
- 遗留 7B 服务：端口 `8007`，位于 `vllm4` tmux session；除非命令明确要求，否则不使用此端点。
- 其它旧 vLLM 服务均已停止。
- 评估任务放在 `eval` tmux session；实验任务仍须串行，评估任务完成后再更新结果汇总。

已用 `.venv` 完成 LOCOMO 和 LongMemEval 极小样本 smoke run，确认 embedding 加载、检索、LLM 回答、predictions/traces/metrics 写出流程可用。

## 实验运行纪律

所有 RAG 实验**必须串行运行**，不得并行启动同一个方法的多个实验。

原因：多个实验并行启动会共享同一个 vLLM 实例（默认端口 `8006`），导致各实验的 LLM 推理延迟互相干扰（latency 偏高）。虽然对 F1 精度影响极小（≤0.006），但 latency 指标不可比较。串行运行确保每个实验独占 vLLM，结果可比。

**历史教训**：SubQuery 和 Adaptive 的初次结果三个 dataset 并行跑出，latency 数据偏高。已全部删除后串行重跑。

串行运行方式：在 tmux 中用 `&&` 链式启动多组实验，确认全部完成后统一并行评估。

```bash
# 示例：单方法三组实验链式串行
cmd1 && cmd2 && cmd3 && echo "all done"
# 全部完成后，三个 eval 可并行
eval_cmd1 & eval_cmd2 & eval_cmd3 & wait
```

## 运行命令

各方法的运行命令和评估命令见各自方法笔记：

- [IRCoT](ircot_rag.md)
- [Rerank RAG](rerank_rag.md)
- [SubQuery RAG](subquery_rag.md)
- [Adaptive RAG](adaptive_rag.md)
- Naive RAG：见下方 LOCOMO 和 LongMemEval 示例

### Naive RAG

LOCOMO 全量：

```bash
source .venv/bin/activate && python scripts/run_naive_rag_locomo.py \
  --config configs/experiments/naive_rag_locomo.yaml
```

LongMemEval 全量：

```bash
source .venv/bin/activate && python scripts/run_naive_rag_longmemeval.py \
  --config configs/experiments/naive_rag_longmemeval.yaml
```

sample100：

```bash
source .venv/bin/activate && python scripts/run_naive_rag_longmemeval.py \
  --config configs/experiments/naive_rag_longmemeval_sample100.yaml
```

## 评估命令

运行完成后，用 `scripts/eval_memory_predictions.sh` 评估 predictions（自动设置 `NLTK_DATA`、`HF_HOME` 等环境变量，使用 `.venv-eval/bin/python`）。`$RUN_ID` 替换为实际 run_id。

```bash
bash scripts/eval_memory_predictions.sh \
  --benchmark <locomo|longmemeval> \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/$RUN_ID.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --simplify --simplify-base-url http://localhost:8006/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

`--semantic-model` 不写时使用脚本默认的 `/raid5/zhiyangli/model/Qwen3-Embedding-0.6B`；只有需要替换 semantic evaluator 时才显式指定。

评估报告输出到 `/raid5/zhiyangli/LLM-KnowledgeArena-Results/reports/$RUN_ID.memory_eval.{json,md}`，包含 raw 和 simplified 两组指标。

各方法具体的 run_id 见 [MEMORY_SUMMARY.md](../../../raid5/zhiyangli/LLM-KnowledgeArena-Results/MEMORY_SUMMARY.md) 和各方法笔记。

## 运行记录

每次运行自动在 `<output_dir>/logs/<run_id>.config.json` 中记录以下信息（见各脚本中的 `_write_resolved_config()`、`_run_invocation()`、`_git_info()`）：

- **实验配置**：完整的 experiment YAML 内容
- **Git 信息**：当前 branch、HEAD commit、worktree 是否 dirty、`git status --short`
- **Resolved config**：逐层 resolve 后的最终配置（method / dataset / llm / embedder / reranker）
- **Invocation**：完整的 Python 可执行路径、所有 argv、cwd
- **运行参数**：seed、torch_seed_info、include_categories 等

此外 `run_memory_benchmark()` 自动写出：
- `<run_id>.predictions.json`：每个 QA 的输入/回答
- `<run_id>.traces.json`（当 `save_traces=True`）：每步检索结果、prompt、token 用量、延迟
- `<run_id>.memory_eval.{json,md}`：评估报告

## 分支处理

当前不合并 main worktree。第一阶段只按路径迁移必要文件。

已迁移：

- `src/ragbench/retrievers/dense.py`
- `src/ragbench/retrievers/reranker.py`
- `src/ragbench/methods/classic/naive_rag.py`
- `src/ragbench/methods/process/rerank_rag.py`
- `src/ragbench/methods/process/subquery_rag.py`
- `src/ragbench/methods/process/ircot.py`
- `src/ragbench/methods/process/adaptive_rag.py`

暂不迁移：

- main worktree 中面向 HotpotQA/NQ/TriviaQA 的运行脚本

后续扩展其它 RAG 方法时，再按方法逐个迁移并保持上述 memory benchmark 约定。

### 文件迁移方式

首选 `git cherry-pick`，保留原始 commit 信息和作者归属，且当 commit 内容干净时可以一行完成迁移。当 cherry-pick 不合适时（如目标文件的引入 commit 包含大量无关修改），退而使用手动搬运。

手动搬运流程：

1. 记录 main worktree 中源文件的路径和当前 HEAD commit（见下面 provenance 记录）。
2. 对纯工具文件（如 `dense.py`、`reranker.py`）：从 main worktree 直接复制到当前 branch，不作修改。
3. 对需要适配的方法文件（如 `naive_rag.py`、`rerank_rag.py`）：照搬结构后手动修改 prompt、参数默认值等。
4. 运行脚本、YAML 配置文件不来自 main worktree，直接在当前 branch 新建。

当前迁移文件的 main 侧 provenance（基于 main worktree commit `975e27dd`）：

| 目标文件 | 源路径 (main worktree) | 改动说明 |
|----------|----------------------|---------|
| `src/ragbench/retrievers/dense.py` | 同路径 | 无 |
| `src/ragbench/retrievers/reranker.py` | 同路径 | 无 |
| `src/ragbench/methods/classic/naive_rag.py` | 同路径 | prompt 替换为 memory-aware 版本；`method_name` 改为 `naive_rag`；`DEFAULT_PROMPT_TEMPLATE` 中 `Context:` → `Conversation history context:` |
| `src/ragbench/methods/process/rerank_rag.py` | 同路径 | 同上 prompt 替换；`retrieve_top_k` 默认 20，`rerank_top_k` 默认 10；`method_name` 改为 `rerank_rag` |
| `src/ragbench/methods/process/subquery_rag.py` | 同路径 | 回答 prompt 替换同上；分解 prompt（`DECOMPOSE_SYSTEM` / `DECOMPOSE_TEMPLATE`）照搬不做修改；`top_k` 默认 10（per sub-query），`rerank_top_k` 默认 10（merge 后 top-k）；`method_name` 改为 `subquery_rag`；新增 `method_name` 字段到 `SubQueryRAGConfig` |
| `src/ragbench/methods/process/adaptive_rag.py` | 同路径 | 回答 prompt（`ANSWER_SYSTEM`/`ANSWER_TEMPLATE`）替换为 memory-aware `DEFAULT_SYSTEM`/`DEFAULT_PROMPT_TEMPLATE`；`CLASSIFY_SYSTEM`/`CLASSIFY_TEMPLATE` 从泛用 "external information/documents" 适配为 "conversation history/conversation turns"；其余 prompt（`NO_RETRIEVAL`/`NEXT_QUERY`/`EVIDENCE`）照搬不做修改；`top_k` 默认 10；新增 `_format_context()`；`method_name` 改为 `adaptive_rag` |
| `src/ragbench/methods/process/ircot.py` | 同路径 | CoT/回答 prompt 适配 conversation history；`_format_context()` 移除 `"Wikipedia Title:"` 前缀；`top_k` 默认 6 → 10；`max_context_docs` 默认 15 → 25；新增 `method_name` 字段 `ircot`。当前实现另按 IRCoT 源码对齐中间 query、纯推理句过滤和停止条件；prepare metadata 由方法提供，runner 统一记录 sample/corpus 级 ingest latency。详见 [`ircot_rag.md`](ircot_rag.md)。 |

## 14B 实验

### 模型与配置

- **模型**: Qwen2.5-14B-Instruct，FP16，TP=2（GPU 4,7），端口 8008
- **模型配置**: `configs/models/qwen25-14b-instruct-vllm.yaml`
- **实验 YAML**: `configs/experiments/*_14b.yaml`（42 个），方法配置 `configs/methods/*_14b.yaml`（5 个 memory 方法）
- **启动命令**: `bash start_llm_14b.sh`
- **评估**: simplify 统一用 7B（`http://localhost:8006/v1`），和 7B 实验保持同一 simplifier

### 运行命令

完整串行脚本：`bash run_14b_experiments.sh`（RAG 15 组 + Memory locomo 5 组 = 20 组）

每个实验的独立命令格式（以 naive_rag 为例）：
```bash
.venv/bin/python scripts/run_naive_rag_locomo.py --config configs/experiments/naive_rag_locomo_14b.yaml
.venv/bin/python scripts/run_naive_rag_longmemeval.py --config configs/experiments/naive_rag_longmemeval_14b.yaml
.venv/bin/python scripts/run_naive_rag_longmemeval.py --config configs/experiments/naive_rag_longmemeval_sample100_14b.yaml
```

Memory 方法使用对应 venv：
```bash
.venv-mem0/bin/python    scripts/run_memorybank_locomo.py --config configs/experiments/memorybank_locomo_14b.yaml
.venv-mem0/bin/python    scripts/run_mem0_locomo.py       --config configs/experiments/mem0_locomo_14b.yaml
.venv-mem0_g/bin/python  scripts/run_mem0_g_locomo.py     --config configs/experiments/mem0_g_locomo_14b.yaml
.venv-letta/bin/python   scripts/run_memgpt_letta_locomo.py --config configs/experiments/memgpt_letta_locomo_14b.yaml
.venv-letta/bin/python   scripts/run_memgpt_letta_locomo.py --config configs/experiments/memgpt_letta_workflow_locomo_14b.yaml
```

> **Memory 方法中需要 tool_choice 的方法（mem0_g, memgpt_letta）需使用 `start_llm_14b_tool.sh` 启动的 vLLM（port 8009），运行时传入 `--llm-base-url http://localhost:8009/v1 --memory-llm-base-url http://localhost:8009/v1`。不需要 tool_choice 的方法（mem0, memorybank, naive_rag 等）使用 `start_llm_14b.sh`（port 8008）。

### run_id 格式

```
{method}__{dataset}__qwen2.5-14b-instruct__seed42__top10__{timestamp}
```

- RAG: method = `naive_rag` / `rerank_rag` / `subquery_rag` / `adaptive_rag` / `ircot`
- Memory: method = `memorybank` / `mem0` / `mem0_g` / `memgpt_letta` / `memgpt_letta_wf`
- Dataset: `locomo` / `longmemeval` / `longmemeval-sample100`

memgpt_letta 的 workflow 模式通过 `method.overrides.method_name: memgpt_letta_wf` 与 retrieval_prompt 模式区分。

### 评估命令

## 72B 实验

### 模型与配置

- **模型**: Qwen2.5-72B-Instruct，FP16，TP=2 + PP=3（GPU 1-6），端口 8010
- **模型配置**: `configs/models/qwen25-72b-instruct-vllm.yaml`
- **实验 YAML**: `configs/experiments/*_72b.yaml`（15 个 RAG 实验）
- **启动命令**: `bash start_llm_72b.sh`（无 tool-call）
- **评估**: simplify 统一用 7B，和 7B/14B 实验保持同一 simplifier

### 运行命令

完整串行脚本：`bash run_72b_rag_experiments.sh`（RAG 15 组）

每个实验的独立命令格式（以 naive_rag 为例）：
```bash
.venv/bin/python scripts/run_naive_rag_locomo.py --config configs/experiments/naive_rag_locomo_72b.yaml
.venv/bin/python scripts/run_naive_rag_longmemeval.py --config configs/experiments/naive_rag_longmemeval_72b.yaml
.venv/bin/python scripts/run_naive_rag_longmemeval.py --config configs/experiments/naive_rag_longmemeval_sample100_72b.yaml
```

其他 RAG 方法同理，替换脚本名和 YAML 即可：
```bash
# Rerank RAG
.venv/bin/python scripts/run_rerank_rag_locomo.py --config configs/experiments/rerank_rag_locomo_72b.yaml
.venv/bin/python scripts/run_rerank_rag_longmemeval.py --config configs/experiments/rerank_rag_longmemeval_72b.yaml
.venv/bin/python scripts/run_rerank_rag_longmemeval.py --config configs/experiments/rerank_rag_longmemeval_sample100_72b.yaml

# SubQuery RAG
.venv/bin/python scripts/run_subquery_rag_locomo.py --config configs/experiments/subquery_rag_locomo_72b.yaml
.venv/bin/python scripts/run_subquery_rag_longmemeval.py --config configs/experiments/subquery_rag_longmemeval_72b.yaml
.venv/bin/python scripts/run_subquery_rag_longmemeval.py --config configs/experiments/subquery_rag_longmemeval_sample100_72b.yaml

# Adaptive RAG
.venv/bin/python scripts/run_adaptive_rag_locomo.py --config configs/experiments/adaptive_rag_locomo_72b.yaml
.venv/bin/python scripts/run_adaptive_rag_longmemeval.py --config configs/experiments/adaptive_rag_longmemeval_72b.yaml
.venv/bin/python scripts/run_adaptive_rag_longmemeval.py --config configs/experiments/adaptive_rag_longmemeval_sample100_72b.yaml

# IRCoT
.venv/bin/python scripts/run_ircot_rag_locomo.py --config configs/experiments/ircot_rag_locomo_72b.yaml
.venv/bin/python scripts/run_ircot_rag_longmemeval.py --config configs/experiments/ircot_rag_longmemeval_72b.yaml
.venv/bin/python scripts/run_ircot_rag_longmemeval.py --config configs/experiments/ircot_rag_longmemeval_sample100_72b.yaml
```

### run_id 格式

```
{method}__{dataset}__qwen2.5-72b-instruct__seed42__top10__{timestamp}
```

### 评估命令

> simplify 用 7B（`http://localhost:8005/v1`），15 组可并行。

```bash
# ========== LOCOMO ==========

# naive_rag
bash scripts/eval_memory_predictions.sh \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/naive_rag__locomo__qwen2.5-72b-instruct__seed42__top10__20260707-0959.jsonl \
    --benchmark locomo \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8005/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# rerank_rag
bash scripts/eval_memory_predictions.sh \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/rerank_rag__locomo__qwen2.5-72b-instruct__seed42__top10__20260707-1113.jsonl \
    --benchmark locomo \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8005/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# subquery_rag
bash scripts/eval_memory_predictions.sh \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/subquery_rag__locomo__qwen2.5-72b-instruct__seed42__top10__20260707-1235.jsonl \
    --benchmark locomo \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8005/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# adaptive_rag
bash scripts/eval_memory_predictions.sh \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/adaptive_rag__locomo__qwen2.5-72b-instruct__seed42__top10__20260707-1448.jsonl \
    --benchmark locomo \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8005/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# ircot
bash scripts/eval_memory_predictions.sh \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/ircot__locomo__qwen2.5-72b-instruct__seed42__top10__20260707-1620.jsonl \
    --benchmark locomo \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8005/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# ========== LME full ==========

# naive_rag
bash scripts/eval_memory_predictions.sh \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/archive/20260817_additional_superseded_runs/predictions/naive_rag__longmemeval__qwen2.5-72b-instruct__seed42__top10__20260707-1029.jsonl \
    --benchmark longmemeval \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8005/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# rerank_rag
bash scripts/eval_memory_predictions.sh \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/archive/20260817_additional_superseded_runs/predictions/rerank_rag__longmemeval__qwen2.5-72b-instruct__seed42__top10__20260707-1143.jsonl \
    --benchmark longmemeval \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8005/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# subquery_rag
bash scripts/eval_memory_predictions.sh \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/archive/20260817_additional_superseded_runs/predictions/subquery_rag__longmemeval__qwen2.5-72b-instruct__seed42__top10__20260707-1348.jsonl \
    --benchmark longmemeval \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8005/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# adaptive_rag
bash scripts/eval_memory_predictions.sh \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/archive/20260817_additional_superseded_runs/predictions/adaptive_rag__longmemeval__qwen2.5-72b-instruct__seed42__top10__20260707-1523.jsonl \
    --benchmark longmemeval \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8005/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# ircot
bash scripts/eval_memory_predictions.sh \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/archive/20260817_additional_superseded_runs/predictions/ircot__longmemeval__qwen2.5-72b-instruct__seed42__top10__20260707-1747.jsonl \
    --benchmark longmemeval \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8005/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# ========== LME sample100 ==========

# naive_rag
bash scripts/eval_memory_predictions.sh \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/archive/20260817_additional_superseded_runs/predictions/naive_rag__longmemeval-sample100__qwen2.5-72b-instruct__seed42__top10__20260707-1105.jsonl \
    --benchmark longmemeval \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8005/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# rerank_rag
bash scripts/eval_memory_predictions.sh \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/archive/20260817_additional_superseded_runs/predictions/rerank_rag__longmemeval-sample100__qwen2.5-72b-instruct__seed42__top10__20260707-1226.jsonl \
    --benchmark longmemeval \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8005/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# subquery_rag
bash scripts/eval_memory_predictions.sh \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/archive/20260817_additional_superseded_runs/predictions/subquery_rag__longmemeval-sample100__qwen2.5-72b-instruct__seed42__top10__20260707-1437.jsonl \
    --benchmark longmemeval \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8005/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# adaptive_rag
bash scripts/eval_memory_predictions.sh \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/archive/20260817_additional_superseded_runs/predictions/adaptive_rag__longmemeval-sample100__qwen2.5-72b-instruct__seed42__top10__20260707-1608.jsonl \
    --benchmark longmemeval \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8005/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# ircot
bash scripts/eval_memory_predictions.sh \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/archive/20260817_additional_superseded_runs/predictions/ircot__longmemeval-sample100__qwen2.5-72b-instruct__seed42__top10__20260707-1919.jsonl \
    --benchmark longmemeval \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8005/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```
