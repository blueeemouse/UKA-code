# ReAct

## MAB LME（7B 正式运行）

```bash
.venv/bin/python scripts/run_react_longmemeval.py \
    --config configs/experiments/react_mab_lme.yaml
```

端口：8010，与其它快速方法串行复用。这里使用 ReAct 自身的文本 action 协议，不依赖 vLLM native tool-call。结果输出到 `/raid5/zhiyangli/LLM-KnowledgeArena-Results`，不手动指定 `run_id`。

### MAB-LME 评测

```bash
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
bash scripts/eval_memory_predictions.sh --benchmark mab_lme --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/react__mab_lme__qwen2.5-7b-instruct__seed42__steps6__20260728-1144.jsonl --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results --simplify --simplify-base-url http://localhost:8009/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

ReAct agent that alternates Thought/Action/Observation steps over each sample's
local evidence pool. Uses lexical keyword scoring to select and inspect
context documents via Search and Lookup tools.

## Control Flow

Each query runs a multi-step agent loop (up to `max_steps`):

1. **Thought**: LLM generates reasoning + one action from `{Search, Lookup, Finish}`.
2. **Parse**: Regex extracts the action (`Search[query]`, `Lookup[keyword]`, `Finish[answer]`).
3. **Observation**: The action is executed against the sample's `context_docs` pool.
4. **Repeat**: The full prompt (Question + all prior Thoughts/Observations) grows each step.

If parsing fails: a repair prompt asks the LLM to retry with the correct format
(max one repair per step). If the repair also fails, the step produces an
`Invalid action` observation and the loop continues.

When the agent emits `Finish[answer]`, the loop ends early. If it reaches
`max_steps` without finishing, a fallback prompt asks for a short answer
based on all accumulated observations.

### Prompt Structure

The core prompt includes three hardcoded HotpotQA-style few-shot examples to
demonstrate the Search/Lookup/Finish grammar:

```
Question: <3-shot example 1 with Search → Lookup → Finish>
Question: <3-shot example 2 with Search → Search → Finish>
Question: <3-shot example 3 with Search → Search → Finish>

Question: <actual user question>
Thought 1: ...
Action 1: ...
Observation 1: ...
```

All LLM calls use `temperature=0.0` (deterministic). Per-step generation is
limited by `max_tokens_per_step` and stopped at `Observation N:` to prevent the
LLM from hallucinating observations.

## Source and Memory-Benchmark Adaptation

Migrated directly from the main branch (`src/ragbench/methods/agentic/react.py`).
Changes:

- Added `method_name` ("react") and `answer_max_tokens` (128) to `ReActConfig`.
- Fallback answer uses `answer_max_tokens` instead of hardcoded 64 tokens.
- Core agent loop, lexical scoring (`_score`), prompt templates (`PROMPT_PREFIX`,
  `SYSTEM_PROMPT`, `REACT_EXAMPLES`), and three-shot examples are unchanged.
- Per-QA episode reset (`reset_episode`) prevents state leakage across multiple
  QAs within the same sample (see Bug Fixes below).

### Bug Fixes vs Main Branch

- **Episode state isolation**: Each `answer()` call resets the `LocalEvidenceEnv`
  episode state (`current_doc`, `lookup_idx`, `tool_calls`, `retrieved`) so that
  multiple QAs in the same sample do not share agent state.
- **Trace snapshots**: `Trace.retrieved_docs`, `reasoning_steps`, and `tool_calls`
  are saved as list/dict copies to prevent mutation by subsequent QAs.
- **Fallback prompt in trace**: When fallback is triggered, the actual
  `final_prompt` is written to `Trace.prompt` instead of just the interactive
  prompt.

## Parameter Conventions

| Parameter | Default | Description |
|---|---|---|
| `max_steps` | 6 | Maximum Thought/Action/Observation cycles |
| `max_tokens_per_step` | 128 | LLM generation cap per step |
| `answer_max_tokens` | 128 | Token limit for fallback final answer |
| `temperature` | 0.0 | Sampling temperature (deterministic) |
| `observation_chars` | 900 | Max chars of a document shown in an observation |

## Retrieval

ReAct does **not** use dense embeddings. It performs lexical retrieval via
`LocalEvidenceEnv`:

- **Search[query]**: Scores every document in `sample.context_docs` using
  exact title match (+10), substring match (+5/+3), and token overlap.
  Returns the single best match, previewed to `observation_chars` characters.
- **Lookup[keyword]**: Scans the current document for sentences containing
  the keyword, returning them one at a time (sequential pagination).

This means ReAct requires no embedding model and no `embedder` section in
experiment YAML.

## LME 14B 退步分析：Prompt Mismatch 导致大量弃答

LME full 上 14B 的 simplified F1 仅 0.107，远低于 7B 的 0.179。trace 分析显示根因是
**14B 跳过检索直接弃答**：

| | LME 7B | LME 14B | LOCOMO 7B | LOCOMO 14B |
|---|---|---|---|---|
| Search 平均步数 | 1.2 | **0.6** | 1.3 | 1.4 |
| 0 次 Search 比例 | 19.6% | **61.8%** | 0.5% | 1.9% |

LME 14B 有 61.8% 的题目完全没做任何 Search，第一反应就是
`"I don't have any information about..."` → `Finish[Insufficient information]`。

### 根因：Few-shot 示例与题目风格不匹配

React 的 3-shot 示例全部来自 HotpotQA，是第三人称百科知识查询
（"Pavel Urysohn"、"Arthur's Magazine"、"Guitars for Wounded Warriors"）。
这些示例教会 agent：看到事实性问题 → Search → 找答案。

但 LME 的题目全部是第一人称个人历史（"How long was I in Korea?"、
"What brand of shampoo do I currently use?"、"How many years older is my grandma
than me?"），与示例的第三人称百科风格完全不同。

- **7B**：对 prompt 服从性强，机械照搬示例模式 → 不论问题风格，照搜不误 → 能检索到对话上下文中的答案。
- **14B**：对 prompt 语义更敏感，感知到第一人称个人问题与百科示例的
  工具使用模式不匹配 → 认为 Search 工具不适用于此类查询 → 直接弃答。

LOCOMO 上 14B 没有这个问题，因为 LOCOMO 的问题提及具体人名
（Caroline、Melanie），与 HotpotQA 示例的命名实体风格更接近，
14B 将其归类为"可搜索的事实查询"。

### 启示

这是 ReAct 这类 agent-based 方法的内在局限：**agent 是否使用工具取决于
LLM 对问题类型与 few-shot 示例一致性的判断**。更强的模型反而更容易因
prompt mismatch 而误判"不需要检索"。与之对比，RAT 的强制多步 pipeline
不依赖 LLM 自主决策是否检索，因此不存在此类退化。

## Run Commands

### 7B (port 8005, GPU 2)

```bash
# LOCOMO
.venv/bin/python scripts/run_react_locomo.py --config configs/experiments/react_locomo.yaml

```

## Evaluation

Requires `export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1` before running.

### Answer Metrics (simplify via port 8006)

```bash
# 7B LOCOMO
bash scripts/eval_memory_predictions.sh \
  --benchmark locomo \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/react__locomo__qwen2.5-7b-instruct__seed42__steps6__20260725-0249.jsonl \
  --simplify --simplify-base-url http://localhost:8006/v1

```

### Retrieval Recall

```bash
# 7B LOCOMO
.venv/bin/python scripts/eval_retrieval_recall.py \
  --benchmark locomo \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/react__locomo__qwen2.5-7b-instruct__seed42__steps6__20260725-0249.jsonl \
  --traces /raid5/zhiyangli/LLM-KnowledgeArena-Results/traces/react__locomo__qwen2.5-7b-instruct__seed42__steps6__20260725-0249.jsonl \
  --data-path /raid5/zhiyangli/benchmark/locomo/data/locomo10.json

```

## Llama 3 70B-Instruct LOCOMO（正式运行）

ReAct 使用 lexical retrieval，不依赖 embedding 服务。

```bash
CUDA_VISIBLE_DEVICES='' PYTHONUNBUFFERED=1 .venv/bin/python scripts/run_react_locomo.py --config configs/experiments/react_locomo_llama3_70b_instruct.yaml
```

## Llama 3 70B-Instruct MAB LME（正式运行）

```bash
CUDA_VISIBLE_DEVICES='' PYTHONUNBUFFERED=1 .venv/bin/python scripts/run_react_longmemeval.py --config configs/experiments/react_mab_lme_llama3_70b_instruct.yaml
```
## Llama 3 70B-Instruct 结果评估

对任一 70B LOCOMO 或 MAB-LME run，填写实际的 `RID` 与 `BENCHMARK`（`locomo` 或 `mab_lme`）后运行：

```bash
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; RID=<run_id>; BENCHMARK=<locomo|mab_lme>; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' bash scripts/eval_memory_predictions.sh --benchmark "$BENCHMARK" --predictions "$R/predictions/$RID.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8009/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

### 2026-08-10：已选 70B run 的 simplified 重评估

LoCoMo（C1--C4）RID：`react__locomo__meta-llama-3-70b-instruct__seed42__steps6__20260730-2242`；MAB-LME RID：`react__mab_lme__meta-llama-3-70b-instruct__seed42__steps6__20260801-2153`。用 8009 Qwen2.5-7B-Instruct 的 `--simplify` 重新评估；仅 LoCoMo 加 `--categories 1,2,3,4`。

## 2026-08-14：Qwen2.5-14B 刷新（MAB-LME + LoCoMo）

本轮 answer LLM 为 Qwen2.5-14B-Instruct @ `8006`；LoCoMo prediction 已仅含 C1--C4。

```bash
CUDA_VISIBLE_DEVICES=0 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 .venv/bin/python scripts/run_react_longmemeval.py --config configs/experiments/react_mab_lme_14b.yaml
CUDA_VISIBLE_DEVICES=0 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 .venv/bin/python scripts/run_react_locomo.py --config configs/experiments/react_locomo_14b.yaml
```

正式 RID：MAB-LME `react__mab_lme__qwen2.5-14b-instruct__seed42__steps6__20260814-1246`；LoCoMo `react__locomo__qwen2.5-14b-instruct__seed42__steps6__20260814-1252`。

```bash
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 bash scripts/eval_memory_predictions.sh --benchmark mab_lme --predictions "$R/predictions/react__mab_lme__qwen2.5-14b-instruct__seed42__steps6__20260814-1246.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8009/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 bash scripts/eval_memory_predictions.sh --benchmark locomo --predictions "$R/predictions/react__locomo__qwen2.5-14b-instruct__seed42__steps6__20260814-1252.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8009/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```
