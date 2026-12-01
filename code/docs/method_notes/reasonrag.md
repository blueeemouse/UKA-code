# ReasonRAG 迁移与复现记录

## 结论

本项目接入的是官方公开的完整微调 checkpoint：

```text
reasonrag/Qwen2.5-7B-Instruct-ReasonRAG
/raid5/zhiyangli/model/Qwen2.5-7B-Instruct-ReasonRAG
```

它是基于 `Qwen/Qwen2.5-7B-Instruct` 的 full-parameter DPO 模型。第一阶段不复现 MCTS 数据生成或 DPO 训练，只复现训练后 policy 的 inference loop；FlashRAG 只作为上游实现依赖和协议参考，不作为本项目的运行时依赖。

## 论文与官方实现

- Paper: [Process vs. Outcome Reward: Which is Better for Agentic RAG Reinforcement Learning](https://arxiv.org/abs/2505.14069)
- Code: [Applied-Machine-Learning-Lab/ReasonRAG](https://github.com/Applied-Machine-Learning-Lab/ReasonRAG)
- Model: [reasonrag/Qwen2.5-7B-Instruct-ReasonRAG](https://huggingface.co/reasonrag/Qwen2.5-7B-Instruct-ReasonRAG)
- Training preference data: [reasonrag/RAG_ProGuide](https://huggingface.co/datasets/reasonrag/RAG_ProGuide)

论文给出的 RAG-ProGuide 统计为 4,603 个问题和 13,289 个 preference pairs：PopQA 704、HotpotQA 2,843、2WikiMultihopQA 1,056。文档和实验摘要中的“约 5k”是四舍五入后的 source-question 数量，结果 metadata 同时保存精确值和约数对应关系。

训练环境是 Wiki18 上的 BGE dense retrieval；官方 inference 默认使用 `BAAI/bge-base-en-v1.5`、FAISS Flat、top-k=3。统一实验替换为本项目的 `all-MiniLM-L6-v2` 和 benchmark-specific local corpus。

官方 `my_config.yaml` 的生成配置是 `generator_max_input_len: 8192` 和
`generation_params.max_tokens: 256`。本项目因此将 256 用于 begin/document-analysis/reasoning
阶段；ReasonRAG 在达到迭代上限或解析失败时还有单独的
`answer_generation` 阶段，本项目按统一实验约定将这一阶段限制为 128 token。正常路径如果
在 reasoning 阶段直接产生 answer，仍使用 256，因为答案就是该次中间生成中提取出的结果。

任务级覆盖为：普通短答案 QA 保持 128；LOCOMO 与 MAB-LME memory transfer 使用 256；
MSRS-Story 的 reasoning/intermediate generation 和独立 final answer generation 都使用 2048，
并启用 document-oriented long-form final prompt。MSRS-Story
走 document-QA runner，`memory_mode` 为 false，因此不能依赖 memory-mode prompt 来提供
长答案语义。

`max_context_tokens=8192` 表示每次调用的 user-side generation input 上限，覆盖
`Question`、`Previous Thoughts` 和 `<reference>` 序列化内容，不是只限制检索结果，也不扣除
输出 token。ReasonRAG/FlashRAG 的 vLLM 路径在超长时使用 head+tail 截断：

```python
half = int(max_input_len / 2) - 20
prompt = tokenizer.decode(tokenized_prompt[:half]) + \
         tokenizer.decode(tokenized_prompt[-half:])
```

本适配器保持这一行为。没有设置独立的 `max_observation_tokens`；检索记录和 reference
序列化不做第二次 observation 截断，过长输入统一由上述 prompt fitting 处理。

### Context budget provenance（重要遵循）

ReasonRAG 的 8192 不是 Qwen2.5-7B-Instruct 的原生 context window 上限。该 checkpoint
的模型配置支持 32K context；8192 来自官方 ReasonRAG inference 配置中的
`generator_max_input_len: 8192`。因此本项目保留 8192，属于对作者方法级 inference
setting 的遵循，而不是因为 vLLM 服务端只能处理 8192。

这与 Search-R1 的 32K 配置有意不同：Search-R1 的 `max_prompt_length=4096` 是训练/rollout
参数，官方 inference 路径没有等价的固定 `generator_max_input_len`。本项目因此对 Search-R1
按 Qwen 的 32K serving window 设置 context safety limit。两者的 context budget 不应被视为
漏配；如果需要研究 context budget 对 policy transfer 的影响，应单独运行 ReasonRAG
`max_context_tokens=32768` 的 diagnostic/ablation，并使用独立 run ID，不覆盖当前
protocol-faithful 主结果。

## 原始 inference state machine

官方 `pipeline/reasonrag_pipeline.py` 的 batch inference 不是 MCTS：

```text
begin_reasoning
  ├─ So the answer is <answer>...</answer>     -> finish
  └─ So the next query is <query>...</query>  -> retrieve
       document_analysis
         └─ <evidence>...</evidence>
              reasoning
                ├─ answer -> finish
                └─ next query -> retrieve again
```

保留的 model-facing protocol：

- query generation: `So the next query is <query>query</query>`
- evidence extraction: `Based on the query, the relevant evidence is <evidence>evidence</evidence>`
- final answer: `So the answer is <answer>answer</answer>`
- upstream stop tokens: `<|im_end|>`, `<|endoftext|>`, `</answer>`, `</query>`, `</evidence>`

官方训练/数据生成路径使用 GPT-4o policy model、MCTS 和 SPRE 构造 process-level preferences，再用 LLaMA-Factory 做 DPO；这些组件不进入评测 inference。评测 trace 仍保存每一轮 raw model output、阶段 prompt、query、evidence、retrieval records、answer、token usage 和 latency。

## 项目内迁移

- Adapter: `src/ragbench/methods/agentic/reasonrag.py`
- Method config: `configs/methods/reasonrag.yaml`
- Model serving config: `configs/models/reasonrag-qwen25-7b-instruct-vllm.yaml`
- Smoke/full experiment: `configs/experiments/reasonrag_docqa_hotpotqa.yaml`
- Tests: `tests/unit/test_methods/test_reasonrag.py`

Checkpoint identity has one runtime source: `llm.config.model` in the serving
config. The adapter derives its tokenizer/checkpoint path only from
`llm.model`; there is no second ReasonRAG checkpoint field in the method YAML.

`run_document_qa_memory.py` 支持方法通过 `requires_shared_retriever = True` 声明共享 retriever，ReasonRAG 的 `prepare_sample()` 会把当前 benchmark corpus 放入统一 dense index。这样 QA 后端可换，ReasonRAG 原有的 query/evidence/answer protocol 不换。

Memory benchmark 使用单独的 `scripts/run_reasonrag_memory.py`。它复用 Search-R1 memory runner 的 seed、git、invocation、resolved `run_config` 审计结构，并显式设置：

```text
memory_mode = true
reference_item_label = "Session"
truncate_answer_at_period = false
```

这是一个 transfer setting：检索输入从 Wiki18 passage 换成 conversation turns，但仍保留 ReasonRAG 的状态机、query/evidence/answer tags。统一 QA prompt 将 corpus-specific 的 `Wikipedia documents` 泛化为 `provided documents`；memory prompt 则是单独的项目适配，不是简单把几个 corpus 名称替换掉：

- 保留 ReasonRAG 的 begin-reasoning → search → document-analysis → reasoning → answer-generation agent loop；
- 结合项目内 IRCoT、RAT、NaiveRAG 和 memory document-QA 的 conversation-history / evidence-only 约束；
- 明确要求搜索 speaker、时间、偏好、事件和关系，并保留这些限定信息；
- 对 factoid 使用短答案，对多跳或长文本 memory question 允许输出连贯的 evidence-grounded answer；
- reference 仍使用 ReasonRAG 的 `<reference>` 容器，但 memory runner 内部序列化为编号的 `Session` 条目；条目正文仍保留具体 conversation turn、speaker 和 timestamp。

因此，QA 与 memory 是两个不同的 prompt profile：前者更接近 strict protocol reproduction，后者是保留 agentic protocol 的 conversation-memory transfer prompt。

Memory answer stage 另外区分 short 与 long-form profile，不在同一个 prompt 中混合两套回答指令。
LOCOMO/MAB-LME 默认使用 short profile；需要长答案的 memory benchmark 必须在 experiment
中显式设置 `answer_prompt_profile: long_form`。

### Long-form profile 的适用阶段与限制

`answer_prompt_profile`、`LONG_FORM_ANSWER_GENERATION_PROMPT` 和对应的 2048/long-form
预算都是本项目迁移层的配置，不是 ReasonRAG 官方 prompt。默认 profile 是 `short`。

MSRS-Story experiment 显式设置：

```yaml
max_generation_tokens: 2048
answer_max_tokens: 2048
answer_prompt_profile: long_form
truncate_answer_at_period: false
```

该 profile 会作用于 `begin_reasoning`、`reasoning` 和独立
`answer_generation` 阶段：保留检索 query 简洁的要求，但去掉对最终 answer 必须简短的
限制。如果模型在 `begin_reasoning` 或 `reasoning` 阶段直接产生 answer，也使用 long-form
answer guidance；MSRS experiment 已将这些中间生成的上限设为 2048，并关闭官方短答案
parser 的句号截断，以免多句长答案只保留第一句。

### 答案句号截断

官方 ReasonRAG parser 在提取 `<answer>...</answer>` 后，如果答案中出现句号，会直接保留
第一个句号之前的内容。这是官方源码中的固定后处理行为，并不是生成 token 上限、prompt
截断或检索结果截断。本项目将该行为显式暴露为：

```python
truncate_answer_at_period: bool = True
```

默认值 `true` 用于保持普通短答案 QA 的 strict reproduction；LOCOMO、MAB-LME 和
MSRS-Story 等可能产生多句答案的 long-form / memory transfer 场景设置为 `false`，避免
解析阶段意外丢掉后续句子。

两种 profile 共用官方的 user-side protocol：首轮是 `Question: {question}`，只有已经产生
thought 后才追加 `Previous Thoughts: ...`；带检索结果的轮次使用
`Question: {question}. Reference: <reference>...</reference>`。memory 的会话语义放在
system prompt 和 `Session` reference serialization 中，不改写这些训练期的
`Question:` / `Reference:` 标签。

## 已知差异与 diagnostic fallback

1. 原论文/官方实现的 native retriever 是 BGE-base-en-v1.5 + Wiki18；默认实验是 MiniLM + 本地 corpus，因此属于 trained-policy transfer，而非 strict reproduction。
2. 如果 MiniLM 下出现 query 正常但 evidence 质量异常、search count 极低或性能显著退化，下一步应恢复 BGE + Wiki18 的 native retriever 做 diagnostic；不要修改模型 protocol 或直接删除该方法。
3. HotpotQA、PopQA、2WikiMultihopQA 在 `trace.extra.evaluation_dataset_seen_in_training` 中标记为 seen；其他 benchmark 标记为 unseen。`dataset_name` 会由 experiment runner 注入 method config。

## 启动方式

先启动 ReasonRAG 专用 vLLM（chat endpoint）：

```bash
bash start_reasonrag.sh
```

脚本默认使用 GPU 1、端口 8000，并加载：

```text
/raid5/zhiyangli/model/Qwen2.5-7B-Instruct-ReasonRAG
```

不要把已经运行 vanilla Qwen 的端口直接复用；启动后检查 `/v1/models` 返回的
model id 必须是 ReasonRAG checkpoint 路径。需要换 GPU 或端口时，直接修改
`start_reasonrag.sh` 中对应参数。

然后运行 5 条样本 smoke：

```bash
PYTHONUNBUFFERED=1 .venv/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/reasonrag_docqa_hotpotqa.yaml \
  --n-samples 5 \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id reasonrag__docqa__hotpotqa__smoke5
```

运行 LOCOMO memory smoke：

```bash
PYTHONUNBUFFERED=1 .venv/bin/python -u scripts/run_reasonrag_memory.py \
  --config configs/experiments/reasonrag_locomo.yaml \
  --n-samples 2 \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id reasonrag__locomo__memory-smoke2
```

### 2026-09-19：8008 剩余 benchmark 串行正式运行

2WikiMultihopQA-dev、LOCOMO 和 MAB-LME 已先行完成。剩余 benchmark 使用 8008 上的
`Qwen2.5-7B-Instruct-ReasonRAG`，按以下顺序串行运行：

```text
GraphRAG-Bench Medical -> GraphRAG-Bench Novel -> MSRS-Story -> HotpotQA -> NQ-REAR
```

完整启动命令如下。GraphRAG-Bench、MSRS-Story 和 NQ-REAR 使用 shared corpus；脚本使用
`set -euo pipefail`，任一 benchmark 失败时停止后续任务。每项均保存独立日志和正式结果
artifact。

```bash
cd /home/lhz/code/LLM-KnowledgeArena
export CUDA_VISIBLE_DEVICES=''
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1

OUTPUT_DIR=/raid5/zhiyangli/LLM-KnowledgeArena-Results
MODEL=/raid5/zhiyangli/model/Qwen2.5-7B-Instruct-ReasonRAG
BASE_URL=http://127.0.0.1:8008/v1

set -euo pipefail
run_logged() {
  local log_path="$1"
  shift
  "$@" 2>&1 | tee "$log_path"
}

run_logged /tmp/reasonrag-8008-graphrag-medical-20260919.log \
  .venv/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/reasonrag_docqa_graphrag_bench_medical.yaml \
  --llm-base-url "$BASE_URL" --llm-model "$MODEL" --scope shared \
  --output-dir "$OUTPUT_DIR" \
  --run-id reasonrag__graphrag_bench_medical__qwen25-7b-instruct-dpo__n1000__seed42__top3__20260919

run_logged /tmp/reasonrag-8008-graphrag-novel-20260919.log \
  .venv/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/reasonrag_docqa_graphrag_bench_novel.yaml \
  --llm-base-url "$BASE_URL" --llm-model "$MODEL" --scope shared \
  --output-dir "$OUTPUT_DIR" \
  --run-id reasonrag__graphrag_bench_novel__qwen25-7b-instruct-dpo__n1000__seed42__top3__20260919

run_logged /tmp/reasonrag-8008-msrs-story-20260919.log \
  .venv/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/reasonrag_docqa_msrs_story.yaml \
  --llm-base-url "$BASE_URL" --llm-model "$MODEL" --scope shared \
  --output-dir "$OUTPUT_DIR" \
  --run-id reasonrag__msrs_story__qwen25-7b-instruct-dpo__longform2048__n260__seed42__top3__20260919

run_logged /tmp/reasonrag-8008-hotpotqa-20260919.log \
  .venv/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/reasonrag_docqa_hotpotqa.yaml \
  --llm-base-url "$BASE_URL" --llm-model "$MODEL" \
  --output-dir "$OUTPUT_DIR" \
  --run-id reasonrag__hotpotqa__qwen25-7b-instruct-dpo__n1000__seed42__top3__20260919

run_logged /tmp/reasonrag-8008-nq-rear-20260919.log \
  .venv/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/reasonrag_docqa_nq_rear.yaml \
  --llm-base-url "$BASE_URL" --llm-model "$MODEL" --scope shared \
  --output-dir "$OUTPUT_DIR" \
  --run-id reasonrag__nq_rear__qwen25-7b-instruct-dpo__n1000__seed42__top3__20260919
```
