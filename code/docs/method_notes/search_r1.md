# Search-R1 方法记录

## 1. 实现目标

本实现复用作者公开的 Search-R1 训练权重，只复现 inference-time 的
reasoning/search loop，不重新训练 Search-R1，也不把它退化成普通的
“先检索、后回答” RAG。

一次运行的结构是：

```text
question
  -> trained Search-R1 policy
  -> <think> ... <search>query</search>
  -> unified local retriever
  -> <information>...</information>
  -> policy continues
  -> <answer>...</answer>
```

Search-R1 checkpoint 同时负责 reasoning、决定是否搜索、生成 query、消费
检索结果以及最终回答。我们不会让它只做 query generator，再交给另一个
vanilla Qwen 回答。

## 2. 参考资料

### 论文

- [Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning](https://arxiv.org/abs/2503.09516)
- [An Empirical Study on Reinforcement Learning for Reasoning-Search Interleaved LLM Agents](https://arxiv.org/abs/2505.15117)

第一篇论文是 Search-R1 的主要方法来源；第二篇论文和官方 v0.3 日志用于
确认后续实验版本和训练设置。训练机制在本项目中仍归类为 outcome-based
online RL；v0.3 的 format reward 作为 checkpoint provenance 记录，但不把
它归类为 step-wise/process-reward 方法。

### 官方代码

- [官方 Search-R1 repository](https://github.com/PeterGriffinJin/Search-R1)
- [官方 inference demo: `infer.py`](https://github.com/PeterGriffinJin/Search-R1/blob/main/infer.py)
- [官方 rollout generation loop](https://github.com/PeterGriffinJin/Search-R1/blob/main/search_r1/llm_agent/generation.py)

实现时优先参考了官方 `infer.py` 和 `generation.py`，没有根据其他项目的
ReAct 格式重新猜测协议。

### 模型权重

默认权重为：

```text
PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-it-em-grpo-v0.3
```

本地目标目录：

```text
/raid5/zhiyangli/model/SearchR1-nq_hotpotqa_train-qwen2.5-7b-it-em-grpo-v0.3
```

其中 `it` 是必须保留的 Instruct 版本标记。adapter 初始化时会读取本地
`config.json`，并检查 `_name_or_path` 是否为
`Qwen/Qwen2.5-7B-Instruct`；如果误放入 base checkpoint，则直接报错。

## 3. Model-facing protocol

默认 prompt 不是自行设计的 Search-R1 新 prompt，而是根据官方
[`infer.py`](https://github.com/PeterGriffinJin/Search-R1/blob/main/infer.py)
中的 prompt 原文迁移到本项目：

下面为了可读性分行展示；代码中的 `SEARCH_R1_PROMPT` 实际使用与官方一致
的连续空格字符串，并保留最后的换行。

```text
Answer the given question.
You must conduct reasoning inside <think> and </think> first every time you get new information.
After reasoning, if you find you lack some knowledge, you can call a search engine by <search> query </search> and it will return the top searched results between <information> and </information>.
You can search as many times as your want.
If you find no further external knowledge needed, you can directly provide the answer inside <answer> and </answer>, without detailed illustrations. For example, <answer> Beijing </answer>.
Question: {question}
```

### Memory / QA prompt audit

Search-R1 默认沿用官方 prompt；MSRS-Story 实验配置单独覆盖为 long-form prompt。
检索对象包括：

```text
memory bench: conversation turns
document-QA: benchmark reference documents
```

这个 prompt 没有显式要求“只回答短语”、没有独立的 final-answer token limit，
也没有调用外部 answer LLM。`without detailed illustrations` 和 `Beijing` 示例
会带来一定的简洁倾向，但它们属于官方 Search-R1 protocol，而不是本项目新增的
MSRS 短答案约束。历史主表 MSRS run 使用上述官方短答案倾向 prompt；其指标和预测保留原样。
当前 MSRS 配置改用 long-form prompt：保留 <think>、<search>、<information>、
<answer> 协议，将短答案示例替换为完整覆盖相关细节和关系的要求，与 StepSearch
的 MSRS 回答指令对齐。Search-R1 仍自行生成答案，不引入独立 reader。生成预算
2048 不变；正式配置 observation 预算仍为 500，obs2048 诊断配置仍为 2048。
2026-11-05 的 long-form CPU-embedding run 已完成并作为主表结果；同日 GPU6 embedding
run 仅用于 latency 对照，不替换主表结果。历史 run 和 artifacts 均保留。

模型可见的标签保持为：

```text
<think>...</think>
<search>query</search>
<information>Doc 1(Title: ...) ...</information>
<answer>...</answer>
```

检索结果也沿用作者的语义格式：

```text
Doc 1(Title: {title}) {text}
Doc 2(Title: {title}) {text}
```

通过 OpenAI-compatible vLLM completions endpoint 发送时，adapter 先按照
官方方式对初始 user prompt 调用 Qwen tokenizer 的 `apply_chat_template`，
随后把 assistant continuation 和 `<information>` 原样追加到同一个 raw
prompt；不会在每轮把整段历史重新包装成 user message。

## 4. Retrieval migration

第一阶段使用统一的本地 retrieval environment，而不是 Search-R1 官方的
Wikipedia/E5 server：

```text
embedding: sentence-transformers/all-MiniLM-L6-v2
top_k: 3
corpus: benchmark loader 提供的 sample.context_docs
backend: 项目内 DenseRetriever
```

这属于明确的 transfer/generalization setting。Search-R1 policy 和 tool
protocol 不变，只替换 search backend。

实验级 embedding 配置通过：

```yaml
embedder:
  ref: configs/models/all-minilm-l6-v2.yaml
```

memory runner 会根据 `embedder.ref` 构造统一的 DenseRetriever，再把它注入
Search-R1 adapter，并把 embedder 配置写入 run log。`embedding_batch_size` 是
DenseRetriever 的运行参数，不属于 Search-R1 policy config。这样可以在实验层
切换 embedding model，而不必修改 Search-R1 method YAML。

## 5. Memory benchmark protocol

本方法同时支持 conversation-level memory benchmark 和 document-QA benchmark。
两类任务使用同一个 Search-R1 adapter、统一 DenseRetriever 和 vLLM client，
但使用不同的 benchmark runner：

```text
src/ragbench/pipelines/run_memory_benchmark.py
scripts/run_search_r1_memory.py
```

每个 memory sample 先由 `prepare_sample()` 将 conversation history 的
`context_docs` 建立本地 dense index，然后对该 sample 的每个 QA question
执行完整 Search-R1 agent loop。LOCOMO、LongMemEval 和 MAB-LME 都遵循这个
路径。

这里的 `context_docs` 是 benchmark loader 提供的会话 turn 文档；因此官方
prompt 中的 “call a search engine” 在本项目中具体对应“检索当前 memory sample
的 conversation turns”。这是统一本地 retriever 下的 transfer setting，不是
把会话 turn 当成原论文 Wikipedia corpus 的严格复现。

在两类 benchmark 中，Search-R1 都不使用 `answer_prompt_profile`、
`answer_max_tokens` 或外部 answer prompt。`<answer>...</answer>` 仍然是同一个
trained policy turn 的终止动作。QA runner 只会把 MSRS 的 answer profile 应用到
声明为 `answer_stage: external` 或未声明 stage 的方法；Search-R1
和 ReasonRAG 在 method YAML 中声明 `answer_stage: integrated`，因此会
保留自己的 model-facing protocol。

MSRS-Story 的通用 `msrs_story_long_form` external-answer profile 不覆盖
Search-R1 的 integrated answer stage。Search-R1 的 MSRS long-form prompt 由实验
YAML 的 `prompt_template` 显式覆盖，不注入独立的 `answer_max_tokens`。

## 6. 参数说明

### `max_observation_tokens`

现在统一改为 `max_observation_tokens=500`，使用 Search-R1 checkpoint 对应
的 Qwen tokenizer，对整个 serialized observation 做 token-level 截断。这个
数值与官方 Search-R1 observation 配置中的 `max_obs_length=500` 对齐。
原来的 `max_observation_chars=4000` 已移除，不再作为 model-facing 的截断
规则；raw retrieved documents 仍会完整保存到 trace。

官方代码的 `max_obs_length` 是 observation 的 token-level 上限，并在
tokenizer 后截断；当前 adapter 采用同样的语义。官方实现只保留截断后的
observation 注入上下文，同时本项目额外保留完整 retrieval record 以便审计。

官方训练分布的长度背景：Search-R1 官方 `train_grpo.sh` 使用 NQ/Wikipedia 的
passage-level corpus，训练配置为 `data.max_obs_length=500`、
`data.max_response_length=500`、`retriever.topk=3`，并按有限的 search turns
构造 rollout。因此这里的“文档较短”更准确地应理解为：训练后的 policy 长期在
每次最多 500 tokens 的检索 observation 上学习，而不是声称 Wikipedia 原始文档
全部短于 500 tokens。

MSRS-Story 的 1,138 个共享 chapter chunks 使用 Search-R1 checkpoint tokenizer
统计：平均 846 tokens，中位数 735，P90 1,335，最大 7,878 tokens。也就是说，
MSRS 的单个平均 chunk 已经超过 Search-R1 的官方 observation budget，而一次
search 仍返回 3 个 documents；当前 run 的 426 次 retrieval observation 全部
触发了 500-token 截断。该差异是 MSRS 低分的重要 transfer-sensitivity 候选因素。

### MSRS observation-length diagnostic

Search-R1 的主结果仍保留官方对齐的 `max_observation_tokens=500`。建议追加一个
只改变 observation budget 的诊断 run：将 MSRS experiment override 设置为
`max_observation_tokens=2048`，保持 checkpoint、prompt、MiniLM、`top_k=3`、
temperature、`max_search_turns=4` 和 MSRS 的 `max_generation_tokens=2048` 不变。
该 run 不替换主表结果，只用于判断更完整的 chapter evidence 能否改善 F1/ROUGE-L；
run id 建议显式加入 `obs2048`。由于 `max_context_tokens=32768` 且每轮仍受
`_fit_prompt` 保护，2048 是合理的第一档诊断值；若仍明显受限，再考虑 4096，
而不直接把它改成新的默认值。

### Cross-benchmark observation-length check

下面统计来自各 Search-R1 trace 中实际出现的 unique retrieved documents/chunks，
不是对所有底层 corpus 文件的重新抽样；`truncation rate` 是 retrieval record
级别的 `observation_truncated` 比例。可以看到，MSRS 是唯一每次 observation
都被 500-token 上限截断的 benchmark。

| Benchmark | Unique docs seen | Avg doc tokens | P90 doc tokens | Observation truncation |
|---|---:|---:|---:|---:|
| LOCOMO C1--C4 | 788 | 60.0 | 85 | 0/2,010 (0.0%) |
| MAB-LME | 929 | 236.8 | 588 | 293/393 (74.6%) |
| NQ-REAR | 3,010 | 139.9 | 158 | 144/1,232 (11.7%) |
| 2WikiMultihopQA-dev | 4,498 | 108.1 | 230 | 360/1,840 (19.6%) |
| HotpotQA | 3,673 | 118.9 | 201 | 252/1,478 (17.1%) |
| MSRS-Story | 441 | 884.6 | 1,366 | 426/426 (100.0%) |

因此其它 QA benchmark 的绝大多数 retrieved chunks 可以在 500-token observation
内完整呈现；即使发生截断，通常也是 top-3 拼接后的总长度超过上限，而不是单个
chunk 本身远超上限。这解释了为什么同样的 Search-R1 policy 在 NQ-REAR、2Wiki
和 HotpotQA 上仍能正常工作，而 MSRS 更容易丢失情节后半段和跨 chunk 证据。

MAB-LME 是一个例外：trace 中实际检索 chunk 平均约 236.8 tokens、P90 约 588
tokens，但 top-3 拼接后有 293/393（74.6%）次 retrieval observation 超过 500
tokens。虽然 MAB-LME 不是 MSRS 那样的长篇故事摘要任务，仍有必要追加同样的
`obs2048` 诊断，以判断当前 MAB 结果是否也受到 observation budget 的系统性影响。
对应配置为 `configs/experiments/search_r1_mab_lme_obs2048.yaml`；只改变
`max_observation_tokens`，不替换 500-token 主结果。

对各 corpus 进一步检查完整 loader corpus：

| Corpus | Chunks | Avg tokens | Median | P90 | Max |
|---|---:|---:|---:|---:|---:|
| NQ-REAR shared passages | 9,633 | 142.6 | 140 | 162 | 533 |
| GraphRAG-Bench Medical chunks | 687 | 367.3 | 367 | 403 | 533 |
| GraphRAG-Bench Novel chunks | 3,264 | 398.7 | 393 | 463 | 1,213 |

NQ-REAR 的单 passage 较短，继续使用官方对齐的 500-token observation。GraphRAG-Bench
的单 chunk 虽然没有 MSRS 那么长，但每次仍返回 3 个 chunks，平均拼接长度约为
1,100--1,200 tokens，500-token 上限会系统性丢弃后续 chunk 内容。此前因此运行了
Medical/Novel 的 `obs2048` 诊断版本；但为了避免不同方法在长文档 benchmark 上使用
不同的 observation budget，主比较口径仍统一回到 `max_observation_tokens=500`。
Medical/Novel 的 `obs2048` 结果只作为 observation-budget sensitivity diagnostic，
不替换主结果。两者仍保持默认 `max_generation_tokens=1024`，因为这里没有 MSRS
那样的长故事摘要答案要求。

`max_context_tokens=32768` 是本项目按 Qwen2.5-7B 的 32K total context window
设置的 inference safety limit；每次请求的实际 prompt budget 为：

```text
max_context_tokens - max_generation_tokens = 32768 - 1024 = 31744
```

MSRS-Story 的 experiment override 为 `max_generation_tokens=2048`，因此该
benchmark 的实际 prompt budget 是 `32768 - 2048 = 30720`；其它 benchmark
继续使用默认的 1024 和 31744 prompt budget。

这样为当前 agent turn 的未来生成预留空间，不会出现输入已经占满 32K、却仍
请求额外 1024 tokens 的情况。adapter 自己的 `_fit_prompt` 是 inference-time
safety helper，不是官方同名函数；它沿用官方 rolling state 的“保留最新 token”
方向。官方 v0.3 rollout 的 `max_prompt_length=4096` 与
`max_response_length=500` 是训练/rollout 参数，不直接替代本项目的本地 32K
服务窗口。`max_search_turns=4` 则与官方 `max_turns=4` 对齐。

### Context budget provenance（重要遵循）

Search-R1 与 ReasonRAG 在这里不采用相同数值是有来源依据的。Search-R1 官方公开的
`max_prompt_length=4096` 属于训练/rollout 配置；其 inference 路径没有 ReasonRAG 那种
固定的 `generator_max_input_len` 方法级输入上限。因此本项目按 Qwen2.5-7B-Instruct
原生 32K context 设置 `max_context_tokens=32768`，并从中扣除当前 generation budget。

对应地，ReasonRAG 遵循作者 inference 配置中的 `generator_max_input_len=8192`，所以其
主实验使用 8192。这个差异是“官方方法级 inference setting”与“项目 serving safety limit”
的区别，不是 Search-R1 或 ReasonRAG 的漏配。若要比较 context budget 本身的影响，建议
将 ReasonRAG 的 32K 配置作为独立 diagnostic/ablation；不要直接覆盖当前主结果。

## 7. Generation setting

Search-R1 的一次 generation call 同时可能包含：

```text
think + search query
```

或者在最终轮包含：

```text
think + answer
```

所以 `max_generation_tokens` 是“每个 agent turn 的生成上限”，不是一个
只用于最终短答案的上限。如果强行设为 128，模型可能还没
完成 reasoning 或闭合 search tag 就被截断，造成 protocol failure。

当前评测设置：

```yaml
temperature: 0.0
max_generation_tokens: 1024
max_observation_tokens: 500
```

选择理由：

1. `temperature=0` 与项目其他 benchmark 的确定性评测约定一致；
2. `1024` 保留给 Search-R1 一个完整的 reasoning/search turn；
3. LOCOMO、LongMemEval、MAB-LME、2Wiki 和 NQ-REAR 使用 1024，因为这里是
   agent turn 上限，不是单独的 final-answer 上限；
4. MSRS-Story 是长答案 benchmark，因此通过
   `configs/experiments/search_r1_docqa_msrs_story.yaml` 单独 override 为
   `max_generation_tokens=2048`。这是对数据集答案长度的实验设置适配，不是
   修改 Search-R1 全局默认值。

### 最终答案阶段

Search-R1 没有独立的 final-answer LLM 阶段。`<answer>...</answer>` 是同一个
trained policy generation turn 的终止动作；因此本方法不设置
独立的 `answer_max_tokens`，只设置整个 agent turn 的
`max_generation_tokens`。默认值为 1024；MSRS-Story 使用 2048，因为
`<think>` reasoning 和 `<answer>` 长答案共享同一个 completion budget。最终
答案由 tag parser 提取，不做额外的 post-hoc token 截断。

MSRS-Story 的 260 条 gold answer 使用 Search-R1 tokenizer 统计后，P50 约
240 tokens、P95 约 606 tokens、最大 668 tokens。虽然 1024 理论上覆盖 gold
答案，但还要为同一 generation 中的 reasoning、tags 和 protocol 留空间；因此
MSRS 使用 2048，以降低 reasoning + long-form answer 被截断的风险。其它
benchmark 不跟随这个例外，继续使用默认 1024，保证设置变更可审计。

官方 `infer.py` 的 demo 使用 `max_new_tokens=1024`、`temperature=0.7`、
sampling；官方 v0.3 veRL 配置则使用 `max_response_length=500`、
`max_prompt_length=4096` 和 rollout temperature 1。我们保留 demo 的
1024 agent-turn budget，将 temperature 改为 0 作为项目统一评测约定，并将
context safety limit 单独设为 Qwen 的 32K window。

## 8. Runtime environment

推理分为两个进程/环境：

### Model server

使用项目已有的：

```text
.venv-local-llm
```

它负责启动 vLLM 并加载 7B checkpoint。当前环境已有 vLLM、Transformers
和 PyTorch，不需要安装官方 Search-R1 的 veRL 训练环境。

### 启动 Search-R1 专用 vLLM 服务

不要把 vanilla `Qwen2.5-7B-Instruct` 服务当作 Search-R1 policy 服务。真正的
Search-R1 smoke/evaluation 必须直接加载训练后的 v0.3 checkpoint：

```bash
CUDA_VISIBLE_DEVICES=2 \
TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 \
.venv-local-llm/bin/python -m vllm.entrypoints.openai.api_server \
  --model /raid5/zhiyangli/model/SearchR1-nq_hotpotqa_train-qwen2.5-7b-it-em-grpo-v0.3 \
  --served-model-name /raid5/zhiyangli/model/SearchR1-nq_hotpotqa_train-qwen2.5-7b-it-em-grpo-v0.3 \
  --host 0.0.0.0 \
  --port 8005 \
  --max-model-len 32768
```

`--served-model-name` 与 `configs/models/search-r1-qwen25-7b-it-v0.3-vllm.yaml`
中的 `model` 保持一致，避免 OpenAI-compatible 请求因 model id 不匹配而失败。
`--max-model-len 32768` 与本项目的 Qwen2.5 context safety limit 对齐；它不是
Search-R1 训练 rollout 的 `max_prompt_length`。

启动后先检查：

```bash
curl http://127.0.0.1:8005/v1/models
```

返回的 model id 应该是上面的 Search-R1 checkpoint 路径，而不是
`/raid5/zhiyangli/model/Qwen2.5-7B-Instruct`。

### Benchmark runner

如果 vLLM 已经作为独立服务运行，benchmark runner 可以使用：

```text
.venv
```

当前 memory benchmark runner 读取 LOCOMO、LongMemEval 和 MAB-LME 的 JSON/JSONL
数据，不依赖 HotpotQA/TriviaQA 的 parquet loader。也可以在已经安装本项目
依赖的 `.venv-local-llm` 中运行 runner，但模型服务和 runner 逻辑上仍应分开
记录。

官方 README 中的 `searchr1` 环境是用于训练/官方 rollout 的旧版组合
（Python 3.9、vLLM 0.6.3、veRL、FlashAttention），当前 inference-only
迁移不直接复用它。

运行 benchmark runner 还需要：

```text
transformers          # 加载 Qwen tokenizer，执行 observation/context 截断
本地 Search-R1 目录    # checkpoint config、权重和 tokenizer
```

当前项目没有 `third_party/search-r1` submodule，也没有
`envs/search-r1.yml`；这是有意的，因为本项目不 vendoring 官方训练仓库，
只通过官方 repository、官方 inference/rollout 代码和 HF checkpoint 复现
inference protocol。环境说明以 `envs/README.md` 的 `.venv` / `.venv-local-llm`
为准。

## 9. Code layout

```text
src/ragbench/methods/agentic/search_r1.py
    prompt、tag parser、agent loop、retrieval injection、trace logging

configs/methods/search_r1.yaml
    method-level defaults

configs/models/search-r1-qwen25-7b-it-v0.3-vllm.yaml
    OpenAI-compatible vLLM endpoint

configs/experiments/search_r1_locomo.yaml
    LOCOMO memory benchmark wiring

configs/experiments/search_r1_mab_lme.yaml
    MemoryAgentBench LongMemEval-S wiring

scripts/run_search_r1_memory.py
    conversation-level memory benchmark runner

scripts/run_document_qa_memory.py
    document-QA benchmark runner；通过 shared-retriever 接口注入 DenseRetriever

tests/unit/test_methods/test_search_r1.py
    parser、multi-turn search、malformed output、checkpoint guard tests
```

每条 trace 保存 raw model output、parsed trajectory、search queries、原始
retrieved documents、final answer、token usage 和 latency。解析失败不会被
静默转换成空答案。

## 10. Current status and smoke test

完成模型下载并启动 vLLM 后，先使用 1 个 LOCOMO sample、5 个问题验证：

```bash
python scripts/run_search_r1_memory.py \
  --config configs/experiments/search_r1_locomo.yaml \
  --n-samples 1 \
  --max-questions 5
```

非法 action 也按照官方 loop 追加 invalid-action observation 并继续生成，
而不是立即把 malformed output 当成最终答案。开始完整 benchmark 前需要
确认：checkpoint 加载、search tag 解析、至少两轮 search、observation 注入、
invalid-action retry、answer tag 解析以及 trace 中的统计字段均正常。

### LOCOMO 正式运行（排除 c5）

LOCOMO 的 category 5 是 adversarial questions。本项目正式 Search-R1 运行通过
experiment 中的 `include_categories: [1, 2, 3, 4]` 排除 c5；runner 会在每个
sample 内过滤 QA items，检索和回答代码本身不做额外的 category 特判。

先启动 Search-R1 v0.3 专用 vLLM 服务（端口 8007），确认 `/v1/models` 返回的
model id 是 Search-R1 checkpoint，然后运行：

```bash
CUDA_VISIBLE_DEVICES='' \
TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 \
.venv/bin/python -u scripts/run_search_r1_memory.py \
  --config configs/experiments/search_r1_locomo.yaml \
  --llm-base-url http://127.0.0.1:8007/v1 \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id search_r1__locomo__qwen25-7b-it-v0.3__cat1-4__full__20260918
```

该命令不设置 `--n-samples` 或 `--max-questions`，因此运行全部 LOCOMO
conversation samples，但只评测 category 1--4。`CUDA_VISIBLE_DEVICES=''` 只
限制 runner 侧的本地 MiniLM embedding 不占用 vLLM GPU；LLM 请求仍发送到
独立的 8007 服务。

### MAB-LME、2Wiki、NQ-REAR 串行正式运行

这三个实验使用同一个 8007 Search-R1 v0.3 服务，按以下顺序串行执行：

```bash
# 1. MAB-LME：5 contexts / 300 questions，memory runner
CUDA_VISIBLE_DEVICES='' TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 \
.venv/bin/python -u scripts/run_search_r1_memory.py \
  --config configs/experiments/search_r1_mab_lme.yaml \
  --llm-base-url http://127.0.0.1:8007/v1 \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id search_r1__mab_lme__qwen25-7b-it-v0.3__n300__seed42__top3__20260918

# 2. 2WikiMultihopQA-dev：1000 questions，document-QA runner
CUDA_VISIBLE_DEVICES='' TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 \
.venv/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/search_r1_docqa_2wikimultihopqa.yaml \
  --llm-base-url http://127.0.0.1:8007/v1 \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id search_r1__2wikimultihopqa-dev__qwen25-7b-it-v0.3__n1000__seed42__top3__20260918

# 3. NQ-REAR：1000 questions / 9633 shared passages，shared-corpus QA runner
CUDA_VISIBLE_DEVICES='' TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 \
.venv/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/search_r1_docqa_nq_rear.yaml \
  --llm-base-url http://127.0.0.1:8007/v1 \
  --scope shared \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id search_r1__nq_rear__qwen25-7b-it-v0.3__n1000__seed42__top3__20260918
```

2Wiki 的 parquet loader 需要 `pyarrow`；项目 `.venv` 已安装与其他环境一致
的 `pyarrow==22.0.0`，因此三个 run 统一使用 `.venv`。NQ-REAR 明确使用
shared scope，2Wiki 则按每题携带的本地 Wikipedia passages 建立检索索引。
串行执行时应在前一个 run 的 metrics 文件生成后再启动下一个；三个 run 都
使用统一的 MiniLM retriever 和 `top_k=3`。

### MSRS-Story、HotpotQA 串行正式运行

项目中的 GraphRAG-Bench subset 名称是 `novel` 和 `medical`；下面这一组命令
对应的是另外两个 document-QA benchmark：MSRS-Story 和 HotpotQA。两者也
使用统一的 MiniLM retriever 和 `top_k=3`，但 corpus scope 不同：MSRS-Story
使用共享 chapter corpus，HotpotQA 使用每题自带的十篇 passages。

```bash
# 1. MSRS-Story：260 questions / 1138 shared documents
CUDA_VISIBLE_DEVICES='' TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 \
.venv/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/search_r1_docqa_msrs_story.yaml \
  --llm-base-url http://127.0.0.1:8007/v1 \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id search_r1__msrs_story__qwen25-7b-it-v0.3__gen2048__n260__seed42__top3__20260919

# 2. HotpotQA：1000 questions / 10 passages per question
CUDA_VISIBLE_DEVICES='' TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 \
.venv/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/search_r1_docqa_hotpotqa.yaml \
  --llm-base-url http://127.0.0.1:8007/v1 \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id search_r1__hotpotqa__qwen25-7b-it-v0.3__n1000__seed42__top3__20260919
```

正式串行脚本为：

```bash
bash scripts/run_search_r1_serial_msrs_hotpot.sh
```

### MSRS-Story long-answer prompt rerun (2026-11-05)

The prompt was updated in `configs/experiments/search_r1_docqa_msrs_story.yaml`
to request a complete answer with relevant details and relationships. The run
retains the previous formal settings: 260 samples, seed 42, Search-R1 v0.3 on
port 8007, MiniLM retrieval with `top_k=3`, and `max_generation_tokens=2048`.
As in the prior run, `CUDA_VISIBLE_DEVICES=''` keeps the local MiniLM embedder
on CPU while NQ-REAR prepare is using GPU 7. The new run uses a distinct ID so
the prior artifacts are preserved.

```bash
cd /home/lhz/code/LLM-KnowledgeArena
tmux new-session -d -s search-r1-msrs-prompt-20261105 \
  'cd /home/lhz/code/LLM-KnowledgeArena && CUDA_VISIBLE_DEVICES="" TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 .venv/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/search_r1_docqa_msrs_story.yaml --llm-base-url http://127.0.0.1:8007/v1 --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results --run-id search_r1__msrs_story__qwen25-7b-it-v0.3__prompt-longform__gen2048__n260__seed42__top3__20261105 2>&1 | tee /raid5/zhiyangli/LLM-KnowledgeArena-Results/logs/search_r1__msrs_story__qwen25-7b-it-v0.3__prompt-longform__gen2048__n260__seed42__top3__20261105.console.log'
```

### Observation-length diagnostic serial run

根据各 benchmark 的 document/chunk 长度与实际 trace 截断率，追加以下四个
`obs2048` 诊断 run：MAB-LME、GraphRAG-Bench Medical、GraphRAG-Bench Novel、
MSRS-Story。历史诊断相对于当时的基准保持 checkpoint、MiniLM、`top_k=3`、prompt、temperature 和
其它 agent-loop 参数不变，只把整体 serialized observation 上限从 500 改为
2048；已有 500-token 主结果不覆盖。NQ-REAR 不在本轮重跑，因为其 9,633 个
shared passages 平均仅 142.6 tokens，原配置足够。

正式串行脚本：

```bash
bash scripts/run_search_r1_serial_obs2048.sh
```

顺序固定为：

```text
MAB-LME → GraphRAG-Bench Medical → GraphRAG-Bench Novel → MSRS-Story
```

对应配置分别为：

```text
configs/experiments/search_r1_mab_lme_obs2048.yaml
configs/experiments/search_r1_docqa_graphrag_bench_medical_obs2048.yaml
configs/experiments/search_r1_docqa_graphrag_bench_novel_obs2048.yaml
configs/experiments/search_r1_docqa_msrs_story_obs2048.yaml
```

### MSRS-Story GPU embedding comparison (2026-11-05)

This run repeats the completed long-form prompt run with the same 260 test
questions, seed 42, Search-R1 v0.3 service on port 8007, MiniLM model, `top_k=3`,
and `max_generation_tokens=2048`. The only intended change is the runner-side
embedding device: `CUDA_VISIBLE_DEVICES=6` exposes physical GPU 6 to the runner.
The model endpoint remains the same separate vLLM service. Results and logs use
a distinct run ID and do not overwrite the CPU run.

GPU 6 was already heavily loaded when this run was prepared (about 95% utilization
and 2.5 GiB free), so record its shared load when comparing latency; this is a
CPU-versus-GPU run comparison under the available GPU conditions, not an isolated
device microbenchmark.

```bash
cd /home/lhz/code/LLM-KnowledgeArena
tmux new-session -d -s search-r1-msrs-gpu6-20261105 \
  'cd /home/lhz/code/LLM-KnowledgeArena && CUDA_VISIBLE_DEVICES=6 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 .venv/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/search_r1_docqa_msrs_story.yaml --llm-base-url http://127.0.0.1:8007/v1 --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results --run-id search_r1__msrs_story__qwen25-7b-it-v0.3__prompt-longform__gpu6-embed__gen2048__n260__seed42__top3__20261105 2>&1 | tee /raid5/zhiyangli/LLM-KnowledgeArena-Results/logs/search_r1__msrs_story__qwen25-7b-it-v0.3__prompt-longform__gpu6-embed__gen2048__n260__seed42__top3__20261105.console.log'
```

Monitor with `tmux capture-pane -p -t search-r1-msrs-gpu6-20261105:0 -S -40`
and inspect the `metrics/` and `logs/` files under the result directory after
completion.

Completed: 260/260 questions, `n_errors=0`. Compared with the CPU embedding run
above, GPU6 reduced wall clock from 1410.53 s to 1376.90 s (33.63 s, 2.4%),
prepare latency from 11.146 s to 1.808 s (9.338 s), and summed inference latency
from 1398.82 s to 1374.05 s (24.770 s, 1.8%). Quality was effectively unchanged
(F1 0.21950 vs 0.21934; ROUGE-L 0.13568 vs 0.13560). GPU6 was shared with a
high-utilization vLLM process during the run, so the total-latency difference is
indicative only; it does not isolate embedding device effects from GPU contention
or normal remote generation variance.

### GraphRAG-Bench obs500 main-comparison rerun

经过与 MAB-LME、MSRS-Story 的 observation 对比后，主比较统一采用 Search-R1
官方训练配置对应的 `max_observation_tokens=500`。因此 Medical 和 Novel 都需要
使用 500-token 版本；此前的 Medical/Novel `obs2048` run 不删除，保留作为诊断。
两项实验使用同一 checkpoint、MiniLM retriever、`top_k=3`、prompt 和 agent loop，
只恢复默认 observation budget，并按顺序串行运行：

```text
GraphRAG-Bench Medical → GraphRAG-Bench Novel
```

启动脚本（8007、项目 `.venv`）：

```bash
bash scripts/run_search_r1_serial_graphrag_obs500.sh
```

这里必须显式使用 `--scope shared`。GraphRAG-Bench 的每个问题都携带同一份
subset corpus；如果省略该参数，runner 默认会按 sample scope 反复建立索引，导致
prepare latency 和总时间严重膨胀，并且不会走自动 long-form metrics 路径。

对应 run id 为：

```text
search_r1__graphrag_bench_medical__qwen25-7b-it-v0.3__obs500__shared__n1000__seed42__top3__20260920
search_r1__graphrag_bench_novel__qwen25-7b-it-v0.3__obs500__shared__n1000__seed42__top3__20260920
```

### MAB-LME simplified evaluation（Qwen2.5-7B-Instruct @ 8011）

Search-R1 的 MAB-LME 生成结果使用与其它 memory 方法一致的
`eval_memory_predictions.sh` 后处理。原始 Search-R1 policy 是 v0.3 trained
checkpoint；这里只用 8011 上的 vanilla `Qwen2.5-7B-Instruct` 做答案简化，
不改变原始 prediction，也不重新生成 Search-R1 trajectory。评估使用项目的
`.venv-eval`，并保留 raw 与 simplified lexical/semantic metrics。

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=7 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 \
  PYTHONUNBUFFERED=1 \
  PYTHON_BIN=/home/lhz/code/LLM-KnowledgeArena/.venv-eval/bin/python

/home/lhz/code/LLM-KnowledgeArena/scripts/eval_memory_predictions.sh \
  --benchmark mab_lme \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/search_r1__mab_lme__qwen25-7b-it-v0.3__n300__seed42__top3__20260918.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --simplify \
  --simplify-base-url http://127.0.0.1:8011/v1 \
  --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

### LOCOMO/MAB-LME simplified evaluation（Qwen2.5-7B-Instruct @ 8010）

LOCOMO 的 Search-R1 raw predictions 此前没有完成简化评估；MAB-LME 原先使用
8011 评估过一次。为统一后处理环境，2026-09-20 使用 8010 串行评估两者，仍然
只简化 prediction，不重新运行 Search-R1 trajectory：

```bash
bash scripts/run_search_r1_memory_eval_8010.sh
```

顺序为 LOCOMO（C1--C4）→ MAB-LME。评估使用 `.venv-eval`，本地语义指标使用
GPU7；8010 只承担 vanilla Qwen2.5-7B-Instruct 的答案简化。

8010 的 `/v1/models` 应返回 `/raid5/zhiyangli/model/Qwen2.5-7B-Instruct`。
评估报告写入 `reports/`，文件名与 prediction run id 相同。
