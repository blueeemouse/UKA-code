# IRCoT RAG

## 2026-09-17：时间戳输入的 7B controller 命令

普通方法直接使用原始 runner，一次加载完整数据集；LLM 使用 `8006`，本地 embedding 使用 GPU7：

```bash
CUDA_VISIBLE_DEVICES=7 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 .venv/bin/python -u scripts/run_ircot_rag_locomo.py --config configs/experiments/ircot_rag_locomo.yaml --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results --run-id ircot__locomo__qwen25-7b__ctx-ts-v1__20260917-single-gpu --llm-base-url http://127.0.0.1:8006/v1 --device cuda:0
CUDA_VISIBLE_DEVICES=7 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 .venv/bin/python -u scripts/run_ircot_rag_longmemeval.py --config configs/experiments/ircot_rag_mab_lme.yaml --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results --run-id ircot__mab_lme__qwen25-7b__ctx-ts-v1__20260917-single-gpu --llm-base-url http://127.0.0.1:8006/v1 --device cuda:0
```

## MAB LME（7B 正式运行）

```bash
.venv/bin/python scripts/run_ircot_rag_longmemeval.py \
    --config configs/experiments/ircot_rag_mab_lme.yaml
```

端口：8010，与其它快速方法串行复用。结果输出到 `/raid5/zhiyangli/LLM-KnowledgeArena-Results`，不手动指定 `run_id`。

### MAB-LME 评测

```bash
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
bash scripts/eval_memory_predictions.sh --benchmark mab_lme --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/ircot__mab_lme__qwen2.5-7b-instruct__seed42__top10__20260728-1049.jsonl --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results --simplify --simplify-base-url http://localhost:8010/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

IRCoT (Interleaving Retrieval with Chain-of-Thought) 来自 Trivedi et al.。核心思路：检索不是一次性的，而是与推理交替进行——每步检索后用检索到的上下文生成一句推理，再用最近一条有效推理句作为下一次检索的 query，如此循环直到得出答案。

## Memory Benchmark 迁移适配

memory bench 中的检索对象不是抽象的字符串，而是统一的 `Document`：

- LoCoMo：每个对话 turn 一个 `Document`，`title` 是 session，`text` 是 speaker 和 turn 内容；
- LongMemEval/MAB-LME：每个 session turn 一个 `Document`，`title` 是 session id，`text` 是 role 和内容；
- runner 在 sample 级别调用 `prepare_sample()`，方法将这些 `Document` 建立为当前 sample 的检索 corpus。

因此可以沿用 main 的 paragraph/document 检索逻辑，但 evidence 的展示必须保留 session/turn 语义，不能使用 Wikipedia 领域文本。实际检查两个 benchmark 后，`Document.title` 都是 session 标识而不是语义标题：LoCoMo 使用 `session_1`、`session_2` 等，MAB-LME 使用 `session_0`、`session_1` 等；`Document.text` 则包含 speaker/role 和 turn 内容。

### Prompt 适配（memory-domain 保留）

main 的 prompt 包含 HotpotQA/2Wiki 的 Wikipedia few-shot 示例和 `Wikipedia Title:` 指令；这些内容不直接迁移到 memory bench。已确定不使用：

- Wikipedia few-shot 示例；
- Wikipedia page title 指令；
- 与 Wikipedia 页面检索绑定的额外指令。

不使用 `Wikipedia Title:`；现有 memory evidence 的 `[i] Title: session_N` 格式可以继续保留。main 的 IRCoT prompt builder 本身也没有把 timestamp 加入 prompt，因此这里不存在需要迁移的 timestamp 逻辑。CoT 继续使用原来的 memory-domain prompt；最终回答也继续使用 memory-domain Chat prompt，但只向 reader 提供累计 evidence 和原问题，不提供中间 CoT。中间 CoT 仅用于下一轮检索 query 的构造；不迁移 Wikipedia few-shot，也不使用 continuation transport。

### 2026-09-09 IRCoT 控制流对齐（历史版本已实施）

对齐参照：

- 检索 query：`/raid5/lhz/code/all_rag/ircot/commaqa/inference/ircot.py` 中 `RetrieveAndResetParagraphsParticipant.query()`；
- CoT 生成：同文件中的 `StepByStepCOTGenParticipant.query()`；
- 退出控制：同文件中的 `StepByStepExitControllerParticipant.query()`；
- 实际 IRCoT 配置：`/raid5/lhz/code/all_rag/ircot/base_configs/ircot_qa_flan_t5_xxl_hotpotqa.jsonnet`。

当前实现的目标行为如下：

1. **移除 sufficiency judge**：删除实验性 `SUFFICIENCY_*` prompt、相关配置、额外 LLM 调用以及 `trace.extra["sufficiency_checks"]`；这不是原始 IRCoT 源码的控制流。
2. **使用源码式 query**：第一轮使用移除 WH 词后的原始问题；后续使用最近一条有效的 CoT 句子，而不是“原始问题 + 全部累积推理”。源码会过滤以 `thus`、`therefore`、`hence`、`so` 等开头的纯推理句以及简单算术推理句；如果没有有效句子，则回退到原始问题。
3. **保留源码式 CoT 输入**：每次生成下一条 CoT 时，输入仍然包含累积检索上下文、原始问题和截至当前的全部 CoT。这部分当前实现已经基本对齐，只保留 memory benchmark 的上下文格式。
4. **恢复 answer marker**：CoT prompt 不再禁止最终答案标记；如果首句匹配源码使用的 `answer is` 模式（例如 `So the answer is: ...`），立即停止迭代。
5. **保留硬上限**：达到 `max_steps` 时停止。空生成作为防御性停止条件，并在 trace 中记录停止原因。

上述内容对应当前已经完成的 dense/chat 版本；后续 main 对齐会作为新的实现阶段，不覆盖历史结果的解释。

### 2026-09-14 main 对齐（已实施）

以下内容已经适配；prompt 的 memory-domain 文本保持原实现：

1. **检索 backend**：DenseRetriever 改为 main 的标题+正文 BM25；保留 `top_k=10`，并保留当前 sample 级 prepare 生命周期。
2. **query/filter 控制流**：继续使用原问题（移除 WH 词）和最近一条有效 reasoning 句作为 query；使用 main 的纯推理句过滤、WH 词过滤、近重复段落判断和长段落过滤实现。
3. **文档合并**：累计 evidence 上限改为 15；新段落超过 600 词时跳过；title 和正文均高度相似的段落不重复追加。
4. **句子切分**：项目 `.venv` 安装 `spacy==3.8.14` 和 `en_core_web_sm==3.8.0`，使用 main 同款 parser-backed 英文句子切分；只有模型/ spaCy 不可用时才回退到 spaCy `blank("en") + sentencizer` 或正则首句。
5. **停止与答案抽取**：保留最大步数、空生成和 answer marker 停止；同时采用 main 的 `answer is` 匹配和最终答案抽取逻辑，支持带/不带冒号的形式；Chat 调用也使用 `stop=["\\n"]` 对齐单行输出边界。
6. **LLM transport**：保持原 memory runner 的 Chat Completion（system + user prompt），因为原 prompt 在末尾包含生成说明/`Answer:`，不迁移 main 的 text-completion continuation 接口。
7. **最终 reader**：对齐 main 的信息流，只使用累计 evidence 和原问题，不把中间 reasoning 放入最终回答 prompt；同时保留 memory-domain 的 conversation-history 格式、回答指令和 Chat transport，不迁移 Wikipedia reader prompt 或 continuation transport。
8. **参数**：`max_steps=10`、`max_context_docs=15`、`max_tokens_per_step=300`；`top_k=10` 和 `answer_max_tokens=128` 保持 memory bench 约定；`temperature=0.0` 保持不变。
9. **上下文预算**：使用本地模型 tokenizer 对 system+user prompt 加生成预算进行检查，当前 Qwen2.5-7B 服务配置为 `model_context_tokens=32768`；如果某次发送前仍超预算，只截断发送给模型的 serialized context，并在 trace 中记录，不修改累计 `retrieved_docs` 或检索逻辑。无本地 tokenizer 的测试 client 会跳过该检查。
10. **ingest metadata**：继续保留现有 `prepare_with_metadata`、sample/corpus scope、prepare latency 和 token 字段。IRCoT prepare 不调用 LLM，因此 token 仍记录为 `not_applicable`/`null`。

helper 使用 main 同款 `rapidfuzz.fuzz.ratio`；项目 `.venv` 已安装 `rapidfuzz==3.14.6`。`para_to_text` 的 350 词截断仍不迁移。

上下文 fitting 只发生在 LLM 请求发送前，目的是避免服务因 context overflow 报错；它不等同于检索阶段的 evidence 截断。`jinja2` 和 `tokenizers` 已作为直接项目依赖声明，用于本地 chat-template tokenizer 计数。

### Evidence 长度处理

main 的 `para_to_text(title, para, 350)` 会在格式化 evidence 时把每段最多保留 350 个词；同时 `_merge_docs()` 会跳过超过 600 词的段落。这个设计主要服务于 Wikipedia paragraph：限制单个段落占用的上下文窗口，避免少数长段落挤压 few-shot、问题和生成预算。

memory bench 不直接搬运 350 词截断：对话 turn 需要保留完整内容，尾部可能包含日期、数量或结论。只保留 main 的超过 600 词过滤。抽样检查中，LoCoMo 的最长 turn 为 81 词；MAB-LME 的一个样本最长 turn 为 648 词，其中 332 个 turn 超过 350 词、2 个超过 600 词，因此在 MAB 上强行截断会实际丢失不少尾部信息。当前 evidence 继续使用完整 memory turn。

### Ingest metadata

`IRCoTRAG.prepare_sample()` 记录文档数、chunk 数以及 token 使用状态。历史 dense 版本的 prepare 阶段执行 embedding/indexing；目标 BM25 版本只执行本地索引。两者都不调用 LLM，因此 `prepare_llm_*_tokens` 使用 `null`，并将 `prepare_token_usage_source` 标记为 `not_applicable`。

QA runner 会围绕实际的 `prepare_sample()` 或 `prepare_corpus()` 调用测量 `prepare_latency_ms`，并按生命周期写入 `metadata/{run_id}.jsonl`：逐题 corpus 每个 sample 一条，共享 corpus 每个 corpus 一条。汇总 metrics 同时记录 ingest record 数、错误数和 latency 总/平均值。

当前版本不使用 few-shot，prompt 文本沿用原来的 memory-domain CoT/reader prompt，runner 固定使用原来的 Chat Completion。

### Smoke validation（2026-09-09）

已使用 Qwen2.5-7B-Instruct（端口 8009）完成短 smoke。结果只用于验证执行链路，不代表正式 benchmark 效果。

| 场景 | 样本/问题 | ingest scope | `prepare_latency_ms` | token 口径 |
|------|-----------|--------------|----------------------|------------|
| LoCoMo memory | 1 / 1 | sample | 583.64 ms | `not_applicable` |
| MAB-LME | 1 / 1 | sample | 988.45 ms | `not_applicable` |
| MultiHop-RAG QA | 1 / 1 | corpus | 397.23 ms | `not_applicable` |
| GraphRAG-Bench medical QA | 1 / 1 | corpus | 346.53 ms | `not_applicable` |

IRCoT 的 ingest 只执行本地 BM25 indexing，不调用 LLM，因此不会产生可从 LLM API 获取的 ingest token；metadata 仍明确记录 `prepare_token_usage_available=false`、`prepare_llm_call_count=0` 和各 token 字段为 `null`。回答阶段 token 仍记录在 trace 和 metrics 中。

### Continuation smoke（2026-09-14，旧 dense 版本）

使用 Qwen2.5-7B-Instruct（8006）的 `/completions` 接口，在 CPU embedding 环境下各运行 1 个 sample/问题；该 smoke 只验证 Completion transport、无 few-shot prompt、停止链路和 metadata 落盘，不代表正式效果。

| 场景 | 结果 | CoT/回答 token | ingest latency | 备注 |
|------|------|----------------|----------------|------|
| LoCoMo | 请求成功，结果非空 | 20 | 1239.73 ms | 单题回答带有额外上下文片段，后续需调 prompt/抽取 |
| MAB-LME | `50 hours/week`（gold `50`） | 124 | 5782.05 ms | 请求和最终回答链路正常 |

LoCoMo run：`/tmp/ircot-continuation-smoke/ircot_continuation_locomo_smoke_cpu_20260914_retry`；MAB-LME run：`/tmp/ircot-continuation-smoke/ircot_continuation_mab_lme_smoke_cpu_20260914`。

### BM25 + 原 memory prompt smoke（2026-09-14）

使用 8006 的 Chat Completion 接口、main 对齐后的本地 BM25、原 memory-domain prompt，运行 1 个 LoCoMo sample/问题：

| 场景 | 结果 | CoT/回答 token | ingest latency | ingest token |
|------|------|----------------|----------------|--------------|
| LoCoMo | 返回 `yesterday`，无 runner/API 错误 | 231 completion / 11320 prompt | 79.87 ms | `not_applicable`，0 calls |
| MAB-LME | 返回 `50`，gold 为 `50` | 413 completion / 69528 prompt | 1483.87 ms | `not_applicable`，0 calls |

临时 run：`/tmp/ircot-bm25-smoke/ircot_bm25_chat_locomo_smoke_20260914`、`/tmp/ircot-bm25-smoke/ircot_bm25_chat_mab_smoke_20260914`。该 smoke 同时确认 BM25 标题+正文检索、近重复/长段落过滤链路、原 prompt 和 sample 级 ingest metadata 均能工作。

安装 `spacy==3.8.14` 后先用 spaCy fallback 各运行 1 个问题：LoCoMo 返回 `yesterday`（ingest `85.997 ms`），MAB-LME 返回 `50`（ingest `1667.621 ms`），两次均正常完成。随后已将 freeze 中的 `en_core_web_sm==3.8.0` 模型包安装到项目 `.venv`，当前 IRCoT 会实际加载 main 同款 parser-backed splitter；模型路径为 `.venv/lib/python3.11/site-packages/en_core_web_sm`。

使用该模型再次进行 LoCoMo 1 题 smoke，返回仍为 `yesterday`，无错误，ingest latency 为 `215.723 ms`。

### 参数约定（当前实现）

| 参数 | 值 | 说明 |
|------|---|------|
| `top_k` | 10 | 每步检索 10 篇文档（与 naive 对齐） |
| `max_steps` | 10 | 对齐 main 的最多检索-推理循环 |
| `max_context_docs` | 15 | 对齐 main 的累计 evidence 上限 |
| `max_tokens_per_step` | 300 | 对齐 main 的中间 CoT 最大 tokens |
| `answer_max_tokens` | 128 | 最终回答最大 tokens |
| `temperature` | 0.0 | 所有 LLM 调用 |

> 当前参数表不包含 sufficiency judge；`sufficiency_max_tokens` 和 `sufficiency_temperature` 仅存在于历史过渡 commit `509cdef5`。

### 运行命令

以下命令使用当前 BM25/Chat Completion 入口；配置中的旧 embedder 字段暂时保留以兼容实验配置，但 IRCoT runner 不会加载 embedding 模型。

```bash
# 7B LOCOMO (answer LLM port 8006; IRCoT uses local BM25, no embedding service)
source .venv/bin/activate && CUDA_VISIBLE_DEVICES=0 python scripts/run_ircot_rag_locomo.py \
  --config configs/experiments/ircot_rag_locomo.yaml \
  --llm-base-url http://localhost:8006/v1

# 14B LOCOMO (port 8009)
source .venv/bin/activate && python scripts/run_ircot_rag_locomo.py \
  --config configs/experiments/ircot_rag_locomo_14b.yaml \
  --llm-base-url http://localhost:8009/v1

# LME sample100
source .venv/bin/activate && python scripts/run_ircot_rag_longmemeval.py \
  --config configs/experiments/ircot_rag_longmemeval_sample100.yaml

# LME full
source .venv/bin/activate && python scripts/run_ircot_rag_longmemeval.py \
  --config configs/experiments/ircot_rag_longmemeval.yaml
```

当前 7B LoCoMo 和 MAB-LME 实验配置将本地 `all-MiniLM-L6-v2` embedding 固定在 `cuda:0`；8006 的 Qwen2.5-7B answer service 使用物理 GPU 2。其它 IRCoT 配置如需运行，应按实际资源显式设置 embedder `device`。

本轮 7B MAB-LME 使用以下命令将 answer LLM 临时切换到 8006：

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/run_ircot_rag_longmemeval.py \
  --config configs/experiments/ircot_rag_mab_lme.yaml \
  --llm-base-url http://localhost:8006/v1
```

## 与 Adaptive RAG 的关系

IRCoT 可以看作是 Adaptive RAG 的 multi-step 策略的简化版——不做分类，所有问题都走迭代检索。区别在于：

- **IRCoT**：第一轮使用移除 WH 词后的问题，后续使用最近一条有效 CoT 句子作为检索 query，并过滤纯推理句；检索-推理交替，不需要额外的 evidence extraction/query planning。
- **Adaptive multi-step**：先检索 → 提取 evidence → 用 planner 生成下一个 query → 再检索，有两个额外的 LLM 调用（evidence extraction + query planning）。

IRCoT 更精简，LLM 调用更少，但可能不如 Adaptive 的 planning + extraction 精确。

## 14B 实验

Qwen2.5-14B-Instruct, FP16, TP=2, port 8008。

```bash
.venv/bin/python scripts/run_ircot_rag_locomo.py --config configs/experiments/ircot_rag_locomo_14b.yaml
.venv/bin/python scripts/run_ircot_rag_longmemeval.py --config configs/experiments/ircot_rag_longmemeval_14b.yaml
.venv/bin/python scripts/run_ircot_rag_longmemeval.py --config configs/experiments/ircot_rag_longmemeval_sample100_14b.yaml
```

> simplify 评估统一用 7B (`--simplify-base-url http://localhost:8006/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct`)。
> 完整串行脚本见 `run_14b_experiments.sh`。

### 评估命令

```bash
bash scripts/eval_memory_predictions.sh \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/ircot__locomo__qwen2.5-14b-instruct__seed42__top10__20260621-0616.jsonl \
    --benchmark locomo \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8008/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# LME full
bash scripts/eval_memory_predictions.sh \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/ircot__longmemeval__qwen2.5-14b-instruct__seed42__top10__20260621-0634.jsonl \
    --benchmark longmemeval \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8008/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# LME sample100
bash scripts/eval_memory_predictions.sh \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/ircot__longmemeval-sample100__qwen2.5-14b-instruct__seed42__top10__20260621-0646.jsonl \
    --benchmark longmemeval \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8008/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

## Llama 3 70B-Instruct LOCOMO（正式运行）

```bash
CUDA_VISIBLE_DEVICES='' PYTHONUNBUFFERED=1 .venv/bin/python scripts/run_ircot_rag_locomo.py --config configs/experiments/ircot_rag_locomo_llama3_70b_instruct.yaml
```

## Llama 3 70B-Instruct MAB LME（正式运行）

```bash
CUDA_VISIBLE_DEVICES='' PYTHONUNBUFFERED=1 .venv/bin/python scripts/run_ircot_rag_longmemeval.py --config configs/experiments/ircot_rag_mab_lme_llama3_70b_instruct.yaml
```
## Llama 3 70B-Instruct 结果评估

对任一 70B LOCOMO 或 MAB-LME run，填写实际的 `RID` 与 `BENCHMARK`（`locomo` 或 `mab_lme`）后运行：

```bash
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; RID=<run_id>; BENCHMARK=<locomo|mab_lme>; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' bash scripts/eval_memory_predictions.sh --benchmark "$BENCHMARK" --predictions "$R/predictions/$RID.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8009/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

### 2026-08-10：已选 70B run 的 simplified 重评估

LoCoMo（C1--C4）RID：`ircot__locomo__meta-llama-3-70b-instruct__seed42__top10__20260730-2327`；MAB-LME RID：`ircot__mab_lme__meta-llama-3-70b-instruct__seed42__top10__20260801-1950`。用 8009 Qwen2.5-7B-Instruct 的 `--simplify` 重新评估；仅 LoCoMo 加 `--categories 1,2,3,4`。
## 2026-08-16：Qwen2.5-14B 刷新结果评估

使用 Qwen2.5-7B-Instruct @ `8006` 做 simplified 评估：

```bash
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; M=/raid5/zhiyangli/model/Qwen2.5-7B-Instruct; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 bash scripts/eval_memory_predictions.sh --benchmark mab_lme --predictions "$R/predictions/ircot__mab_lme__qwen2.5-14b-instruct__seed42__top10__20260814-2345.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8006/v1 --simplify-model "$M"
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; M=/raid5/zhiyangli/model/Qwen2.5-7B-Instruct; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 bash scripts/eval_memory_predictions.sh --benchmark locomo --predictions "$R/predictions/ircot__locomo__qwen2.5-14b-instruct__seed42__top10__20260814-2357.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8006/v1 --simplify-model "$M"
```
