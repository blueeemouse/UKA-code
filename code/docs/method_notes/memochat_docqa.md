# MemoChat Document-QA 变体

本文记录独立的 `memochat_docqa`。原有 `memochat` conversation-memory adapter 不修改，LoCoMo/MAB-LME 的
复现路径与 prompt 保持不变。通用适配原则见 [memory_to_document_qa.md](memory_to_document_qa.md)。

## 适配判断

MemoChat 的核心机制并不要求 personal conversation：recent buffer、topic segmentation、topic memory、topic
selection、fallback retrieval 和 recent evidence 都可以作用于一题的 reference documents。因此本变体复用这些
机制，只替换 conversation 语义层。

它没有独立的 user profile、assistant knowledge 或 personality extraction 分支；本次不需要额外禁用高层画像。

## 具体替换

- 每个 QA sample 创建独立 runtime；每个 source document 作为一个输入单元，source id 为原始 document id。
- 输入格式改为 `Title + Source + document text`，不伪造 speaker、timestamp 或 dialog id。
- topic segmentation prompt 将 `Task Conversation` / user-bot / chat range 改为 reference documents、文档序号范围和
  factual topic；summary 保留实体、日期、数字、关系及限定条件。
- topic selection 保留 MemoChat 的 option-number 输出协议，仅改为从 reference-document topics 中选择。
- recent buffer 仍保留，作为尚未归纳的 recent documents；它不表示连续对话。
- 最终回答使用统一的 `DOCUMENT_QA_SYSTEM_PROMPT` 与 `DOCUMENT_QA_ANSWER_PROMPT`，不再提示 two speakers、User
  Input、timestamps 或 dialog IDs。
- `retrieved_docs` 仍记录 topic summary、topic documents、recent documents，并保留 `source_ids` provenance。

不修改 `src/ragbench/methods/memory/memochat.py`，不修改第三方代码。

## 参数与长度

当前配置沿用已验证的 Qwen2.5-7B MemoChat 参数：topic summary / selection 的内部温度与 token 上限保持原值，
DocQA 只新增 `top_k=5` 和 `ingest_document_token_budget=28000`。后者使用目标模型 tokenizer 约束单篇渲染文档，
并将截断 source id、原始 token 数和发送 token 数写入 trace；它不声称精确覆盖 MemoChat 私有 prompt。

`tokenizer_encoding=cl100k_base` 刻意保留，与 conversation-memory 版本及 MemoryData 的配置一致；不把
MemoChat 的 memory 版改成 Qwen tokenizer。由于 cl100k_base 对本地 Qwen token 数可能略有低估，DocQA 变体将
`memory_context_window` 设为 `28000`（当前实际服务仍是 Qwen 的 32K context），作为一个保守的逻辑预算。
`_fit_memory_prompt` 会在这个预算中再扣除 summary/retrieval 的生成预留。这个设置只属于 DocQA 变体，换模型时
应在对应 experiment/method variant 中单独调整，不能将它视为所有模型的固定值。

注意：`memory_context_window` 只约束 MemoChat 内部的 topic-summary/topic-selection prompt。DocQA 现在另设
`answer_input_budget_tokens=28000` 和 `answer_tokenizer_model`：最终回答会用目标 answer LLM 的 tokenizer，套上实际
的 system/user chat template 后计数。检索结果仍完整写入 `retrieved_docs`；实际送给 answer LLM 的 prompt 按检索排名
逐个加入，最后一个可部分保留，后面的 passage 丢弃。trace 会记录 before/sent request tokens、实际发送的 doc
rank/id、partial document 和 dropped ranks。这样不改变 conversation MemoChat 的默认路径，也不把
`cl100k_base` 的内部预算误认为最终请求预算。

2026-08-22 的 FRAMES 重跑发现，旧实现的最终 answer 路径没有使用任何截断，qid 137、724 直接因 38,523 input
tokens 超过 Qwen 32K 而返回空答案；该 run 不应作为完整有效结果。修复后需要重新跑 FRAMES，HotpotQA/TriviaQA/
2Wiki 的已有结果未因本次配置变更自动重写。

## 验证与正式命令

先用 HotpotQA、TriviaQA 各做有文档、空 context、较长文档 smoke，检查 topic 输出、fallback、answer 和 source ids。
正式协议与 main RAG 对齐：每个数据集前 1,000 题、`top_k=5`、回答 `temperature=0`、`max_tokens=128`，结果写入
`/raid5/zhiyangli/LLM-KnowledgeArena-Results`。正式运行应串行使用一个 LLM 端口：

```bash
cd /home/lhz/code/LLM-KnowledgeArena
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results
.venv-amem/bin/python scripts/run_document_qa_memory.py --config configs/experiments/memochat_docqa_hotpotqa.yaml --output-dir "$R" --llm-base-url http://localhost:8008/v1 && \
.venv-amem/bin/python scripts/run_document_qa_memory.py --config configs/experiments/memochat_docqa_triviaqa.yaml --output-dir "$R" --llm-base-url http://localhost:8008/v1
```

本轮正式队列使用 `docqa-formal:memochat-8008-n1000`，不手动指定 run ID；实际 run ID 会自动包含
`memochat_docqa`、数据集名、模型名、`n1000`、`seed42` 和 `top5`。

### 2WikiMultihopQA dev（n1000）

2Wiki 每题独立 ingest 10 篇 Wikipedia paragraphs，dataset YAML 固定 dev 前 1,000 题。本次位于 8006 队列，
在 A-MEM 后、Letta 前运行：

```bash
.venv-amem/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/memochat_docqa_twowikimultihopqa.yaml --output-dir "$R" --llm-base-url http://localhost:8006/v1
```

## FRAMES localwiki 正式运行（n172，8006 队列）

MemoChat 没有独立的 `memory_llm_base_url` 或 embedding 配置字段，内部 memory LLM 复用 answer LLM，因此只指定
answer LLM 端口：

```bash
.venv-amem/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/memochat_docqa_frames_localwiki.yaml --output-dir "$R" --llm-base-url http://localhost:8006/v1
```

## GraphRAG-Bench medical / novel（共享 corpus，n1000）

使用 `.venv-amem`、8006，两个 subset 串行执行：

```bash
.venv-amem/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/memochat_docqa_graphrag_bench_medical.yaml --scope subset --output-dir "$R" --llm-base-url http://localhost:8006/v1 --memory-llm-base-url http://localhost:8006/v1 &&
.venv-amem/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/memochat_docqa_graphrag_bench_novel.yaml --scope subset --output-dir "$R" --llm-base-url http://localhost:8006/v1 --memory-llm-base-url http://localhost:8006/v1
```

## MultiHop-RAG 正式运行（共享 corpus，n1000，Qwen 7B）

MemoChat 的内部 memory LLM 复用 answer LLM，且使用本地 fallback embedding，因此不需要额外 embedding API。`--scope shared` 与 main
分支协议一致：先 ingest 一次全局 corpus，再回答 1,000 个问题。

```bash
cd /home/lhz/code/LLM-KnowledgeArena && export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 && R=/raid5/zhiyangli/LLM-KnowledgeArena-Results && .venv-amem/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/memochat_docqa_multihoprag.yaml --n-samples 1000 --scope shared --output-dir "$R" --llm-base-url http://localhost:8009/v1
```

## NQ-HTML 正式运行（n1000，Qwen 7B）

MemoChat 的内部 memory LLM 复用 answer LLM，使用本地 `all-MiniLM-L6-v2`，不需要 embedding API。

```bash
cd /home/lhz/code/LLM-KnowledgeArena && export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 && R=/raid5/zhiyangli/LLM-KnowledgeArena-Results && .venv-amem/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/memochat_docqa_nq_html.yaml --output-dir "$R" --llm-base-url http://localhost:8006/v1 --memory-llm-base-url http://localhost:8006/v1
```

## NQ-REAR 全量运行（2026-09-09，Qwen 7B）

使用 HippoRAG2/REAR 的 9,633 条 shared passages 和 1,000 条 query；`scope=shared`
只 prepare 一次 corpus。MemoChat 使用 `.venv-amem` 的本地 CPU embedding，结果为
`memochat_docqa__nq_rear__qwen25-7b__full__8009__20260909`。

```bash
cd /home/lhz/code/LLM-KnowledgeArena
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
.venv-amem/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/memochat_docqa_nq_rear.yaml \
  --n-samples 1000 --scope shared \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id memochat_docqa__nq_rear__qwen25-7b__full__8009__20260909 \
  --llm-base-url http://localhost:8009/v1 \
  --memory-llm-base-url http://localhost:8009/v1
```

## Qwen2.5-14B HotpotQA 正式运行（n1000）

MemoChat 的内部 memory LLM 复用 answer LLM；本轮统一使用无 tool-call 的 `8007`，本地 embedding
随 `.venv-amem` 使用，不需要额外 embedding API 或 Docker 服务。正式结果写入统一结果目录。

```bash
cd /home/lhz/code/LLM-KnowledgeArena && export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 && R=/raid5/zhiyangli/LLM-KnowledgeArena-Results && .venv-amem/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/memochat_docqa_hotpotqa_14b.yaml --output-dir "$R" --llm-base-url http://localhost:8007/v1
```

## Qwen2.5-14B 2WikiMultihopQA-dev 正式运行（n1000）

本轮使用 `configs/experiments/memochat_docqa_twowikimultihopqa_14b.yaml`；MemoChat 的内部 memory LLM
复用 answer LLM，统一使用无 tool-call 的 `8007`，并继续使用 `.venv-amem` 的 CPU hash embedding/fallback。
run ID 自动生成，结果写入统一结果目录。

```bash
cd /home/lhz/code/LLM-KnowledgeArena && export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 && R=/raid5/zhiyangli/LLM-KnowledgeArena-Results && .venv-amem/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/memochat_docqa_twowikimultihopqa_14b.yaml --output-dir "$R" --llm-base-url http://localhost:8007/v1
```
