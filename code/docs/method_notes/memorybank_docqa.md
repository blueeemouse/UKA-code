# MemoryBank Document-QA 适配说明

## 适配结论

QA 场景使用独立的 `memorybank_docqa` adapter，不修改原有
`memorybank` conversation adapter。原始 MemoryBank 的三类输入：

```text
conversation pair + session summary + personality analysis
```

在每题独立的 QA corpus 中改为：

```text
original document + factual document summary
```

这样保留了 MemoryBank 的核心流程：先用 memory LLM 生成高层摘要，再用
embedding 对 memory candidates 做相似度检索；同时不伪造 speaker、session pair
或用户人格。

## Candidate memory 设计

每个非空 source document 产生：

1. 一条原始 document memory，保留精确实体、日期、数字和限定词；
2. 一条 factual summary memory，摘要成功时才加入。

两类 memory 使用同一个 embedding 空间，共同竞争最终 `top_k`。它们共享原始
`source_id`，trace 的 `memory_type` 会区分 `document` 和 `summary`。因此 top-k
不是“top-k 原文再额外附加摘要”，而是候选 memory 总数上的 top-k；这避免了
无界地把摘要作为额外上下文塞给 answer LLM。

摘要失败时保留原文 memory，并在 `prepare_stats` 中记录失败，不让单个摘要调用
失败导致整道 QA 失败。

## Prompt 变化

- summary prompt 改为“reference document 的事实性摘要”，保留实体、日期、数字、
  关系和限定词；
- 完全移除 personality analysis，因为 QA corpus 没有用户人格或 assistant persona
  语义；
- answer prompt 使用共享的 document-QA prompt，与其它 QA memory adapter 对齐；
- 原有 conversation MemoryBank 的 prompt 和调用路径保持不变。

## 配置与运行

方法配置：`configs/methods/memorybank_docqa.yaml`

实验配置：

- `configs/experiments/memorybank_docqa_hotpotqa.yaml`
- `configs/experiments/memorybank_docqa_triviaqa.yaml`

通用 runner：`scripts/run_document_qa_memory.py`。正式运行时不手动指定 run id，
输出到统一结果目录：

```bash
.venv-amem/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/memorybank_docqa_hotpotqa.yaml --llm-base-url http://localhost:8008/v1 --memory-llm-base-url http://localhost:8008/v1

.venv-amem/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/memorybank_docqa_triviaqa.yaml --llm-base-url http://localhost:8008/v1 --memory-llm-base-url http://localhost:8008/v1
```

正式运行时使用串行大命令，HotpotQA 完成后再运行 TriviaQA：

```bash
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1; .venv-amem/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/memorybank_docqa_hotpotqa.yaml --llm-base-url http://localhost:8008/v1 --memory-llm-base-url http://localhost:8008/v1 && .venv-amem/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/memorybank_docqa_triviaqa.yaml --llm-base-url http://localhost:8008/v1 --memory-llm-base-url http://localhost:8008/v1
```

命令中的 `python -u` 是 unbuffered 模式，使 stdout/stderr 及时刷新到终端和
tmux 日志；它只影响日志可见性，不改变模型调用、参数或实验结果。

当前配置与 QA 适配的其它方法一致：HotpotQA/TriviaQA 各使用 main RAG 对齐的前
1,000 题、`top_k=5`、answer `temperature=0`、`max_tokens=128`。两个数据集应在
同一个 answer LLM 端口上串行执行。

## 可审计字段

每个 trace 的 `retrieved_docs[].metadata` 记录：

- `memory_type`: `document` 或 `summary`；
- `source_ids`: 对应的原始文档 ID；
- `retrieval_rank` 和 `score`。

prepare 统计记录 source document 数量、原文/摘要候选数量、摘要成功/失败数量、
文档截断信息和 ingestion token budget。embedding 与 memory LLM 的 token usage
仍按现有 MemoryBank 约定记录；prepare 阶段的 LLM token usage 不虚报为完整统计。

## 复现注意事项

原始 MemoryBank conversation 版本仍可使用原来的配置和 runner；本适配新增的
`memorybank_docqa` 名称用于避免结果和旧 conversation 结果混淆。它不依赖新的
submodule，也不修改第三方源码。

## 2WikiMultihopQA dev（n1000）

2Wiki 每题独立 ingest 10 篇 Wikipedia paragraphs，dataset YAML 固定 dev 前 1,000 题。本次位于 8008 队列，
在 Mem0、MemoryOS 后串行运行：

```bash
.venv-amem/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/memorybank_docqa_twowikimultihopqa.yaml --output-dir "$R" --llm-base-url http://localhost:8008/v1 --memory-llm-base-url http://localhost:8008/v1
```

## FRAMES localwiki 正式运行（n172，8006 队列）

```bash
.venv-amem/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/memorybank_docqa_frames_localwiki.yaml --output-dir "$R" --llm-base-url http://localhost:8006/v1 --memory-llm-base-url http://localhost:8006/v1
```

## GraphRAG-Bench medical / novel（共享 corpus，n1000）

使用既有 `.venv-amem` 环境、8006，两个 subset 串行执行：

```bash
.venv-amem/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/memorybank_docqa_graphrag_bench_medical.yaml --scope subset --output-dir "$R" --llm-base-url http://localhost:8006/v1 --memory-llm-base-url http://localhost:8006/v1 &&
.venv-amem/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/memorybank_docqa_graphrag_bench_novel.yaml --scope subset --output-dir "$R" --llm-base-url http://localhost:8006/v1 --memory-llm-base-url http://localhost:8006/v1
```

## MultiHop-RAG 正式运行（共享 corpus，n1000，Qwen 7B）

本轮使用 `--scope shared`，与 main 分支保持全局 corpus 只 ingest 一次的行为。MemoryBank 使用本地 embedding，不需要额外 API
端口；Zep 与 mem0_g 不在本轮串行队列中。

```bash
cd /home/lhz/code/LLM-KnowledgeArena && export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 && R=/raid5/zhiyangli/LLM-KnowledgeArena-Results && .venv-amem/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/memorybank_docqa_multihoprag.yaml --n-samples 1000 --scope shared --output-dir "$R" --llm-base-url http://localhost:8009/v1 --memory-llm-base-url http://localhost:8009/v1
```

## NQ-HTML 正式运行（n1000，Qwen 7B）

MemoryBank 使用本地 `all-MiniLM-L6-v2`，不需要 embedding API。

```bash
cd /home/lhz/code/LLM-KnowledgeArena && export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 && R=/raid5/zhiyangli/LLM-KnowledgeArena-Results && .venv-amem/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/memorybank_docqa_nq_html.yaml --output-dir "$R" --llm-base-url http://localhost:8006/v1 --memory-llm-base-url http://localhost:8006/v1
```

## NQ-REAR 全量运行（2026-09-09，Qwen 7B）

使用 HippoRAG2/REAR 的 9,633 条 shared passages 和 1,000 条 query；`scope=shared`
只 prepare 一次 corpus。MemoryBank 使用 `.venv-amem` 的本地 CPU embedding，结果为
`memorybank_docqa__nq_rear__qwen25-7b__full__8009__20260909`。

```bash
cd /home/lhz/code/LLM-KnowledgeArena
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
.venv-amem/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/memorybank_docqa_nq_rear.yaml \
  --n-samples 1000 --scope shared \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id memorybank_docqa__nq_rear__qwen25-7b__full__8009__20260909 \
  --llm-base-url http://localhost:8009/v1 \
  --memory-llm-base-url http://localhost:8009/v1
```

## Qwen2.5-14B HotpotQA 正式运行（n1000）

本轮 answer/memory LLM 使用无 tool-call 的 `8007`；MemoryBank 使用 `.venv-amem` 的本地
`all-MiniLM-L6-v2`，不需要额外 embedding API 或 Docker 服务。正式结果写入统一结果目录。

```bash
cd /home/lhz/code/LLM-KnowledgeArena && export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 && R=/raid5/zhiyangli/LLM-KnowledgeArena-Results && .venv-amem/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/memorybank_docqa_hotpotqa_14b.yaml --output-dir "$R" --llm-base-url http://localhost:8007/v1 --memory-llm-base-url http://localhost:8007/v1
```

## Qwen2.5-14B 2WikiMultihopQA-dev 正式运行（n1000）

本轮使用 `configs/experiments/memorybank_docqa_twowikimultihopqa_14b.yaml`，answer/memory LLM 使用无
tool-call 的 `8007`；MemoryBank 使用 `.venv-amem` 的本地 `all-MiniLM-L6-v2`，不需要额外 embedding API
或 Docker 服务。run ID 自动生成，结果写入统一结果目录。

```bash
cd /home/lhz/code/LLM-KnowledgeArena && export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 && R=/raid5/zhiyangli/LLM-KnowledgeArena-Results && .venv-amem/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/memorybank_docqa_twowikimultihopqa_14b.yaml --output-dir "$R" --llm-base-url http://localhost:8007/v1 --memory-llm-base-url http://localhost:8007/v1
```
