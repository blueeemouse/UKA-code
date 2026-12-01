# MemoryOS Document-QA 变体

本文件记录 `memoryos_docqa`。原 `memoryos` conversation-memory 方法、其 prompt 与 LoCoMo/MAB-LME 复现路径
保持不变；通用迁移原则见 [memory_to_document_qa.md](memory_to_document_qa.md)。

## 实现与隔离

- 实现：`src/ragbench/methods/memory/memoryos_document_qa.py:MemoryOSDocumentQAMethod`；
- 配置：`configs/methods/memoryos_docqa.yaml`；
- runner：`scripts/run_document_qa_memory.py`。

每个 QA sample 建立独立 runtime。每篇 paragraph/search-result document 写成一条带原始 `source_id` 的 source
note，不伪造 speaker、assistant reply、用户身份或真实时间。最终答案严格使用 main Naive RAG 对齐的
`system + Context / Question / Answer` prompt，`top_k=5`、`temperature=0`、`max_tokens=128`。

## 保留与替换的 MemoryOS 层

```text
reference document -> short-term -> page -> topic session -> factual knowledge base -> retrieval
```

- 保留：page embedding、关键词、按主题聚合 session、session heat、从热 session 提炼长期 factual knowledge、
  page/session/knowledge 的混合检索与 source-id provenance。
- 不建立 `pre_page / next_page` link，也不生成 `meta_info`。原 link 的判断 prompt 针对前后相邻的
  `User / Assistant` 对话；Document-QA 的输入顺序只是 loader 顺序，不能假定为叙事连续。
- 禁用原 `user_profile` 与 `assistant_knowledge` 两条高层分支。DocQA runtime 覆盖原 `_update_profile()`：在相同
  heat 触发条件下，仅从未分析的 pages 提取原文支持的原子事实并写入 `knowledge_base`。
- ingestion 的关键词、主题摘要与长期事实提取 prompt 均改为 reference-document / factual-QA 语义；原 MemoryOS
  conversation prompt 不被修改。

### Heat 与长期事实层的决策

`heat_threshold=5.0`、`short_term_capacity=1`、session 容量、topic similarity 与所有检索阈值均沿用原
`memoryos` 配置；只有 QA 对齐所必需的 `top_k=5` 和单篇 source 的输入长度保护是新增/变化项。

原 MemoryOS 的 heat 表达的是一个对话 session 经持续累积、访问后，才值得固化为画像或长期知识。Document-QA 则是
一次性 ingest 一题的局部 source corpus、回答一个 query 后即销毁 runtime，并没有多轮访问和长期交互。因此**不为
DocQA 降低 heat threshold**。在 HotpotQA 前 5 题 smoke 中，每题 10 篇 documents 分别形成 4--9 个 sessions，
没有 session 达到原阈值，`knowledge_base` 均未触发；这符合该一次性使用形态，而不是需要用低阈值“修复”的缺陷。

极少数情况下，若至少约 7 篇 source 被聚进同一 session，原阈值仍可能触发。此时 DocQA runtime 只提取可追溯的
factual knowledge，不生成 user profile 或 assistant knowledge；这是对原高层状态机的中性语义替换。

## 输入长度与 trace

`ingest_document_token_budget=28000` 仅约束单篇送给 MemoryOS 的 rendered source document，给其私有 prompt 与
生成预留空间。若发生截断，`Trace.extra.ingest_truncations` 记录 source id、原 token 数与发送 token 数。trace 还会
记录 `memoryos_document_links_enabled=false`、高层 profile/assistant 分支已关闭，以及实际返回 evidence 的
`retrieved_source_id_groups`。

## 预期运行方式

HotpotQA 和 TriviaQA 都使用共享 dataset YAML 的前 1,000 题，和 main 分支已保存的 RAG 正式结果题目严格对齐。
正式命令在 smoke 通过后补充到下方运行记录；需要同时给 answer LLM 和 MemoryOS 内部 LLM 指定同一个独占服务端口。

## 当前验证状态

- 静态导入、配置解析与 YAML 校验通过；DocQA 复用的 `memoryos.py` runtime 已包含 STM 生命周期和 direct-context 改动。
- HotpotQA 前 1 题及前 5 题均已在 Qwen2.5-7B / port 8008 完成端到端 smoke：5/5 无运行错误，平均约 15 秒/题；
  每题均写入 10 篇 source、取回 5 条 evidence，且 `source_ids` 正确。
- trace 已验证不包含 document links、profile 或 assistant knowledge，并显式记录这些分支的开关状态。
- TriviaQA 前 5 题亦已在相同服务完成 smoke：5/5 无运行错误，每题写入 2--8 条非空搜索摘要、取回 2--5 条
  evidence，未遇到空 context。1/5 因 8 条高度同主题的摘要自然聚为一个热 session 而触发 factual knowledge；这正是
  保持原阈值、只允许非典型局部 corpus 自然触发的预期行为。

因此当前 adapter 已具备进入正式实验队列的条件；smoke artifact 保留在 `/tmp`，不作为正式结果。

## 运行环境与正式命令

为与既有 `memoryos` 的复现环境保持一致，`memoryos_docqa` 使用 `.venv-amem`。该环境当前不暴露 CUDA，因此
`SentenceTransformer` embedding 在 CPU 运行；不得仅为使用 GPU 而替换为另一个方法的 venv。历史 HotpotQA/TriviaQA
命令使用 8008；本轮 2Wiki 正式运行使用 8007。

HotpotQA → TriviaQA 必须在同一窗口串行执行：

```bash
cd /home/lhz/code/LLM-KnowledgeArena
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results
.venv-amem/bin/python scripts/run_document_qa_memory.py --config configs/experiments/memoryos_docqa_hotpotqa.yaml --output-dir "$R" --llm-base-url http://localhost:8008/v1 --memory-llm-base-url http://localhost:8008/v1 &&
.venv-amem/bin/python scripts/run_document_qa_memory.py --config configs/experiments/memoryos_docqa_triviaqa.yaml --output-dir "$R" --llm-base-url http://localhost:8008/v1 --memory-llm-base-url http://localhost:8008/v1
```

### 2WikiMultihopQA dev（n1000，Qwen2.5-7B，8007）

2Wiki 的每题独立 ingest 其 10 篇 Wikipedia paragraphs，dataset YAML 固定 dev 前 1,000 题。本轮 answer/memory
LLM 使用 8007，在 Mem0 后、MemoryBank 前运行：

```bash
cd /home/lhz/code/LLM-KnowledgeArena && export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 && R=/raid5/zhiyangli/LLM-KnowledgeArena-Results && .venv-amem/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/memoryos_docqa_twowikimultihopqa.yaml --output-dir "$R" --llm-base-url http://localhost:8007/v1 --memory-llm-base-url http://localhost:8007/v1
```

## FRAMES localwiki 正式运行（n172，8008 队列）

```bash
.venv-amem/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/memoryos_docqa_frames_localwiki.yaml --output-dir "$R" --llm-base-url http://localhost:8008/v1 --memory-llm-base-url http://localhost:8008/v1
```

## GraphRAG-Bench medical / novel（共享 corpus，n1000）

继续使用既有 `.venv-amem` CPU embedding 环境，answer/memory LLM 串行使用 8006：

```bash
.venv-amem/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/memoryos_docqa_graphrag_bench_medical.yaml --scope subset --output-dir "$R" --llm-base-url http://localhost:8006/v1 --memory-llm-base-url http://localhost:8006/v1 &&
.venv-amem/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/memoryos_docqa_graphrag_bench_novel.yaml --scope subset --output-dir "$R" --llm-base-url http://localhost:8006/v1 --memory-llm-base-url http://localhost:8006/v1
```

## MultiHop-RAG 正式运行（共享 corpus，n1000，Qwen 7B）

MemoryOS 继续使用既有 `.venv-amem` 和本地 CPU embedding，避免引入新的 API 端口。`--scope shared` 表示全局 corpus 只 ingest 一次，
随后回答全部 1,000 个问题；Zep 与 mem0_g 暂不加入。

```bash
cd /home/lhz/code/LLM-KnowledgeArena && export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 && R=/raid5/zhiyangli/LLM-KnowledgeArena-Results && .venv-amem/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/memoryos_docqa_multihoprag.yaml --n-samples 1000 --scope shared --output-dir "$R" --llm-base-url http://localhost:8009/v1 --memory-llm-base-url http://localhost:8009/v1
```

## NQ-HTML 正式运行（n1000，Qwen 7B）

MemoryOS 使用本地 `all-MiniLM-L6-v2`，不需要 embedding API。

```bash
cd /home/lhz/code/LLM-KnowledgeArena && export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 && R=/raid5/zhiyangli/LLM-KnowledgeArena-Results && .venv-amem/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/memoryos_docqa_nq_html.yaml --output-dir "$R" --llm-base-url http://localhost:8006/v1 --memory-llm-base-url http://localhost:8006/v1
```

## NQ-REAR 全量运行（2026-09-09，Qwen 7B；代码修订前 provisional baseline）

使用 HippoRAG2/REAR 的 9,633 条 shared passages 和 1,000 条 query；`scope=shared`
只 prepare 一次 corpus。MemoryOS 使用 `.venv-amem` 的本地 CPU embedding，结果为
`memoryos_docqa__nq_rear__qwen25-7b__full__8009__20260909`。由于当前正在审查
MemoryOS 的实现，该结果只作为修订前基线，修订后需要重新全量运行。

```bash
cd /home/lhz/code/LLM-KnowledgeArena
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
.venv-amem/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/memoryos_docqa_nq_rear.yaml \
  --n-samples 1000 --scope shared \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id memoryos_docqa__nq_rear__qwen25-7b__full__8009__20260909 \
  --llm-base-url http://localhost:8009/v1 \
  --memory-llm-base-url http://localhost:8009/v1
```

## NQ-REAR → HotpotQA 串行重跑（2026-09-11，代码修订后，8006）

本轮用于替换上面的 MemoryOS provisional baseline：先完整运行修订后的 NQ-REAR，只有在其成功退出后才运行
HotpotQA。answer LLM 和 MemoryOS 内部 LLM 均使用 `8006`。为满足本轮 GPU embedding 要求，改用具有 CUDA
支持的 `.venv-mem0`，并通过 `CUDA_VISIBLE_DEVICES=0` 将本进程可见设备绑定到物理 GPU0；MemoryOS 内部的
`SentenceTransformer` 会自动选择该设备。这里不需要 embedding API、reranker 或 Neo4j。

命令中加入了 GPU preflight：如果驱动更新后 CUDA 仍不可用，命令会在长实验开始前退出，不会静默退回 CPU。
当前检查到 `8006` 的 OpenAI-compatible endpoint 正常；但宿主机 `nvidia-smi` 报告无法连接 NVIDIA driver，
因此启动前需要重新确认 preflight 通过。

注意：若把下面的命令嵌入 `tmux new-session "..."` 的外层双引号，`$R` 会被外层 shell 提前展开。
为避免得到空的 `--output-dir`，正式 tmux 启动时使用结果目录绝对路径；如果必须使用变量，需写成 `\$R`。

```bash
cd /home/lhz/code/LLM-KnowledgeArena
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0

.venv-mem0/bin/python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.device_count() >= 1, "CUDA/GPU0 unavailable; do not start the long run"; print(f"embedding CUDA device: {torch.cuda.get_device_name(0)}")' && \
.venv-mem0/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/memoryos_docqa_nq_rear.yaml \
  --n-samples 1000 --scope shared \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id memoryos_docqa__nq_rear__qwen25-7b__full__8006__20260911 \
  --llm-base-url http://localhost:8006/v1 \
  --memory-llm-base-url http://localhost:8006/v1 && \
.venv-mem0/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/memoryos_docqa_hotpotqa.yaml \
  --n-samples 1000 \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id memoryos_docqa__hotpotqa__qwen25-7b__full__8006__20260911 \
  --llm-base-url http://localhost:8006/v1 \
  --memory-llm-base-url http://localhost:8006/v1
```

## （已由下方新队列替代）NQ-REAR → MSRS-Story → HotpotQA 串行准备命令（8007）

这是早先拟定但未启动的队列；已由文末的“7B 中断任务重启”队列替代。保留原命令仅用于历史记录，
不要按此处的三项顺序重新启动。
三项严格串行，前一项失败时不会启动后一项：

- NQ-REAR：1,000 queries、9,633 shared passages，`scope=shared`；
- MSRS-Story：test split 260 queries、1,138 shared chapters，`scope=shared`；
- HotpotQA：1,000 queries、每题独立 10 paragraphs，不指定 shared scope。

使用 `.venv-mem0` 和 `CUDA_VISIBLE_DEVICES=0`，使 MemoryOS 的本地 `all-MiniLM-L6-v2` embedding 使用 GPU0；
不需要 embedding API、reranker 或 Neo4j。命令使用绝对结果目录，避免 tmux 外层 shell 展开变量造成空参数。

```bash
cd /home/lhz/code/LLM-KnowledgeArena
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0

.venv-mem0/bin/python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.device_count() >= 1, "CUDA/GPU0 unavailable; do not start the long run"; print(f"embedding CUDA device: {torch.cuda.get_device_name(0)}")' && \
.venv-mem0/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/memoryos_docqa_nq_rear.yaml \
  --n-samples 1000 --scope shared \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id memoryos_docqa__nq_rear__qwen25-7b__full__8007__20260911 \
  --llm-base-url http://localhost:8007/v1 \
  --memory-llm-base-url http://localhost:8007/v1 && \
.venv-mem0/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/memoryos_docqa_msrs_story.yaml \
  --n-samples 260 --scope shared \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id memoryos_docqa__msrs_story__qwen25-7b__test260__8007__20260911 \
  --llm-base-url http://localhost:8007/v1 \
  --memory-llm-base-url http://localhost:8007/v1 && \
.venv-mem0/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/memoryos_docqa_hotpotqa.yaml \
  --n-samples 1000 \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id memoryos_docqa__hotpotqa__qwen25-7b__full__8007__20260911 \
  --llm-base-url http://localhost:8007/v1 \
  --memory-llm-base-url http://localhost:8007/v1
```

启动时使用交互式 tmux shell，再用 `send-keys` 发送上面的串行命令；不要把整段命令作为
`tmux new-session` 的一次性 command。这样三项任务结束或中途失败后，session 会保留在 shell 提示符，
便于查看 `SERIAL_QUEUE_EXIT` 和最后输出：

```bash
tmux new-session -d -s memoryos-nq-msrs-hotpotqa-8007 -c /home/lhz/code/LLM-KnowledgeArena
tmux send-keys -t memoryos-nq-msrs-hotpotqa-8007:0 'cd /home/lhz/code/LLM-KnowledgeArena; export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0; .venv-mem0/bin/python -c '\''import torch; assert torch.cuda.is_available() and torch.cuda.device_count() >= 1, "CUDA/GPU0 unavailable; do not start the long run"; print(f"embedding CUDA device: {torch.cuda.get_device_name(0)}")'\'' && .venv-mem0/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/memoryos_docqa_nq_rear.yaml --n-samples 1000 --scope shared --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results --run-id memoryos_docqa__nq_rear__qwen25-7b__full__8007__20260911 --llm-base-url http://localhost:8007/v1 --memory-llm-base-url http://localhost:8007/v1 && .venv-mem0/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/memoryos_docqa_msrs_story.yaml --n-samples 260 --scope shared --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results --run-id memoryos_docqa__msrs_story__qwen25-7b__test260__8007__20260911 --llm-base-url http://localhost:8007/v1 --memory-llm-base-url http://localhost:8007/v1 && .venv-mem0/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/memoryos_docqa_hotpotqa.yaml --n-samples 1000 --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results --run-id memoryos_docqa__hotpotqa__qwen25-7b__full__8007__20260911 --llm-base-url http://localhost:8007/v1 --memory-llm-base-url http://localhost:8007/v1; rc=$?; echo "SERIAL_QUEUE_EXIT=$rc"; echo "Session intentionally kept open; inspect with tmux attach -t memoryos-nq-msrs-hotpotqa-8007"' C-m
```

## Qwen2.5-14B HotpotQA 正式运行（n1000）

本轮 answer/memory LLM 使用无 tool-call 的 `8007`；MemoryOS 继续使用 `.venv-amem` 和本地 CPU
embedding，不需要额外 embedding API 或 Docker 服务。正式结果写入统一结果目录。

```bash
cd /home/lhz/code/LLM-KnowledgeArena && export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 && R=/raid5/zhiyangli/LLM-KnowledgeArena-Results && .venv-amem/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/memoryos_docqa_hotpotqa_14b.yaml --output-dir "$R" --llm-base-url http://localhost:8007/v1 --memory-llm-base-url http://localhost:8007/v1
```

## Qwen2.5-14B 2WikiMultihopQA-dev 正式运行（n1000）

本轮使用 `configs/experiments/memoryos_docqa_twowikimultihopqa_14b.yaml`，answer/memory LLM 使用无
tool-call 的 `8007`；MemoryOS 继续使用 `.venv-amem` 的本地 CPU embedding，不需要额外 embedding API
或 Docker 服务。run ID 自动生成，结果写入统一结果目录。

```bash
cd /home/lhz/code/LLM-KnowledgeArena && export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 && R=/raid5/zhiyangli/LLM-KnowledgeArena-Results && .venv-amem/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/memoryos_docqa_twowikimultihopqa_14b.yaml --output-dir "$R" --llm-base-url http://localhost:8007/v1 --memory-llm-base-url http://localhost:8007/v1
```

## 2026-09-11：7B 中断任务重启（NQ-REAR → HotpotQA；MAB-LME → MSRS-Story）

服务器重启后重新启动尚未完成的四项任务。两条队列并行启动，但每条队列内部严格串行；answer LLM 和
MemoryOS 内部 LLM 使用同一端口。`.venv-mem0` 为 CUDA 版环境，`CUDA_VISIBLE_DEVICES=0` 将本地
`all-MiniLM-L6-v2` embedding 绑定到 GPU0。显式 `run_id` 用于避免与中断残留产物冲突。

8007 队列：NQ-REAR 完成后才启动 HotpotQA；8008 队列：MAB-LME 完成后才启动 MSRS-Story。
若前一项失败，后一项不会启动；每项日志分别写入 `/tmp/`。

```bash
# Queue A: NQ-REAR -> HotpotQA, LLM port 8007
tmux new-session -d -s memoryos-nq-hotpot-8007 -c /home/lhz/code/LLM-KnowledgeArena
tmux send-keys -t memoryos-nq-hotpot-8007:0 'cd /home/lhz/code/LLM-KnowledgeArena && export CUDA_VISIBLE_DEVICES=0 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 && R=/raid5/zhiyangli/LLM-KnowledgeArena-Results && set -o pipefail && .venv-mem0/bin/python -c "import torch; assert torch.cuda.is_available() and torch.cuda.device_count() >= 1; print(torch.cuda.get_device_name(0))" && .venv-mem0/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/memoryos_docqa_nq_rear.yaml --n-samples 1000 --scope shared --output-dir "$R" --run-id memoryos_docqa__nq_rear__qwen25-7b__full__8007__20260911 --llm-base-url http://localhost:8007/v1 --memory-llm-base-url http://localhost:8007/v1 2>&1 | tee /tmp/memoryos-nq-rear-8007.log && .venv-mem0/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/memoryos_docqa_hotpotqa.yaml --n-samples 1000 --output-dir "$R" --run-id memoryos_docqa__hotpotqa__qwen25-7b__full__8007__20260911 --llm-base-url http://localhost:8007/v1 --memory-llm-base-url http://localhost:8007/v1 2>&1 | tee /tmp/memoryos-hotpotqa-8007.log; rc=$?; echo "SERIAL_QUEUE_EXIT=$rc"; echo "Session intentionally kept open"' C-m

# Queue B: MAB-LME -> MSRS-Story, LLM port 8008
tmux new-session -d -s memoryos-mab-msrs-8008 -c /home/lhz/code/LLM-KnowledgeArena
tmux send-keys -t memoryos-mab-msrs-8008:0 'cd /home/lhz/code/LLM-KnowledgeArena && export CUDA_VISIBLE_DEVICES=0 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 && R=/raid5/zhiyangli/LLM-KnowledgeArena-Results && set -o pipefail && .venv-mem0/bin/python -c "import torch; assert torch.cuda.is_available() and torch.cuda.device_count() >= 1; print(torch.cuda.get_device_name(0))" && .venv-mem0/bin/python -u scripts/run_memoryos_longmemeval.py --config configs/experiments/memoryos_mab_lme.yaml --output-dir "$R" --run-id memoryos__mab_lme__qwen25-7b__full__8008__20260911 --llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct --llm-base-url http://localhost:8008/v1 --memory-llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct --memory-llm-base-url http://localhost:8008/v1 2>&1 | tee /tmp/memoryos-mab-lme-8008.log && .venv-mem0/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/memoryos_docqa_msrs_story.yaml --n-samples 260 --scope shared --output-dir "$R" --run-id memoryos_docqa__msrs_story__qwen25-7b__test260__8008__20260911 --llm-base-url http://localhost:8008/v1 --memory-llm-base-url http://localhost:8008/v1 2>&1 | tee /tmp/memoryos-msrs-story-8008.log; rc=$?; echo "SERIAL_QUEUE_EXIT=$rc"; echo "Session intentionally kept open"' C-m
```

## 2026-09-12：HotpotQA → GraphRAG-Bench medical → novel（8007，embedding GPU7）

HotpotQA 上一轮因 GPU0 与并行队列争用显存而产生大量 OOM，旧 run 已清理。本轮重新运行 HotpotQA，
随后串行运行 GraphRAG-Bench medical 和 novel。三项均使用 Qwen2.5-7B-Instruct 的 answer/memory LLM @
`8007`；MemoryOS 的本地 `all-MiniLM-L6-v2` embedding 使用 `.venv-mem0`，并绑定物理 GPU7（进程内
设备编号为 0）。GraphRAG-Bench 两项使用 `scope=subset`，各 1,000 questions；前一项失败时不会启动后一项。

```bash
tmux new-session -d -s memoryos-hotpot-graphrag-8007-gpu7 -c /home/lhz/code/LLM-KnowledgeArena
tmux send-keys -t memoryos-hotpot-graphrag-8007-gpu7:0 'cd /home/lhz/code/LLM-KnowledgeArena && export CUDA_VISIBLE_DEVICES=7 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 && R=/raid5/zhiyangli/LLM-KnowledgeArena-Results && set -o pipefail && .venv-mem0/bin/python -c "import torch; assert torch.cuda.is_available() and torch.cuda.device_count() >= 1; print(torch.cuda.get_device_name(0))" && .venv-mem0/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/memoryos_docqa_hotpotqa.yaml --n-samples 1000 --output-dir "$R" --run-id memoryos_docqa__hotpotqa__qwen25-7b__full__8007__20260912 --llm-base-url http://localhost:8007/v1 --memory-llm-base-url http://localhost:8007/v1 2>&1 | tee /tmp/memoryos-hotpotqa-8007-gpu7.log && .venv-mem0/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/memoryos_docqa_graphrag_bench_medical.yaml --n-samples 1000 --scope subset --output-dir "$R" --run-id memoryos_docqa__graphrag_bench_medical__qwen25-7b__full__8007__20260912 --llm-base-url http://localhost:8007/v1 --memory-llm-base-url http://localhost:8007/v1 2>&1 | tee /tmp/memoryos-graphrag-medical-8007-gpu7.log && .venv-mem0/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/memoryos_docqa_graphrag_bench_novel.yaml --n-samples 1000 --scope subset --output-dir "$R" --run-id memoryos_docqa__graphrag_bench_novel__qwen25-7b__full__8007__20260912 --llm-base-url http://localhost:8007/v1 --memory-llm-base-url http://localhost:8007/v1 2>&1 | tee /tmp/memoryos-graphrag-novel-8007-gpu7.log; rc=$?; echo "SERIAL_QUEUE_EXIT=$rc"; echo "Session intentionally kept open"' C-m
```

监控：

```bash
tmux capture-pane -pt memoryos-hotpot-graphrag-8007-gpu7:0 -S -40
tail -f /tmp/memoryos-hotpotqa-8007-gpu7.log
tail -f /tmp/memoryos-graphrag-medical-8007-gpu7.log
tail -f /tmp/memoryos-graphrag-novel-8007-gpu7.log
```

## 2026-09-12：MemoryOS HotpotQA（8009，embedding GPU7）

本次运行使用 Qwen2.5-7B-Instruct `8009` 作为 answer/memory LLM；本地
`all-MiniLM-L6-v2` embedding 绑定物理 GPU7。

```bash
CUDA_VISIBLE_DEVICES=7 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 \
  .venv-mem0/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/memoryos_docqa_hotpotqa.yaml \
  --n-samples 1000 \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id memoryos_docqa__hotpotqa__qwen25-7b__full__8009__20260912 \
  --llm-base-url http://localhost:8009/v1 \
  --memory-llm-base-url http://localhost:8009/v1 \
  2>&1 | tee /tmp/memoryos-hotpotqa-8009-gpu7.log
```
