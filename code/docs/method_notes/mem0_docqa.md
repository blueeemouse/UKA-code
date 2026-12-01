# Mem0 Document-QA 变体

本文件记录 `mem0_docqa`；原 `mem0` conversation-memory 方法及其 LoCoMo/MAB-LME 复现路径不变。通用迁移
原则见 [memory_to_document_qa.md](memory_to_document_qa.md)。

## 实现与隔离

- 实现：`src/ragbench/methods/memory/mem0_document_qa.py:Mem0DocumentQAMethod`；
- 配置：`configs/methods/mem0_docqa.yaml`；
- runner：`scripts/run_document_qa_memory.py`；
- 每题创建独立 Mem0 runtime，使用 `{qid}::documents` 作为局部 namespace；不同 QA 不共享 memory。
- 默认 `state_mode: online`，保持原有 prepare / answer 生命周期。可选 `build`、`load`、`build_or_load`
  将每题（共享语料 benchmark 则是整个 corpus）的 Mem0 state 保存并复用；配置字段沿用 `Mem0Config` 的
  `state_mode` / `state_dir`。

每个 `context_doc` 独立调用一次 Mem0 ingestion。trace 保存实际检索到的 facts、其 source metadata、add/search
计数与 ingestion 截断信息。

## Mem0 state snapshots

`state_mode: online` 是默认值，不读写可复用 snapshot，运行方式与原来相同。启用 `build` 或 `load` 时，
`state_dir` 指定 snapshot 根目录；省略时使用 runner 的 `runtime/mem0_docqa/<run_id>/snapshots/`。每个
snapshot 以 sample ID 和输入内容 fingerprint 命名，目录内包括 FAISS index、docstore、`history.db`、
`source_map.json` 和 `manifest.json`。Fingerprint 根据 sample ID、source document ID/title/text/metadata
计算；输入变化后会定位到不同 snapshot。load 会检查 fingerprint、Mem0 基础配置和 snapshot 文件是否齐全，
校验范围与 A-MEM snapshot 接近。

7B 构建、27B 答题时，构建运行将方法配置设为 `state_mode: build` 并指定稳定的 `state_dir`；保持
`memory_llm_model` 为 7B，最终答案的 `llm` 配置使用 7B 或其他可用模型。随后 answer-only 运行使用同一个
`state_dir`、相同的输入数据和 embedding 配置，设 `state_mode: load`，并把实验的 `llm` 指向 Qwen3.5-27B。
`memory_llm_model` 不参与 snapshot load 的匹配，因此 load 阶段不会调用它；建议仍在运行配置和结果日志中
保留原构建模型设置，以便审计。build 模式也会照常完成一次 QA，所以可直接保存 7B 结果，同时供 27B
后续复用。

实验 YAML 可这样配置（两个实验共享 `state_dir`，load 配置更换 `state_mode` 和最终答题模型）：

```yaml
method:
  ref: configs/methods/mem0_docqa.yaml
  overrides:
    state_mode: build
    state_dir: /raid5/zhiyangli/LLM-KnowledgeArena-Results/mem0_snapshots/hotpotqa/qwen25-7b
    memory_llm_model: /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

snapshot load 适用于相同 benchmark 输入和 Mem0/embedding 口径。它跳过 memory ingestion，检索和最终回答仍在
load run 中执行；因此 27B 的耗时主要来自 27B 答题，而不再重复 7B 的 Mem0 抽取过程。

## 2026-10-04：7B shared-corpus snapshot prepare（port 8008）

本轮只构建可复用的 Mem0 state，不执行 QA 阶段。`--prepare-only` 在 shared/subset corpus 完成一次
prepare 后退出；成功记录写入 Results 的 `metadata/<run_id>.jsonl` 和 `metrics/<run_id>.json`。
每个 benchmark 的题目共用一份 corpus，因此每个 benchmark 只生成一个 corpus snapshot。Medical 和 Novel
各自使用自己的 GraphRAG-Bench subset corpus。

截至 2026-10-05，队列中的四个 prepare-only 构建均已结束，表中每个 snapshot 目录都已生成 `manifest.json`，对应 runner metadata 的 `error` 均为 `null`。每个 benchmark 只构建了一份共享 corpus snapshot。

构建日志 `/tmp/mem0-docqa-snapshots-8008.log` 中有 25 条 Mem0 extraction JSON 解析或 unsupported-item 告警；runner 仍正常完成，但部分抽取结果可能被 SDK 跳过。复用前可按需抽查 snapshot 内容。

| Benchmark | Scope / 样本 | Snapshot 路径 | Build config |
| --- | --- | --- | --- |
| NQ-REAR | `shared`, 1,000; 9,633 passages | `/raid5/zhiyangli/LLM-KnowledgeArena-Results/mem0_snapshots/nq_rear/qwen25-7b-instruct/nq_rear_corpus__3be50315ce3813b6/` | `configs/experiments/mem0_docqa_snapshot_build_nq_rear_7b.yaml` |
| MSRS-Story | `shared`, 260; 1,138 chapters | `/raid5/zhiyangli/LLM-KnowledgeArena-Results/mem0_snapshots/msrs_story/qwen25-7b-instruct/msrs_story_corpus__4d73a9a5b6a057b8/` | `configs/experiments/mem0_docqa_snapshot_build_msrs_story_7b.yaml` |
| GraphRAG-Bench Medical | `subset`, 1,000; 687 chunks | `/raid5/zhiyangli/LLM-KnowledgeArena-Results/mem0_snapshots/graphrag_bench_medical/qwen25-7b-instruct/graphrag_bench_medical_corpus__993b51652391332c/` | `configs/experiments/mem0_docqa_snapshot_build_graphrag_bench_medical_7b.yaml` |
| GraphRAG-Bench Novel | `subset`, 1,000; 3,264 chunks | `/raid5/zhiyangli/LLM-KnowledgeArena-Results/mem0_snapshots/graphrag_bench_novel/qwen25-7b-instruct/graphrag_bench_novel_corpus__8a87af7296faae87/` | `configs/experiments/mem0_docqa_snapshot_build_graphrag_bench_novel_7b.yaml` |

每个 snapshot 目录包含 FAISS index/docstore、`history.db`、`source_map.json` 和 `manifest.json`。这些完整
路径由当前 runner 的实际 corpus 输入预先计算；prepare-only 元数据也会记录 `memory_state_dir`。

## 2026-10-05：Qwen3.5-27B artifact-load 队列

复用上表四个 Qwen2.5-7B Mem0 snapshot，只运行 Qwen3.5-27B 的 answer/retrieval 阶段；不重新执行 Mem0
ingestion。Qwen3.5-27B 服务为 `8013`，`all-MiniLM-L6-v2` 查询 embedding 绑定 GPU4，所有请求关闭 thinking。
队列运行在 tmux session `mem0-qwen35-snapshot-load-8013`，顺序为 NQ-REAR、MSRS-Story、GraphRAG-Bench
Medical、GraphRAG-Bench Novel。

```bash
CUDA_VISIBLE_DEVICES=4 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 \
  .venv-mem0/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/mem0_docqa_nq_rear_qwen35_27b_snapshot_load.yaml \
  --n-samples 1000 --scope shared --disable-thinking \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --llm-base-url http://localhost:8013/v1 --memory-llm-base-url http://localhost:8013/v1
```

其余三个 benchmark 使用对应的 `mem0_docqa_*_qwen35_27b_snapshot_load.yaml`，MSRS-Story 使用
`--scope shared`，Medical/Novel 使用 `--scope subset`。四个配置均将 `state_mode: load` 指向上表路径，
并保留 Qwen2.5-7B 作为 snapshot 的 `memory_llm_model` 审计信息。

## 2026-10-09：纯 Qwen3.5-27B 构造与答题（不复用 7B state）

此前完成的 NQ-REAR、MSRS-Story、GraphRAG-Bench Medical/Novel 的 27B run 均为
`state_mode: load`，读取的是 7B state，不能作为“全流程 27B Mem0”结果；MAB 的 10-turn
single-question 与 HotpotQA 3-question 仅为 `state_mode: online` smoke，也没有可复用 state。

本轮创建 8 个 `*_qwen35_27b_build.yaml` 配置。answer LLM 与 `memory_llm_model` 均为
`qwen35-27b` @ `8013`，且 `enable_thinking: false`；MiniLM embedding 以
`CUDA_VISIBLE_DEVICES=4` 运行。所有配置使用 `state_mode: build`，将 27B prepare 的
FAISS/docstore/history/source-map/manifest 保存到
`/raid5/zhiyangli/LLM-KnowledgeArena-Results/mem0_snapshots/<benchmark>/qwen35-27b/`。
这些 state 不会被本轮 Mem0 读取（首次必须完整 27B prepare），但可供后续 Mem0-G 复用向量部分。

| Benchmark | 27B state 根目录 | 配置 |
| --- | --- | --- |
| LoCoMo | `/raid5/zhiyangli/LLM-KnowledgeArena-Results/mem0_snapshots/locomo/qwen35-27b/` | `configs/experiments/mem0_locomo_qwen35_27b_build.yaml` |
| MAB-LME | `/raid5/zhiyangli/LLM-KnowledgeArena-Results/mem0_snapshots/mab_lme/qwen35-27b/` | `configs/experiments/mem0_mab_lme_qwen35_27b_build.yaml` |
| HotpotQA | `/raid5/zhiyangli/LLM-KnowledgeArena-Results/mem0_snapshots/hotpotqa/qwen35-27b/` | `configs/experiments/mem0_docqa_hotpotqa_qwen35_27b_build.yaml` |
| 2WikiMultihopQA | `/raid5/zhiyangli/LLM-KnowledgeArena-Results/mem0_snapshots/2wikimultihopqa_dev/qwen35-27b/` | `configs/experiments/mem0_docqa_twowikimultihopqa_qwen35_27b_build.yaml` |
| NQ-REAR | `/raid5/zhiyangli/LLM-KnowledgeArena-Results/mem0_snapshots/nq_rear/qwen35-27b/` | `configs/experiments/mem0_docqa_nq_rear_qwen35_27b_build.yaml` |
| MSRS-Story | `/raid5/zhiyangli/LLM-KnowledgeArena-Results/mem0_snapshots/msrs_story/qwen35-27b/` | `configs/experiments/mem0_docqa_msrs_story_qwen35_27b_build.yaml` |
| GraphRAG-Bench Medical | `/raid5/zhiyangli/LLM-KnowledgeArena-Results/mem0_snapshots/graphrag_bench_medical/qwen35-27b/` | `configs/experiments/mem0_docqa_graphrag_bench_medical_qwen35_27b_build.yaml` |
| GraphRAG-Bench Novel | `/raid5/zhiyangli/LLM-KnowledgeArena-Results/mem0_snapshots/graphrag_bench_novel/qwen35-27b/` | `configs/experiments/mem0_docqa_graphrag_bench_novel_qwen35_27b_build.yaml` |

```bash
cd /home/lhz/code/LLM-KnowledgeArena
export CUDA_VISIBLE_DEVICES=4 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results

.venv-mem0/bin/python -u scripts/run_mem0_locomo.py --config configs/experiments/mem0_locomo_qwen35_27b_build.yaml --output-dir "$R" --run-id mem0__locomo__qwen35-27b__build__8013__20261009 --llm-base-url http://localhost:8013/v1 --memory-llm-base-url http://localhost:8013/v1 &&
.venv-mem0/bin/python -u scripts/run_mem0_longmemeval.py --config configs/experiments/mem0_mab_lme_qwen35_27b_build.yaml --output-dir "$R" --run-id mem0__mab_lme__qwen35-27b__build__8013__20261009 --llm-base-url http://localhost:8013/v1 --memory-llm-base-url http://localhost:8013/v1 &&
.venv-mem0/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/mem0_docqa_hotpotqa_qwen35_27b_build.yaml --n-samples 1000 --scope sample --output-dir "$R" --run-id mem0_docqa__hotpotqa__qwen35-27b__build__8013__gpu4__20261009 --llm-base-url http://localhost:8013/v1 --memory-llm-base-url http://localhost:8013/v1 --disable-thinking &&
.venv-mem0/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/mem0_docqa_twowikimultihopqa_qwen35_27b_build.yaml --n-samples 1000 --scope sample --output-dir "$R" --run-id mem0_docqa__2wikimultihopqa-dev__qwen35-27b__build__8013__gpu4__20261009 --llm-base-url http://localhost:8013/v1 --memory-llm-base-url http://localhost:8013/v1 --disable-thinking &&
.venv-mem0/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/mem0_docqa_nq_rear_qwen35_27b_build.yaml --n-samples 1000 --scope shared --output-dir "$R" --run-id mem0_docqa__nq_rear__qwen35-27b__build__8013__gpu4__20261009 --llm-base-url http://localhost:8013/v1 --memory-llm-base-url http://localhost:8013/v1 --disable-thinking &&
.venv-mem0/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/mem0_docqa_msrs_story_qwen35_27b_build.yaml --n-samples 260 --scope shared --output-dir "$R" --run-id mem0_docqa__msrs_story__qwen35-27b__build__8013__gpu4__20261009 --llm-base-url http://localhost:8013/v1 --memory-llm-base-url http://localhost:8013/v1 --disable-thinking &&
.venv-mem0/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/mem0_docqa_graphrag_bench_medical_qwen35_27b_build.yaml --n-samples 1000 --scope subset --output-dir "$R" --run-id mem0_docqa__graphrag_bench_medical__qwen35-27b__build__8013__gpu4__20261009 --llm-base-url http://localhost:8013/v1 --memory-llm-base-url http://localhost:8013/v1 --disable-thinking &&
.venv-mem0/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/mem0_docqa_graphrag_bench_novel_qwen35_27b_build.yaml --n-samples 1000 --scope subset --output-dir "$R" --run-id mem0_docqa__graphrag_bench_novel__qwen35-27b__build__8013__gpu4__20261009 --llm-base-url http://localhost:8013/v1 --memory-llm-base-url http://localhost:8013/v1 --disable-thinking
```

### 27B short-answer regression diagnosis（2026-10-11）

27B 的 QA 指标并非主要由 7B artifact 造成。对 NQ-REAR、MSRS-Story、GraphRAG-Bench Medical/Novel，分别比较了
7B 完整构造、27B 仅 answer（读取 7B state）和 27B 完整构造；完整 27B 相比 27B+7B state 在四项上均有改善，说明
27B 自己的 extraction/vector artifact 是有效的，但不能消除 NQ/GraphRAG 的下降。

在“同一 7B snapshot、只替换 answer LLM”的受控审计中，实际 `trace.prompt` 逐字节相同：NQ 1000/1000、Medical
1000/1000、Novel 999/999、MSRS 260/260。系统 prompt 也未要求拒答，反而明确要求 context 不足时按 context 给出
best guess。因此差异来自 answer model 的行为，而不是 prompt 模板、top-k 或 snapshot 变化。

| Benchmark | 7B 完整 F1 | 27B + 7B state F1 | 27B 完整 state F1 | 27B refusal-like rate |
| --- | ---: | ---: | ---: | ---: |
| NQ-REAR | 0.2660 | 0.2090 | 0.2166 | 26.3% |
| MSRS-Story | 0.2088 | 0.2261 | 0.2459 | 0.0% |
| GraphRAG Medical | 0.1545 | 0.0969 | 0.1048 | 40.1% |
| GraphRAG Novel | 0.1541 | 0.1085 | 0.1273 | 29.4% |

HotpotQA/2Wiki 的 refusal-like rate 也分别为 12.8%/18.4%，但 27B 的其余问答能力大致抵消了该影响；MSRS 使用 long-form
summary prompt，27B 平均答案约 151 words，因而没有短答案式的保守拒答。NQ/GraphRAG 常需要从间接证据抽取很短的
实体答案，27B 更常输出 `Context insufficient`/`Insufficient context`（例如同一 NQ prompt 中 7B 输出 `Boston Celtics`，
27B 输出 `Context insufficient`）。GraphRAG trace 的 `supporting_doc_ids` 为空是 source-map attribution 未匹配，
不是检索为空：每题仍平均取得 5 条 memory。因此后续改动应单独研究短答案 prompt/解码约束；不能把该现象归因为 7B vector
artifact 质量。

```bash
cd /home/lhz/code/LLM-KnowledgeArena
export CUDA_VISIBLE_DEVICES=7 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results
set -o pipefail
.venv-mem0/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/mem0_docqa_snapshot_build_nq_rear_7b.yaml --n-samples 1000 --scope shared --prepare-only --output-dir "$R" --run-id mem0_docqa__nq_rear__qwen25-7b__snapshot-build__8008__20261004 --llm-base-url http://localhost:8008/v1 --memory-llm-base-url http://localhost:8008/v1 2>&1 | tee /tmp/mem0-docqa-snapshots-8008.log &&
.venv-mem0/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/mem0_docqa_snapshot_build_msrs_story_7b.yaml --n-samples 260 --scope shared --prepare-only --output-dir "$R" --run-id mem0_docqa__msrs_story__qwen25-7b__snapshot-build__8008__20261004 --llm-base-url http://localhost:8008/v1 --memory-llm-base-url http://localhost:8008/v1 2>&1 | tee -a /tmp/mem0-docqa-snapshots-8008.log &&
.venv-mem0/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/mem0_docqa_snapshot_build_graphrag_bench_medical_7b.yaml --n-samples 1000 --scope subset --prepare-only --output-dir "$R" --run-id mem0_docqa__graphrag_bench_medical__qwen25-7b__snapshot-build__8008__20261004 --llm-base-url http://localhost:8008/v1 --memory-llm-base-url http://localhost:8008/v1 2>&1 | tee -a /tmp/mem0-docqa-snapshots-8008.log &&
.venv-mem0/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/mem0_docqa_snapshot_build_graphrag_bench_novel_7b.yaml --n-samples 1000 --scope subset --prepare-only --output-dir "$R" --run-id mem0_docqa__graphrag_bench_novel__qwen25-7b__snapshot-build__8008__20261004 --llm-base-url http://localhost:8008/v1 --memory-llm-base-url http://localhost:8008/v1 2>&1 | tee -a /tmp/mem0-docqa-snapshots-8008.log
```

## Answer protocol

最终 answer 对齐 main 分支 Naive RAG：`top_k=5`、`temperature=0`、`max_tokens=128`，并复用
`system + Context / Question / Answer` QA prompt。Mem0 检索到的 facts 是该 context 的内容，保留 title/source id。

## Ingestion 语义适配

Mem0 官方 `Memory.add(str)` 会将字符串转为 `role=user` message，并套用 conversation-oriented additive
extraction prompt。DocQA 变体通过官方公开的 `Memory.add(..., prompt=...)` per-call hook 传入
`document_qa_factual_source_v1`：本次 new-message content 是 factual QA 的 reference source，抽取应为原子、
自包含、受原文证据约束的事实，并避免 user/speaker attribution 与无根据的 preference/intent inference。

该 instruction 是与上游 system prompt 兼容的输入语义补充，不替换或修改 `third_party/mem0`。正式运行前应 smoke
确认它减少 `User shared ...` 式事实表述，且不损失关键实体、日期、数值与关系。

## 结果状态

2026-08-17 的 HotpotQA / TriviaQA 初跑使用旧 `top_k=10` 和旧 answer prompt，保留用于诊断 extraction，不能作为
与 main RAG 横向比较的正式结果。启用当前对齐 answer protocol 与 extraction instruction 后需要重跑。

## 7B 正式运行（n1000）

HotpotQA 与 TriviaQA 均由共享 dataset YAML 固定为与 main RAG 相同的前 1,000 题。使用同一服务串行运行：

```bash
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results
.venv-mem0/bin/python scripts/run_document_qa_memory.py --config configs/experiments/mem0_docqa_hotpotqa.yaml --output-dir "$R" --llm-base-url http://localhost:8006/v1 --memory-llm-base-url http://localhost:8006/v1 &&
.venv-mem0/bin/python scripts/run_document_qa_memory.py --config configs/experiments/mem0_docqa_triviaqa.yaml --output-dir "$R" --llm-base-url http://localhost:8006/v1 --memory-llm-base-url http://localhost:8006/v1
```

## 7B 正式运行：2WikiMultihopQA dev（n1000）

2Wiki 的每题有独立的 10 篇 Wikipedia paragraphs；dataset YAML 固定读取 dev split 前 1,000 题。
本次与 MemoryOS、MemoryBank 同属 8008 队列，端口内串行执行：

```bash
.venv-mem0/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/mem0_docqa_twowikimultihopqa.yaml --output-dir "$R" --llm-base-url http://localhost:8008/v1 --memory-llm-base-url http://localhost:8008/v1
```

## FRAMES localwiki 正式运行（n172，8006 队列）

```bash
.venv-mem0/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/mem0_docqa_frames_localwiki.yaml --output-dir "$R" --llm-base-url http://localhost:8006/v1 --memory-llm-base-url http://localhost:8006/v1
```

## GraphRAG-Bench medical / novel（共享 corpus，n1000）

使用 `.venv-mem0`、8006，两个 subset 串行执行：

```bash
.venv-mem0/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/mem0_docqa_graphrag_bench_medical.yaml --scope subset --output-dir "$R" --llm-base-url http://localhost:8006/v1 --memory-llm-base-url http://localhost:8006/v1 &&
.venv-mem0/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/mem0_docqa_graphrag_bench_novel.yaml --scope subset --output-dir "$R" --llm-base-url http://localhost:8006/v1 --memory-llm-base-url http://localhost:8006/v1
```

## MultiHop-RAG 正式运行（共享 corpus，n1000，Qwen 7B）

MultiHop-RAG 按 main 分支协议使用一个全局 corpus；`--scope shared` 会先完成一次全局 ingest，再回答 1,000 个问题。
Mem0 使用本地 `all-MiniLM-L6-v2`，不占用 embedding API 端口。Zep 与 mem0_g 不在本轮队列中。

```bash
cd /home/lhz/code/LLM-KnowledgeArena && export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 && R=/raid5/zhiyangli/LLM-KnowledgeArena-Results && .venv-mem0/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/mem0_docqa_multihoprag.yaml --n-samples 1000 --scope shared --output-dir "$R" --llm-base-url http://localhost:8009/v1 --memory-llm-base-url http://localhost:8009/v1
```

## NQ-HTML 正式运行（n1000，Qwen 7B）

NQ-HTML 每题使用自己的完整 HTML 文档；Mem0 使用本地 `all-MiniLM-L6-v2`，不需要 embedding API。

```bash
cd /home/lhz/code/LLM-KnowledgeArena && export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 && R=/raid5/zhiyangli/LLM-KnowledgeArena-Results && .venv-mem0/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/mem0_docqa_nq_html.yaml --output-dir "$R" --llm-base-url http://localhost:8006/v1 --memory-llm-base-url http://localhost:8006/v1
```

## NQ-REAR 全量运行（2026-09-10，Qwen 7B）

NQ-REAR 使用 HippoRAG2/REAR 的 9,633 条 shared passages 和 1,000 条 query；
`scope=shared` 只 prepare 一次 corpus。Mem0 使用 `.venv-mem0` 本地加载
`all-MiniLM-L6-v2`，`SentenceTransformer` 自动使用 CUDA，不需要 embedding API、Neo4j 或 reranker。
本次 LLM 使用端口 `8008`，run ID 为
`mem0_docqa__nq_rear__qwen25-7b__full__8008__20260910`。

```bash
cd /home/lhz/code/LLM-KnowledgeArena
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
.venv-mem0/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/mem0_docqa_nq_rear.yaml \
  --n-samples 1000 --scope shared \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id mem0_docqa__nq_rear__qwen25-7b__full__8008__20260910 \
  --llm-base-url http://localhost:8008/v1 \
  --memory-llm-base-url http://localhost:8008/v1
```

## Qwen2.5-14B HotpotQA 正式运行（n1000）

本轮使用独立的 `configs/experiments/mem0_docqa_hotpotqa_14b.yaml`，answer/memory LLM 均指向无
tool-call 的 Qwen2.5-14B 服务 `8007`。Mem0 使用本地 `all-MiniLM-L6-v2`，不需要额外 embedding API
或 Docker 服务；正式结果写入统一结果目录，run ID 自动生成。

```bash
cd /home/lhz/code/LLM-KnowledgeArena && export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 && R=/raid5/zhiyangli/LLM-KnowledgeArena-Results && .venv-mem0/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/mem0_docqa_hotpotqa_14b.yaml --output-dir "$R" --llm-base-url http://localhost:8007/v1 --memory-llm-base-url http://localhost:8007/v1
```

## Qwen2.5-14B 2WikiMultihopQA-dev 正式运行（n1000）

本轮使用 `configs/experiments/mem0_docqa_twowikimultihopqa_14b.yaml`，answer/memory LLM 均指向无
tool-call 的 Qwen2.5-14B 服务 `8007`。Mem0 使用本地 `all-MiniLM-L6-v2`，不需要额外 embedding API
或 Docker 服务；run ID 自动生成，结果写入统一结果目录。

```bash
cd /home/lhz/code/LLM-KnowledgeArena && export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 && R=/raid5/zhiyangli/LLM-KnowledgeArena-Results && .venv-mem0/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/mem0_docqa_twowikimultihopqa_14b.yaml --output-dir "$R" --llm-base-url http://localhost:8007/v1 --memory-llm-base-url http://localhost:8007/v1
```

## 2026-09-12：NQ-REAR 全量运行（Qwen2.5-7B，8009，embedding GPU7）

本轮使用与当前 2Wiki 实验相同的 Qwen2.5-7B-Instruct 服务 `8009` 作为 answer/memory LLM；
Mem0 为 vector-only 配置（`enable_graph=false`），使用本地 `all-MiniLM-L6-v2` 和 FAISS，
不需要 Neo4j、embedding API 或 reranker。NQ-REAR 使用 `scope=shared`，只 prepare 一次 shared corpus；
本地 embedding 绑定物理 GPU7。

```bash
CUDA_VISIBLE_DEVICES=7 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 \
  .venv-mem0/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/mem0_docqa_nq_rear.yaml \
  --n-samples 1000 --scope shared \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id mem0_docqa__nq_rear__qwen25-7b__full__8009__20260912 \
  --llm-base-url http://localhost:8009/v1 \
  --memory-llm-base-url http://localhost:8009/v1 \
  2>&1 | tee /tmp/mem0-nq-rear-8009-gpu7.log
```

## MSRS-Story（2026-09-13，Qwen2.5-7B，8007，GPU7）

使用 `configs/experiments/mem0_docqa_msrs_story.yaml`，test split 取 260 题，`scope=shared`，
共享 1,138 个 documents。Mem0 使用 `.venv-mem0`、本地 `all-MiniLM-L6-v2` 和 FAISS；通过
`CUDA_VISIBLE_DEVICES=7` 请求 GPU7，若 CUDA 可用则 SentenceTransformer 使用该卡。不需要 Neo4j 或额外
embedding 服务。该任务与 A-MEM token-fitting 重跑共用 8007，但由同一个 tmux shell 串行执行。

```bash
CUDA_VISIBLE_DEVICES=7 .venv-mem0/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/mem0_docqa_msrs_story.yaml \
  --n-samples 260 --scope shared \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id mem0_docqa__msrs_story__qwen25-7b__full__8007__20260913_gpu7 \
  --llm-base-url http://localhost:8007/v1 \
  --memory-llm-base-url http://localhost:8007/v1
```

## MSRS-Story 长答案正式重跑（2026-09-14，8006，GPU7）

该轮与 A-MEM、MemoryOS 串行执行；完整 queue 命令记录在
`docs/benchmark_notes/msrs_story.md`。Mem0 使用 `.venv-mem0`、本地 embedding
和 GPU7，no-tool-call Qwen2.5-7B 使用 `http://localhost:8006/v1`：

```bash
CUDA_VISIBLE_DEVICES=7 .venv-mem0/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/mem0_docqa_msrs_story.yaml \
  --n-samples 260 --scope shared \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id mem0_docqa__msrs_story__qwen25-7b__longform__8006__20260914_gpu7 \
  --llm-base-url http://localhost:8006/v1 \
  --memory-llm-base-url http://localhost:8006/v1
```
