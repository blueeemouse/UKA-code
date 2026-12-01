# A-MEM Document-QA 变体

本文件记录 `amem_docqa`；原 `amem` conversation-memory 方法及其 LoCoMo/MAB-LME 复现路径不变。通用迁移
原则见 [memory_to_document_qa.md](memory_to_document_qa.md)。

## 实现与隔离

- 实现：`src/ragbench/methods/memory/amem_document_qa.py:AMemDocumentQAMethod`；
- 配置：`configs/methods/amem_docqa.yaml`；
- runner：`scripts/run_document_qa_memory.py`。

每题的 documents 转为中性 `role=document` notes，保留 title/source metadata，不伪造 speaker、用户偏好或事件时间。
每个 QA sample 都创建新的 A-MEM memory system，不能跨题继承 notes。

## Answer protocol

最终 answer 对齐 main 分支 Naive RAG：`top_k=5`、`temperature=0`、`max_tokens=128` 与
`system + Context / Question / Answer` QA prompt。A-MEM 的 dense note retrieval 与可选 link expansion 仍按方法自身
配置执行。回答前会使用目标回答模型 tokenizer 对完整 chat request 做输入预算检查；当前
`answer_input_budget_tokens=28000`，为 32K serving context 预留回答和格式开销。超限时只从检索结果尾部
丢弃 evidence，必要时对第一个超限文档做 prefix 截断，不改变 A-MEM 的检索、note 添加或 link expansion。
完整检索结果仍保留在 trace 中，并记录实际发送文档及 token 截断审计信息。

## Ingestion 语义

A-MEM 上游的首个 LLM 调用为 generic `Content for analysis` → `KEYWORDS / CONTEXT / TAGS`，后续 evolve prompts
只处理 notes 与邻居，并未假设 user/assistant conversation 或 user profile。因此 DocQA 变体不需要、也不应为了表面
统一而改动 third-party A-MEM prompt；标题与来源由 adapter 的文档内容和 metadata 保留。

## Prepare snapshot 与跨模型复用

snapshot 功能已下沉至正常的 `AMemMemoryMethod` / `AMemDocumentQAMethod`：
`configs/methods/amem.yaml` 与 `configs/methods/amem_docqa.yaml` 都显式默认
`memory_snapshot_mode: off`，故既有 baseline 的 ingestion、evolution 与 retrieval
路径完全不变。只有显式设为 `save` 或 `load` 时，正常的 baseline 类才会保存或复用
post-evolution state；不再需要为正式复用实验切换到 snapshot 变体类。

snapshot 包含 post-evolution notes、links、timestamps、evolution history、
retriever corpus、向量和输入 fingerprint。`load` 时会校验 sample/fingerprint/
embedding model，并跳过 A-MEM memory LLM prepare。已有 HotpotQA snapshot-load
运行已经验证了这条复用路径。

因此可以构造一个明确标注的组合：**Qwen2.5-7B prepare + Qwen3.5-27B answer**。
这不是完整的 Qwen3.5-27B A-MEM baseline，因为 note evolution 仍由 7B 完成；
但它适合测量“固定 7B memory state 后换 answer model”的效果。load 时还需要
把 `answer_tokenizer_model` 切换到 27B tokenizer；snapshot 本身只要求 embedding
model 保持一致。

本轮四个 shared-corpus 7B prepare 配置及 snapshot 路径为：

| Dataset | Build config | Snapshot directory |
| --- | --- | --- |
| HotpotQA（既有 baseline artifact） | `amem_docqa_hotpotqa_snapshot_build.yaml` | `/raid5/zhiyangli/LLM-KnowledgeArena-Results/amem_snapshots/hotpotqa/qwen25-7b-instruct/` |
| GraphRAG-Bench medical | `amem_docqa_snapshot_build_graphrag_bench_medical_7b.yaml` | `/raid5/zhiyangli/LLM-KnowledgeArena-Results/amem_snapshots/graphrag_bench_medical/qwen25-7b-instruct-baseline-docqa/` |
| GraphRAG-Bench novel | `amem_docqa_snapshot_build_graphrag_bench_novel_7b.yaml` | `/raid5/zhiyangli/LLM-KnowledgeArena-Results/amem_snapshots/graphrag_bench_novel/qwen25-7b-instruct-baseline-docqa/` |
| MSRS-Story | `amem_docqa_snapshot_build_msrs_story_7b.yaml` | `/raid5/zhiyangli/LLM-KnowledgeArena-Results/amem_snapshots/msrs_story/qwen25-7b-instruct-baseline-docqa/` |
| NQ-REAR | `amem_docqa_snapshot_build_nq_rear_7b.yaml` | `/raid5/zhiyangli/LLM-KnowledgeArena-Results/amem_snapshots/nq_rear/qwen25-7b-instruct-baseline-docqa/` |

本轮使用 `--n-samples 1 --scope shared`，只回答一个 smoke 问题，但 prepare
仍覆盖完整 shared corpus。队列使用 `.venv-amem` 和 8008，日志为
`/tmp/amem-docqa-baseline-7b-prepare-8008.log`。

## 结果状态

2026-08-17 的旧 A-MEM DocQA 队列在完成前已中断，且使用旧 `top_k=10` / answer prompt；partial artifact 不作为
正式结果。应按当前对齐配置重跑。

## Embedding 设备

当前 `.venv-amem` 中的 A-MEM 运行进程未获得可用 CUDA embedding 路径，因此其 `SentenceTransformer` embedding
实际运行在 CPU。该行为来自该专用环境，而非本次 Document-QA adapter 有意指定 CPU；正式结果应据此记录其时间开销。
为避免在正式队列运行中改变环境或引入不可比性，当前不在运行时强行切换设备。相比之下，同批的 Mem0 与 Mem0-G
embedding 自动使用空闲的 GPU 0。

## 7B 正式运行（n1000）

HotpotQA 与 TriviaQA 均由共享 dataset YAML 固定为与 main RAG 相同的前 1,000 题。使用同一服务串行运行：

```bash
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results
.venv-amem/bin/python scripts/run_document_qa_memory.py --config configs/experiments/amem_docqa_hotpotqa.yaml --output-dir "$R" --llm-base-url http://localhost:8009/v1 --memory-llm-base-url http://localhost:8009/v1 &&
.venv-amem/bin/python scripts/run_document_qa_memory.py --config configs/experiments/amem_docqa_triviaqa.yaml --output-dir "$R" --llm-base-url http://localhost:8009/v1 --memory-llm-base-url http://localhost:8009/v1
```

## MSRS-Story 重跑（2026-09-13，Qwen2.5-7B，8007）

此前误用 `.venv-mem0` 运行 A-MEM；该环境没有 A-MEM 上游无条件导入的
`litellm`，因此在 `prepare_corpus` 初始化阶段失败。A-MEM 应继续使用其既有的
`.venv-amem` 环境。该环境的 PyTorch 为 CPU 版，所以本次 SentenceTransformer
embedding 按既有 A-MEM 运行约定使用 CPU；`CUDA_VISIBLE_DEVICES` 不会将 CPU-only
环境变为 GPU embedding。

本次只重跑 A-MEM，使用独立 retry run ID；MSRS-Story test split 为 260 queries，
共享 corpus 为 1,138 个 documents，LLM 使用 `8007`。

```bash
cd /home/lhz/code/LLM-KnowledgeArena
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results
.venv-amem/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/amem_docqa_msrs_story.yaml \
  --n-samples 260 --scope shared \
  --output-dir "$R" \
  --run-id amem_docqa__msrs_story__qwen25-7b__full__8007__20260913_retry \
  --llm-base-url http://localhost:8007/v1 \
  --memory-llm-base-url http://localhost:8007/v1 \
  2>&1 | tee /tmp/amem-msrs-story-8007-retry.log
```

## MSRS-Story 重跑：A-MEM token fitting 后接 Mem0（2026-09-13，8007）

本轮使用回答前完整 prompt token fitting。A-MEM 仍使用 `.venv-amem`；该环境为 CPU-only PyTorch，
因此不强制切换 embedding 设备。随后串行运行 Mem0，使用 `.venv-mem0` 和本地 `all-MiniLM-L6-v2`，
通过 `CUDA_VISIBLE_DEVICES=7` 让其在 CUDA 可用时使用 GPU7。Mem0 使用 FAISS 本地存储，不需要额外的
embedding API、Neo4j 或 Docker 服务。两个任务共用 8007，但严格串行。

```bash
cd /home/lhz/code/LLM-KnowledgeArena
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results
status=0
.venv-amem/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/amem_docqa_msrs_story.yaml \
  --n-samples 260 --scope shared \
  --output-dir "$R" \
  --run-id amem_docqa__msrs_story__qwen25-7b__full__8007__20260913_tokenfit \
  --llm-base-url http://localhost:8007/v1 \
  --memory-llm-base-url http://localhost:8007/v1 \
  2>&1 | tee /tmp/amem-msrs-story-8007-tokenfit.log || status=$?
if [ "$status" -eq 0 ]; then
  CUDA_VISIBLE_DEVICES=7 .venv-mem0/bin/python -u scripts/run_document_qa_memory.py \
    --config configs/experiments/mem0_docqa_msrs_story.yaml \
    --n-samples 260 --scope shared \
    --output-dir "$R" \
    --run-id mem0_docqa__msrs_story__qwen25-7b__full__8007__20260913_gpu7 \
    --llm-base-url http://localhost:8007/v1 \
    --memory-llm-base-url http://localhost:8007/v1 \
    2>&1 | tee /tmp/mem0-msrs-story-8007-gpu7.log || status=$?
fi
echo "SERIAL_QUEUE_EXIT=$status"
echo "Session intentionally kept open"
```

## MSRS-Story 长答案正式重跑（2026-09-14，8006，GPU7）

该轮与 Mem0、MemoryOS 串行执行；完整 queue 命令记录在
`docs/benchmark_notes/msrs_story.md`。A-MEM 使用 `.venv-amem`，本地 embedding
绑定 GPU7，no-tool-call Qwen2.5-7B 使用 `http://localhost:8006/v1`：

```bash
CUDA_VISIBLE_DEVICES=7 .venv-amem/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/amem_docqa_msrs_story.yaml \
  --n-samples 260 --scope shared \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id amem_docqa__msrs_story__qwen25-7b__longform__8006__20260914_gpu7 \
  --llm-base-url http://localhost:8006/v1 \
  --memory-llm-base-url http://localhost:8006/v1
```

## 7B 正式运行：2WikiMultihopQA dev（n1000）

2Wiki 每题独立处理 10 篇 Wikipedia paragraphs，dataset YAML 固定 dev 前 1,000 题。A-MEM 在 8006 队列先运行，随后
依次运行 MemoChat 与 Letta；同一端口内严格串行。

```bash
.venv-amem/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/amem_docqa_twowikimultihopqa.yaml --output-dir "$R" --llm-base-url http://localhost:8006/v1 --memory-llm-base-url http://localhost:8006/v1
```

## FRAMES localwiki 正式运行（n172，8008 队列）

```bash
.venv-amem/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/amem_docqa_frames_localwiki.yaml --output-dir "$R" --llm-base-url http://localhost:8008/v1 --memory-llm-base-url http://localhost:8008/v1
```

## GraphRAG-Bench medical / novel（共享 corpus，n1000）

使用 `.venv-amem`、8006，两个 subset 串行执行：

```bash
.venv-amem/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/amem_docqa_graphrag_bench_medical.yaml --scope subset --output-dir "$R" --llm-base-url http://localhost:8006/v1 --memory-llm-base-url http://localhost:8006/v1 &&
.venv-amem/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/amem_docqa_graphrag_bench_novel.yaml --scope subset --output-dir "$R" --llm-base-url http://localhost:8006/v1 --memory-llm-base-url http://localhost:8006/v1
```

## MultiHop-RAG 正式运行（共享 corpus，n1000，Qwen 7B）

`--scope shared` 与 main 分支的全局 corpus 协议一致：每个方法只 ingest 一次共享文档库，随后回答全部 1,000 个问题。
A-MEM 使用既有 `.venv-amem` 的本地 embedding，不占用 embedding API 端口；Zep 与 mem0_g 暂不加入本轮。

```bash
cd /home/lhz/code/LLM-KnowledgeArena && export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 && R=/raid5/zhiyangli/LLM-KnowledgeArena-Results && .venv-amem/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/amem_docqa_multihoprag.yaml --n-samples 1000 --scope shared --output-dir "$R" --llm-base-url http://localhost:8009/v1 --memory-llm-base-url http://localhost:8009/v1
```

## NQ-HTML 正式运行（n1000，Qwen 7B）

NQ-HTML 每题使用自己的完整 HTML 文档；A-MEM 使用既有 `.venv-amem` 的本地 embedding，不需要 embedding API。

```bash
cd /home/lhz/code/LLM-KnowledgeArena && export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 && R=/raid5/zhiyangli/LLM-KnowledgeArena-Results && .venv-amem/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/amem_docqa_nq_html.yaml --output-dir "$R" --llm-base-url http://localhost:8006/v1 --memory-llm-base-url http://localhost:8006/v1
```

## Qwen2.5-14B HotpotQA 正式运行（n1000）

使用独立的 14B experiment YAML，answer/memory LLM 均指向无 tool-call 的 `8007`。A-MEM 继续使用
`.venv-amem` 和本地 CPU embedding，不需要额外 embedding API 或 Docker 服务；正式结果写入统一结果目录。

```bash
cd /home/lhz/code/LLM-KnowledgeArena && export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 && R=/raid5/zhiyangli/LLM-KnowledgeArena-Results && .venv-amem/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/amem_docqa_hotpotqa_14b.yaml --output-dir "$R" --llm-base-url http://localhost:8007/v1 --memory-llm-base-url http://localhost:8007/v1
```

## Qwen2.5-14B 2WikiMultihopQA-dev 正式运行（n1000）

本轮使用 `configs/experiments/amem_docqa_twowikimultihopqa_14b.yaml`，answer/memory LLM 均指向无
tool-call 的 Qwen2.5-14B 服务 `8007`。A-MEM 继续使用 `.venv-amem` 的本地 CPU embedding，不需要额外
embedding API 或 Docker 服务；run ID 自动生成，结果写入统一结果目录。

```bash
cd /home/lhz/code/LLM-KnowledgeArena && export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 && R=/raid5/zhiyangli/LLM-KnowledgeArena-Results && .venv-amem/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/amem_docqa_twowikimultihopqa_14b.yaml --output-dir "$R" --llm-base-url http://localhost:8007/v1 --memory-llm-base-url http://localhost:8007/v1
```
# Qwen3.5-27B / 8013 串行续跑

27B DocQA 使用 `.venv-amem`，服务端为 `http://localhost:8013/v1`，模型名为
`qwen35-27b`。所有命令均传入 `--disable-thinking`，并将 ingest/answer
tokenizer 显式设为 `/raid5/zhiyangli/model/Qwen3.5-27B`。

MAB-LME 成功后，使用以下脚本自动串行接续剩余 6 个 benchmark：

```bash
./scripts/run_qwen35_amem_docqa_after_mab.sh <MAB_运行脚本PID>
```

脚本顺序为：2WikiMultihopQA、HotpotQA、GraphRAG-Bench medical、
GraphRAG-Bench novel、NQ-REAR、MSRS-Story。脚本会先检查 MAB 的
`prepare_errors=0` 且 predictions 无 error，检查不通过时不会继续运行。

## Qwen3.5-27B：复用 7B A-MEM snapshot（2026-10-07）

为避免在后续共享语料 benchmark 上重复 A-MEM 的昂贵 note evolution，本轮固定 7B 的
post-evolution memory state，只将 answer LLM 切换为 Qwen3.5-27B。这是
**7B prepare + 27B answer** 的组合实验，不应标为完整 27B A-MEM baseline。

可用且已验证完整的 snapshot 为：

| Benchmark | 7B snapshot | Notes |
| --- | --- | ---: |
| GraphRAG-Bench medical | `amem_snapshots/graphrag_bench_medical/qwen25-7b-instruct-baseline-docqa/` | 687 |
| GraphRAG-Bench novel | `amem_snapshots/graphrag_bench_novel/qwen25-7b-instruct-baseline-docqa/` | 3264 |
| NQ-REAR | `amem_snapshots/nq_rear/qwen25-7b-instruct-baseline-docqa/` | 9633 |
| MSRS-Story | `amem_snapshots/msrs_story/qwen25-7b-instruct-baseline-docqa/` | 1138 |

正式复用均使用正常 baseline 类
`ragbench.methods.memory.amem_document_qa:AMemDocumentQAMethod`（method ref:
`configs/methods/amem_docqa.yaml`）。一题 smoke 会确认 fingerprint 一致、
`memory_snapshot_mode=load`、`memory_add_count=0`，且 prepare 阶段没有 memory-LLM
token/call；snapshot load 的约 6 秒仅为本进程重建 MiniLM retriever 与读取 vectors，
不是重新 evolution。该正常 baseline smoke 的 RID 为
`amem_docqa__graphrag_bench_medical__qwen35-27b__baseline-7b-snapshot-load__8013__smoke-20261007`：
实际 trace 为 687 notes、`memory_llm_total_tokens=0`、`memory_add_count=0`。

正式串行命令：

```bash
tmux new-session -d -s amem-qwen35-baseline-snapshot-reuse-8013 \
  'cd /home/lhz/code/LLM-KnowledgeArena && exec ./scripts/run_qwen35_amem_snapshot_reuse_serial.sh 2>&1 | tee /tmp/amem-qwen35-baseline-snapshot-reuse-8013.log'
tmux new-window -t amem-qwen35-baseline-snapshot-reuse-8013 -n monitor \
  'tail -F /tmp/amem-qwen35-baseline-snapshot-reuse-8013.log'
```

脚本依次跑 Medical、Novel、NQ-REAR、MSRS-Story，显式使用 8013、Qwen3.5-27B tokenizer 和
`--disable-thinking`。2Wiki 是每题独立语料，目前没有可用于 1000 题的完整 snapshot 集合，因此不进入此复用队列；
HotpotQA 已有单题 snapshot 集合但 27B 已完成，不重复运行。

## 7B baseline artifact 五路构建（MAB-LME / HotpotQA / 2Wiki）

`scripts/run_amem_7b_artifact_build_parallel.sh` 是纯 prepare/save 队列：不调用
answer 阶段，也不生成 QA prediction。它使用正常 baseline 类（`amem` / `amem_docqa`），
显式关闭 thinking，并在以下 5 个已经启动的 Qwen2.5-7B endpoint 上并行：
`8006, 8007, 8008, 8009, 8012`。

为平衡耗时，五个 worker 各处理一个 MAB-LME conversation，并各处理不重叠的
HotpotQA / 2Wiki 行区间 `[0,200)`, `[200,400)`, ..., `[800,1000)`。三个数据集的
artifact 分别保存到：

| Dataset | Config | Snapshot directory |
| --- | --- | --- |
| MAB-LME | `amem_snapshot_build_mab_lme_7b_baseline.yaml` | `amem_snapshots/mab_lme/qwen25-7b-instruct-baseline/` |
| HotpotQA | `amem_docqa_snapshot_build_hotpotqa_7b_baseline.yaml` | `amem_snapshots/hotpotqa/qwen25-7b-instruct-baseline/` |
| 2WikiMultihopQA | `amem_docqa_snapshot_build_twowikimultihopqa_7b_baseline.yaml` | `amem_snapshots/2wikimultihopqa/qwen25-7b-instruct-baseline/` |

每个 artifact 仍以 `sample_id + input fingerprint` 命名，因而同一目录的五路写入不会互相覆盖。
启动时传入固定 tag 便于汇总：

```bash
tmux new-session -d -s amem-7b-artifact-build \
  'cd /home/lhz/code/LLM-KnowledgeArena && exec ./scripts/run_amem_7b_artifact_build_parallel.sh 20261007-7b-baseline-parallel 2>&1 | tee /tmp/amem-7b-artifact-build-20261007-7b-baseline-parallel.log'
tmux new-window -t amem-7b-artifact-build -n monitor \
  'tail -F /tmp/amem-7b-artifact-build-20261007-7b-baseline-parallel.log'
```

## Qwen3.5-27B：余下四项 7B artifact-load（LoCoMo / MAB / Hotpot / 2Wiki）

当 8013 的 Qwen3.5-27B 服务可用时，使用
`scripts/run_qwen35_amem_remaining_snapshot_reuse_serial.sh` 串行完成余下四项。所有
load config 都使用正常 baseline `amem` / `amem_docqa` 类、`--disable-thinking`；DocQA
还显式传入 Qwen3.5 tokenizer。它们只做 27B answer，不会重新调用 A-MEM memory LLM：

| Benchmark | Load config | 7B snapshot directory |
| --- | --- | --- |
| LoCoMo | `amem_locomo_qwen35_27b_snapshot_load.yaml` | `amem_snapshots/locomo/qwen25-7b-instruct/` |
| MAB-LME | `amem_mab_lme_qwen35_27b_snapshot_load.yaml` | `amem_snapshots/mab_lme/qwen25-7b-instruct-baseline/` |
| HotpotQA | `amem_docqa_hotpotqa_qwen35_27b_snapshot_load.yaml` | `amem_snapshots/hotpotqa/qwen25-7b-instruct-baseline/` |
| 2WikiMultihopQA | `amem_docqa_twowikimultihopqa_qwen35_27b_snapshot_load.yaml` | `amem_snapshots/2wikimultihopqa/qwen25-7b-instruct-baseline/` |

```bash
tmux new-session -d -s amem-qwen35-remaining-snapshot-reuse-8013 \
  'cd /home/lhz/code/LLM-KnowledgeArena && exec ./scripts/run_qwen35_amem_remaining_snapshot_reuse_serial.sh 20261008-remaining-7b-snapshot-load 2>&1 | tee /tmp/amem-qwen35-remaining-snapshot-reuse-8013.log'
tmux new-window -t amem-qwen35-remaining-snapshot-reuse-8013 -n monitor \
  'tail -F /tmp/amem-qwen35-remaining-snapshot-reuse-8013.log'
```

已于 2026-10-08 以 tag `20261008-remaining-7b-snapshot-load` 启动；tmux session 为
`amem-qwen35-remaining-snapshot-reuse-8013`，日志为
`/tmp/amem-qwen35-remaining-snapshot-reuse-8013.log`。执行顺序为 LoCoMo、MAB-LME、
HotpotQA、2WikiMultihopQA；run ID 统一含 `baseline-7b-snapshot-load__8013`。
