# Memory-R2

## 状态

Memory-R2 是训练型的 agentic memory 方法。项目接入的是公开的
LoGo-GRPO memory-manager checkpoint，而不是重新训练该方法；因此 adapter
运行时的 `requires_training` 为 `false`。

- 上游代码：https://github.com/ahmedehabb/Memory-R2
- 上游权重：https://huggingface.co/ahmedehabb/Memory-R2
- 基座：`Qwen/Qwen2.5-7B-Instruct`
- 权重许可证与上游代码许可证：Apache-2.0
- manager 权重目录：`/raid5/lhz/models/Memory-R2`
- answer-agent 权重目录：`/raid5/lhz/models/Memory-R2-answer-agent`

下载命令：

```bash
.venv-model-download/bin/hf download \
  ahmedehabb/Memory-R2 \
  --local-dir /raid5/lhz/models/Memory-R2 \
  --max-workers 4
```

启动两个 vLLM 服务（使用项目本地 `.venv-local-llm` 环境）：

```bash
CUDA_VISIBLE_DEVICES=1 /home/lhz/code/LLM-KnowledgeArena/.venv-local-llm/bin/python \
  -m vllm.entrypoints.openai.api_server \
  --model /raid5/lhz/models/Memory-R2-answer-agent \
  --host 0.0.0.0 \
  --port 8009

# Memory manager: port 8008
CUDA_VISIBLE_DEVICES=7 /home/lhz/code/LLM-KnowledgeArena/.venv-local-llm/bin/python \
  -m vllm.entrypoints.openai.api_server \
  --model /raid5/lhz/models/Memory-R2 \
  --host 0.0.0.0 \
  --port 8008
```

命令省略 `--dtype`，由 vLLM 按默认 `auto` 选择模型 dtype。启动后检查两个 `/v1/models` endpoint，并用一次短请求确认生成可用。

## 方法机制

上游将 Memory-R2 checkpoint 定位为外部记忆管理器，论文中最终答案由单独的 answer agent 生成。本项目按当前实验约定，manager client 指向 `8008`，answer client 指向 `8009`；两阶段是独立调用。

每个 sample 依次经过两阶段：

```text
conversation turns
  -> stage 1 extractor: atomic facts
  -> stage 2 manager: INSERT / UPDATE / DELETE
  -> sample-local memory store
  -> semantic retrieval + answer-agent LLM call
```

### 阶段 1：事实抽取

memory extractor 从当前 session 的对话块中产生 JSON：

```json
{"facts": [{"speaker": "John", "dia_id": "D1:2", "fact": "John likes chess"}]}
```

事实应是原子、带显式主体、可独立理解且有来源 `dia_id` 的长期信息。

### 阶段 2：记忆维护

manager 接收既有记忆、上述事实及每项事实的语义候选记忆 ID，返回：

```json
{"operations": [
  {"operation": "INSERT", "speaker": "John", "content": "John likes chess", "dia_id": "D1:2"},
  {"operation": "UPDATE", "memory_id": "existing-id", "content": "...", "dia_id": "D2:4"},
  {"operation": "DELETE", "memory_id": "obsolete-id"}
]}
```

`UPDATE` 只能补充或修正同一事实，不能丢失旧事实；`DELETE` 只能处理明确矛盾。

本项目直接使用上游 `prompt/math/multi_turn_mamrp.py` 中的
`MEMORY_REASONER_PROMPT` 和 `MEMORY_EXECUTOR_PROMPT`，以
`memory_r2_upstream_prompts.py` 保留其原文。两者只依赖统一的
`speaker`、`text`、`dia_id` 对话字段及 `{memories, facts}` 操作输入，因而同样适用于
LoCoMo 和 LongMemEval 语义兼容的 MAB-LME；不包含特定 benchmark 的 QA wording。

Document QA 的输入是参考文档而非个人对话，smoke 显示通用 Qwen 使用官方
`MEMORY_REASONER_PROMPT` 时会对部分文档返回空 facts，导致 Executor 不运行。
因此 DocQA profile 使用 `DOCUMENT_QA_REASONER_PROMPT` 抽取来源支持的事实，Executor
仍使用官方 `MEMORY_EXECUTOR_PROMPT`。memory benchmark 继续逐字使用官方 Reasoner。

## 本项目实现

实现入口：

- `src/ragbench/methods/memory/memory_r2.py`
- `configs/methods/memory_r2.yaml`
- `scripts/run_memory_r2_locomo.py`
- `configs/experiments/memory_r2_locomo.yaml`

`prepare_sample(sample)` 初始化 sample-local memory store，并按 session 依次完成两阶段写入。
`answer(query)` 对该 sample 的 memory store 做语义检索，构造 `Document` evidence 并调用框架注入的 answer LLM。Memory bench 使用与 MemoryOS 对齐的 MemoryData 短回答模板；Document QA 使用项目共享 DocQA prompt，MSRS-Story 使用长回答 profile。每条记忆都保留 `speaker`、`session_time(s)` 和 `dia_ids`，用于 trace 与溯源。LoCoMo 和 MAB-LME loader 均将 session 时间戳放入每个 turn；Reasoner 输入带有该字段，INSERT 将其存入记忆，UPDATE 会合并新来源时间。memory-benchmark 最终回答 prompt 也显式呈现 speaker 和 session time，供时间相关问题作答。DocQA 没有对话 session 时间语义时不造时间戳。

若输入 sample 没有 `conversation_turns` 而有 `context_docs`，adapter 会将每篇文档标准化为
一个 `Document` speaker 的 turn，再沿用对应的文档抽取器与官方 Executor 写入流程；
MSRS-Story 的最终回答预算应在其 experiment config 中覆盖为
`answer_max_tokens: 1024`，与现有 document-QA 约定一致。

不同 sample 不共享 memory store，因此不会出现跨 conversation 泄漏。

### Memory state cache

Memory-R2 keeps a normalized embedding vector for every stored memory. INSERT
encodes only the new memory, UPDATE re-encodes only the updated memory, and
candidate/answer retrieval encodes only the incoming fact or question before a
matrix dot product. This avoids re-encoding every retained memory for every
new fact.

Setting `memory_snapshot_mode: save` stores each sample's memory records and
embedding matrix below the run-local `memory_dir`, or below an explicitly set
`memory_snapshot_dir` for reuse across experiment runs. The snapshot key is a
fingerprint of the normalized input and memory-affecting configuration.
Setting `load` requires that exact state and skips manager calls; `save` always
rebuilds then writes one; `off` disables persistence. Snapshots remain
sample-local and therefore do not introduce cross-conversation memory sharing.

### Formal cache-build queue (2026-11-01)

The first formal queue builds, rather than loads, reusable snapshots. It runs
serially to avoid competing for the answer-agent (port 8009) and manager
(port 8008); the runner's MiniLM embedding model is restricted to GPU 7.

```bash
cd /home/lhz/code/LLM-KnowledgeArena
tmux new-session -d -s memory-r2-formal-build \
  'bash scripts/run_memory_r2_formal_build_serial.sh'
tmux attach -t memory-r2-formal-build
```

The exact queue, in order, is GraphRAG-Medical, MSRS-Story, and
GraphRAG-Novel. It uses `.venv/bin/python`, `PYTHONUNBUFFERED=1`,
`CUDA_VISIBLE_DEVICES=7` (unless overridden), seed 42, answer top-k 5, and
explicit models/endpoints in every runner command. Console logs are written to
`/raid5/zhiyangli/LLM-KnowledgeArena-Results/logs/`.

First-build cache roots are:

```text
/raid5/zhiyangli/LLM-KnowledgeArena-Results/cache/memory-r2/graphrag-medical
/raid5/zhiyangli/LLM-KnowledgeArena-Results/cache/memory-r2/msrs-story
/raid5/zhiyangli/LLM-KnowledgeArena-Results/cache/memory-r2/graphrag-novel
```

For an explicit reuse run, retain the corresponding `--memory-snapshot-dir`
and replace `--memory-snapshot-mode save` with `--memory-snapshot-mode load`.

### Formal memory-benchmark queue (2026-11-02)

The next queue runs LoCoMo then MAB-LME serially, with the same environment and
explicit served-model parameters as the DocQA cache-build queue. The in-process
MiniLM embedder uses GPU 7 (`CUDA_VISIBLE_DEVICES=7`), the manager is
`http://localhost:8008/v1`, and the answer agent is `http://localhost:8009/v1`.

```bash
cd /home/lhz/code/LLM-KnowledgeArena
tmux new-session -d -s memory-r2-formal-memory-build \
  'bash scripts/run_memory_r2_formal_memory_build_serial.sh'
tmux attach -t memory-r2-formal-memory-build
```

It uses seed 42, answer `top_k=10`, `memory_snapshot_mode=save`, and writes
logs below `/raid5/zhiyangli/LLM-KnowledgeArena-Results/logs/`. Its snapshot
roots are `/raid5/zhiyangli/LLM-KnowledgeArena-Results/cache/memory-r2/locomo`
and `/raid5/zhiyangli/LLM-KnowledgeArena-Results/cache/memory-r2/mab-lme`.

### Remaining formal DocQA queue (2026-11-03)

The first answer-agent cache-build pass completed GraphRAG-Medical, MSRS-Story,
and GraphRAG-Novel. The remaining DocQA runs are HotpotQA, NQ-REAR, and
2WikiMultiHopQA. They use the same `.venv/bin/python`, seed 42, DocQA `top_k=5`,
GPU 7 for the in-process MiniLM embedder, manager `/raid5/lhz/models/Memory-R2`
on port 8008, and answer agent `/raid5/lhz/models/Memory-R2-answer-agent` on
port 8009. Each run builds and saves its own cross-run memory snapshot.

```bash
cd /home/lhz/code/LLM-KnowledgeArena
tmux new-session -d -s memory-r2-remaining-docqa \
  'bash scripts/run_memory_r2_remaining_docqa_serial.sh'
```

The queue order is HotpotQA, NQ-REAR, then 2WikiMultiHopQA. Console logs are
written to `/raid5/zhiyangli/LLM-KnowledgeArena-Results/logs/`; snapshot roots
are `/raid5/zhiyangli/LLM-KnowledgeArena-Results/cache/memory-r2/hotpotqa`,
`.../nq-rear`, and `.../twowikimultihopqa`.

### Simplified evaluation for completed memory benchmarks (2026-11-03)

For the completed LoCoMo and MAB-LME runs, use the established
`eval_memory_predictions.py --simplify --no-semantic` path. It sends only
post-hoc answer-simplification requests to Qwen2.5-7B-Instruct at port 8009;
it does not alter predictions, memory snapshots, or the formal answer-agent
configuration.

```bash
cd /home/lhz/code/LLM-KnowledgeArena
tmux new-session -d -s memory-r2-simplified-eval \
  'bash scripts/eval_memory_r2_simplified_serial.sh'
tmux attach -t memory-r2-simplified-eval
```

The script uses `.venv-eval/bin/python`, the model path
`/raid5/zhiyangli/model/Qwen2.5-7B-Instruct`, endpoint
`http://localhost:8009/v1`, `NLTK_DATA=/raid5/zhiyangli/LLM-KnowledgeArena-Results/resources/nltk_data`, and writes reports and console logs below
`/raid5/zhiyangli/LLM-KnowledgeArena-Results/`.

### Table 1 模块画像

以下映射采用结果论文 `latex-ustc/tables/method_taxonomy.tex` 的既有术语与
分类边界，描述的是本项目当前 adapter 实际启用的功能，而不是上游方法所有可能
的扩展能力。

| Table 1 栏位 | Memory-R2 | 判定依据 |
|---|---|---|
| Category | Agentic Memory | manager checkpoint 根据新事实和既有记忆决定持久记忆操作。 |
| K1--Ext. | `Sem` | Reasoner 将 turn/文档抽取为自包含的原子事实；`speaker`、`dia_id` 与时间是溯源字段，不单独构成 `Struct`。 |
| K1--Org. | `Ch` | 记忆以独立、扁平的事实记录保存；未构建节点/边图或层级树。 |
| K2--Maint. | `C/RCH` | Executor 对语义相关的既有记忆生成 `INSERT`、`UPDATE` 或冲突时的 `DELETE`；`UPDATE` 会合并来源和时间。没有独立的 retention-based forgetting/eviction，故不标 `FE`。 |
| Query processing | `Pr` | 原问题直接用于 answer-stage 检索；没有改写、扩展或分解。 |
| Retrieval | `Emb` | 对 query 和事实内容以 MiniLM embedding 做余弦相似度 top-k 检索。 |
| Evidence processing | `Id` | 检索到的事实直接进入回答 prompt；相似度阈值和 top-k 属于候选获取预算，不构成独立 rerank、fusion 或 transformation。 |
| Generation \& reasoning | `Ans` | answer LLM 基于已取回的事实生成最终回答。 |
| Control policy | `KM:Write` | 训练得到的 LoGo-GRPO manager 在摄取时决定写入、更新或删除哪条持久记忆；这不是固定的 append-only 管线。 |

可直接加入 Table 1 的紧凑行（Category 分组由表格外层 `\\multirow` 控制）：

```tex
& Memory-R2 & Sem & Ch & C/RCH & Pr & Emb & Id & Ans & KM:Write \\
```

### Context window 预检与错误处理

Memory-R2 的 manager 和 answer 请求会使用本地 `manager_model` tokenizer 的 chat
template 预先计数，要求 `input_tokens + max_tokens` 不超过配置的
`context_window_tokens: 32768`。Extractor 按实际 token 预算拆分过长的 turn；长文本按
token 切成连续片段逐段处理，不丢弃尾部。Executor 按事实批处理，并只传入这些事实检索到的
候选 memories；单条事实的候选仍超限时，按相似度从低到高移除候选，事实文本本身不截断。
回答阶段不自动截断 prompt；若输入加生成预算仍超限，会在请求发送前给出包含输入 token、
输出预算和上下文窗口的明确错误。

共享 `LocalVLLMClient` 不再重试 HTTP 4xx，因为这类请求错误重试不会修复输入；网络错误和
服务端 5xx 仍保留有限重试。当前 DocQA 的 shared-corpus prepare 在任一 prepare 错误时
会终止本次队列；memory benchmark 会把单条样本的 prepare 错误写入 metadata 并继续，因此
最终必须核对 `prepare_errors == 0`，不能只看进程是否跑完。

2026-10-22 的 GraphRAG medical 4-doc prepare smoke 在加入预检后成功：8 次 manager
调用、18 条 memory、`error: null`。原始 8010 MAB-LME 5 条样本均 prepare 失败，原始
GraphRAG medical 在 corpus prepare 失败；失败记录保留。之后确认 benchmark 输入单位应为
memory 的单个 turn、DocQA 的单篇 document，因此废弃中途启动的旧粒度队列；正式重跑使用
`ctxunit20261022` run id。

## 参数边界

### 参数与项目统一口径

下面列出当前 YAML 默认值以及正式实验中的覆盖。配置值会进入每次运行的 resolved config，便于和现有方法一样复现实验；smoke 的命令行覆盖也会写入该 resolved config。端口属于可临时覆盖的服务位置，不改变方法参数语义。

| 参数 | Memory bench | DocQA | 含义/记录口径 |
|---|---:|---:|---|
| `chunk_turns` | 0 | 0 | 默认每个 turn 单独提取；仅 memory benchmark 可显式配置多个 turn 合并处理。DocQA 固定每篇 document 单独提取 |
| `candidate_top_k` | 20 | 20 | manager 更新阶段最多提供的语义候选记忆数（内部参数） |
| `operation_similarity_threshold` | 0.1 | 0.1 | 更新操作候选记忆的最低余弦相似度 |
| `retrieval_similarity_threshold` | 0.0 | 0.0 | answer 检索的最低相似度；低于阈值的结果不返回 |
| `top_k` | 10 | 5 | 最终回答检索的记忆数上限；这是 retrieval top-k，不是生成采样 top-k |
| `extraction_max_tokens` | 2048 | 2048 | 阶段 1 facts JSON 的生成上限 |
| `operation_max_tokens` | 1024 | 1024 | 阶段 2 operations JSON 的生成上限 |
| `answer_max_tokens` | 128 | 128；MSRS-Story 1024 | 最终回答生成上限；MSRS-Story 按该 bench 的长回答需求显式覆盖 |
| `temperature` | 0.0 | 0.0 | manager 两阶段和最终回答都使用项目统一 temperature |
| `seed` | 42 | 42 | 数据抽样及 Python/NumPy/PyTorch 随机种子 |
| embedding | 本地 `all-MiniLM-L6-v2`, `cuda` | 同左 | SentenceTransformers 在 runner 进程内加载，不是独立 API；resolved config 记录模型路径和设备 |

项目的 `LLMClient.complete()` 显式接收 `temperature`、`max_tokens` 和 `stop`，但没有 generation `top_k` 参数；因此生成采样 top-k 沿用服务端默认值，不能把表中的 retrieval `top_k` 理解为采样参数。若之后需要固定采样 top-k，应在统一 LLM client 配置中显式支持并记录，而不是只改 Memory-R2。

manager 与最终回答当前均使用公开 Memory-R2 checkpoint。其 `model` 与服务地址分别记录在 method config、answer LLM config 中；LoCoMo/MAB-LME 的 resolved config 包含 method/dataset/LLM 配置、seed、PyTorch seed 信息和 git revision，DocQA 的 `.config.json` 包含 method/dataset/LLM/embedder 配置及完整 argv。`--llm-base-url` 与 `--manager-llm-base-url` 可在启动时覆盖 endpoint，覆盖值随 resolved config 保存。

候选和 answer-stage 检索使用本地 `all-MiniLM-L6-v2` embedding；不使用 hashing fallback。上游 LongMemEval 代码使用 OpenAI embedding，这是实现差异，正式实验的 resolved config 会记录本项目实际使用的本地模型与设备。

memory benchmark 的最终 answer prompt 对齐项目其他 memory 方法的 MemoryData 简短回答模板；LoCoMo 和 MAB-LME 共用该模板。上游提供 LoCoMo 与 LongMemEval 流程，可作为方法输入与数据字段的参考；MAB-LME 是 LongMemEval-S 子集，因此采用同一 memory-benchmark prompt。DocQA 与 MSRS-Story 使用项目共享回答模板。

## 正式运行命令

以下命令使用完整 experiment 配置，不传 smoke 限制参数。runner 默认将结果写入配置中的
`/raid5/zhiyangli/LLM-KnowledgeArena-Results`，并保存 predictions、metrics、trace/metadata
与 resolved config。按顺序串行运行，避免多个任务同时占用 GPU 和模型服务：

```bash
set -e
export PYTHONUNBUFFERED=1

.venv/bin/python scripts/run_memory_r2_locomo.py \
  --config configs/experiments/memory_r2_locomo.yaml

.venv/bin/python scripts/run_memory_r2_mab_lme.py \
  --config configs/experiments/memory_r2_mab_lme.yaml

.venv/bin/python scripts/run_document_qa_memory.py \
  --config configs/experiments/memory_r2_docqa_hotpotqa.yaml

.venv/bin/python scripts/run_document_qa_memory.py \
  --config configs/experiments/memory_r2_docqa_twowikimultihopqa.yaml

.venv/bin/python scripts/run_document_qa_memory.py \
  --config configs/experiments/memory_r2_docqa_nq_rear.yaml

.venv/bin/python scripts/run_document_qa_memory.py \
  --config configs/experiments/memory_r2_docqa_graphrag_bench_medical.yaml

.venv/bin/python scripts/run_document_qa_memory.py \
  --config configs/experiments/memory_r2_docqa_graphrag_bench_novel.yaml

.venv/bin/python scripts/run_document_qa_memory.py \
  --config configs/experiments/memory_r2_docqa_msrs_story.yaml
```

模型服务端口变更时，LoCoMo/MAB-LME runner 和 DocQA runner 都支持分别传入
`--llm-base-url` 与 `--manager-llm-base-url`；答案与 manager checkpoint 也可用
`--llm-model`、`--manager-llm-model` 覆盖。override 会写入 resolved config。运行前按 GPU
占用设置 `CUDA_VISIBLE_DEVICES`，它同时决定本地 embedding 所见的 CUDA 设备。

### 历史队列记录（已废弃，不可直接复用）

以下 2026-10-22 的记录保留作审计；它假定单一 `Memory-R2` 服务，使用的
8015/8010 endpoint 与当前分离的 answer-agent/manager 部署不兼容。请勿执行，正式
命令以本文件的 “Formal cache-build queue (2026-11-01)” 及
`scripts/run_memory_r2_formal_build_serial.sh` 为准。

#### 旧队列：LoCoMo → HotpotQA → NQ-REAR → MSRS-Story

2026-10-22 确认 `http://localhost:8015/v1/models` 提供 `/raid5/lhz/models/Memory-R2`。
四项使用同一公开 checkpoint、各自正式 experiment YAML 和统一输出目录，串行执行；
runner 的 `CUDA_VISIBLE_DEVICES=0` 将本地 embedding 放在 GPU0，模型服务继续使用 GPU1。
队列脚本为 `scripts/run_memory_r2_locomo_hotpot_nq_msrs_serial.sh`，内容如下，完整输出
记录到 `/tmp/memory-r2-formal-20261022.log`：

```bash
#!/usr/bin/env bash
set -euo pipefail
ROOT=/home/lhz/code/LLM-KnowledgeArena
OUTPUT_DIR=/raid5/zhiyangli/LLM-KnowledgeArena-Results
PYTHON="${ROOT}/.venv/bin/python"
cd "${ROOT}"
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

"${PYTHON}" -u scripts/run_memory_r2_locomo.py \
  --config configs/experiments/memory_r2_locomo.yaml \
  --output-dir "${OUTPUT_DIR}" \
  --run-id memory_r2__locomo__memory-r2-7b__full__seed42__top10__ctxunit20261022
"${PYTHON}" -u scripts/run_document_qa_memory.py \
  --config configs/experiments/memory_r2_docqa_hotpotqa.yaml \
  --output-dir "${OUTPUT_DIR}" \
  --run-id memory_r2_docqa__hotpotqa__memory-r2-7b__n1000__seed42__top5__ctxunit20261022
"${PYTHON}" -u scripts/run_document_qa_memory.py \
  --config configs/experiments/memory_r2_docqa_nq_rear.yaml \
  --output-dir "${OUTPUT_DIR}" \
  --run-id memory_r2_docqa__nq_rear__memory-r2-7b__n1000__seed42__top5__ctxunit20261022
"${PYTHON}" -u scripts/run_document_qa_memory.py \
  --config configs/experiments/memory_r2_docqa_msrs_story.yaml \
  --output-dir "${OUTPUT_DIR}" \
  --run-id memory_r2_docqa__msrs_story__memory-r2-7b__full__seed42__top5__ctxunit20261022
```

在项目目录中创建 tmux session 并向 pane 发送队列命令：

```bash
tmux new-session -d -s memory-r2-formal-20261022 -c /home/lhz/code/LLM-KnowledgeArena
tmux send-keys -t memory-r2-formal-20261022:0 \
  'cd /home/lhz/code/LLM-KnowledgeArena && set -o pipefail && ./scripts/run_memory_r2_locomo_hotpot_nq_msrs_serial.sh 2>&1 | tee /tmp/memory-r2-formal-20261022.log; rc=$?; echo "SERIAL_QUEUE_EXIT=$rc"; echo "Session intentionally kept open"; exec bash' C-m
```

查看进度：`tmux attach -t memory-r2-formal-20261022` 或 `tail -F /tmp/memory-r2-formal-20261022.log`。

#### 旧队列：MAB-LME → GraphRAG medical → GraphRAG novel → 2Wiki

第二组使用 8010 上的同一 Memory-R2 checkpoint。`/v1/models` 已确认服务模型名为
`/raid5/lhz/models/Memory-R2`。同端口内四项按下列顺序串行运行；它与使用 8015 的队列
互相独立，可以并行。四项都通过 `--llm-base-url` 和 `--manager-llm-base-url` 覆盖到 8010，
实际 endpoint 会进入 resolved config。完整输出写入 `/tmp/memory-r2-ctxunit-formal-8010-20261022.log`。

脚本为 `scripts/run_memory_r2_mab_graphrag_2wiki_serial.sh`，四个正式命令依次为：

```bash
.venv/bin/python -u scripts/run_memory_r2_mab_lme.py \
  --config configs/experiments/memory_r2_mab_lme.yaml \
  --llm-base-url http://localhost:8010/v1 \
  --manager-llm-base-url http://localhost:8010/v1 \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id memory_r2__mab_lme__memory-r2-7b__full__seed42__top10__ctxunit20261022

.venv/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/memory_r2_docqa_graphrag_bench_medical.yaml \
  --llm-base-url http://localhost:8010/v1 \
  --manager-llm-base-url http://localhost:8010/v1 \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id memory_r2_docqa__graphrag_bench_medical__memory-r2-7b__n1000__seed42__top5__ctxunit20261022

.venv/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/memory_r2_docqa_graphrag_bench_novel.yaml \
  --llm-base-url http://localhost:8010/v1 \
  --manager-llm-base-url http://localhost:8010/v1 \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id memory_r2_docqa__graphrag_bench_novel__memory-r2-7b__n1000__seed42__top5__ctxunit20261022

.venv/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/memory_r2_docqa_twowikimultihopqa.yaml \
  --llm-base-url http://localhost:8010/v1 \
  --manager-llm-base-url http://localhost:8010/v1 \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id memory_r2_docqa__twowikimultihopqa__memory-r2-7b__n1000__seed42__top5__ctxunit20261022
```

第二组在独立 tmux session 中运行：

```bash
tmux new-session -d -s memory-r2-formal-8010-20261022 -c /home/lhz/code/LLM-KnowledgeArena
tmux send-keys -t memory-r2-formal-8010-20261022:0 \
  'cd /home/lhz/code/LLM-KnowledgeArena && set -o pipefail && ./scripts/run_memory_r2_mab_graphrag_2wiki_serial.sh 2>&1 | tee /tmp/memory-r2-formal-8010-20261022.log; rc=$?; echo "SERIAL_QUEUE_EXIT=$rc"; echo "Session intentionally kept open"; exec bash' C-m
```

查看第二组：`tmux attach -t memory-r2-formal-8010-20261022` 或 `tail -F /tmp/memory-r2-formal-8010-20261022.log`。

2026-10-24 状态调整：因 8010 的原队列在转入 Novel 时被 watcher 中断，且 Novel 已分配给 8007，2Wiki 改为在 8010 独立运行，不再等待 Novel 串行结束。实际启动命令：

```bash
cd /home/lhz/code/LLM-KnowledgeArena
export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0
.venv/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/memory_r2_docqa_twowikimultihopqa.yaml \
  --llm-base-url http://localhost:8010/v1 \
  --manager-llm-base-url http://localhost:8010/v1 \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id memory_r2_docqa__twowikimultihopqa__memory-r2-7b__n1000__seed42__top5__ctxfix20261024-8010
```

当前 tmux session：`memory-r2-twowiki-8010-20261024`；日志：`/tmp/memory-r2-twowiki-8010-20261024.log`。

## 上游源码与 submodule

当前运行时不依赖上游源码仓库：已发布的 HF checkpoint 可由本项目的
`LLMClient` / vLLM 服务加载，Memory-R2 的外部 memory store 也由本项目 adapter
维护。因此本阶段不新增 `third_party/Memory-R2` submodule。

若后续要复现 LoGo-GRPO 训练、直接运行上游 OOD 评测脚本，或需要逐字复用上游 prompt
生成器，再将仓库作为 submodule 固定到明确 commit；届时需同步记录 commit、patch 与环境。

## 验证

单元测试：

```bash
PYTHONPATH=src .venv/bin/python -m pytest -q tests/unit/test_methods/test_memory_r2.py
```

该测试覆盖 extractor 事实输出、manager INSERT 操作、sample-local memory 写入，以及
answer 阶段从 memory evidence 回答的问题路径。

Prepare metadata 同时暴露通用汇总字段 `prepare_llm_call_count`、
`prepare_llm_latency_ms` 和 `prepare_llm_*_tokens`，以及 Memory-R2 专属的
`memory_llm_*_tokens`，供 benchmark metrics 汇总与 trace 审计使用。

本地公开权重核对记录：目录包含 tokenizer/config/generation config、`model.safetensors.index.json` 和 index 指定的 4 个权重分片；目录约 29G。静态检查确认清单和文件齐全，但不替代服务端实际加载验证。
