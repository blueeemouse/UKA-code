# I10：Legacy Mem0 知识维护（ADD/UPDATE/DELETE）

## 状态与范围

I10 研究 Mem0 的写入阶段知识维护是否带来收益：同一套对话、embedding、检索和 answer LLM 下，对比 legacy Mem0 的原生维护流程与关闭 `infer` 后的原始消息写入。

本 I10 使用官方 `mem0ai/mem0` 仓库的 action-based legacy 版本，而不是当前 V3 ADD-only 版本。旧的 MemoryOS recency I10 不属于本实验，当前文档是 Mem0 I10 的唯一方法说明。

结果与数据集依赖分析的独立汇总文件：
`/raid5/zhiyangli/LLM-KnowledgeArena-Results/reports/i10_legacy_variant_results.md`。

## Legacy submodule provenance

```text
submodule path: third_party/mem0-legacy
repository:     https://github.com/mem0ai/mem0.git
commit:         57f944e18ad8ec3186297ea2caf7ff8e47ec3ec0
parent:         fe3f7ae61879ab3f779e3f0d33d76579b5f6ae06
```

该 commit 与项目原有 `blueeemouse/mem0` clone 中的同 SHA commit 完全相同，但 I10 的 submodule URL 固定为官方仓库。该版本位于 V3 `a488e190...` 重构之前，包含 legacy action pipeline。

## 实际写入流程

`infer=true` 时，legacy `Memory.add()` 执行：

```text
new messages
  → LLM #1：抽取 new facts
  → 对每个 fact 检索相关旧 memories（top_k=5）
  → LLM #2：决定 ADD / UPDATE / DELETE / NONE
  → 执行对应 vector-store 与 history-db 操作
```

代码位置：

- action prompt：`third_party/mem0-legacy/mem0/configs/prompts.py:405`
- 旧 memory 检索与 action LLM：`third_party/mem0-legacy/mem0/memory/main.py:565-628`
- action 执行：`third_party/mem0-legacy/mem0/memory/main.py:641-710`
- UPDATE 覆盖旧 memory 并写 history：`third_party/mem0-legacy/mem0/memory/main.py:1297`
- DELETE 删除向量并写 history：`third_party/mem0-legacy/mem0/memory/main.py:1356`

`NONE` 是 API 中的 no-op 标签；日志文本写成 `NOOP for Memory`。`UPDATE` 是用新的事实文本和 embedding 替换目标 memory，不是把多条 memory 拼接成一个集合摘要。

`infer=false` 直接逐条将 message content 写成 `ADD`，跳过两次 memory-maintenance LLM 调用、旧 memory 检索、UPDATE、DELETE 和 NONE 判断。

## Prompt 与参数对齐审计

这里需要区分“框架 answer prompt”和“Mem0 内部维护 prompt”：

- 最终回答使用 [`src/ragbench/methods/memory/mem0.py`](../../src/ragbench/methods/memory/mem0.py) 中的 `DEFAULT_ANSWER_PROMPT`。legacy 子类直接继承它，因此 legacy baseline、legacy `infer=false` 和原有当前 Mem0 adapter 的 answer prompt 完全相同。该 prompt 是项目原有的 LoCoMo/双 speaker prompt，不是 SDK 内置的通用 `MEMORY_ANSWER_PROMPT`；这保持了既有实验的 answer 阶段不变。
- legacy `infer=true` 使用官方 commit 中的 `USER_MEMORY_EXTRACTION_PROMPT`、`DEFAULT_UPDATE_MEMORY_PROMPT` 和 `get_update_memory_messages()`。`third_party/mem0-legacy/mem0/configs/prompts.py` 的前 459 行与当前 submodule 中对应的旧 prompt 区域一致；当前 V3 追加的 `ADDITIVE_EXTRACTION_PROMPT` 不会被 legacy runtime 调用。
- legacy `infer=false` 不调用任何 extraction/update prompt，而是把非 system message 原文直接写入向量库。因此不存在需要与 baseline 对齐的内部 prompt；两组仍共享同一个 answer prompt。

两组外层运行参数也保持一致，只有实验设计要求的字段不同：

| 参数 | legacy baseline | legacy variant | 说明 |
|---|---:|---:|---|
| `top_k` | 10 | 10 | answer 阶段每个 speaker 的检索数 |
| `batch_size` | 2 | 2 | adapter 调用 `Memory.add()` 的批大小 |
| `memory_llm_model` | Qwen2.5-7B-Instruct | 同左 | 内部 extraction/action LLM |
| `memory_llm_base_url` | `http://localhost:8000/v1` | 同左 | 可由实验命令覆盖 |
| `memory_embedding_model/dim` | MiniLM-L6-v2 / 384 | 同左 | 向量库一致 |
| answer `temperature` / `max_tokens` | 0.0 / 128 | 同左 | 外层 answer LLM |
| `infer` | `true` | `false` | 唯一维护机制变量 |
| `method_name` | `mem0_legacy` | `mem0_legacy_no_infer` | 用于索引/runtime 隔离 |

需要注意一个版本差异：legacy 内部 action 判断对每个新 fact 的旧 memory 检索在 SDK 代码中固定为 `top_k=5`；adapter 配置里的 `top_k=10` 只控制最终回答阶段的 `memory.search()`，不能改变这个 legacy 内部常量。当前 V3 的内部 extraction/retrieval 已改为另一套 pipeline，因此不把这个常量差异解释为实验变量。

另外，两个 SDK 的最终 `Memory.search()` 参数签名不同：当前 V3 要求 `filters={"user_id": ...}`，legacy 接受显式的 `user_id=...`。`Mem0LegacyMemoryMethod` 只在这一处做兼容性覆盖；这不改变检索数量、过滤范围或 answer prompt。

SDK 默认值也有版本差异：当前 V3 的 `search()` 默认 `threshold=0.1, rerank=False`，legacy 默认 `threshold=None, rerank=True`。我们的 legacy baseline 和 variant 都走同一个 legacy 默认值，且没有配置 reranker，所以这不是 I10 的组间变量；不要为了“对齐 V3”而改动 legacy 行为。

## Graph / Mem0-G 范围

官方 legacy SDK 源码本身包含 `GraphStoreConfig` 和 `GraphStoreFactory`，支持 Neo4j、Memgraph、Kuzu、Neptune、Apache AGE 等 graph provider。但当前 `Mem0LegacyMemoryMethod` 是纯 vector adapter：`enable_graph` 目前不写入 `Memory.from_config()` 的 `graph_store`，因此 I10 保持 `enable_graph=false`，不能直接把现有 `mem0_g` 类当作 legacy Mem0-G 使用。legacy graph 需要单独的 adapter/config、graph backend 和相应 Python 依赖。

## Snapshot build/load modes

Adapter 新增 `state_mode` 和 `state_dir`：

| `state_mode` | 行为 |
|---|---|
| `online` | 现有默认行为：当前 run 内从头 prepare，每个 sample 独立运行，不使用 snapshot |
| `build` | 从头建立 sample snapshot，保存后继续在同一 runtime 上回答 |
| `load` | 要求 snapshot 已存在，加载 FAISS、history DB 和 source map，跳过 ingest，直接回答 |
| `build_or_load` | snapshot 完整时加载，否则从头建立并保存 |

`state_dir` 是 snapshot 根目录，每个 sample 写入独立子目录：

```text
<state_dir>/<sample_id>/
  faiss/<method_name>.faiss
  faiss/<method_name>.pkl
  history.db
  source_map.json
  manifest.json
```

`manifest.json` 会校验 `sample_id`、`method_name`、`infer`、embedding 维度和 batch size，避免 baseline 与 `infer=false` 误复用同一个索引。baseline 和 variant 必须使用不同的 `state_dir`。

例如先构建并保存：

```yaml
config:
  state_mode: build
  state_dir: /raid5/lhz/mem0_i10_snapshots/legacy_locomo_build
```

之后复用回答：

```yaml
config:
  state_mode: load
  state_dir: /raid5/lhz/mem0_i10_snapshots/legacy_locomo_build
```

`load` 模式不会调用 `memory.add()`，因此不会再次触发抽取或维护；它仍会执行 answer 阶段的 vector search 和 answer LLM。若 snapshot 不完整或配置校验不匹配，adapter 会直接报错，而不是静默重建。

## 配对条件

| 组别 | method config | 行为 |
|---|---|---|
| Legacy baseline | `configs/methods/mem0_legacy.yaml` | `infer=true`，原生 ADD/UPDATE/DELETE/NONE |
| I10 variant | `configs/methods/mem0_legacy_no_infer.yaml` | `infer=false`，raw-message ADD-only |

两组仅在 `infer` 和隔离用的 `method_name` / runtime directory 上不同。`batch_size=2`、`top_k=10`、embedding、memory LLM、answer LLM、speaker 双视角、session 顺序和评估流程保持一致。

注意：`infer=false` 不是“抽取后只 ADD”的第三组，而是 legacy SDK 定义的原始 message 直写控制。它不调用 fact extraction LLM。

## Adapter 与环境隔离

入口子类为 [`Mem0LegacyMemoryMethod`](../../src/ragbench/methods/memory/mem0_legacy.py)，配置类为 `Mem0LegacyConfig`。子类复用现有 Mem0 conversation adapter 的双 speaker、batch、source map、search 和 answer 逻辑，但在 runtime 创建时检查实际加载的 `mem0` 路径必须来自 `third_party/mem0-legacy`，避免静默跑到 V3。

两个环境必须分开：

```text
.venv-mem0
  → /raid5/lhz/venvs/LLM-KnowledgeArena/.venv-mem0
  → third_party/mem0             （当前 V3）

.venv-mem0-legacy
  → /raid5/lhz/venvs/LLM-KnowledgeArena/.venv-mem0-legacy
  → third_party/mem0-legacy       （legacy action pipeline）
```

两个 Python 包都名为 `mem0`，不能在同一个环境中同时 editable-install。当前 legacy 环境拥有独立 Python 和独立 `mem0` editable 指向；由于机器当前无法访问 PyPI，其它已安装第三方依赖通过只读 `.pth` 路径复用 `.venv-mem0`。这不会改变 `.venv-mem0` 的包或依赖版本。若以后需要完全独立的依赖副本，网络可用时在 `.venv-mem0-legacy` 中重新执行完整依赖安装。

原环境切换命令（仅在明确需要时执行）：

```bash
uv pip install --python .venv-mem0/bin/python --no-deps -e third_party/mem0
```

legacy 环境安装命令：

```bash
uv venv /raid5/lhz/venvs/LLM-KnowledgeArena/.venv-mem0-legacy --python 3.11
uv pip install --python .venv-mem0-legacy/bin/python -e third_party/mem0-legacy -e .
```

## LoCoMo 实验

配置：

```text
configs/experiments/mem0_legacy_locomo.yaml
configs/experiments/mem0_legacy_no_infer_locomo.yaml
```

运行：

```bash
.venv-mem0-legacy/bin/python scripts/run_mem0_locomo.py \
  --config configs/experiments/mem0_legacy_locomo.yaml

.venv-mem0-legacy/bin/python scripts/run_mem0_locomo.py \
  --config configs/experiments/mem0_legacy_no_infer_locomo.yaml
```

五路并行正式运行使用专用 controller；一次只运行一个“数据集 × method config”，五个 worker 内部并行，实验之间由操作者串行切换。默认端口为 `8006,8008,8009,8010,8012`，本地 HuggingFace embedding 默认固定到 GPU 4：

```bash
.venv-mem0-legacy/bin/python scripts/run_mem0_legacy_parallel.py \
  --dataset locomo \
  --config configs/experiments/mem0_legacy_locomo.yaml

.venv-mem0-legacy/bin/python scripts/run_mem0_legacy_parallel.py \
  --dataset locomo \
  --config configs/experiments/mem0_legacy_no_infer_locomo.yaml
```

## MAB-LME 实验

配置：

```text
configs/experiments/mem0_legacy_mab_lme.yaml
configs/experiments/mem0_legacy_no_infer_mab_lme.yaml
```

运行：

```bash
.venv-mem0-legacy/bin/python scripts/run_mem0_longmemeval.py \
  --config configs/experiments/mem0_legacy_mab_lme.yaml

.venv-mem0-legacy/bin/python scripts/run_mem0_longmemeval.py \
  --config configs/experiments/mem0_legacy_no_infer_mab_lme.yaml
```

MAB-LME 同样使用该 controller：

```bash
.venv-mem0-legacy/bin/python scripts/run_mem0_legacy_parallel.py \
  --dataset mab_lme \
  --config configs/experiments/mem0_legacy_mab_lme.yaml

.venv-mem0-legacy/bin/python scripts/run_mem0_legacy_parallel.py \
  --dataset mab_lme \
  --config configs/experiments/mem0_legacy_no_infer_mab_lme.yaml
```

四个正式 run 的顺序建议为：baseline-LoCoMo、baseline-MAB-LME、variant-LoCoMo、variant-MAB-LME。每个 run 的 worker 输入、runtime、日志和结果位于 `output_dir/parallel/<run_id>/worker-*`，合并结果仍写入标准 `predictions/`、`traces/`、`metadata/`、`metrics/` 目录。

直接调用单数据集 runner 时，LoCoMo/MAB-LME 会沿用各自 YAML 中的 endpoint 默认值；上面的五路 controller 会显式把 answer 和 memory LLM endpoint 都覆盖为 `8006,8008,8009,8010,8012`，因此正式运行前只需确认这五个 vLLM 服务和本地 embedding 模型可用。

## 正式结果（2026-09-24）

四个 run 均使用相同的 legacy adapter、Qwen2.5-7B answer/memory 服务和本地
`all-MiniLM-L6-v2` embedding。简化评估使用 Qwen2.5-7B 的 `--simplify`，并用
`--no-semantic` 只计算 lexical metrics；每个结果包含 LoCoMo C1--C4 或
MAB-LME 的全部问题。完整逐题结果在：

```text
/raid5/zhiyangli/LLM-KnowledgeArena-Results/reports/<run_id>.memory_eval.json
```

### Legacy baseline 与 infer=false

下表是简化后的总体结果（EM、F1、METEOR、ROUGE-L）：

| benchmark | run | EM | F1 | METEOR | ROUGE-L |
|---|---|---:|---:|---:|---:|
| LoCoMo | legacy baseline (`infer=true`) | 0.0740 | 0.1938 | 0.1401 | 0.1982 |
| LoCoMo | `infer=false` | **0.1325** | **0.3175** | **0.2411** | **0.3193** |
| MAB-LME | legacy baseline (`infer=true`) | 0.1900 | **0.3576** | **0.2450** | **0.3444** |
| MAB-LME | `infer=false` | **0.2000** | 0.3238 | 0.2187 | 0.3150 |

未简化原始答案的核心指标为：LoCoMo baseline/variant 的
`EM/F1 = 0.0688/0.1951`、`0.1130/0.3174`；MAB-LME
baseline/variant 的 `EM/F1 = 0.1833/0.3642`、`0.1967/0.3269`。

对应 run ID 为：

```text
i10_legacy_baseline_locomo_retry1
i10_legacy_baseline_mab_lme_retry1
i10_legacy_variant_locomo_retry1
i10_legacy_variant_mab_lme_retry1
```

`infer=true` 的 prepare 阶段分别调用了 8,986 次（LoCoMo）和 12,663 次
（MAB-LME）内部 memory LLM；`infer=false` 两者均为 0 次。legacy history DB
中的 action 分布为：

| benchmark | ADD | UPDATE | DELETE |
|---|---:|---:|---:|
| LoCoMo baseline | 2,697 | 1,031 | 61 |
| MAB-LME baseline | 16,817 | 7,362 | 687 |
| LoCoMo `infer=false` | 6,244 | 0 | 0 |
| MAB-LME `infer=false` | 12,880 | 0 | 0 |

两个 baseline 的 worker 日志中各出现 135 次
`UPDATE skipped: LLM returned unknown id`。这不能单独证明每次都是错误维护，
但说明 action LLM 输出与当前候选 memory ID 不一致确实发生了，是 LoCoMo 中
维护可能损失有效事实的一个直接诊断信号。

### 与当前 V3 Mem0 的参照

下面不是严格配对重跑，而是同为 Qwen2.5-7B 的已有 V3 报告，仅用于方向性参照：

| benchmark | method | EM | F1 | METEOR | ROUGE-L |
|---|---|---:|---:|---:|---:|
| LoCoMo | current V3 Mem0 | 0.1214 | 0.3192 | 0.2354 | 0.3230 |
| LoCoMo | legacy baseline | 0.0740 | 0.1938 | 0.1401 | 0.1982 |
| LoCoMo | legacy `infer=false` | **0.1325** | 0.3175 | **0.2411** | 0.3193 |
| MAB-LME | current V3 Mem0 | 0.1433 | 0.2630 | 0.1745 | 0.2479 |
| MAB-LME | legacy baseline | 0.1900 | **0.3576** | **0.2450** | **0.3444** |
| MAB-LME | legacy `infer=false` | **0.2000** | 0.3238 | 0.2187 | 0.3150 |

V3 参照 run：

```text
mem0__locomo__qwen2.5-7b-instruct__seed42__top10__20260708-1132
mem0__mab_lme__qwen2.5-7b-instruct__seed42__top10__20260728-1041
```

## 初步分析：为什么机制收益依赖数据集

结果不是“维护越强越好”或“原文直写总是更好”，而是两个效应的竞争：

1. **维护可以消除重复和冲突。** `infer=true` 会抽取事实，再检索旧 memory
   并执行 UPDATE/DELETE。MAB-LME 的长上下文和重复/变化事实更可能从这种合并中
   获益；本次 MAB baseline 的 F1、METEOR、ROUGE-L 都高于 `infer=false`。
2. **维护也可能损失细节或做错 action。** LoCoMo 中原始对话的具体措辞、人物关系、
   时间和上下文细节对回答很重要。抽取、top-5 旧 memory 候选和 action 判断任何一环
   出错，都可能把可检索的细节压缩、错误 UPDATE，或 DELETE 掉后续仍需要的事实。
   因此 LoCoMo 的 raw-message ADD-only 全面高于 baseline。

LoCoMo 的差异主要由 C4（commonsense/world-knowledge）驱动：C4 占本次 1,540
题中的 841 题，简化 F1 从 baseline 的 0.1992 上升到 `infer=false` 的 0.3640；
C1/C2 也提升，而 C3（temporal）变化较小。这个模式更像是原文直写保留了更完整
的证据，而不是单纯的 answer LLM 波动。

MAB-LME 当前结果只有一个总类别 `longmemeval_s`，不能直接把收益定位到 temporal
或 knowledge-update 子类型。但它的 baseline 发生了 7,362 次 UPDATE 和 687 次
DELETE，说明该数据流确实大量触发了 legacy maintenance；这与 baseline 在 F1/
ROUGE-L 上领先是相容的。`infer=false` 的 EM 略高，说明维护带来的整体答案覆盖
提升并不等价于每个答案的 token-level overlap 提升。

与 V3 对照也呈现同样的“数据集依赖”：LoCoMo 上 V3 与 legacy `infer=false` 很接近，
且都明显高于 legacy action baseline；这支持“旧 action 阶段在 LoCoMo 上可能有损”的
解释。MAB-LME 上两个 legacy 版本都高于已有 V3，说明 MAB 更可能受益于 legacy 的
冲突合并。不过 V3 对照不是同一时间的严格 paired run，且 V3 的 extraction、search
默认值和 SDK pipeline 都不同，不能把差异单独归因于 `infer`。

### 后续应做的可识别性检查

- 增加同一 legacy 版本的 **extract-then-ADD-only** 条件，把“事实抽取损失”和
  “UPDATE/DELETE action 损失”分开；这是当前两组无法区分的混杂因素。
- 按题目做 paired delta，并重点检查 LoCoMo C4 与 MAB 中涉及更新/时间变化的题，
  同时记录检索到的 memory IDs、action 和最终答案证据。
- 对 legacy 与 V3 做同一 answer endpoint、同一评估环境的 paired rerun；当前 V3
  结果只能作为已有系统参照，不能作为严格因果基线。

## Runtime 隔离与审计

每个 run 的 memory runtime 写入 output directory 下独立的 run ID 路径；baseline 与 variant 不得复用 runtime。resolved config 中应记录：

- `infer` 的实际值；
- `method_name` 与 `memory_dir`；
- `third_party/mem0-legacy` 的 commit；
- memory LLM endpoint、answer LLM endpoint、embedding model 和 `batch_size`；
- prepare 阶段 memory LLM 调用次数、latency 和 token（若 provider 返回 usage）。
- `memory_state_mode`、`memory_state_dir`、`memory_snapshot_loaded`；
- snapshot manifest 与 source map 是否完整。

两次 smoke 检查已经确认：legacy runtime 可创建，`infer=false` 返回原始文本的 `event=ADD`，且当前 V3 `.venv-mem0` 仍加载 `third_party/mem0`。

## 解释边界

该对比可以回答：

> legacy Mem0 的抽取、旧 memory 检索、action 判断以及 UPDATE/DELETE 维护，相对于原始消息直写，是否改善 LoCoMo/MAB-LME 表现。

它不能把收益进一步唯一归因到某一个 action。若需要区分“事实抽取”与“维护 action”，应另行实现同一 legacy 版本的 extract-then-ADD-only 对照；当前 I10 只包含 baseline 与 `infer=false` 两组。
