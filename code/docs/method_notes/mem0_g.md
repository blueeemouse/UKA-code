# Mem0G (mem0 + 图记忆) 方法笔记

## Prepare-only token 与 latency 统计

LoCoMo、MAB-LME 的 conversation runner 支持 `--prepare-only`：只执行 memory prepare 并记录开销，不回答 QA。该参数默认关闭，因此既有命令的复现流程不变；MAB-LME 并行 runner 也会把该参数传给两个 worker。

样本 metadata 和 aggregate metrics 使用通用 prepare token、latency 字段。Mem0-G 另有 vector-memory 与 graph-memory 两路 LLM 的分项统计，aggregate prepare totals 包含两路用量。

## 7B Neo4j 修复后 rerun（当前汇报结果）

这是当前使用的 Qwen2.5-7B-Instruct 结果，不是旧的 Kuzu/Neo4j 初测。两个 benchmark 使用不同的
LLM 端口和 Neo4j 实例；Mem0G 的 embedding 在进程内加载
`/raid5/zhiyangli/model/all-MiniLM-L6-v2`，不使用 embedding API 端口。

### LoCoMo（C1--C4）

结果 run ID：
`mem0_g_neo4j__locomo__qwen2.5-7b-instruct__seed42__top10__20260810-1000`。

实际 invocation：

```bash
cd /home/lhz/code/LLM-KnowledgeArena
.venv-mem0_g/bin/python scripts/run_mem0_g_locomo.py \
  --config configs/experiments/mem0_g_neo4j_locomo_rerun.yaml
```

实际生效参数包括：answer/memory LLM `http://localhost:8007/v1`、Neo4j
`bolt://localhost:7693`、`top_k=10`、`batch_size=2`、`infer=true`、`graph_provider=neo4j`，并且只回答
LoCoMo Cat1--4。结果配置记录在统一结果目录的对应 `.config.json` 中。

### MAB LongMemEval-S

结果 run ID：
`mem0_g_neo4j__mab_lme__qwen2.5-7b-instruct__seed42__top10__20260810-1000`。

实际 invocation：

```bash
cd /home/lhz/code/LLM-KnowledgeArena
.venv-mem0_g/bin/python scripts/run_mem0_g_longmemeval.py \
  --config configs/experiments/mem0_g_neo4j_mab_lme_rerun.yaml
```

实际生效参数包括：answer/memory LLM `http://localhost:8008/v1`、Neo4j
`bolt://localhost:7694`、`top_k=10`、`batch_size=2`、`infer=true`、`graph_provider=neo4j`。结果配置记录在统一结果目录的对应
`.config.json` 中。

上述两条命令来自正式结果的 `run_config.invocation.command`；两个 rerun YAML 中的 override 与结果日志中的
`method_config` 一致。两个结果均输出到 `/raid5/zhiyangli/LLM-KnowledgeArena-Results`，不手动指定
`run_id`。

### Neo4j entity_type 兼容性说明

这是 `third_party/mem0-g` 修复前 Neo4j graph backend 的上游实现问题，不是本框架为 MAB-LME 添加的逻辑。实体抽取工具 schema 已将 `entity_type` 声明为必填，但 7B vLLM tool-call 输出偶尔仍会返回缺少该字段的实体。旧 Neo4j backend 使用 `item["entity_type"]`，没有像 Kuzu/Memgraph backend 那样使用 fallback，因此会产生 `KeyError: 'entity_type'`，并使本轮实体抽取在异常实体处提前截断。历史结果中应记录该 warning；当前工作区的修复见下一节。

### Graph extraction / Neo4j 写入鲁棒性修复（2026-08-08）

上述描述适用于历史 run；当前工作区已补齐三层兜底，历史 mem0_g 结果仍必须重跑：

1. `graph_memory.py` 逐项校验 entity tool output：缺 `entity_type` 的有效实体以 `unknown` 写入；缺 `entity`、非 dict 项或空名称直接跳过，不再提前终止同一批其余实体。
2. `remove_spaces_from_entities()` 在 relation 规范化后再校验 source/relationship/destination；空 relation（原始为空或清洗后为空）不进入 Cypher，反引号会规范化，单条 Cypher edge 写入/删除异常只跳过该 edge。
3. `Memory.add()` 将 vector 与 graph 并发结果解耦：graph future 失败时保留已成功的 vector `results`，以 `relations.graph_degraded=true` 返回；我们的 `prepare_sample()` 再按 batch 捕获 vector-side 异常并继续后续 batch/session，而不再中止整个 context。

每个 sample 的 trace `extra` 现在会累计：`memory_add_failed_batches`、`memory_add_failed_batch_error_types`、`entity_type_fallbacks`、`invalid_entity_items_skipped`、`invalid_relations_skipped`、`edge_write_failures` 与 `graph_degraded_batches`。其中 graph failure 是降级信号，不代表 vector memory 写入失败；所有这些字段为零/缺失时，旧 run 也不能据此反推“没有失败”。

本文记录 Mem0G 方法（mem0 向量记忆 + Kuzu 图记忆）的接入方案、架构、配置和运行命令。通用方法和 benchmark 设计见 `docs/method_notes/method_integration_guide.md`。

## 方案概述

Mem0G = mem0 向量记忆 + Kuzu 嵌入式图记忆。mem0 的 `Memory` 类在启用 `graph_store` 后，会自动在 `add()` 时抽取实体和关系写入 Kuzu，在 `search()` 时同时搜索向量库和图谱，返回两路结果。

mem0 的图记忆功能在 commit `a488e190`（"feat(oss): port v3 pipeline"）中被移除。本方法通过独立的 submodule `third_party/mem0-g` 使用移除前的版本（`ac9cdd48` + normalize patch `f37082f6`）。

## Neo4j graph state 复用

对于 Neo4j 后端，可以把 graph 构建和正式实验拆成两个阶段。`--save-graph-state` 保存的是一个小的
JSON manifest（数据集、sample/user 范围、Neo4j URI/database 和构建元信息），Neo4j 中的节点和关系仍然
是实际数据源；它不是把 Neo4j 导出成单个 vector-index 文件。加载时只做轻量的定位校验，再创建两个 runtime：

1. vector-only runtime：重新执行 vector fact extraction、embedding 和 FAISS 写入；
2. graph runtime：只连接已有 Neo4j，并在查询时调用 graph search，不执行 graph ingest。

因此 load 模式可以省掉构建 graph 阶段的实体/关系抽取 LLM 调用，同时保持 vector 部分按当前实验重新处理。
默认不加这两个参数仍然走原来的 legacy 路径，便于复现历史结果；state 模式只支持 Neo4j。

先构建并保存 graph：

```bash
.venv-mem0_g/bin/python scripts/run_mem0_g_locomo.py \
    --config configs/experiments/mem0_g_neo4j_locomo_rerun.yaml \
    --save-graph-state /raid5/zhiyangli/neo4j/mem0_g/locomo-graph-v1.json
```

复用 graph、重新构建 vector 并运行实验：

```bash
.venv-mem0_g/bin/python scripts/run_mem0_g_locomo.py \
    --config configs/experiments/mem0_g_neo4j_locomo_rerun.yaml \
    --load-graph-state /raid5/zhiyangli/neo4j/mem0_g/locomo-graph-v1.json
```

加载校验包括：state schema/status、Neo4j backend 和 endpoint、数据集、请求 sample/user 覆盖范围。构建时的
LLM、当前查询/回答 LLM、embedding、batch/infer 等运行配置不作为加载条件，因此可以由一个 LLM 构建 graph，
再由另一个 LLM 复用。旧 state 中的 `graph_config_fingerprint` 仅作为构建元信息保留，不再参与硬匹配。
默认只有 `status=complete` 的 state 才允许加载；Neo4j 容器、database 以及 state manifest 都需要保留，删除数据库
本身无法由 manifest 恢复。

对于已经保存但状态为 `partial` 的 graph，默认仍拒绝加载；如果明确接受其可能不完整的 graph 质量，可在
LOCOMO、MAB-LME 或 DocQA runner 上额外传入 `--allow-partial-graph-state`。该选项只放宽 manifest 的
状态门槛，不放宽 Neo4j 地址、dataset、sample/user namespace 覆盖校验，并会在启动时打印 warning。
复用时 graph runtime 只读查询，vector runtime 仍按当前 run 重新建立，不会重新执行 graph ingest。

### 2026-11-30：27B 推理复用 7B Mem0-G graph 与原生向量

本次实验使用 `vector_state_mode: load_native`，按 sample ID 直接读取 7B Mem0-G 的 FAISS 和 pickle
docstore，graph 从下文所列 Neo4j workspace 加载；不进行 memory 抽取或索引格式转换。八项配置及
sample 到原始向量目录的映射位于 `results/mem0_g_7b_native/`，由
`scripts/prepare_mem0_g_7b_native.py` 根据以下来源生成。该 results 目录被 Git 忽略，迁移工作区后须重建。

| Benchmark | 7B 向量与图的来源 |
|---|---|
| HotpotQA | `mem0_g_docqa_neo4j__hotpotqa__qwen25-7b__n1000__8012__isolated_gpu7_build_20260915_v2` |
| 2Wiki | `mem0_g__2wikimultihopqa-dev__qwen25-7b__graph-parallel-8010-8011__20261012-v3` |
| Medical | `mem0_g_docqa_neo4j__graphrag_bench_medical__qwen2.5-7b-instruct__n1000__seed42__top5__20260918-1757` |
| Novel | `mem0_g_docqa_neo4j__graphrag_bench_novel__qwen25-7b-instruct__n1000__seed42__top5__8011__isolated_20260919` |
| MSRS-Story | `mem0_g_docqa__msrs_story__savegraph__8007`，2026-09-13 至 09-14 |
| NQ-REAR | `mem0_g_docqa__nq_rear__savegraph__8007`，向量创建时间为 2026-09-14 至 09-16；manifest 保留同名 run ID，但旧文档标注 09-13，无法仅据此确认 graph 与当前向量完全同一批 |
| LoCoMo | `mem0_g_neo4j__locomo__qwen25-7b__graphsave__8012__20260920` |
| MAB-LME | 2026-09-21：s17/s18 graph rerun，s19 并行 worker 8012，s20/s21 repair v2；与下方 graph aggregate 的各 sample lineage 对应 |

MAB-LME s18 graph 有一个 degraded batch；LoCoMo 和 NQ-REAR 的 graph manifest 也为 partial。
对话向量的旧 runtime 未持久化 turn-level source map，回答推理可运行，但按 turn ID 的 evidence recall
无法从本次复用 trace 可靠计算。`load_native` 只读取可信本地 pickle，不修改原始 vector 文件。

本次实际 artifact 路径（`R=/raid5/zhiyangli/LLM-KnowledgeArena-Results`；`/samples/*` 表示逐样本目录）：

| Benchmark | 原始向量目录 | graph data / manifest |
|---|---|---|
| HotpotQA | `$R/runtime/mem0_g_docqa_neo4j_hotpot_8012/mem0_g_docqa_neo4j__hotpotqa__qwen25-7b__n1000__8012__isolated_gpu7_build_20260915_v2/samples/*` | `/raid5/lhz/neo4j/mem0g-docqa-hotpot-8012/data`；`$R/graph_states/mem0_g_docqa_neo4j__hotpotqa__qwen25-7b__n1000__8012__isolated_gpu7_v2.json` |
| 2Wiki | `$R/parallel/mem0_g__2wikimultihopqa-dev__qwen25-7b__graph-parallel-8010-8011__20261012-v3/worker-*/results/runtime/mem0_g_docqa_neo4j/*/samples/*` | `/raid5/lhz/neo4j/mem0g/2wikimultihopqa/qwen25-7b-parallel-8010-8011-v3/data`；`$R/graph_states/mem0_g__2wikimultihopqa-dev__qwen25-7b__graph-parallel-8010-8011__20261012-v3.json` |
| Medical | `$R/runtime/mem0_g_docqa_neo4j/mem0_g_docqa_neo4j__graphrag_bench_medical__qwen2.5-7b-instruct__n1000__seed42__top5__20260918-1757` | `/raid5/lhz/neo4j/mem0g-graphrag-bench-medical-8011/data`；`$R/graph_states/mem0_g_docqa_neo4j__graphrag_bench_medical__qwen25-7b__n1000__8011__isolated_20260918.json` |
| Novel | `$R/runtime/mem0_g_docqa_neo4j/mem0_g_docqa_neo4j__graphrag_bench_novel__qwen25-7b-instruct__n1000__seed42__top5__8011__isolated_20260919/samples/*` | `/raid5/lhz/neo4j/mem0g-graphrag-bench-novel-8011/data`；`$R/graph_states/mem0_g_docqa_neo4j__graphrag_bench_novel__qwen25-7b__n1000__8011__isolated_20260919.json` |
| NQ-REAR | `$R/runtime/mem0_g_docqa_nq_rear_8007/mem0_g_docqa__nq_rear__savegraph__8007/samples/*` | `/raid5/lhz/neo4j/mem0g/nq-rear/qwen25-7b-8007/data`；同一父目录的 `graph_state.json` |
| MSRS-Story | `$R/runtime/mem0_g_docqa_msrs_story_8007/mem0_g_docqa__msrs_story__savegraph__8007/samples/*` | `/raid5/lhz/neo4j/mem0g/msrs-story/qwen25-7b-8007/data`；同一父目录的 `graph_state.json` |
| LoCoMo | `$R/runtime/mem0_g/mem0_g_neo4j__locomo__qwen25-7b__graphsave__8012__20260920/samples/*` | `/raid5/lhz/neo4j/mem0g/locomo/qwen25-7b-8012/data`；同一父目录的 `graph_state.json` |
| MAB-LME | `$R/parallel/` 下 `mem0_g__mab_lme__qwen25-7b__graph-rerun-8007-tool__20260921`（s17/s18）、`mem0_g__mab_lme__qwen25-7b__graph-parallel__ports8007-8012__20260921/worker-8012-1`（s19）、`mem0_g__mab_lme__qwen25-7b__graph-repair-s20-s21__8007__20260921-v2`（s20/s21）的 `**/samples/*` | `/raid5/lhz/neo4j/mem0g/mab_lme/qwen25-7b-parallel-8007-8012/data`；同一父目录的 `graph_state_reuse_partial_all.json` |

每份映射给出完整 sample 路径；运行配置保存 `vector_state_dir` 指向映射。正式 run 应另存映射副本和
run ID，以免映射后来重建后影响来源追溯。

2026-11-30 正式串行队列由 `scripts/run_mem0_g_27b_reuse_7b_native_queue.py` 启动，tmux session 为
`mem0g27b_7bnative_20261130`。embedding 使用物理 GPU0，27B tool-call API 使用 8013；顺序为 LoCoMo、
MAB-LME、HotpotQA、2Wiki、NQ-REAR、MSRS-Story、Medical、Novel。每项 run ID 为
`mem0_g__<benchmark>__qwen35-27b__reuse-7b-native__8013__20261130`；使用不同 run ID，避免覆盖旧结果。
配置及映射副本、逐任务日志、任务完成记录和包含进程启动的墙钟时间保存于
`$R/artifacts/mem0_g_27b_reuse_7b_native_20261130/`；prediction、metrics、trace、metadata 仍在 `$R` 相应子目录。
队列遇到进程错误、prepare 错误、prediction 错误或样本数不符会停止，不会静默继续。

LoCoMo 与 MAB-LME 的正式 prediction 完成后，使用 `scripts/eval_memory_predictions.sh`（`.venv-eval`，
Qwen2.5-7B-Instruct，分别为 8005 和 8006）执行 `--simplify`：

| Benchmark | 题数 | 简化 EM / F1 | 详细报告（相对于 `$R/reports`） |
|---|---:|---:|---|
| LoCoMo C1–C4 | 1,540 | 9.48 / 22.50 | `mem0_g__locomo__qwen35-27b__reuse-7b-native__8013__20261130.memory_eval.json` |
| MAB-LME | 300 | 23.33 / 39.21 | `mem0_g__mab_lme__qwen35-27b__reuse-7b-native__8013__20261130.memory_eval.json` |

评估包含标准 lexical 和 semantic 指标；完整命令与环境见各 JSON 的 `eval` 字段。两个报告均覆盖全部题目，
简化答案均非空。简化器遇到请求异常或空回复会回退到原回答且不记录独立错误，因此不能据报告证明每次
simplify API 调用都成功。

#### 与 2026-10 旧 27B 结果的差异核查

旧 run 使用 7B graph + **27B Mem0 向量**，本次使用 7B graph + **7B Mem0-G 向量**；两者不是相同的
prepare artifact。LoCoMo 的旧/新原始 F1 为 45.20/21.26，简化 F1 为 48.64/22.50；MAB-LME 的旧/新原始
F1 为 44.45/37.66，简化 F1 为 46.97/39.21。两个 run 分别逐项匹配 1540/1540 和 300/300 个问题、
gold 与 qid。两轮复用同一路径 graph，问题 prompt 中的 graph relations 分别有 1517/1540 和 287/300 题
完全一致；这是对记录内容的比较，不证明 graph 数据在两次运行之间绝对不可变。

LoCoMo 的 7B/27B 向量分别包含 5,113/12,523 条记忆，MAB-LME 为 16,167/26,468 条。新 run 的 15,400
条 LoCoMo 检索记录和 3,000 条 MAB-LME 检索记录均可按 ID 在选中的 7B 原始 docstore 中找到且文本一致；
该检查未证明 top-k 排序和所有语义内容均正确。LoCoMo 对照 smoke 中，native 直接加载与 JSON 转换版在
2/2 题中返回同序、相同文本的向量记忆。旧 Mem0 和本次 Mem0-G 的向量提取代码版本也不同，不能把分数差异
单独归因于构建模型大小。证据支持检索记忆内容/覆盖差异是重要解释，但不构成严格控制实验的因果证明。

### 2026-10-11：27B answer + 7B graph + 27B vector artifact

本轮目标是只做 Qwen3.5-27B 推理：Neo4j graph 继续使用已构建的 7B graph，向量记忆使用纯 27B Mem0
构造的 artifact，而不重新执行 vector fact extraction 或图抽取。此前的 `--load-graph-state` **仅**会跳过图
ingest，仍会新建 vector runtime；因此不能只靠已有 graph-state 达成此目标。

增加的 `Mem0GConfig` 字段为：`vector_state_mode: load`、`vector_state_dir` 与
`vector_state_collection_name`。加载时严格检查 Mem0 snapshot 的 manifest、embedding model/dim、FAISS、docstore、
history 和 source map。Mem0 目前用 JSON 保存 FAISS docstore，而固定版本的 Mem0-G 只读取 legacy pickle；adapter
会在本次运行自己的 `runtime/.../vector_state_cache/` 中无损转换 JSON docstore/index-to-id 并复制 FAISS index，
源 27B artifact 保持只读、不被修改。trace 会记录 `vector_reused=true` 和
`vector_runtime_mode=loaded_mem0_snapshot`，prepare LLM calls 应为零。

所有 27B config 都关闭最终 answer 的 thinking；固定版本 Mem0-G 的 vLLM provider 不支持 `extra_body`，因此内部
memory/graph client 明确忽略该字段（而 vector load 本身不发 extraction 请求）。
配置已准备在 `configs/experiments/mem0_g_*_qwen35_27b_reuse.yaml`：conversation benchmark 的 vector collection
是 `mem0`，DocQA benchmark 是 `mem0_docqa`。其 27B artifact 根目录均为
`/raid5/zhiyangli/LLM-KnowledgeArena-Results/mem0_snapshots/<benchmark>/qwen35-27b/`。

Graph endpoint/state 对应关系：LoCoMo `7740`（manifest partial，覆盖 10 个 sample）、HotpotQA `7711`、2Wiki
`7717`、MSRS `7738`、Medical `7713`、Novel `7714`（均已有 7B graph）；NQ-REAR `7739` 的 manifest 为 partial，
但没有 graph/vector batch failure，load 时必须显式 `--allow-partial-graph-state`。MAB-LME `7741` 的可复用 graph
应按下面的最终 lineage 读取：s17 完整、s18 有一个 graph-degraded batch、s19 完整、s20/s21 已由 repair run 完整重建。
旧 8012 worker 的两个 prepare error 是 s20/s21 当时的 GPU OOM，**不是** s19；它不得覆盖 repair state。
五样本的 provenance 仍应标为 partial（因为 s18），但不应因缺少单一 aggregate manifest 阻塞复用。

当前 LOCOMO 的已保存 graph 使用以下资源：

```text
Neo4j data:  /raid5/lhz/neo4j/mem0g/locomo/qwen25-7b-8012/data
Graph state: /raid5/lhz/neo4j/mem0g/locomo/qwen25-7b-8012/graph_state.json
Neo4j URL:   bolt://localhost:7740
```

### 2WikiMultihopQA（Qwen2.5-7B，并行 graph workspace，已完成）

2Wiki 的 1,000 个 question-local corpus 已由 8010/8011 两个 worker 分片构建完成；两个 worker 的本地
`all-MiniLM-L6-v2` embedding 均使用 GPU4，LLM 请求分别发送到 8010 和 8011。当前可复用资源为：

```text
Neo4j container: neo4j-mem0g-2wiki-parallel-8010-8011-v3
Neo4j URL:       bolt://localhost:7717
Neo4j data:      /raid5/lhz/neo4j/mem0g/2wikimultihopqa/qwen25-7b-parallel-8010-8011-v3/data
Graph manifest:  /raid5/zhiyangli/LLM-KnowledgeArena-Results/graph_states/mem0_g__2wikimultihopqa-dev__qwen25-7b__graph-parallel-8010-8011__20261012-v3.json
```

manifest 状态为 `complete`，覆盖 1,000/1,000 个 sample；没有 prepare error、failed batch、graph-degraded
batch 或 edge write failure。旧的 8012、并行 v1 和并行 v2 2Wiki workspace 不再作为 graph artifact 使用。

### 2026-10-13：补齐 27B 2Wiki 推理与 memory-bench simplified 评估

旧的 2Wiki 27B run 使用了不完整 graph；此处改用上述 `7717` 的完整 graph manifest，且显式使用独立的
`mem0_g_docqa_neo4j_2wiki_7717.yaml`，避免改写旧 `7712` 配置。vector snapshot 仍为 27B 构造的
`mem0_snapshots/2wikimultihopqa_dev/qwen35-27b`。完整的串行脚本是
`scripts/run_mem0_g_2wiki_then_simplify_27b.sh`：先在 8013 以非思考模式完成 2Wiki 1000 题推理，成功后用
8010 的 Qwen2.5-7B 对既有 27B LoCoMo 与 MAB-LME prediction 做标准 `--simplify` 评估。

### MAB-LME 并行 graph workspace（Qwen2.5-7B，2026-09-21）

MAB-LME 的并行构建共用同一个 Neo4j workspace；不同 sample 通过各自的
`sample_id`/namespace 隔离，不能把旧 benchmark 的 graph 混进来。当前实际 graph
数据位于：

```text
Neo4j container: neo4j-mem0g-mab-lme-parallel-8007-8012
Neo4j URL:       bolt://localhost:7741
Neo4j data:      /raid5/lhz/neo4j/mem0g/mab_lme/qwen25-7b-parallel-8007-8012/data
```

当前保存的 manifest/state 文件如下：

```text
# 最终 s_17/s_18 rerun：s_17 完整；s_18 有 1 个 graph-degraded batch（tool-call JSON 解析失败），因此 partial
/raid5/lhz/neo4j/mem0g/mab_lme/qwen25-7b-parallel-8007-8012/graph_state_8007_rerun.json

# 8007 修复 s_20/s_21：两个 sample 均 complete
/raid5/lhz/neo4j/mem0g/mab_lme/qwen25-7b-parallel-8007-8012/graph_state_8007_s20_s21.json

# 8012 原始 worker state：s_19 正常；s_20/s_21 曾 OOM。只作 s19 lineage / 历史诊断，不能覆盖 repair state。
/raid5/zhiyangli/LLM-KnowledgeArena-Results/parallel/mem0_g__mab_lme__qwen25-7b__graph-parallel__ports8007-8012__20260921/worker-8012-1/graph_state.json

# 27B 复用的五样本 aggregate：仅合并上述最终 lineage，不修改 Neo4j；partial 仅因 s18 的一个 degraded batch。
/raid5/lhz/neo4j/mem0g/mab_lme/qwen25-7b-parallel-8007-8012/graph_state_reuse_partial_all.json
```

对应的 worker 运行目录为：

```text
/raid5/zhiyangli/LLM-KnowledgeArena-Results/parallel/mem0_g__mab_lme__qwen25-7b__graph-rerun-8007-tool__20260921/
/raid5/zhiyangli/LLM-KnowledgeArena-Results/parallel/mem0_g__mab_lme__qwen25-7b__graph-repair-s20-s21__8007__20260921-v2/
```

共享 Neo4j data path 才是实际图数据源。上面的五样本 aggregate 显式保留 `partial`，而非伪装为
`complete`：s17 正常、s18 有一个 degraded batch、s19 正常、s20/s21 是 repair 后的 complete state。旧的
8012 state 只为 s19 提供 lineage，绝不覆盖 repair 后的 s20/s21。

8 个 benchmark 的 27B 推理（不重新构建 vector 或 graph）由下列串行脚本统一启动；脚本中的 MAB 命令
只使用上述 `graph_state_reuse_partial_all.json`，并显式带 `--allow-partial-graph-state`：

```bash
bash scripts/run_mem0_g_qwen35_27b_reuse_serial.sh
```

该脚本固定使用 GPU4 承载本地 embedding runtime、`http://127.0.0.1:8013/v1` 作为 Qwen3.5-27B 的
answer/tool-call endpoint，并按 LoCoMo、MAB-LME、HotpotQA、2Wiki、NQ-REAR、MSRS-Story、GraphRAG-Medical、
GraphRAG-Novel 的顺序串行运行。

由于该 graph 的 manifest 为 `partial`，后续显式复用示例为：

```bash
.venv-mem0_g/bin/python scripts/run_mem0_g_locomo.py \
  --config configs/experiments/mem0_g_neo4j_locomo_graph_8012.yaml \
  --run-id mem0_g_neo4j__locomo__qwen25-7b__load-partial__8012__20260921 \
  --load-graph-state \
  /raid5/lhz/neo4j/mem0g/locomo/qwen25-7b-8012/graph_state.json \
  --allow-partial-graph-state
```

DocQA 也使用同一套 `legacy/build/load` 分支。`scripts/run_document_qa_memory.py` 支持相同的
`--save-graph-state PATH` / `--load-graph-state PATH` 参数；共享 corpus 的 state namespace 是
`{dataset}::corpus::documents`，`--scope shared` 或 `--scope subset` 下只会对 corpus prepare 一次。
load 模式会复用 Neo4j graph，同时为当前运行重新建立 vector-only runtime，因此换 answer/memory LLM 时仍可
保持 vector 侧按当前配置重算。未传这两个参数时，DocQA 仍走原来的 legacy combined runtime。

### 为什么仍然保留 complete 标记

这里需要区分两种状态：单个 `add()`/document ingest 失败时，runner 可以记录错误并继续后续 batch 或 document；但
graph state 一旦被标记为 `complete`，后续实验会把它当作已经构建好的事实来源，跳过 graph ingest。由于 Mem0-G
的 vector/graph 写入不是一个可回滚的统一事务，某个 batch 可能已经写入部分节点、关系或 vector 后才失败。因此
`complete` 仍然只应在构建过程没有观察到明确失败信号时写入。这里不再把运行配置 fingerprint 作为加载条件，避免
阻止跨 LLM 复用一个已经定位明确的 Neo4j graph：

- `entity_type` 缺失但使用 `unknown` fallback 时，实体仍会写入，不阻止 `complete`；
- 非法 entity/relation extraction item 会被上游跳过并作为诊断统计，不单独阻止 `complete`；
- 单条 edge 写入失败、`graph_degraded`、vector batch 异常、prepare error 或缺失 sample/namespace 时，才只允许保存为
  `partial`，不能作为默认 load state；
- `partial` 不会阻止当前 benchmark 完成，它只阻止该 manifest 被当作完整 graph 自动加载；
- 这表示“没有观察到明确失败信号”，不等价于事务意义上的所有事实都已进入 Neo4j。尤其是 LLM 静默返回空抽取结果时，
  上游目前不会抛出明确错误，仍需结合模型日志和抽取统计判断。

### 与 mem0 方法的差异

| 方面 | mem0 | mem0_g |
|------|------|--------|
| 向量存储 | FAISS | FAISS |
| 图谱存储 | 无 | Kuzu（嵌入式，`:memory:` 或文件） |
| `add()` 返回 | `{"results": [...]}` | `{"results": [...], "relations": {...}}` |
| `search()` 返回 | `{"results": [...]}` | `{"results": [...], "relations": [...]}` |
| 检索信息来源 | 向量记忆文本 | 向量记忆文本 + 知识图三元组 |
| 额外依赖 | 无 | `kuzu`, `rank-bm25` |
| submodule | `third_party/mem0` | `third_party/mem0-g` |

### Kuzu 图记忆的工作原理

Kuzu 是嵌入式列式图数据库，支持 `:memory:` 模式和文件模式。Mem0G 默认使用 `:memory:`，不依赖外部服务。

图记忆 ingest 流程（由 mem0 的 `_add_to_graph` 触发）：

```text
messages → LLM 实体抽取 → BM25 模糊匹配已有节点 →
LLM 关系建立 → 写入 Kuzu（Entity 节点 + CONNECTED_TO 边）
```

图记忆 search 流程：

```text
query → LLM 实体抽取 → BM25 匹配节点名 →
图遍历获取关系三元组 → 返回 [{"source", "relationship", "destination"}, ...]
```

## Graph Store 配置

Kuzu 配置传递路径：

```text
Memory.from_config({
    "graph_store": {
        "provider": "kuzu",
        "config": {"db": ":memory:"},
    },
    ...
})
```

`graph_store.config.db` 可以是 `:memory:`（进程内，不持久）或文件路径（跨进程持久）。默认 `:memory:` 即可满足 benchmark 需求，因为每个 conversation 的 runtime 独立。

图记忆的 LLM 配置与 mem0 主配置共享（即 `memory_llm_*` 配置同时用于向量记忆 extraction 和图谱 entity extraction）。

### Neo4j 后端（可选）

通过 `graph_provider: neo4j` 切换为 Neo4j 图数据库，与 Kuzu 互斥。

**Docker 启动**（端口对齐 zep 惯例）：

```bash
# 7B 实验（bolt: 7688）
docker run -d --name neo4j-mem0g-7b \
    -p 7688:7687 -p 7475:7474 \
    -e NEO4J_AUTH=neo4j/neo4jneo4j \
    -e NEO4J_dbms_transaction_timeout=300s \
    -e NEO4J_db_transaction_timeout=300s \
    -e NEO4J_PLUGINS='["apoc"]' \
    neo4j:5

# 14B 实验（bolt: 7687）
docker run -d --name neo4j-mem0g-14b \
    -p 7687:7687 -p 7474:7474 \
    -e NEO4J_AUTH=neo4j/neo4jneo4j \
    -e NEO4J_dbms_transaction_timeout=300s \
    -e NEO4J_db_transaction_timeout=300s \
    -e NEO4J_PLUGINS='["apoc"]' \
    neo4j:5
```

`NEO4J_PLUGINS='["apoc"]'` 使 Neo4j 自动下载 APOC 插件，`langchain_neo4j.Neo4jGraph` 依赖 APOC 做 schema 查询。

**并发隔离**：Neo4j Community Edition 仅支持单 database `neo4j`，因此不同实验必须使用不同容器（不同端口）。同一实验内 sample 串行执行，`memory.reset()` 清空图数据。

**依赖**：

```bash
.venv-mem0_g/bin/python -m pip install "neo4j==5.28.1" "langchain-neo4j>=0.4.0"
```

**YAML 配置**（`configs/methods/mem0_g_neo4j.yaml`）：

```yaml
enable_graph: true
graph_provider: neo4j
neo4j_url: bolt://localhost:7688
neo4j_user: neo4j
neo4j_password: neo4jneo4j
neo4j_database: neo4j
```

## 代码结构

```text
src/ragbench/methods/memory/mem0_g.py     # Mem0GConfig + Mem0GMemoryMethod
src/ragbench/methods/memory/mem0_g_state.py # Neo4j graph state manifest / validation
    Mem0GConfig: 方法配置 dataclass，默认 enable_graph=True
    Mem0GMemoryMethod: 继承 RAGMethod
        _create_memory_runtime(): 创建带 graph_store 的 Memory 实例
        prepare_sample(): ingest 向量 + 图谱
        answer(): 搜索向量 + 图谱，合并结果到 prompt

third_party/mem0-g/                        # 独立 submodule，含 graph 功能
    mem0/memory/kuzu_memory.py             # Kuzu MemoryGraph 实现
    mem0/memory/graph_memory.py            # Neo4j MemoryGraph（未使用）
    mem0/graphs/tools.py                   # 实体抽取 LLM tool 定义
    mem0/graphs/utils.py                   # 图相关 prompt 模板
```

## Trace 字段

`extra` 中新增字段：

| 字段 | 说明 |
|------|------|
| `n_graph_relations` | 两 speaker 图搜索结果三元组总数 |
| `speaker_a_graph_relations` | speaker_a 图搜索结果数 |
| `speaker_b_graph_relations` | speaker_b 图搜索结果数 |
| `graph_entities_added` | prepare_sample 阶段新增的图实体数 |

其余字段（`n_speaker_a_memories`、`llm_latency_ms` 等）与 mem0 一致。

## Memory Runtime 生命周期（per-sample 隔离）

与 mem0 一致，每个 sample 使用独立的 `Memory` 运行时，包含 FAISS 索引和 Kuzu 图。`prepare_sample` 开始时关闭上一个 runtime（reset FAISS + 清 Kuzu），创建新的空 runtime。避免跨 sample 的向量/图累积导致 ANN 召回下降和 OpenBLAS 内存溢出。

## Prompt 策略

对齐 memory-in 论文结构，per-speaker 分节展示图和记忆：

```text
Memories for user {speaker_a}:
{speaker_a_memories}

Relations for user {speaker_a}:
{speaker_a_relations}

Memories for user {speaker_b}:
{speaker_b_memories}

Relations for user {speaker_b}:
{speaker_b_relations}

Question: {question}
Answer:
```

指令集：8 条（含 "Use graph relations only as supporting context for entity relationships."），与 memory-in 论文的图版完全一致。

图关系格式为 `Alice --[purchased]--> MacBook` 三元组。通过 `_format_graph_relations()` 去重并格式化。

## 环境与依赖

### 环境创建

```bash
uv venv --python 3.11 .venv-mem0_g
# 从 submodule 安装 mem0-g（含 graph 支持）
uv pip install -e third_party/mem0-g --python .venv-mem0_g/bin/python
# 图数据库和 BM25 依赖
uv pip install kuzu rank-bm25 --python .venv-mem0_g/bin/python
# 本地 embedding 依赖
uv pip install sentence-transformers faiss-cpu --python .venv-mem0_g/bin/python
```

`third_party/mem0-g` 指向 `blueeemouse/mem0.git` 的 `llm-knowledgearena-mem0-graph` 分支（commit `3a88ebd7`）。

### Patch

`patches/third_party/mem0-g-entity-type-missing.patch`：7B 模型的 tool-call 偶尔遗漏 `entity_type` 或 `entity` 字段，使用 `.get()` 默认值替代直接 key access 以避免 KeyError。涉及 `kuzu_memory.py` 和 `memgraph_memory.py` 的 `_retrieve_nodes_from_data` 方法。

`patches/third_party/mem0-g-cypher-sanitize.patch`：**Neo4j 路径专用**，包含两层修复：

1. **`graph_memory.py` 关系类型反引号** — 将 `[r:{relationship}]` 改为 `` [r:`{relationship}`] ``。Neo4j 的 Cypher 语法中，未加反引号的 identifier 只允许 `[a-zA-Z][a-zA-Z0-9_]*`，而 7B/14B 弱模型提取的 entity/relation 名常含 `–`、`:`、`]` 等非法字符导致 `CypherSyntaxError`。反引号包裹后 Neo4j 接受任意字符，不再需要逐字符清洗。

2. **`utils.py` char_map 扩展** — 额外补充了 `–`（U+2013）、`—`（U+2014）、`:` 的映射。反引号修复后此层变为防御性，可保留无害。

两层都只影响 Neo4j 路径（`provider=neo4j`），Kuzu 路径走 `kuzu_memory.py` 的参数化查询，天然免疫此问题。

**已知残留问题**：7B 模型提取的 relationship name 可能包含反引号（`` ` ``）。Neo4j 反引号标识符内的反引号需双写转义（`` ` `` → `` `` `` ``），当前未处理。触发时会导致该 conversation 的所有 QA 报 `CypherSyntaxError`（如 `conv-48`，191/191 题全部失败）。修复方式：在 `graph_memory.py` 中将 `{relationship}` 替换前先 `.replace('`', '``')`。14B 模型暂未观测到此问题。

### 前置服务

mem0_g 的图实体抽取依赖 LLM tool calling（详见 `third_party/mem0-g/mem0/graphs/tools.py` 的 `EXTRACT_ENTITIES_TOOL` / `RELATIONS_TOOL`，以及 `memgraph_memory.py:223-285` 的 `generate_response(..., tools=...)` 调用）。

因此 vLLM 必须开启 tool-call 支持（即使 memory_llm 和 answer_llm 共用同一端口）：

```bash
# vLLM with tool-call support for graph entity extraction & answer generation
CUDA_VISIBLE_DEVICES=1 \
python -m vllm.entrypoints.openai.api_server \
    --model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct \
    --port 8004 \
    --max-model-len 32768 \
    --gpu-memory-utilization 0.9 \
    --enable-auto-tool-choice \
    --tool-call-parser hermes
```

## 运行命令

### LOCOMO Smoke（5 samples）

```bash
.venv-mem0_g/bin/python scripts/run_mem0_g_locomo.py \
    --config configs/experiments/mem0_g_locomo_demo.yaml
```

### LOCOMO 正式（5 categories, all samples）

mem0_g 图实体抽取依赖 LLM tool calling，`--memory-llm-base-url` 必须指向带 `--enable-auto-tool-choice --tool-call-parser hermes` 的 vLLM 端口。

```bash
# 7B
.venv-mem0_g/bin/python scripts/run_mem0_g_locomo.py \
    --config configs/experiments/mem0_g_locomo.yaml \
    --llm-base-url http://localhost:8006/v1 \
    --memory-llm-base-url http://localhost:8006/v1

# 14B
.venv-mem0_g/bin/python scripts/run_mem0_g_locomo.py \
    --config configs/experiments/mem0_g_locomo_14b.yaml \
    --llm-base-url http://localhost:8007/v1 \
    --memory-llm-base-url http://localhost:8007/v1
```

### LongMemEval Smoke（2 samples）

```bash
.venv-mem0_g/bin/python scripts/run_mem0_g_longmemeval.py \
    --config configs/experiments/mem0_g_longmemeval_demo.yaml
```

### LongMemEval Sample100

```bash
.venv-mem0_g/bin/python scripts/run_mem0_g_longmemeval.py \
    --config configs/experiments/mem0_g_longmemeval_sample100.yaml
```

### LongMemEval 全量（500 questions）

```bash
.venv-mem0_g/bin/python scripts/run_mem0_g_longmemeval.py \
    --config configs/experiments/mem0_g_longmemeval.yaml
```

### 评测

评测需在 `.venv-eval` 环境中运行（`eval_memory_predictions.sh` 会自动使用 `.venv-eval/bin/python`）。

```bash
# LOCOMO（answer_llm 在 8005）
CUDA_VISIBLE_DEVICES=0 \
bash scripts/eval_memory_predictions.sh \
    --benchmark locomo \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/mem0_g__locomo__qwen2.5-7b-instruct__seed42__top10__20260611-0456.jsonl \
    --simplify \
    --simplify-base-url http://localhost:8005/v1 \
    --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# LongMemEval（answer_llm 在 8004）
CUDA_VISIBLE_DEVICES=0 \
bash scripts/eval_memory_predictions.sh \
    --benchmark longmemeval \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/mem0_g__longmemeval-sample100__qwen2.5-7b-instruct__seed42__top10__20260611-0510.jsonl \
    --simplify \
    --simplify-base-url http://localhost:8004/v1 \
    --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

`eval_memory_predictions.sh` 自动处理 `NLTK_DATA`、`HF_HOME` 等环境变量。`--simplify` 用 answer LLM 简化预测文本后再算指标。`--simplify-base-url` 和 `--simplify-model` 需对应当前运行用的 answer LLM。

## 运行耗时估算

瓶颈在 prepare 阶段（ingest 对话到 mem0 + 图抽取），answer 阶段可忽略。

实测（Qwen2.5-7B-Instruct, batch_size=2, 单卡）：

| 配置 | 端口 | 每 batch | 说明 |
|------|------|---------|------|
| 纯 memory extraction（无图） | 8007（无 tool_call） | **2.5s** | 图抽取报错跳过 |
| memory + 图抽取 | 8006（空闲） | **6.9s** | 干净环境 |
| memory + 图抽取 | 8004（有竞争） | **7.9s** | 与其它实验共享 GPU |

**全量 LongMemEval（500 样本, 246,750 turns）时间估算：**

- 8006（空闲）：246,750 × 6.9s ≈ **~20 天**
- 8004（有竞争）：246,750 × 7.9s ≈ **~22.5 天**

瓶颈：每 batch 两次 7B LLM tool-call（memory infer + graph entity extraction），单卡无法加速。

## 检索召回率支持（source_ids 传递）

mem0_g 与 mem0 共享相同的 source_ids 机制。`prepare_sample` 阶段，每个 batch 的 `memory.add()` 返回 memory id 后，将其映射到该 batch 对应的 `turn_id` 列表，存储在 `_source_map` 中。`answer` 阶段 `_memory_to_doc` 在构建 `Document` 时从 `_source_map` 反查，写入 `metadata["source_ids"]`。

**粒度**：batch 级，与 mem0 一致。batch_size=2 时每个 memory 对应最多 2 个 turn_id。

**注意**：图关系（graph relations）不作为 Document 返回（仅格式化到 prompt 中），不在 `retrieved_docs` 中，因此不参与召回率计算。当前召回率仅统计向量检索结果。

### 评估 Retrieval Recall

```bash
.venv/bin/python scripts/eval_retrieval_recall.py \
    --benchmark locomo \
    --predictions /raid5/.../predictions/{run_id}.jsonl \
    --traces /raid5/.../traces/{run_id}.jsonl \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results
```

## 已知问题与限制

1. **Kuzu `:memory:` 模式不持久**：每个 runtime 目录独立，进程退出后图数据丢失。正式运行时临时 runtime 目录在进程结束时自动清理，无影响。
2. **图实体抽取额外消耗 LLM token**：`memory.add()` 在 `infer=True` 时本身已调用 LLM extraction，图功能的 `_add_to_graph` 会额外调用 LLM 做实体抽取和关系建立。当前 `prepare_token_usage_available = false`，未单独统计这部分 token。
3. **BM25 检索精度有限**：Kuzu `MemoryGraph.search()` 使用 BM25 对实体名做关键词匹配，不直接做语义搜索。如果 query 实体名与存储实体名差异较大，图检索可能无结果。
4. **`graph_db_path` 支持文件模式**：如需调试图内容，可设置 `graph_db_path` 为具体文件路径（如 `"/tmp/mem0_g_graph"`），用 Kuzu CLI 或 Python 连接查看。
5. **graph_store 配置仅 Kuzu 经过测试**：代码层面支持 Neo4j、Memgraph、Apache AGE 等，但本方法仅测试了 Kuzu（`:memory:` 模式）。

## 14B 实验

Qwen2.5-14B-Instruct, FP16, TP=2, port 8008。

```bash
.venv-mem0_g/bin/python scripts/run_mem0_g_locomo.py --config configs/experiments/mem0_g_locomo_14b.yaml
```

> simplify 评估统一用 7B (`--simplify-base-url http://localhost:8006/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct`)。
> 完整串行脚本见 `run_14b_experiments.sh`。

### 2026-08-15：14B 刷新（并行 MAB-LME + LoCoMo）

Mem0_g 的图抽取需要 native tool calling。本轮使用两个相互隔离的 Qwen2.5-14B-Instruct 服务与 Neo4j Community 实例：MAB-LME 为 `8006` / `bolt://localhost:7696`，LoCoMo（C1--C4）为 `8007` / `bolt://localhost:7697`。两个 benchmark 不能共享同一 Neo4j 实例，否则 `memory.reset()` 会清除对方的图数据。

```bash
# MAB-LME
TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0 .venv-mem0_g/bin/python scripts/run_mem0_g_longmemeval.py --config configs/experiments/mem0_g_neo4j_mab_lme_14b.yaml

# LoCoMo（配置内已限定 C1--C4）
TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0 .venv-mem0_g/bin/python scripts/run_mem0_g_locomo.py --config configs/experiments/mem0_g_neo4j_locomo_14b.yaml
```

完成后使用 Qwen2.5-7B-Instruct @ `8006` 做 simplified 评估：

```bash
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; M=/raid5/zhiyangli/model/Qwen2.5-7B-Instruct; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 bash scripts/eval_memory_predictions.sh --benchmark mab_lme --predictions "$R/predictions/mem0_g_neo4j__mab_lme__qwen2.5-14b-instruct__seed42__top10__20260815-0353.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8006/v1 --simplify-model "$M"
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; M=/raid5/zhiyangli/model/Qwen2.5-7B-Instruct; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 bash scripts/eval_memory_predictions.sh --benchmark locomo --predictions "$R/predictions/mem0_g_neo4j__locomo__qwen2.5-14b-instruct__seed42__top10__20260815-0353.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8006/v1 --simplify-model "$M"
```

### LongMemEval sample100 运行命令

```bash
.venv-mem0_g/bin/python scripts/run_mem0_g_longmemeval.py \
    --config configs/experiments/mem0_g_longmemeval_sample100_14b.yaml \
    --llm-base-url http://localhost:8009/v1 \
    --memory-llm-base-url http://localhost:8009/v1
```

> simplify 评估统一用 7B (`--simplify-base-url http://localhost:8008/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct`)。

### LOCOMO 评估命令

```bash
# 7B
bash scripts/eval_memory_predictions.sh \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/archive/20260817_additional_superseded_runs/predictions/mem0_g__locomo__qwen2.5-7b-instruct__seed42__top10__20260709-1445.jsonl \
    --benchmark locomo \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8005/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# 14B
bash scripts/eval_memory_predictions.sh \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/archive/20260813_pre_mab_lme_14b_refresh/predictions/mem0_g__locomo__qwen2.5-14b-instruct__seed42__top10__20260709-1445.jsonl \
    --benchmark locomo \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8005/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

```bash
bash scripts/eval_memory_predictions.sh \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/mem0_g__longmemeval-sample100__qwen2.5-14b-instruct__seed42__top10__20260626-1320.jsonl \
    --benchmark longmemeval \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8008/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

## 2026-09-14：MSRS-Story DocQA（Qwen2.5-7B，8007）

运行 ID：`mem0_g_docqa__msrs_story__savegraph__8007`。本次使用 Neo4j `bolt://localhost:7738`、
GPU7 上的本地 `all-MiniLM-L6-v2`，`--scope shared`，对 1,138 个共享 documents 只执行一次 ingest，
回答 260 个问题。

QA 主流程已完成：`n_errors=0`，EM=`0.00000`，F1=`0.04353`，ROUGE-L=`0.02888`。runner 记录的
1,138 次 document add 没有显式 batch exception；但 upstream Mem0-G 会把 action JSON 解析失败
内部转为空 memory list，旧 metadata 没有单独统计这类失败，因此该数字不能证明 1,138 个文档的
vector memories 全部成功写入。旧 vector FAISS 实际有 8,920 条 entries，说明并非全部失败。

Graph 侧记录到 `entity_type_fallbacks=4`、`invalid_entity_items_skipped=6`、
`invalid_relations_skipped=229`，没有 edge write failure。按现行规则，这些 extraction skip 属于诊断项，
不阻止 graph manifest 标记为 `complete`。现有 manifest 已基于原 metadata 更新为 complete，可从
`/raid5/lhz/neo4j/mem0g/msrs-story/qwen25-7b-8007/graph_state.json` 用 `--load-graph-state` 复用；
本条 QA 结果仍应保留这些 skip 统计作为 graph 质量诊断。

## 2026-09-13：NQ-REAR graph 保存（Qwen2.5-7B，8007）

NQ-REAR 的共享 corpus graph 已经实际构建并保存，不再重复运行构图。运行 ID 为
`mem0_g_docqa__nq_rear__savegraph__8007`，Neo4j 使用 `bolt://localhost:7739`，共享 namespace 为
`nq_rear::corpus::documents`。

实际 graph 数据目录：

```text
/raid5/lhz/neo4j/mem0g/nq-rear/qwen25-7b-8007/data
```

对应 manifest：

```text
/raid5/lhz/neo4j/mem0g/nq-rear/qwen25-7b-8007/graph_state.json
```

当前 manifest 为 `status=partial`、`complete=false`。这是现有严格完成校验留下的状态标记；Neo4j
数据目录和 graph 数据本身已经保留，因此本条不重新构图。manifest 中记录 `edge_write_failures=0`、
`graph_degraded_batches=0`、`memory_add_failed_batches=0`、`prepare_errors=0`；其余
`entity_type_fallbacks=52`、`invalid_entity_items_skipped=87`、`invalid_relations_skipped=585`
作为构图诊断保留。由于状态仍是 `partial`，当前 runner 不会把它作为严格意义上的
`--load-graph-state` 完整 graph 自动接受；后续若手动复用，应同时保留上述 Neo4j 数据目录和 manifest。

## 2026-09-14：MSRS-Story 长答案重跑（复用 graph，Qwen2.5-7B，8010）

旧 run 的答案上限为 128，因此本次使用当前 MSRS-Story 的 long-form answer profile（长答案 prompt，
`answer_max_tokens=1024`），并将回答 LLM 和 Mem0-G 内部抽取 LLM 都切换到 Qwen2.5-7B-Instruct
`http://127.0.0.1:8010/v1`。运行位于独立 tmux session `mem0g-msrs-story-8010` 的 `run` window。
另外，Mem0-G upstream vector LLM 的默认 `max_tokens=2000` 会在 MSRS 长文档上截断 action JSON；本次
DocQA 配置显式使用 `memory_llm_max_tokens=4096`，它独立于回答阶段的 `answer_max_tokens`。
当前 adapter 同时通过 upstream 的 `graph_store.llm` 提供独立的 `graph_llm_max_tokens=2000`。
因此若从头 build，可明确复现“vector=4096、graph=2000”；旧配置未显式区分时，两者默认均为 2000。

本次复用已有 Neo4j graph，不重新进行 graph extraction。Neo4j 容器为
`neo4j-mem0g-msrs-story-8007`，Bolt `bolt://localhost:7738`；实际 graph 数据仍位于：

```text
/raid5/lhz/neo4j/mem0g/msrs-story/qwen25-7b-8007/data
```

第一次使用 2000-token 内部预算的尝试（run ID 为
`mem0_g_docqa__msrs_story__qwen25-7b-instruct__loadgraph__8010__20260914`）因连续出现截断 JSON
而主动中止，其部分 vector runtime 不作为结果使用。修正后的正式 run 使用以下命令：

```bash
cd /home/lhz/code/LLM-KnowledgeArena
CUDA_VISIBLE_DEVICES=7 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 \
  .venv-mem0_g/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/mem0_g_docqa_msrs_story_8007.yaml \
  --n-samples 260 \
  --scope shared \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id mem0_g_docqa__msrs_story__qwen25-7b-instruct__loadgraph__8010__4096__20260914 \
  --llm-base-url http://127.0.0.1:8010/v1 \
  --memory-llm-base-url http://127.0.0.1:8010/v1 \
  --load-graph-state \
  /raid5/lhz/neo4j/mem0g/msrs-story/qwen25-7b-8007/graph_state.json
```

上面的命令是本次实际送入 tmux 的 invocation；当时旧实验配置已解析为 vector `4096`。为保持基础
DocQA 方法配置对历史 benchmark 的复现兼容，基础文件现恢复为 vector/graph 均 `2000`；以后要复现
本次 MSRS 长答案设置，应使用专用配置
`configs/experiments/mem0_g_docqa_msrs_story_longform.yaml`，其中显式设置 vector `4096`、graph `2000`。

Mem0-G 的当前 adapter 在进程内直接加载本地 `/raid5/zhiyangli/model/all-MiniLM-L6-v2`，不读取
embedding API；因此本次通过 `CUDA_VISIBLE_DEVICES=7` 将该进程内 embedding 放到物理 GPU7，未另起
一个不会被 Mem0-G 使用的 embedding API。`--load-graph-state` 只跳过 Neo4j graph 的重新抽取和写入，
仍会重新遍历 1,138 个 documents，建立新的 vector/FAISS runtime；旧 vector 文件不会由该参数自动加载。
因此本次是 graph 复用、vector 侧重算，而不是完全 load-only；load 模式下 graph runtime 只用于检索，
不会根据新的 vector ingest 修改已有 graph。
