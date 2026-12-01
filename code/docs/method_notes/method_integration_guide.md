# 方法接入通用规范

本文记录在本项目中新增一个方法时需要考虑的通用事项。它来自 Mem0 接入过程中的经验总结，后续每接入一个新方法都应持续补充。

## 目标

新增方法时，目标不是只跑通一个脚本，而是让方法在 benchmark、配置、运行产物和评估口径上都可复现、可比较、可追溯。

一次完整接入至少应回答这些问题：

```text
方法如何从 Sample/Query 得到 Answer
方法是否需要 per-sample ingestion / index / memory runtime
检索范围如何隔离，是否会跨 sample 泄漏
最终 answer LLM 和方法内部 LLM 如何配置
prompt、retrieved context、token、latency 如何记录
结果如何落盘，评估如何后处理
第三方源码、patch 和环境如何复现
```

## 方法边界

方法实现应优先接入框架统一接口：

```text
src/ragbench/core/method.py
src/ragbench/core/types.py
```

推荐结构：

```text
dataclass MethodConfig
class MethodName(RAGMethod)
prepare_sample(sample)
answer(query) -> tuple[Answer, Trace]
```

其中：

```text
prepare_sample(sample): 处理一个 conversation/user/sample 的 ingestion、memory 写入或索引准备
answer(query): 只回答当前 sample 下的问题，不重新 ingest 全量数据
Trace: 保存回答过程的 prompt、retrieved_docs、raw_completion、token_usage、latency_ms、extra
```

如果方法是传统 corpus RAG，可以实现 `build_index` / `load_index`。如果方法是 memory 系统，通常应在 `prepare_sample` 中为当前 sample 建立或加载隔离 runtime。

## 数据与隔离

新增方法必须明确检索范围。

对 memory benchmark，推荐规则是：

```text
一个 conversation-level Sample 调一次 prepare_sample
该 Sample 下所有 QA 复用同一份 sample-local memory/index
不同 sample 之间通过 sample_id、user_id、collection、namespace 或 runtime_dir 隔离
不要为了方便检索把所有 conversation 混入同一个 namespace
```

如果 benchmark 提供多个 speaker、session、timestamp 或 supporting evidence，应尽量保留到 `Document.metadata`、method runtime metadata 和 trace 中，避免评估或排错时丢失语义。

## 配置

正式实验入口应优先 YAML 驱动，dataclass 默认值只作为字段缺省兜底。

配置建议分层：

```text
experiment config: run_id、seed、output_dir、n_samples、category filter
dataset config: benchmark 名称、raw data path、split 或 sample 范围
method config: 方法自身参数、top_k、batch_size、runtime 行为
llm config: 最终 answer LLM 的 model、base_url、api_key、max_tokens、temperature
embedder config: embedding model/path/dim/provider
```

不要把正式实验依赖的关键设置只放在临时 CLI override 中。CLI override 可以用于 smoke/debug，但 resolved config 必须落盘。

每次正式运行应保存：

```text
resolved config
启动命令和 argv
cwd 和 Python executable
git commit、dirty status、submodule commit
seed / torch seed / CUDA 可见设备
关键环境变量和模型路径
```

## Runtime 与结果目录

方法运行时产物不应写入源码目录，也不应写入官方 benchmark clone。

建议目录约定：

```text
raw benchmark data: /raid5/zhiyangli/benchmark
result root: /raid5/zhiyangli/LLM-KnowledgeArena-Results
method runtime: {output_dir}/runtime/{method}/{run_id}
predictions: {output_dir}/predictions/{run_id}.jsonl
traces: {output_dir}/traces/{run_id}.jsonl
metrics: {output_dir}/metrics/{run_id}.json
logs: {output_dir}/logs/{run_id}.config.json
reports: {output_dir}/reports/{run_id}.*
```

`runtime_dir` 应尽量由 runner 根据 `output_dir` 和 `run_id` 派生，不要手写到 experiment YAML 中。清理结果时只删除明确指定的 run，不要批量删除共享目录。

## 第三方方法源码

第三方方法优先放在 `third_party/`，并尽量作为 git submodule 管理。

如果需要修改第三方源码，应遵循：

```text
先判断 adapter/wrapper 能否解决，不要过早 fork 或 patch
patch 尽量最小，只修兼容性或可复现运行必需问题
保留 patch 文件到 patches/third_party/
在 docs/method_notes/{method}.md 中解释原因、影响范围和 upstream 差异
记录 submodule URL、branch、commit
```

不要悄悄修改第三方 prompt、默认推理逻辑或核心算法，除非这是明确的实验变量，并在 run config 和方法文档中标注。

## LLM 与 Prompt

需要区分两类 LLM 调用：

```text
方法内部 LLM: memory extraction、compression、query rewriting、planning、reranking 等
最终 answer LLM: 根据 retrieved context 生成 benchmark answer
```

为了公平比较，最终 answer LLM 最好由框架统一注入，方法 config 只保存方法自身 runtime 参数。方法内部 LLM 可以使用方法原生配置，但需要在 docs 和 resolved config 中清楚记录。

Prompt 策略应明确：

```text
最终 answer prompt 应优先使用方法在其参考实现（论文/开源仓库/复现）中使用的 prompt，而非自行设计
如参考实现有多个版本，在方法文档中说明来源和选择理由
方法内部 prompt（summarization、extraction 等）应与对应参考实现保持一致
方法核心中间组件（embedding 模型、检索算法/后端、memory doc 粒度、LLM 调用参数如 temperature/max_tokens、system prompt 等）也应尽量对齐原始方法源码。若因 benchmark 适配需要做出差异，必须在方法 docs 中明确记录并解释原因
最终 answer prompt 默认不要求是跨方法统一的 shared prompt；各方法可用其原版 prompt
是否要求 short direct answer
是否需要 timestamp、speaker、session 信息
是否允许 reasoning 或 chain-of-thought 输出
```

所有 prompt 模板应作为常量或 config 字段可追溯，不应只在 LLM 调用处硬编码字符串。最终 answer prompt 必须写入 `Trace.prompt`。

## 方法类之间的代码复用

新增方法时，不要直接复制其他方法的非公共方法（如 `_format_memories`、`_extract_retrieved_facts`、`cleanup_sample` 等）。每个方法的检索结果格式、内存管理方式都不同，复制会导致隐藏的不兼容。

应只依赖：

```text
RAGMethod 基类定义的公共接口：prepare_sample / answer / build_index / load_index
core.types 中的类型：Sample, Query, Answer, Trace, Document
框架注入的 LLMClient / answer_llm
```

如多个方法有通用逻辑需要复用，应先抽象到独立的工具函数或基类中，而不是跨方法复制代码。

## Trace 与指标口径

每个回答至少应保存：

```text
sample_id
qid
question
gold_answers
prediction
category / task type
supporting_doc_ids if available
error
```

trace 至少应保存：

```text
retrieved_docs
prompt
raw_completion
token_usage
latency_ms
extra
```

`token_usage` 默认表示最终 answer LLM 的输入/输出 token：

```text
prompt_tokens = answer prompt 的总输入 token
completion_tokens = answer 生成 token
```

如果需要单独统计 retrieved context tokens，应在 trace 中保留完整 prompt 或完整 context。只有 predictions 不足以补算 context tokens；有 traces 时通常可以离线补算，不需要重跑方法。

Latency 建议拆分到 `Trace.extra`：

```text
prepare / ingestion latency
search latency
answer LLM latency
total latency
method-specific counters
```

## 接入复核中补充的检查项

Memory-R2 接入暴露出几项通用清单此前没有明确写出的要求，后续方法也应逐项核对：

1. **区分方法内部模型与最终回答模型的服务配置。** 分别记录 checkpoint 路径、served model 名称、base URL、端口、generation 参数和用途。确认 runner 把内部模型 client 注入方法，并且请求使用的 `model` 名称能被服务端接受。
2. **确认元数据不只“存了”，也到达需要它的阶段。** 对 timestamp、speaker、session、source ID 等字段，逐段检查 loader → `Sample` → ingestion prompt → memory/index metadata → retrieval `Document` → 最终 answer prompt。trace 中有字段不等于 answer LLM 看到了字段。UPDATE/merge 操作还要确认不会丢掉旧来源。
3. **为不同输入语境检查中间 prompt。** 对话 memory、文档 QA 等数据可能共用算法阶段，但抽取 prompt 的输入假设不同。至少检查一个真实 benchmark 样本，确认输出非空、来源 ID 有效、下一阶段有执行；记录保留上游原文的 prompt 和为新语境编写的 adapter prompt。
4. **核对公开权重目录与启动方式。** 检查 tokenizer/config、权重索引、所有索引分片和文件可读性，记录基座模型与 checkpoint 来源；静态完整性检查后还需要一次服务端实际加载与短请求验证。明确模型目录、环境、GPU、端口、served name 和启动命令。
5. **做限量真实 smoke 并记录资源用量。** 每个目标 benchmark 至少跑一个真实 sample 和 QA，检查 prepare/answer 阶段、零错误、结果与 trace 落盘；同时记录样本/turn/question/document 上限、耗时、LLM 调用数与 token。若 smoke 为缩短耗时限制文档数或对话长度，必须写入 resolved config 或 smoke 记录，不能将该结果描述为正式质量评测。
6. **检查汇总字段是否被 runner 消费。** 方法返回的 prepare 调用数、token、latency 字段应使用框架约定的名称，并确认 benchmark 聚合结果确实包含这些值；只在 trace 里能看到专属字段不代表 summary metrics 已汇总。
7. **记录 benchmark 特例及覆盖优先级。** 明确 dataset profile、method config、experiment override、CLI override 的生效顺序；特别核对长答案 benchmark 的 `max_tokens`、统一的 temperature/top-k、seed 是否在随机调用前设置，以及最终 resolved config 是否保存实际值。

## 评估

生成和评估应解耦。

推荐流程：

```text
run script 只生成 predictions、traces、runtime metrics、resolved config
eval script 从 predictions/traces 后处理质量指标
LLM judge 与 deterministic NLP metrics 分开运行
```

Deterministic NLP metrics 可以包括：

```text
exact match
F1
METEOR
ROUGE-1/2/L
BLEU-1/2/3/4
embedding cosine similarity
BERTScore F1
```

评估脚本不应隐式联网下载 NLTK 或 Hugging Face 资源。缺少资源时应 fail fast，并给出明确下载命令。

如果 benchmark 有 category/task type，评估报告应至少包含：

```text
overall metrics
category/task metrics
sample/user-level metrics when useful
evaluated question count
filtered categories/tasks
```

## 环境

环境文档放在 `envs/README.md`，方法文档只说明方法额外依赖和资源。

建议按用途拆分环境：

```text
method runtime env: 跑方法、ingestion、generation
eval env: 跑 deterministic metrics / reports
model download env: 下载 HF 模型和 cache 资源
```

不要把真实虚拟环境提交到仓库。`envs/` 只记录准备方式、依赖说明和未来 lock 文件。

## Smoke 与正式实验

新增方法至少应有两个层级验证：

```text
smoke: 小样本、快速检查 ingestion/search/answer/prediction/trace 是否完整
formal run: 固定 seed、固定 config、完整或明确过滤后的 benchmark 范围
```

Smoke 可以使用小 `n_samples`，但不要把 smoke 结果混作正式结果。正式结果需要保存 resolved config 和 git/submodule 状态。

正式实验完成后至少检查：

```text
prediction 行数是否等于 expected questions
error_count 是否为 0 或可解释
empty_prediction_count 是否为 0 或可解释
traces 行数是否匹配
retrieved_docs 是否非空或符合方法预期
token totals / latency 是否合理
eval report 是否覆盖目标 categories/tasks
```

## 文档

每个方法应有一份方法笔记：

```text
docs/method_notes/{method}.md
```

建议包含：

```text
参考实现来源和版本
adapter 入口
第三方源码/submodule/patch 状态
方法内部 ingestion/search/answer 流程
namespace/runtime 隔离规则
LLM、embedding、vector store 配置
prompt 差异
已跑 smoke / formal run 记录
已知 warning、non-fatal error、限制和后续 TODO
```

通用 benchmark 设计、评估入口和资源准备可以放在：

```text
docs/benchmark_notes/
envs/README.md
```

## 提交前检查清单

提交一个方法或评估管线前，至少确认：

```text
git status 中没有误纳入本地 runtime、cache、result、虚拟环境
staged diff 只包含本次方法接入相关文件
第三方 patch 有 patch 文件和文档说明
正式配置不依赖临时 CLI override
run config、metrics、reports 已在结果目录生成
必要 smoke/eval 命令已运行或明确说明未运行原因
start script 或本地 GPU 选择没有误提交，除非这就是本次改动目标
```

推荐提交拆分：

```text
1. schema/runner/config 基础设施
2. third_party submodule 或方法 adapter
3. experiment config 和运行脚本
4. eval/report pipeline
5. 方法文档和复现记录
```

如果一个 commit 同时包含方法逻辑、环境、文档和评估结果入口，应在 commit message 中明确主目标，避免后续追踪困难。

## 参考文档

- `docs/method_caveats.md` — 各方法设计差异与细节记录（per-speaker 检索、记忆粒度、LLM 架构差异等），跨方法分析时必读。
