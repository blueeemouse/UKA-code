# Microsoft GraphRAG

## 2026-09-17：时间戳输入的 7B controller 命令

GraphRAG 默认使用 `8006–8010`，每个 sample 由一个端口完整负责：

```bash
.venv/bin/python -u scripts/run_memory_parallel.py --method graphrag_ms --dataset locomo --config configs/experiments/graphrag_ms_locomo.yaml --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results --run-id graphrag_ms__locomo__qwen25-7b__ctx-ts-v1__20260918-embed8017 --input-version ctx-ts-v1 --worker-gpu 7
.venv/bin/python -u scripts/run_memory_parallel.py --method graphrag_ms --dataset mab_lme --config configs/experiments/graphrag_ms_mab_lme.yaml --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results --run-id graphrag_ms__mab_lme__qwen25-7b__ctx-ts-v1__20260918-embed8017 --input-version ctx-ts-v1 --worker-gpu 7
```

Workspaces: `artifacts/graphrag_ms/{dataset}/ctx-ts-v1/graphrag-workspaces/`，每个 sample 独立保存；merged rows contain stable `artifact_id`, e.g. `graphrag_ms__mab_lme__ctx-ts-v1__sample_x`。

最终有效的 timestamped-input run 使用 GPU7 上的 embedding endpoint `8017`，对应
上述两个 `20260918-embed8017` RID；早先的 `20260917-single-gpu` GraphRAG attempt
因 embedding 服务不可用而作废。可复用的 workspace 根目录为：

```text
/raid5/zhiyangli/LLM-KnowledgeArena-Results/artifacts/graphrag_ms/locomo/ctx-ts-v1/graphrag-workspaces/
/raid5/zhiyangli/LLM-KnowledgeArena-Results/artifacts/graphrag_ms/mab_lme/ctx-ts-v1/graphrag-workspaces/
```

本次两个 timestamped-input run 的 index/workspace 均已完整落盘：LOCOMO `10/10` 个 sample 的
`manifest.json` 都是 `index_complete=true`，MAB-LME `5/5` 个 sample 都是
`index_complete=true`。对应的 prepare 开销（来自 run metrics）为：

| Dataset | Samples | Prepare latency | Prepare tokens | Prepare errors |
|---|---:|---:|---:|---:|
| LOCOMO | 10 | 8,926s（2.48h） | 9,665,772 | 0 |
| MAB-LME | 5 | 52,952s（14.71h） | 52,756,949 | 0 |

对应 metrics 为：

```text
/raid5/zhiyangli/LLM-KnowledgeArena-Results/metrics/graphrag_ms__locomo__qwen25-7b__ctx-ts-v1__20260918-embed8017.json
/raid5/zhiyangli/LLM-KnowledgeArena-Results/metrics/graphrag_ms__mab_lme__qwen25-7b__ctx-ts-v1__20260918-embed8017.json
```

## 当前状态

本文档记录将 main worktree 中的 Microsoft GraphRAG 实现迁移到当前 memory
benchmark 框架的环境、运行口径和实施计划。

当前已完成 adapter、运行脚本、实验配置和单元级 smoke 测试；最新 LOCOMO 和 MAB-LME
结果已分别使用 8011/8012 上的 Qwen2.5-7B-Instruct 完成简化评估。

当前 LOCOMO 和 MAB-LME memory benchmark profile 为：

~~~
index-method: standard
skip-community-reports: false
query-method: local
index completion max_tokens: 4096
community report completion max_tokens: 4096
answer max_tokens: 128
temperature: 0.0
sync_ms_input: false for the current migration
~~~

main 代码仍然支持 local、global、basic 和 hybrid；当前 memory benchmark 只运行
Local。当前目标实验都引用 `configs/methods/graphrag_ms.yaml`。

## 2026-09-14：最新 GraphRAG LOCOMO 简化评估（新代码，8011）

这是当前分支新 GraphRAG 代码的最新 LOCOMO 结果，使用 `standard` index、启用
community reports、官方 Local query、index/community completion 均为 4096，最终
回答仍为 128 tokens、temperature 0.0。LOCOMO 评估明确只包含 C1--C4，1540/1540
题；原始预测文件本身已经是去掉 C5 的 run。评估使用专用 `.venv-eval`，BERTScore
使用 GPU7，答案简化由 8011 上的 Qwen2.5-7B-Instruct 完成。

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=7 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 \
  PYTHONUNBUFFERED=1 PYTHON_BIN=/home/lhz/code/LLM-KnowledgeArena/.venv-eval/bin/python
/home/lhz/code/LLM-KnowledgeArena/scripts/eval_memory_predictions.sh \
  --benchmark locomo \
  --categories 1,2,3,4 \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/graphrag_ms__locomo__qwen25-7b__llm8011__local_standard__4096__noc5__venvgraphrag__20260914.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --simplify \
  --simplify-base-url http://127.0.0.1:8011/v1 \
  --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

结果为 raw EM/F1 `0.1240/0.2801`，simplified EM/F1 `0.1260/0.2771`；simplified
BERTScore F1 为 `0.3571`，semantic similarity 为 `0.6989`。对应文件：

```text
/raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/graphrag_ms__locomo__qwen25-7b__llm8011__local_standard__4096__noc5__venvgraphrag__20260914.jsonl
/raid5/zhiyangli/LLM-KnowledgeArena-Results/metrics/graphrag_ms__locomo__qwen25-7b__llm8011__local_standard__4096__noc5__venvgraphrag__20260914.json
/raid5/zhiyangli/LLM-KnowledgeArena-Results/traces/graphrag_ms__locomo__qwen25-7b__llm8011__local_standard__4096__noc5__venvgraphrag__20260914.jsonl
/raid5/zhiyangli/LLM-KnowledgeArena-Results/reports/graphrag_ms__locomo__qwen25-7b__llm8011__local_standard__4096__noc5__venvgraphrag__20260914.memory_eval.json
/raid5/zhiyangli/LLM-KnowledgeArena-Results/reports/graphrag_ms__locomo__qwen25-7b__llm8011__local_standard__4096__noc5__venvgraphrag__20260914.memory_eval.md
```

## 2026-09-14：最新 GraphRAG MAB-LME 简化评估（新代码，8012）

这是当前分支新 GraphRAG 代码的最新 MAB-LME 结果，使用 5 个 context、300 个问题，
配置为 `standard` index、启用 community reports、官方 Local query，index/community
completion 均为 4096，最终回答为 128 tokens、temperature 0.0。评估使用专用
`.venv-eval`，BERTScore 使用 GPU7，答案简化由 8012 上的 Qwen2.5-7B-Instruct 完成。

raw EM/F1 为 `0.1733/0.2472`，simplified EM/F1 为 `0.1800/0.2501`；simplified
BERTScore F1 为 `0.3723`，semantic similarity 为 `0.6635`。原始运行 300/300 条预测
均有效，ingestion error 为 0。索引中有 64/2444 个 community report 因模型返回不完整
JSON 而缺失，coverage 为 96.3%--98.2%；这属于中间 community summary 的局部失败，
不影响整次 run 完成。

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=7 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 \
  PYTHONUNBUFFERED=1 PYTHON_BIN=/home/lhz/code/LLM-KnowledgeArena/.venv-eval/bin/python
/home/lhz/code/LLM-KnowledgeArena/scripts/eval_memory_predictions.sh \
  --benchmark mab_lme \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/graphrag_ms__mab_lme__qwen25-7b__llm8012__local_standard__4096__venvgraphrag__20260914.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --simplify \
  --simplify-base-url http://127.0.0.1:8012/v1 \
  --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

对应文件：

```text
/raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/graphrag_ms__mab_lme__qwen25-7b__llm8012__local_standard__4096__venvgraphrag__20260914.jsonl
/raid5/zhiyangli/LLM-KnowledgeArena-Results/metrics/graphrag_ms__mab_lme__qwen25-7b__llm8012__local_standard__4096__venvgraphrag__20260914.json
/raid5/zhiyangli/LLM-KnowledgeArena-Results/traces/graphrag_ms__mab_lme__qwen25-7b__llm8012__local_standard__4096__venvgraphrag__20260914.jsonl
/raid5/zhiyangli/LLM-KnowledgeArena-Results/reports/graphrag_ms__mab_lme__qwen25-7b__llm8012__local_standard__4096__venvgraphrag__20260914.memory_eval.json
/raid5/zhiyangli/LLM-KnowledgeArena-Results/reports/graphrag_ms__mab_lme__qwen25-7b__llm8012__local_standard__4096__venvgraphrag__20260914.memory_eval.md
```

## 2026-09 main 行为对齐

本次对齐 main GraphRAG 中影响 index 行为的两项修改：

1. 增加 `community_report_max_tokens`，并将当前 memory benchmark 配置为 `4096`；
2. 为 community reports 使用独立的 completion model，使其生成预算不再受普通
   completion/query budget 限制。

当前 adapter 将预算分成三层：`index_max_tokens` 用于普通 index 构造，
`community_report_max_tokens` 只用于 community report completion model，
Local 最终回答使用 `answer_max_tokens` 和 `temperature`。这里的
`max_tokens` 是一次 LLM 请求允许生成的 completion token 上限，不是整个实验的
token 总预算；达到上限时模型可能在 GraphRAG 要求的结构化 JSON 完成前停止。
Hybrid 仍直接使用框架注入的 answer LLM，并沿用相同的最终回答限制。

memory benchmark 的对齐 profile 为：

```yaml
index_method: standard
skip_community_reports: false
index_max_tokens: 4096
community_report_max_tokens: 4096
query_method: local
answer_max_tokens: 128
temperature: 0.0
response_type: Single Short Answer
```

LOCOMO 和 MAB-LME 使用 sample-local index，当前只运行 Local。index 和
community report 的中间参数沿用 main 最近 standard QA runner；最终回答保持当前
memory benchmark 的 128 tokens、temperature 0。

当前 4096 是已确定的 memory benchmark 配置；默认 Local query 仍是 128，community
report 使用独立的 completion model。main 在 2026-09-10 的 standard
official QA retest workspace 中曾使用 2048，作为此前适配时的参考。对应 workspace 位于
`/raid5/zhiyangli/LLM-KnowledgeArena/workspaces/graphrag_local_retests_20260910/`。
当前 memory profile 将普通 index 和 community report 都提升为 4096，以降低 Qwen
在结构化中间输出阶段被截断的概率。

同时，main 较早的 Qwen14B 历史 QA workspace 使用的是 `extract_graph_nlp`，并且
采用 128/192 的普通 completion、跳过 community reports；那是另一套 fast/skip-report
profile，不能拿来证明 standard LLM extraction 用 512 就一定足够。当前
这套旧 profile 与当前 memory benchmark 的 standard 配置不同，因此不混用。

当前项目沿用现有 memory benchmark runner，不复制 main 的 document-QA runner。
`MicrosoftGraphRAG` 通过 main 的 `graphrag_local_query.py` 直接调用官方 Local
engine；每个 sample 的多个 QA 复用同一份 index。最终查询 prompt 使用
`prompts/graphrag_short_answer.txt`，并在 trace/manifest 中记录 prompt hash。

memory runner 会把实际的 `dataset_name` 和 model 注入 `GraphRAGConfig`，因此 workspace
不会落到配置类默认的 `memory` 目录。索引位于：

```text
{workspace_root}/{dataset_name}/{llm_model}/{run_id}/samples/{sample_id}/
  input/
  output/                 # entities/relationships/communities/*.parquet
  output/lancedb/
  cache/
  manifest.json           # index_fingerprint 和 index_complete
```

manifest 的 fingerprint 与输入文档、index 参数、LLM/embedding 配置绑定；匹配时第二次
运行直接加载已有 output，不重新执行 index。dataset 和 LLM model 共同决定 workspace
目录，切换其中任一项都会进入独立的 graph 目录。

## Reference 来源

main worktree 的主要入口：

~~~
/home/lhz/code/LLM-KnowledgeArena-main/scripts/run_graphrag_eval.py
~~~

main 的 GraphRAG 环境来自外部 conda 环境：

~~~
/raid5/zhiyangli/anaconda3/envs/graphrag
~~~

当前项目不修改该外部环境。其只读 pip freeze 已导出到：

~~~
envs/graphrag-main-freeze.txt
~~~

本项目自己的 GraphRAG venv 为：

~~~
/home/lhz/code/LLM-KnowledgeArena/.venv-graphrag
~~~

## 环境创建完整命令

以下命令是在当前项目中实际执行并验证通过的完整流程。

### 1. 进入当前项目

~~~
cd /home/lhz/code/LLM-KnowledgeArena
~~~

### 2. 查看 main 环境依赖

这条命令只读取外部环境，不修改它：

~~~
/raid5/zhiyangli/anaconda3/envs/graphrag/bin/python \
  -m pip freeze
~~~

导出的结果保存为：

~~~
envs/graphrag-main-freeze.txt
~~~

main 环境关键版本：

~~~
Python 3.11.0
graphrag 3.1.0
graphrag-cache 3.1.0
graphrag-chunking 3.1.0
graphrag-common 3.1.0
graphrag-input 3.1.0
graphrag-llm 3.1.0
graphrag-storage 3.1.0
graphrag-vectors 3.1.0
litellm 1.86.2
lancedb 0.24.3
pyarrow 22.0.0
pandas 2.3.3
numpy 2.4.6
openai 2.40.0
tiktoken 0.13.0
~~~

### 3. 创建项目自己的 Python 3.11 venv

系统默认 Python 版本过新，因此显式指定 Python 3.11。UV_CACHE_DIR 放到 /tmp
是为了避免 uv 写入不可写的用户缓存目录。

~~~
UV_CACHE_DIR=/tmp/codex-uv-cache-graphrag \
  uv venv .venv-graphrag --python 3.11
~~~

### 4. 安装 main 的冻结依赖

~~~
UV_CACHE_DIR=/tmp/codex-uv-cache-graphrag \
  uv pip install \
  --python .venv-graphrag/bin/python \
  -r envs/graphrag-main-freeze.txt
~~~

如果包源访问受限，需要在允许访问 PyPI 的环境中执行同一条命令。不要对外部
/raid5/.../envs/graphrag 执行安装、升级或降级。

### 5. 验证环境

~~~
UV_CACHE_DIR=/tmp/codex-uv-cache-graphrag \
  uv pip check --python .venv-graphrag/bin/python

.venv-graphrag/bin/python - <<'PY'
import sys
import importlib.metadata as metadata
import graphrag
import litellm
import lancedb

print("python:", sys.version.split()[0])
print("executable:", sys.executable)
print("graphrag module:", graphrag.__file__)
for name in ("graphrag", "litellm", "lancedb", "pyarrow", "pandas", "numpy", "openai"):
    print(f"{name}: {metadata.version(name)}")
PY

.venv-graphrag/bin/graphrag --help
~~~

当前验证结果为：129 个包依赖一致，GraphRAG、LiteLLM、LanceDB 可以导入，
graphrag CLI 的 index 和 query 命令可用。

## Workspace 和 index 生命周期

GraphRAG index 按 sample 隔离，不把不同 conversation 合并到一个 index。建议的
目录结构为：

~~~
/raid5/zhiyangli/LLM-KnowledgeArena-Results/graphrag-workspaces/
  {dataset}/
    {llm_model}/
      {run_id}/
      run_manifest.json
      samples/
        {safe_sample_id}/
          input/
          output/
          output/lancedb/
          cache/
          logs/
          prompts/
          settings.yaml
          manifest.json
~~~

run_memory_benchmark 每个 Sample 调用一次 prepare_sample，因此方法内部应当：

~~~
prepare_sample(sample)
  -> 根据 dataset/run_id/sample_id 定位 workspace
  -> 检查 manifest 和配置 fingerprint
  -> 已存在且匹配时复用 index
  -> 否则写 input 并运行 graphrag index

answer(query)
  -> 只使用当前 sample 的 workspace
  -> 运行 GraphRAG official local query
~~~

LOCOMO 一个 sample 下的多个 QA 复用同一个 index。MAB-LME 按其 loader 提供的 sample
生命周期复用 index，并保留 index 以支持断点恢复和结果审计。

main worktree 当前已经存在 HotpotQA/TriviaQA 的历史 workspace，但它们不直接作为
LOCOMO/MAB-LME 的 index 使用。当前分支默认使用
/raid5/zhiyangli/LLM-KnowledgeArena-Results/graphrag-workspaces 根目录，并通过 dataset、
run_id 和 sample_id 避免覆盖历史内容。

sync_ms_input 只会把 input 复制到外部 MS-GraphRAG/input，不是 GraphRAG 算法的一部分。
由于该路径是共享目录，当前 sample-local 迁移默认关闭，不调用该同步函数。

## 参数口径

GraphRAG 核心 settings 和 workflow 尽量沿用 main。LOCOMO/MAB-LME profile 使用当前
框架的最终回答参数：

~~~
answer_max_tokens -> 当前框架配置，默认 128
temperature       -> 当前框架配置，默认 0.0
~~~

index/community 参数按 main 最近 standard runner 对齐；最终回答仍使用当前 memory
benchmark 的 `answer_max_tokens=128` 和 `temperature=0.0`。

其它 GraphRAG 内部参数继续参考 main，包括：

~~~
chunk_size / chunk_overlap
extract_graph.max_gleanings
summarize_descriptions.max_length
community_reports.max_length
community_reports.max_input_length
entity_types
prune_graph
cluster_graph
LanceDB vector store
GraphRAG prompts
~~~

第一版默认使用 main 的 fast、关闭 community reports、hybrid 查询 profile。

## Trace 旁路信息

Trace 补充只用于观测和离线评估，不改变 GraphRAG 的 index、query、prompt 或 LLM
调用流程。

当前 Trace 记录 workspace、index 是否复用、index fingerprint、索引耗时、选中的
source document、graph entity/relationship id、来源分组、最终回答 token usage 以及
answer_max_tokens/temperature。这些字段都在现有 Trace 的 extra/retrieved_docs 旁路
中，不会改变方法核心流程。

## 当前实现入口

~~~
src/ragbench/methods/structure/graphrag_ms.py
configs/methods/graphrag_ms.yaml
scripts/run_graphrag_ms_memory.py
scripts/run_graphrag_ms_locomo.py
scripts/run_graphrag_ms_longmemeval.py  # MAB-LME 入口，沿用历史文件名
~~~

例如先用一个 sample、一个问题做服务连通性和索引 smoke：

~~~
.venv-graphrag/bin/python scripts/run_graphrag_ms_memory.py \
  --config configs/experiments/graphrag_ms_locomo.yaml \
  --n-samples 1 --max-questions 1
~~~

实际索引构建仍依赖 main 中相同的 LiteLLM/OpenAI chat endpoint 和 embedding
endpoint。上述命令会把索引写到配置指定的 workspace，不会调用 main 的
sync_ms_input，也不会覆盖外部共享 MS-GraphRAG workspace。最新 LOCOMO 简化评估命令
和对应结果文件见本文档的“最新 GraphRAG LOCOMO 简化评估”一节。

计划在 Trace.extra 中记录：

~~~
workspace
sample_id
index_method
query_method
skip_community_reports
index_latency_ms
query_latency_ms
text_unit_count
entity_count
relationship_count
community_count
~~~

如果能够从 text units 反查原始 turn/session 来源，再增加：

~~~
text_unit_source_id_groups
entity_source_id_groups
relationship_source_id_groups
community_source_id_groups
~~~

这些字段用于后续分别计算不同 GraphRAG 结果粒度的 retrieval recall，不参与最终
answer prompt。

## 下一步实施顺序

### 第一步：实现 workspace/index 管理器

先从 main 的 workspace 准备逻辑中抽出 adapter 内部组件，负责：

~~~
sample -> input
sample -> settings.yaml
sample -> manifest.json
sample -> sample-local workspace
workspace -> fast index
~~~

这一步先不接完整 benchmark runner，先用一个 LOCOMO sample 验证 index 能生成。

### 第二步：接入 official local query

新增 MicrosoftGraphRAG RAGMethod，保留 main 的 hybrid context 选择和 prompt，
只把最终回答接到当前框架的 answer_llm，使用 answer_max_tokens 和 temperature。

### 第三步：补 Trace 和 resume

完成：

~~~
retrieved_docs
prompt
raw_completion
token_usage
index/query/answer latency
workspace manifest
~~~

并验证 index 已存在时不会重复构建。

### 第四步：接入配置和运行脚本

新增：

~~~
configs/methods/graphrag_ms.yaml
configs/experiments/graphrag_ms_locomo.yaml
configs/experiments/graphrag_ms_mab_lme.yaml
scripts/run_graphrag_ms_locomo.py
scripts/run_graphrag_ms_longmemeval.py  # MAB-LME 入口
~~~

运行入口使用 run_memory_benchmark，不复用 main 的普通 QA runner。

### 第五步：逐级 smoke

验证顺序：

~~~
1 sample：能建 index、能回答 1 个 QA
5 samples：检查 sample 隔离和 workspace 复用
完整 LOCOMO：检查多 QA 复用同一 index
MAB-LME sample：检查 sample 隔离和失败恢复
~~~

当前 memory benchmark 使用 GraphRAG official local query；adapter 会记录查询上下文
和延迟，但 GraphRAG 官方 query API 本身不返回当前框架格式的 token usage，因此这两项
暂记为零。

## Llama 3 70B-Instruct LOCOMO（正式运行）

使用已启动的 embedding API `7999`；不在本进程加载本地 embedding 模型。

```bash
CUDA_VISIBLE_DEVICES='' PYTHONUNBUFFERED=1 .venv-graphrag/bin/python scripts/run_graphrag_ms_memory.py --config configs/experiments/graphrag_ms_locomo_llama3_70b_instruct.yaml
```

## Llama 3 70B-Instruct MAB LME（正式运行）

使用共享 embedding API `7999`；`run_graphrag_ms_longmemeval.py` 是同一通用 runner 的 MAB 入口。

```bash
CUDA_VISIBLE_DEVICES='' PYTHONUNBUFFERED=1 .venv-graphrag/bin/python scripts/run_graphrag_ms_longmemeval.py --config configs/experiments/graphrag_ms_mab_lme_llama3_70b_instruct.yaml
```
## Llama 3 70B-Instruct 结果评估

对任一 70B LOCOMO 或 MAB-LME run，填写实际的 `RID` 与 `BENCHMARK`（`locomo` 或 `mab_lme`）后运行：

```bash
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; RID=<run_id>; BENCHMARK=<locomo|mab_lme>; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' bash scripts/eval_memory_predictions.sh --benchmark "$BENCHMARK" --predictions "$R/predictions/$RID.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8009/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

### 2026-08-10：已选 70B run 的 simplified 重评估

LoCoMo（C1--C4）RID：`graphrag_ms__locomo__meta-llama-3-70b-instruct__seed42__20260801-0457`；MAB-LME RID：`graphrag_ms__mab_lme__meta-llama-3-70b-instruct__seed42__20260802-1924`。用 8009 Qwen2.5-7B-Instruct 的 `--simplify` 重新评估；仅 LoCoMo 加 `--categories 1,2,3,4`。

## 2026-08-14：Qwen2.5-14B 刷新（MAB-LME + LoCoMo）

answer LLM 为 Qwen2.5-14B-Instruct @ `8007`；独立 embedding API 为 `7996`（GPU 0）；LoCoMo 仅 C1--C4。

```bash
CUDA_VISIBLE_DEVICES=0 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 .venv-graphrag/bin/python scripts/run_graphrag_ms_longmemeval.py --config configs/experiments/graphrag_ms_mab_lme_14b.yaml
CUDA_VISIBLE_DEVICES=0 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 .venv-graphrag/bin/python scripts/run_graphrag_ms_locomo.py --config configs/experiments/graphrag_ms_locomo_14b.yaml
```

正式 RID：MAB-LME `graphrag_ms__mab_lme__qwen2.5-14b-instruct__seed42__20260814-0631`；LoCoMo `graphrag_ms__locomo__qwen2.5-14b-instruct__seed42__20260814-0655`。

```bash
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 bash scripts/eval_memory_predictions.sh --benchmark mab_lme --predictions "$R/predictions/graphrag_ms__mab_lme__qwen2.5-14b-instruct__seed42__20260814-0631.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8009/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 bash scripts/eval_memory_predictions.sh --benchmark locomo --predictions "$R/predictions/graphrag_ms__locomo__qwen2.5-14b-instruct__seed42__20260814-0655.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8009/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```
