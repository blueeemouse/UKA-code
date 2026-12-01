# 新服务器部署 Qwen3.5 + Mem0 / Mem0-G / A-MEM

本文面向另一台服务器上的 AI agent。目标是从主项目 clone 开始，固定 submodule 版本，部署 Qwen3.5-27B，并完成 Mem0、Mem0-G、A-MEM 的最小 smoke。

不要提交 `.venv*`、模型、数据集、Neo4j 数据卷或 `results/`。

## 0. 前置条件

主项目必须已经包含 submodule 指针 commit `e2beea9a`。原服务器如尚未推送：

```bash
git push origin memory-benchmarks-schema
```

需要准备：

- Linux + Python 3.11
- `uv`
- NVIDIA driver、CUDA、`nvidia-smi`
- Docker（Mem0-G 需要 Neo4j）
- 可访问 GitHub、Hugging Face 和 vLLM nightly wheel 源
- Qwen3.5-27B 模型目录
- all-MiniLM-L6-v2 embedding 模型目录
- 本文后面的 benchmark 数据文件

## 1. 设置机器变量

把尖括号替换成新服务器的真实值。`REPO_URL` 使用主项目仓库 URL；不要填 submodule URL。

```bash
export REPO_URL='<主项目 Git URL>'
export BRANCH='memory-benchmarks-schema'
export WORKDIR="$HOME/code/LLM-KnowledgeArena"
export MODEL_DIR='/absolute/path/to/Qwen3.5-27B'
export EMBED_MODEL_DIR='/absolute/path/to/all-MiniLM-L6-v2'
export BENCH_ROOT='/absolute/path/to/benchmark'
export RESULTS_DIR='/absolute/path/to/LLM-KnowledgeArena-Results'
export NEO4J_ROOT='/absolute/path/to/neo4j/mem0g-hotpotqa'
export GPU_IDS='0,1,2,3'
export VLLM_PORT='8013'

mkdir -p "$(dirname "$WORKDIR")" "$RESULTS_DIR" "$NEO4J_ROOT"/{data,logs,plugins}
test -d "$MODEL_DIR"
test -d "$EMBED_MODEL_DIR"
nvidia-smi
docker version
```

## 2. Clone主项目和 submodule

```bash
git clone --branch "$BRANCH" --recurse-submodules "$REPO_URL" "$WORKDIR"
cd "$WORKDIR"

git submodule sync --recursive
git submodule update --init --recursive

git log -1 --oneline
git submodule status
```

必须确认以下 SHA；如果不一致，停止并报告，不要自行切换到其他版本：

```text
third_party/mem0    7626be0deb0533442014045890826bba540ae8b7
third_party/mem0-g  83634b2cf432a237d06166579a6bcd2e1d229484
third_party/a-mem   0c8039f28fdcc08189a23c07a3437d9d2482f9c2
```

检查命令：

```bash
git -C third_party/mem0 rev-parse HEAD
git -C third_party/mem0-g rev-parse HEAD
git -C third_party/a-mem rev-parse HEAD
```

Mem0 和 Mem0-G 都来自 `https://github.com/blueeemouse/mem0.git` 的不同分支/提交；A-MEM 使用上游 `https://github.com/WujiangXu/AgenticMemory` 的固定提交，不需要另建 fork。

## 3. Qwen3.5 专用 vLLM 环境

旧的 `.venv-local-llm` 保留给 Qwen2.5；Qwen3.5 使用独立的 nightly 环境。

```bash
cd "$WORKDIR"
uv venv .venv-qwen35-vllm --python 3.11

UV_HTTP_TIMEOUT=600 uv pip install \
  --python .venv-qwen35-vllm/bin/python \
  -U vllm \
  --torch-backend=auto \
  --extra-index-url https://wheels.vllm.ai/nightly

.venv-qwen35-vllm/bin/python -c '
import torch, vllm
print("torch:", torch.__version__)
print("cuda:", torch.version.cuda)
print("vllm:", vllm.__version__)
assert torch.cuda.is_available()
'
```

当前参考环境记录在：

- `envs/qwen35-vllm-nightly.txt`
- `docs/qwen35-vllm-repro.md`

参考构建为 `vllm==0.30.1rc1.dev144+g5ff3bbfb0`。如果 nightly 源已不再提供该构建，不要随意换版本；应使用 wheel cache，或按 `docs/qwen35-vllm-repro.md` 从对应 vLLM commit 重建。

## 4. Mem0、Mem0-G、A-MEM 独立环境

Mem0 和 Mem0-G 都导出 Python 包 `mem0`，必须使用不同 venv。

```bash
cd "$WORKDIR"

# Mem0
uv venv .venv-mem0 --python 3.11
uv pip install --python .venv-mem0/bin/python \
  -e third_party/mem0 -e .
uv pip install --python .venv-mem0/bin/python \
  --no-deps pyarrow==22.0.0

# Mem0-G
uv venv .venv-mem0_g --python 3.11
uv pip install --python .venv-mem0_g/bin/python \
  -e third_party/mem0-g -e .
uv pip install --python .venv-mem0_g/bin/python \
  --no-deps pyarrow==22.0.0
uv pip install --python .venv-mem0_g/bin/python \
  "neo4j==5.28.1" "langchain-neo4j>=0.4.0"

# A-MEM
uv venv .venv-amem --python 3.11
uv pip install --python .venv-amem/bin/python \
  -e third_party/a-mem -e .

.venv-mem0/bin/python -c 'import mem0; print(mem0.__file__)'
.venv-mem0_g/bin/python -c 'import mem0; print(mem0.__file__)'
.venv-amem/bin/python -c 'import sys; print(sys.executable)'
```

## 5. 数据集获取与版本固定

正式复现优先从已有服务器同步“当前实际使用的文件”，不要直接换用同名但可能 schema、行顺序或 split 不同的版本。仓库没有可用的 `scripts/prepare_data/download_all.sh`，不要执行这个过时入口。

### 5.1 从原服务器镜像并生成 SHA256 manifest

在原服务器执行：

```bash
mkdir -p /tmp/knowledgearena-dataset-manifest

sha256sum \
  /raid5/zhiyangli/benchmark/HotpotQA/distractor/validation-00000-of-00001.parquet \
  /raid5/zhiyangli/benchmark/trivia_qa/rc/validation-00000-of-00004.parquet \
  /raid5/zhiyangli/benchmark/2WikiMultihopQA/dev.parquet \
  /raid5/zhiyangli/benchmark/locomo/data/locomo10.json \
  /raid5/zhiyangli/benchmark/LongMemEval/data/longmemeval_s_cleaned.json \
  /raid5/zhiyangli/benchmark/MemoryAgentBench/data/longmemeval_s.jsonl \
  > /tmp/knowledgearena-dataset-manifest/files.sha256

(
  cd /raid5/zhiyangli/benchmark/GraphRAG-Bench
  find Datasets -type f -print0 | sort -z | xargs -0 sha256sum \
    > /tmp/knowledgearena-dataset-manifest/graphrag-bench.sha256
)
```

在新服务器执行。先设置：

```bash
export SOURCE_HOST='<原服务器 SSH host>'
export SOURCE_BENCH_ROOT='/raid5/zhiyangli/benchmark'
mkdir -p "$BENCH_ROOT" "$BENCH_ROOT/manifests"
```

同步：

```bash
rsync -a --info=progress2 "$SOURCE_HOST:$SOURCE_BENCH_ROOT/HotpotQA/" "$BENCH_ROOT/HotpotQA/"
rsync -a --info=progress2 "$SOURCE_HOST:$SOURCE_BENCH_ROOT/trivia_qa/" "$BENCH_ROOT/trivia_qa/"
rsync -a --info=progress2 "$SOURCE_HOST:$SOURCE_BENCH_ROOT/2WikiMultihopQA/" "$BENCH_ROOT/2WikiMultihopQA/"
rsync -a --info=progress2 "$SOURCE_HOST:$SOURCE_BENCH_ROOT/locomo/" "$BENCH_ROOT/locomo/"
rsync -a --info=progress2 "$SOURCE_HOST:$SOURCE_BENCH_ROOT/LongMemEval/" "$BENCH_ROOT/LongMemEval/"
rsync -a --info=progress2 "$SOURCE_HOST:$SOURCE_BENCH_ROOT/MemoryAgentBench/" "$BENCH_ROOT/MemoryAgentBench/"
rsync -a --info=progress2 "$SOURCE_HOST:$SOURCE_BENCH_ROOT/GraphRAG-Bench/" "$BENCH_ROOT/GraphRAG-Bench/"
rsync -a "$SOURCE_HOST:/tmp/knowledgearena-dataset-manifest/" "$BENCH_ROOT/manifests/"
```

校验：

```bash
sed "s|$SOURCE_BENCH_ROOT|$BENCH_ROOT|g" \
  "$BENCH_ROOT/manifests/files.sha256" \
  > "$BENCH_ROOT/manifests/files.local.sha256"

sha256sum -c "$BENCH_ROOT/manifests/files.local.sha256"

(
  cd "$BENCH_ROOT/GraphRAG-Bench"
  sha256sum -c "$BENCH_ROOT/manifests/graphrag-bench.sha256"
)
```

任一 SHA256 不一致都应停止，不要继续跑正式实验。

### 5.2 数据集 protocol

| 数据集 | 项目使用的文件 | 固定 protocol |
|---|---|---|
| HotpotQA | `HotpotQA/distractor/validation-00000-of-00001.parquet` | distractor validation，按文件顺序前 1000 条，每题 question-local 10 paragraphs |
| TriviaQA | `trivia_qa/rc/validation-00000-of-00004.parquet` | RC validation，前 1000 条，每题最多前 10 个 search-result descriptions，空 description 跳过 |
| 2WikiMultihopQA | `2WikiMultihopQA/dev.parquet` | dev split 前 1000 条；不要使用 test split |
| GraphRAG-Bench | `GraphRAG-Bench/Datasets/{Corpus,Questions}/...` | medical / novel 各自 shared corpus，前 1000 条问题，chunk 1800 / overlap 200 |
| LOCOMO | `locomo/data/locomo10.json` | 完整 LOCOMO-10，10 个 conversation-level samples |
| LongMemEval | `LongMemEval/data/longmemeval_s_cleaned.json` | cleaned LongMemEval-S JSON，全量或显式 `n_samples` |
| MemoryAgentBench | `MemoryAgentBench/data/longmemeval_s.jsonl` | MAB LongMemEval-S JSONL；不能用官方 LongMemEval JSON 替换 |

可参考的公开来源：

- [HotpotQA 官方页面](https://hotpotqa.github.io/)，以及 Hugging Face 的 distractor validation parquet。
- [2WikiMultihopQA 官方仓库](https://github.com/Alab-NII/2wikimultihop)。
- [GraphRAG-Bench 官方仓库](https://github.com/jeremycp3/GraphRAG-Bench)。
- [LOCOMO 官方仓库](https://github.com/snap-research/locomo)。
- [LongMemEval 官方仓库](https://github.com/xiaowu0162/LongMemEval)。

如果使用公开来源重新下载，必须将它们视为“新数据版本”，重新生成 manifest、检查 schema，并且不要直接与原服务器正式结果混合比较。

### 5.3 本机 dataset config，不修改正式配置

```bash
cd "$WORKDIR"
printf '%s\n' 'configs/local/' >> .git/info/exclude
mkdir -p configs/local/datasets configs/local/experiments

for name in hotpotqa triviaqa twowikimultihopqa \
  graphrag_bench_medical graphrag_bench_novel locomo longmemeval mab_lme; do
  sed "s|/raid5/zhiyangli/benchmark|$BENCH_ROOT|g" \
    "configs/datasets/$name.yaml" \
    > "configs/local/datasets/$name.yaml"
done

sed 's|configs/datasets/hotpotqa.yaml|configs/local/datasets/hotpotqa.yaml|' \
  configs/experiments/mem0_docqa_hotpotqa_qwen35_27b.yaml \
  > configs/local/experiments/mem0_docqa_hotpotqa_qwen35_27b.yaml

sed 's|configs/datasets/hotpotqa.yaml|configs/local/datasets/hotpotqa.yaml|' \
  configs/experiments/mem0_g_docqa_neo4j_hotpotqa.yaml \
  > configs/local/experiments/mem0_g_docqa_neo4j_hotpotqa.yaml
```

### 5.4 数据 loader 校验

```bash
.venv-mem0/bin/python -c "
from ragbench.data.loaders.hotpotqa import load_hotpotqa
x=load_hotpotqa('$BENCH_ROOT/HotpotQA/distractor/validation-00000-of-00001.parquet', n_samples=1000)
assert len(x)==1000 and all(s.context_docs for s in x)
print('HotpotQA OK', len(x), x[0].qid)
"

.venv-mem0/bin/python -c "
from ragbench.data.loaders.triviaqa import load_triviaqa
x=load_triviaqa('$BENCH_ROOT/trivia_qa/rc/validation-00000-of-00004.parquet', n_samples=1000, max_search_results=10)
assert len(x)==1000
print('TriviaQA OK', len(x), x[0].qid)
"

.venv-mem0/bin/python -c "
from ragbench.data.loaders.twowiki import load_twowiki
x=load_twowiki('$BENCH_ROOT/2WikiMultihopQA/dev.parquet', n_samples=1000)
assert len(x)==1000 and all(s.answers and s.answers[0] for s in x)
print('2Wiki OK', len(x), x[0].qid)
"

.venv-mem0/bin/python -c "
from ragbench.data.loaders.graphrag_bench import load_graphrag_bench
x=load_graphrag_bench('$BENCH_ROOT/GraphRAG-Bench', subset='medical', n_samples=1000)
assert len(x)==1000 and x[0].context_docs
print('GraphRAG medical OK', len(x), len(x[0].context_docs))
"

.venv-mem0/bin/python -c "
from ragbench.data.loaders.locomo import load_locomo
x=load_locomo('$BENCH_ROOT/locomo/data/locomo10.json')
assert len(x)==10
print('LOCOMO OK', len(x), x[0].sample_id)
"

.venv-mem0/bin/python -c "
from ragbench.data.loaders.longmemeval import load_longmemeval
x=load_longmemeval('$BENCH_ROOT/LongMemEval/data/longmemeval_s_cleaned.json')
assert x
print('LongMemEval OK', len(x), x[0].sample_id)
"

.venv-mem0/bin/python -c "
from ragbench.data.loaders.memoryagentbench_longmemeval_s import load_memoryagentbench_longmemeval_s
x=load_memoryagentbench_longmemeval_s('$BENCH_ROOT/MemoryAgentBench/data/longmemeval_s.jsonl')
assert x and x[0].qa_items
print('MAB-LME OK', len(x), x[0].sample_id)
"
```

## 6. 启动 Qwen3.5 vLLM

仓库中的启动脚本写死了原服务器路径，不要直接使用；用下面命令替换路径。

```bash
cd "$WORKDIR"
export CUDA_HOME="$WORKDIR/.venv-qwen35-vllm/lib/python3.11/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib:${LD_LIBRARY_PATH:-}"

CUDA_VISIBLE_DEVICES="$GPU_IDS" \
  "$WORKDIR/.venv-qwen35-vllm/bin/python" \
  -m vllm.entrypoints.openai.api_server \
  --model "$MODEL_DIR" \
  --served-model-name qwen35-27b \
  --tensor-parallel-size 4 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.90 \
  --reasoning-parser qwen3 \
  --language-model-only \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --host 127.0.0.1 \
  --port "$VLLM_PORT"
```

另一个 shell 检查：

```bash
curl -fsS "http://127.0.0.1:${VLLM_PORT}/v1/models"
curl -fsS "http://127.0.0.1:${VLLM_PORT}/health"
```

## 7. 启动 Mem0-G 独占 Neo4j

不要与 Zep、Letta 或其他 Mem0-G 实验共用数据卷。

```bash
docker rm -f neo4j-mem0g-hotpotqa 2>/dev/null || true

docker run -d \
  --name neo4j-mem0g-hotpotqa \
  -p 7698:7687 \
  -p 7486:7474 \
  -e NEO4J_AUTH=neo4j/neo4jneo4j \
  -e 'NEO4J_PLUGINS=["apoc"]' \
  -v "$NEO4J_ROOT/data:/data" \
  -v "$NEO4J_ROOT/logs:/logs" \
  -v "$NEO4J_ROOT/plugins:/plugins" \
  neo4j:5

until curl -fsS -u neo4j:neo4jneo4j \
  http://127.0.0.1:7486 >/dev/null; do
  sleep 3
done
```

## 8. Mem0 Qwen3.5 smoke

```bash
cd "$WORKDIR"

.venv-mem0/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/local/experiments/mem0_docqa_hotpotqa_qwen35_27b.yaml \
  --n-samples 2 \
  --output-dir "$RESULTS_DIR" \
  --llm-base-url "http://127.0.0.1:${VLLM_PORT}/v1" \
  --memory-llm-base-url "http://127.0.0.1:${VLLM_PORT}/v1" \
  --llm-model qwen35-27b \
  --memory-llm-model qwen35-27b \
  --ingest-tokenizer-model "$MODEL_DIR" \
  --disable-thinking \
  --run-id mem0_qwen35_smoke
```

## 9. Mem0-G Qwen3.5 smoke

```bash
.venv-mem0_g/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/local/experiments/mem0_g_docqa_neo4j_hotpotqa.yaml \
  --n-samples 2 \
  --output-dir "$RESULTS_DIR" \
  --llm-base-url "http://127.0.0.1:${VLLM_PORT}/v1" \
  --memory-llm-base-url "http://127.0.0.1:${VLLM_PORT}/v1" \
  --llm-model qwen35-27b \
  --memory-llm-model qwen35-27b \
  --ingest-tokenizer-model "$MODEL_DIR" \
  --disable-thinking \
  --run-id mem0g_qwen35_smoke
```

## 10. A-MEM smoke

A-MEM 使用 conversation-memory 数据集，不使用 HotpotQA 的 Document-QA runner。先确认本机已有 LOCOMO 数据，然后使用仓库中对应的 Qwen3.5 experiment；如果该 experiment 的 dataset path 仍是旧机器路径，按第 5.3 节复制到 `configs/local/` 并替换路径。

```bash
.venv-amem/bin/python -u scripts/run_amem_locomo.py \
  --config configs/experiments/amem_locomo.yaml \
  --n-samples 1 \
  --output-dir "$RESULTS_DIR" \
  --llm-base-url "http://127.0.0.1:${VLLM_PORT}/v1" \
  --memory-llm-base-url "http://127.0.0.1:${VLLM_PORT}/v1" \
  --llm-model qwen35-27b \
  --memory-llm-model qwen35-27b \
  --disable-thinking
```

如果 `amem_locomo.yaml` 没有 Qwen3.5 override，先复制为 `configs/local/experiments/amem_locomo_qwen35_local.yaml`，然后把 answer/memory LLM model、base URL、dataset path 和 output_dir 改为本机值；不要修改 tracked baseline config。

## 11. 成功标准

- `curl /v1/models` 和 `/health` 成功。
- 所有数据 loader 校验通过。
- Mem0 与 Mem0-G smoke 命令退出码为 0。
- Mem0-G 没有 `connection refused`、`tool parser unavailable` 或 `KeyError: entity_type`。
- `$RESULTS_DIR/metrics/` 和 `$RESULTS_DIR/metadata/` 中出现对应 run ID。
- `git status --short` 不显示需要提交的环境、模型、数据集、Neo4j 数据或结果文件。
