# LLM-KnowledgeArena 🏟️

> **LLM-KnowledgeArena** is a systematic, multi-dimensional evaluation framework designed to benchmark **External Knowledge Storage Substrates** for Large Language Models (LLMs).

Moving beyond simple retrieval accuracy, this "Arena" lets different knowledge storage paradigms compete and cooperate under a **Unified Design Space**. Inspired by advanced RAG taxonomies, we decouple and evaluate three core categories of **Knowledge Substrates** across the entire system lifecycle:

* 📂 **Flat Corpus (Unstructured Space)**: Dense & Sparse Vector Stores (e.g., Milvus, Chroma, BM25) — *The Classic Contenders.*
* 🕸️ **Structured Corpus (Graph/DB Space)**: Topological, Hierarchical, and Relational Systems (e.g., Neo4j, GraphRAG, RAPTOR) — *The Structure-Enhanced Challengers.*
* 🧠 **Persistent Memory (Stateful Space)**: Dynamic, Agentic, and Continuous Memory Systems (e.g., MemGPT, HippoRAG, Mem0) — *The Evolving Veterans.*
---

## 一、顶层目录结构（一图速览）

```
rag-survey/
├── README.md                       # 项目入口 + Quick Start
├── pyproject.toml                  # 统一依赖（uv / poetry 管理）
├── Makefile                        # 一键命令（setup / eval / report / clean）
├── .env.example                    # API keys 模板（OpenAI / Anthropic / Tavily / Serper）
├── .gitignore                      # 忽略 data/ results/ *.ckpt envs/ 等
├── .pre-commit-config.yaml         # ruff + mypy
│
├── docs/                           # 文档与笔记
│   ├── RAG_Survey_and_Evaluation_Design.md   # 调研文档（已有）
│   ├── Reproduction_Project_Layout.md        # 本文档
│   ├── method_notes/                         # 每个方法一篇复现笔记
│   │   ├── self_rag.md
│   │   ├── lightrag.md
│   │   ├── hipporag.md
│   │   └── ...
│   ├── benchmark_notes/                      # 每个数据集的预处理细节
│   │   ├── hotpotqa.md
│   │   ├── musique.md
│   │   └── locomo.md
│   └── ADR/                                  # Architecture Decision Records
│       ├── 0001-method-interface.md
│       └── 0002-config-schema.md
│
├── configs/                        # ★ 实验定义全在这里（YAML）
│   ├── datasets/                   # 每个 benchmark 一个 yaml
│   ├── methods/                    # 每个 method 一个 yaml
│   ├── models/                     # LLM / Embedding / Reranker 配置
│   ├── retrievers/                 # BM25 / Dense / Hybrid / Web 配置
│   ├── corpus/                     # 检索语料配置（Wikipedia / UltraDomain）
│   └── experiments/                # 完整实验拼装（method × dataset × model）
│
├── src/ragbench/                   # 主代码包（pip install -e .）
│   ├── __init__.py
│   ├── core/                       # 抽象接口与数据类
│   │   ├── method.py               # RAGMethod 基类（所有方法插件化的核心）
│   │   ├── retriever.py            # Retriever 基类
│   │   ├── generator.py
│   │   ├── memory.py
│   │   ├── trace.py                # 执行 trace 数据结构
│   │   └── types.py                # Query / Document / Answer / Step 等
│   ├── data/
│   │   ├── loaders/                # 每个 benchmark 一个 loader（返回统一 Sample 格式）
│   │   │   ├── nq.py
│   │   │   ├── hotpotqa.py
│   │   │   ├── musique.py
│   │   │   ├── locomo.py
│   │   │   └── ultradomain.py
│   │   ├── corpus/                 # 大型检索语料管理
│   │   ├── schema.py               # 统一 Sample / Corpus 模型
│   │   └── splits.py
│   ├── retrievers/                 # 共享检索器
│   │   ├── bm25.py
│   │   ├── dense_faiss.py
│   │   ├── dense_chroma.py
│   │   ├── hybrid.py
│   │   ├── reranker.py             # bge-reranker, cohere-rerank
│   │   └── web_search.py           # Tavily / Serper / DuckDuckGo
│   ├── llm/                        # LLM 客户端封装（带缓存与重试）
│   │   ├── base.py
│   │   ├── openai_client.py
│   │   ├── anthropic_client.py
│   │   ├── deepseek_client.py
│   │   ├── local_vllm.py           # 本地 vLLM/Ollama
│   │   └── cache.py                # SQLite/diskcache 响应缓存
│   ├── methods/                    # ★ 23 个方法实现，按调研文档分类
│   │   ├── classic/
│   │   │   ├── naive_rag.py
│   │   │   └── modular_rag.py
│   │   ├── process/                # 过程/控制流增强
│   │   │   ├── rewrite_retrieve_read.py
│   │   │   ├── self_rag.py
│   │   │   ├── crag.py
│   │   │   ├── adaptive_rag.py
│   │   │   ├── flare.py
│   │   │   ├── rag_fusion.py
│   │   │   └── recomp.py
│   │   ├── structure/              # 结构/知识载体增强
│   │   │   ├── raptor.py
│   │   │   ├── graphrag_ms.py      # wrap third_party/graphrag
│   │   │   ├── lightrag.py         # wrap third_party/lightrag
│   │   │   ├── pathrag.py
│   │   │   └── kg_rag_tog.py
│   │   ├── memory/                 # 持久化记忆
│   │   │   ├── memgpt_letta.py
│   │   │   ├── mem0.py
│   │   │   ├── zep.py
│   │   │   ├── hipporag.py
│   │   │   └── memorybank.py
│   │   └── agentic/                # Agentic Search
│   │       ├── agentic_rag.py
│   │       ├── memr3.py
│   │       ├── search_r1.py
│   │       └── react.py
│   ├── metrics/                    # 评测指标
│   │   ├── em_f1.py                # SQuAD-style EM / F1
│   │   ├── retrieval.py            # Recall@k / MRR / NDCG
│   │   ├── llm_judge.py            # LLM-as-Judge（RAGAS / GPT-4 评分）
│   │   ├── ultradomain.py          # Comprehensiveness/Diversity/Empowerment 5 维
│   │   ├── locomo.py               # LOCOMO J-score
│   │   ├── longmemeval.py
│   │   └── cost.py                 # token / latency / $$ 统计
│   ├── pipelines/                  # 高层运行管线
│   │   ├── run_method.py           # 跑一个 method × dataset
│   │   ├── run_eval.py             # 仅 score 一份 predictions
│   │   ├── batch_runner.py         # 方法 × 数据集矩阵
│   │   └── registry.py             # 方法/数据集注册表
│   ├── cli.py                      # 命令行入口（typer / click）
│   └── utils/
│       ├── io.py
│       ├── logging.py              # rich + loguru
│       ├── seed.py
│       ├── timing.py
│       └── hashing.py              # 实验 run_id 生成
│
├── scripts/                        # 一键自动化脚本
│   ├── prepare_data/
│   │   ├── download_nq.sh
│   │   ├── download_hotpotqa.sh
│   │   ├── download_musique.sh
│   │   ├── download_locomo.sh
│   │   └── download_wikipedia_corpus.sh
│   ├── build_index/
│   │   ├── build_bm25.py
│   │   ├── build_dense.py          # 批量构 FAISS
│   │   ├── build_graph.py          # GraphRAG / LightRAG / HippoRAG
│   │   └── build_raptor_tree.py
│   ├── run_single.sh               # 跑单个实验
│   ├── run_matrix.sh               # 跑 method × dataset 矩阵
│   ├── aggregate_results.py        # 汇总成 CSV + Markdown 表
│   └── render_report.py            # 一键出最终对比报告
│
├── data/                           # 数据（.gitignore）
│   ├── raw/                        # 原始下载
│   │   ├── nq/
│   │   ├── hotpotqa/
│   │   └── ...
│   ├── processed/                  # 清洗后的统一 jsonl 格式
│   │   ├── nq.jsonl
│   │   └── ...
│   ├── corpus/                     # 检索语料
│   │   ├── wikipedia_2018/
│   │   └── ultradomain/
│   └── indices/                    # 预构建索引
│       ├── bm25/
│       ├── faiss/
│       ├── graphrag/
│       └── lightrag/
│
├── results/                        # 实验结果（.gitignore 大文件，metrics 可留）
│   ├── predictions/                # 每实验一个 jsonl
│   │   └── {run_id}.jsonl
│   ├── metrics/                    # 每实验一个 json（可入库）
│   │   └── {run_id}.json
│   ├── traces/                     # 详细 trace（检索文档/推理步骤）
│   │   └── {run_id}.jsonl
│   ├── logs/                       # 每实验一个 log
│   │   └── {run_id}.log
│   ├── runs.db                     # SQLite 索引（汇总查询用）
│   └── reports/                    # 汇总报告
│       ├── matrix_2026-05-21.csv
│       └── matrix_2026-05-21.md
│
├── notebooks/                      # 探索分析
│   ├── 01_data_inspection.ipynb
│   ├── 02_method_comparison.ipynb
│   ├── 03_error_analysis.ipynb
│   └── 04_cost_latency_tradeoff.ipynb
│
├── tests/
│   ├── unit/
│   │   ├── test_methods/
│   │   ├── test_data_loaders/
│   │   └── test_metrics/
│   ├── integration/                # 端到端 smoke test（用 5 条样本）
│   │   ├── test_naive_rag_nq.py
│   │   └── test_lightrag_musique.py
│   └── fixtures/                   # 迷你测试数据
│
├── third_party/                    # ★ 用 git submodule 锁定原仓库 commit
│   ├── self-rag/                   # submodule: AkariAsai/self-rag
│   ├── graphrag/                   # submodule: microsoft/graphrag
│   ├── lightrag/                   # submodule: HKUDS/LightRAG
│   ├── hipporag/                   # submodule: OSU-NLP-Group/HippoRAG
│   ├── raptor/
│   ├── pathrag/
│   ├── tog/
│   ├── flare/
│   ├── recomp/
│   ├── adaptive-rag/
│   ├── crag/
│   ├── search-r1/
│   ├── react/
│   └── memorybank/
│
└── envs/                           # 多 conda env（应对依赖冲突）
    ├── base.yml                    # 默认环境（覆盖 80% 方法）
    ├── search-r1.yml               # veRL + PyTorch 2.5 + flash-attn
    ├── graphrag.yml                # 微软 GraphRAG + Datashaper
    └── letta.yml                   # MemGPT/Letta + Postgres 客户端
```

---

## 二、核心设计决策（为什么这样组织）

### 2.1 `configs/` 与 `src/` 分离
**做什么**：实验由 YAML 文件定义，Python 代码只负责"读 yaml → 执行"。
**为什么**：调一次模型不用改代码；新方法接入只写一个 yaml + 一个 method 类。

示例：`configs/experiments/lightrag_musique_qwen3.yaml`
```yaml
name: lightrag-musique-qwen3-32b
method:
  ref: configs/methods/lightrag.yaml
  overrides:
    query_mode: hybrid
dataset:
  ref: configs/datasets/musique.yaml
  split: dev
  n_samples: 500          # 调试时只跑 500 条
llm:
  ref: configs/models/qwen3-32b-vllm.yaml
embedder:
  ref: configs/models/bge-m3.yaml
retriever:
  top_k: 10
metrics: [em, f1, recall@5, cost]
seed: 42
output_dir: results/
```

### 2.2 `methods/` 目录直接对应调研文档的 4 类设计空间
**做什么**：`classic / process / structure / memory / agentic` 子目录与文档章节一一对应。
**为什么**：方便论文写作时按类对比；后续加新方法（如 ToG-3）能立即归位。

### 2.3 `third_party/` 用 git submodule 而非 pip
**做什么**：23 个方法的原仓库以 submodule 形式锁在 `third_party/`。
**为什么**：
- GraphRAG / LightRAG / HippoRAG / Self-RAG 的代码与论文实验细节耦合紧，pip 包未必同步；
- submodule 可锁定 commit，确保半年后仍能复现；
- 想升级时 `git submodule update --remote --merge` 即可，且能 diff 出上游变化。

### 2.4 `results/` 三件套：predictions / metrics / traces 分离
**做什么**：每次 run 产出 4 个文件，名字都是 `{run_id}.*`。
**为什么**：
- `predictions.jsonl` 是模型原始输出，需要长期保留；
- `metrics.json` 极小，可以入 SQLite 做 dashboard；
- `traces.jsonl` 含检索文档/思维链/工具调用，用于错误分析；
- `logs/` 是 stderr+rich log，调试时翻它。
- 三者分离可以**只重跑 metrics 而不重跑模型**（省钱），也可以**只看 trace 不污染主表**。

### 2.5 `run_id` 命名规则
```
{method}__{dataset}__{model_short}__seed{N}__{YYYYMMDD-HHMM}__{git_sha[:7]}
```
例：`lightrag-hybrid__musique-dev__qwen3-32b__seed42__20260521-1430__a7c9f2b`

好处：grep 一行就知道是什么实验；不同 git 状态产出物绝不混淆。

### 2.6 `envs/` 多 conda 环境隔离
**做什么**：默认 `base.yml` 装 ~80% 方法的依赖；`search-r1.yml`、`graphrag.yml`、`letta.yml` 各自隔离。
**为什么**：
- Search-R1 需要 veRL + 特定 PyTorch / flash-attn，与 LightRAG/HippoRAG 的 transformers 版本冲突；
- Microsoft GraphRAG 锁定了 datashaper、azure-* 等版本；
- Letta 需要 Postgres 客户端与 sqlalchemy 旧版。
不要把所有依赖塞一个环境，否则两周后必崩。

---

## 三、关键代码契约：`RAGMethod` 接口（所有方法插件化的核心）

```python
# src/ragbench/core/method.py
from abc import ABC, abstractmethod
from .types import Query, Answer, Trace

class RAGMethod(ABC):
    name: str
    requires_corpus_index: bool = True      # 是否需要先建索引
    requires_training: bool = False          # 是否需要训练（Self-RAG/Search-R1）
    supports_streaming: bool = False

    @abstractmethod
    def build_index(self, corpus_path: str, index_dir: str) -> None:
        """一次性索引构建，结果落盘 index_dir。"""

    @abstractmethod
    def load_index(self, index_dir: str) -> None: ...

    @abstractmethod
    def answer(self, query: Query) -> tuple[Answer, Trace]:
        """单条查询。Trace 中必须包含：
        - retrieved_docs（含 doc_id, score）
        - reasoning_steps（如有）
        - tool_calls（如有）
        - token_usage / latency_ms
        """

    def batch_answer(self, queries: list[Query]) -> list[tuple[Answer, Trace]]:
        return [self.answer(q) for q in queries]   # 默认串行，可被覆写
```

**所有 23 个方法都实现这一个接口**。Pipeline 完全不需要知道方法内部细节：
```python
method = registry.load("lightrag")
method.load_index("data/indices/lightrag/musique/")
for q in queries:
    ans, trace = method.answer(q)
    save_prediction(run_id, q, ans, trace)
```

---

## 四、统一数据 Schema（让 9 个数据集长一个样）

每个 benchmark 经 loader 后产出统一的 `Sample`：

```python
# src/ragbench/data/schema.py
from pydantic import BaseModel

class Sample(BaseModel):
    qid: str
    question: str
    answers: list[str]            # 允许多个 ground truth
    supporting_doc_ids: list[str] = []   # 多跳数据集才有
    metadata: dict = {}           # hop_count / question_type / session_id 等
    # Memory/对话类数据集额外字段：
    conversation_history: list[dict] | None = None
    session_id: str | None = None
```

数据集 → 统一 jsonl 后存到 `data/processed/{name}.jsonl`，每行一个 Sample。
**好处**：方法实现里不用判断数据集类型；新数据集接入只写一个 loader。

---

## 五、自动化脚本入口

### 5.1 Makefile（一键命令）
```makefile
.PHONY: setup data index test run-single matrix report clean

setup:
	uv venv && uv pip install -e ".[dev]"
	git submodule update --init --recursive
	cp -n .env.example .env

data:
	bash scripts/prepare_data/download_all.sh

index:
	python scripts/build_index/build_bm25.py --corpus wikipedia_2018
	python scripts/build_index/build_dense.py --corpus wikipedia_2018 --embedder bge-m3

test:
	pytest tests/unit -q
	pytest tests/integration -q -m "not slow"

run-single:
	python -m ragbench.cli run --config $(CONFIG)

# 跑全矩阵：methods × baseline 数据集
matrix:
	bash scripts/run_matrix.sh configs/experiments/baseline_grid.yaml

report:
	python scripts/aggregate_results.py --since 2026-05-01
	python scripts/render_report.py
```

### 5.2 CLI 入口示例
```bash
# 单实验
python -m ragbench.cli run --config configs/experiments/self_rag_popqa.yaml

# 仅评分（不重跑）
python -m ragbench.cli score --run-id self-rag__popqa__llama2-13b__seed42__...

# 批量
python -m ragbench.cli matrix \
    --methods naive_rag,self_rag,adaptive_rag,lightrag \
    --datasets nq,hotpotqa,musique \
    --models qwen3-32b,gpt-4o-mini \
    --seeds 42,123,2024 \
    --parallel 4

# 实时看进度
python -m ragbench.cli runs list --status running
```

### 5.3 矩阵脚本（`scripts/run_matrix.sh`）
对 `methods × datasets` 笛卡儿积逐个生成 run，配合 GNU parallel 或本地任务队列：
```bash
#!/usr/bin/env bash
set -euo pipefail
EXP_FILE=$1     # YAML 含 methods / datasets / models / seeds 列表
python -m ragbench.cli matrix --config "$EXP_FILE" --dry-run \
  | parallel -j 4 --bar --joblog results/matrix.joblog
```

---

## 六、数据与索引的预处理流程（推荐执行顺序）

```
Step 0  下载 raw → data/raw/
Step 1  统一 jsonl → data/processed/
Step 2  构 corpus 索引：
          - 维基 dump → BM25 + FAISS（NQ/TriviaQA/HotpotQA/2Wiki/MuSiQue 共用）
          - UltraDomain → 4 域文档库
          - LOCOMO 对话语料 → 不需要 corpus，但 Memory 方法需写入 memory store
Step 3  方法特殊索引：
          - RAPTOR: 摘要树
          - GraphRAG/LightRAG/HippoRAG/PathRAG: 实体图 + 嵌入
          - ToG: 接 Wikidata SPARQL / Freebase dump
Step 4  方法训练（只对 Self-RAG / Search-R1 / RECOMP 等需要训练的）
Step 5  推理 → results/predictions/
Step 6  评分 → results/metrics/
Step 7  汇总 → results/reports/
```

**每一步都对应 `scripts/` 下一个脚本，可独立重跑。**

---

## 七、分阶段复现路线图（推荐 6 个阶段）

> 不要一开始就 23 个方法全上，分阶段稳步推进。每阶段都要有"端到端跑通"的里程碑。

| 阶段 | 目标 | 包含方法 | 数据集 | 产出 |
|------|------|---------|--------|------|
| **Phase 1**：脚手架 | 跑通 1 个方法 × 1 个数据集 | Naive RAG | NQ | 端到端 pipeline 工作 + 第一份 metrics.json |
| **Phase 2**：基线打满 | 完成 5 个 baseline 数据集 + Classic 系列 | Naive, Modular, RAG Fusion, RRR | NQ, TriviaQA, HotpotQA, 2Wiki, PopQA | 第一张完整对比表 |
| **Phase 3**：过程增强 | 加入"低复现难度"过程类 | Self-RAG, CRAG, Adaptive-RAG, FLARE, RECOMP | + MuSiQue | 验证 process-enhanced 是否真的赢 baseline |
| **Phase 4**：结构/图谱类 | 加入图 RAG | RAPTOR, LightRAG, HippoRAG | + UltraDomain | 用 LLM-as-Judge 测全局能力 |
| **Phase 5**：Memory & Agent | 加入记忆与 agentic | Mem0, Zep, ReAct, Agentic RAG, MemR³ | + LOCOMO, LongMemEval | 长期记忆与动态决策对比 |
| **Phase 6**：硬核可选 | 高成本方法 | Microsoft GraphRAG, ToG, PathRAG, Search-R1, Letta | （已有数据集） | 只对关键 dataset 跑，论文报数足够 |

每阶段结束都跑一次 `make report` 出对比表，确认无回归。

### Phase 5 Memory 方法扩展优先级

当前已接入的 memory 方法包括 `mem0`、`mem0_g`、`zep`、`memgpt_letta`、`memorybank`、`amem`、`memochat`。对比 `/home/lhz/code/all_mem/MemoryData` 和 `/home/lhz/code/Memory-in-the-LLM-Era` 后，优先补充两边都已有、但本项目尚未实现的方法：

| 优先级 | 方法 | 推荐理由 | 接入难度 |
|--------|------|----------|----------|
| 1 | A-MEM | 已接入；两个参考项目都实现；MemoryData 的 `AMemAdapter` 已暴露 `add_chunk`、`retrieve_items`、`retrieve_with_source_groups`，最贴近本项目 `prepare_sample` + `answer` 生命周期 | 中低 |
| 2 | MemoChat | 已接入；两个参考项目都实现；MemoryData 的 `MemoChatAdapter` 很薄，提供 `add_chunk`、`retrieve`、`save/load`，可直接包装成 retrieved context 后交给统一 answer LLM | 中低 |
| 3 | MemoryOS | 两个参考项目都实现；MemoryData 有 `MemoryOSAdapter`，接口清晰，但 short/mid/long-term state、heat/profile/knowledge 等状态管理更复杂 | 中 |
| 4 | MemTree | 两个参考项目都实现；建议参考 MemoryData 的 `memtree_adapter.py`，不要直接搬 Memory-in-the-LLM-Era 的全局配置/Milvus式 runner | 中 |
| 5 | SimpleMem / LightMem | MemoryData 独有但 adapter 质量高，可作为第二批扩展 | 中 |
| 6 | MemOS | 两个参考项目都实现，但它是完整 Memory Operating System，依赖、配置、Qdrant/Neo4j、MemCube/scheduler 都较重，最后接 | 高 |

MemoryData 的 `MemAgent` 不是原论文训练权重的复现，而是一个 prompt-only recurrent memory baseline：对长上下文分块，反复用 `UPDATE_MEMORY_TEMPLATE` 更新一段文本 memory，最后用 `FINAL_ANSWER_TEMPLATE` 答题。因此它可以跑任意 OpenAI-compatible 开源或闭源聊天模型，但这不等价于原论文训练过的 MemAgent checkpoint。若接入本项目，建议把它标注为 `memagent_recurrent_prompt` 或类似名称，避免和训练版方法混淆。

---

## 八、复现易踩坑清单（按方法）

| 方法 | 易踩的坑 | 建议 |
|------|---------|------|
| Self-RAG | 反思 token 训练数据收集复杂；推理需用专门的 critic 权重 | 直接用 HF 上 `selfrag/selfrag_llama2_7b` 预训练权重，跳过训练 |
| CRAG | 默认依赖 Google Search API | 用 Tavily 或 Wikipedia API 替换；T5 评估器权重 HuskyInSalt 仓库有提供 |
| Adaptive-RAG | 分类器训练依赖 silver label | 用原仓库 release 的分类器权重直接推理 |
| FLARE | 需要 logprobs（OpenAI 部分模型已不开放） | 用 vLLM 部署本地模型可保证 logprobs；Anthropic API 不支持，需绕过 |
| RECOMP | extractive/abstractive 双模型 | HF 上有 `fangyuan/nq_extractive_compressor`，单卡可跑 |
| RAPTOR | 摘要阶段 token 消耗高 | 用小模型（Qwen3-4B）做摘要可降 10× 成本 |
| Microsoft GraphRAG | 构图阶段一次烧几十美元 | 限制语料到 1-5MB，或用 DeepSeek-V3 代替 GPT-4 |
| LightRAG | 默认 Nano-VectorDB 在数据量大时慢 | 切到 PGVector/Qdrant |
| PathRAG | 论文复现数据集是 UltraDomain | 直接复用 LightRAG 的索引产物，省一半时间 |
| ToG | Freebase dump ~250GB | 用 Wikidata API 走在线模式；原仓库有 `main_wiki.py` |
| MemGPT/Letta | 需 Postgres + Docker | 也可走 SQLite mode；评测建议跑 LongMemEval |
| Mem0 | 默认 LLM 是 gpt-5-mini | 评测前在 config 锁死 LLM/embedder，否则结果漂移 |
| Zep | 需 Neo4j/FalkorDB | 评测用 graphiti 本地模式即可，避免商用 Zep Cloud |
| HippoRAG | OpenIE 抽取很慢 | 先抽好缓存到 `data/processed/hipporag_triples/` |
| Search-R1 | veRL + 多卡训练 | 不复现训练，直接使用 HF 上的 `PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-it-em-grpo-v0.3` Instruct checkpoint；实现记录见 `docs/method_notes/search_r1.md` |
| ReAct | 不同 LLM Action 解析格式不一 | 用 LangChain 的 `create_react_agent` 兜底解析 |
| MemR³ | 论文太新可能无开源代码 | 自己用 LangGraph 实现：retrieve / reflect / answer 三节点 + evidence-gap tracker |

---

## 九、可观测性：实验追踪与结果汇总

### 9.1 实验追踪
- **轻量方案**：`results/runs.db`（SQLite）+ `results/metrics/*.json` 入库，写一个 `streamlit_dashboard.py` 自查；
- **中量方案**：W&B 或 MLflow（在 config 里加 `tracking: wandb` 开启）；
- **重量方案**：Prefect / Airflow，只有矩阵 > 1000 个 run 时才值得。

推荐从轻量开始。

### 9.2 汇总报告（`scripts/aggregate_results.py`）
```python
# 伪代码
runs = load_all_metrics("results/metrics/*.json")
df = pd.DataFrame(runs)
pivot = df.pivot_table(
    index="method", columns="dataset",
    values=["em", "f1", "cost_usd", "latency_ms"],
    aggfunc="mean",
)
pivot.to_csv("results/reports/matrix_{date}.csv")
render_markdown_table(pivot, "results/reports/matrix_{date}.md")
```
最终在每周 review 时打开 `results/reports/matrix_2026-05-21.md` 就能看到当前所有方法的横纵对比。

---

## 十、最小可执行示例（5 分钟跑通 Naive RAG）

```bash
# 1. 初始化
git clone <repo> && cd rag-survey
make setup

# 2. 下载小数据集 + 构索引（先用 PopQA，500 条 / 200MB 维基子集）
bash scripts/prepare_data/download_popqa_demo.sh
python scripts/build_index/build_dense.py \
    --corpus data/corpus/popqa_demo \
    --embedder bge-small \
    --out data/indices/faiss/popqa_demo

# 3. 跑 Naive RAG
python -m ragbench.cli run \
    --config configs/experiments/naive_rag_popqa_demo.yaml

# 4. 出报告
make report
open results/reports/matrix_*.md
```
能跑通这 4 步，就说明骨架对了，后面 22 个方法只是"再写一个 method 类 + 一个 yaml"。

---

## 十一、规模化与成本估算（提前心里有数）

按 5 个 baseline 数据集 + 4 个硬核数据集 × 23 个方法 × 1 个 LLM × 1 个 seed 估算：

| 项目 | 单价/估算 | 总量 |
|------|---------|------|
| LLM 推理调用 | DeepSeek-V3 输入 ¥1/M tok，输出 ¥4/M tok | 单方法 × 单数据集 平均 200-500 万 token，全矩阵 ≈ **¥3-5 万**（用 GPT-4o-mini 大约同价） |
| Embedding | bge-m3 本地免费；OpenAI text-embedding-3-small $0.02/M tok | 全量索引 < ¥500 |
| Web Search API | Tavily $0.005/请求 | Agentic 类需要，全矩阵 ≈ ¥1000-2000 |
| GPU 训练（Search-R1, Self-RAG） | 8×A100 × 24h | 单方法 ≈ ¥3000-5000；建议**直接用公开权重，跳过训练** |
| 存储 | 维基 + GraphRAG/LightRAG 图索引 | < 500GB |

**重要提示**：开 LLM 响应缓存（`src/ragbench/llm/cache.py`）能省 30-60% 调用费——同一个 query 被多个方法复用时直接命中缓存。

---

## 十二、给团队/未来自己的"使用契约"

> 写在 README 最上面，强制遵守。

1. **任何新方法接入** = 加一个 `src/ragbench/methods/<cat>/<name>.py`（实现 `RAGMethod`）+ 一个 `configs/methods/<name>.yaml`，不能改 pipeline 代码。
2. **任何新数据集接入** = 加一个 `src/ragbench/data/loaders/<name>.py`（输出 `Sample` 列表）+ 一个 `configs/datasets/<name>.yaml`。
3. **所有实验必须经 `python -m ragbench.cli run` 启动**，禁止 ad-hoc 在 notebook 里跑出"我电脑上能复现"的结果。
4. **`results/` 下任何文件都不允许人工编辑**，metrics 错了就重跑或重 score，不要手动 fix。
5. **submodule commit 锁定后不要随意升级**，每次升级要在 `docs/ADR/` 写一笔。
6. **每个方法完成后写一篇 `docs/method_notes/<name>.md`**，记录：踩了什么坑、用了哪个权重、跑一次多少钱、本地复现命令。半年后你会感谢自己。

---

## 十三、推荐的初始化命令序列（Day 1）

```bash
# 仓库初始化
mkdir rag-survey && cd rag-survey
git init
uv init --package
uv venv && source .venv/bin/activate

# 目录骨架（按本文档创建）
mkdir -p src/ragbench/{core,data/loaders,data/corpus,retrievers,llm,methods/{classic,process,structure,memory,agentic},metrics,pipelines,utils}
mkdir -p configs/{datasets,methods,models,retrievers,corpus,experiments}
mkdir -p scripts/{prepare_data,build_index} data/{raw,processed,corpus,indices} results/{predictions,metrics,traces,logs,reports}
mkdir -p docs/{method_notes,benchmark_notes,ADR} notebooks tests/{unit,integration,fixtures} third_party envs

# 装基础依赖
uv pip install pydantic typer rich loguru pyyaml pandas pytest ruff mypy

# 拉所有方法仓库为 submodule（示例）
git submodule add https://github.com/AkariAsai/self-rag third_party/self-rag
git submodule add https://github.com/microsoft/graphrag third_party/graphrag
git submodule add https://github.com/HKUDS/LightRAG third_party/lightrag
git submodule add https://github.com/OSU-NLP-Group/HippoRAG third_party/hipporag
git submodule add https://github.com/parthsarthi03/raptor third_party/raptor
# ... 其余 18 个仿照
```

完成后即进入 Phase 1：写 `core/method.py` + `methods/classic/naive_rag.py` + `configs/methods/naive_rag.yaml`，跑通第一个端到端实验。
