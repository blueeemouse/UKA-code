# Qwen2.5-14B-Instruct：MAB-LME + LoCoMo 全量重跑

本轮使用三套 Qwen2.5-14B-Instruct 服务：8006、8007、8008。每个端口内严格串行；三条
队列可并行。所有内部 embedding 与 reranker 固定在物理 GPU 0（`CUDA_VISIBLE_DEVICES=0`）。
LoCoMo 配置均只包含 C1--C4；MAB-LME 为当前 MemoryAgentBench LongMemEval-S 的 5 contexts / 300 QA。

运行前服务：GraphRAG embedding 7996、Letta embedding 7997 + REST 8285/PostgreSQL 5434、Zep
embedding 7998 + Neo4j 7695。三套均为本轮隔离实例。

## Queue 8006

```bash
cd /home/lhz/code/LLM-KnowledgeArena && export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0 && .venv-amem/bin/python scripts/run_amem_longmemeval.py --config configs/experiments/amem_mab_lme_14b.yaml && .venv-amem/bin/python scripts/run_amem_locomo.py --config configs/experiments/amem_locomo_14b.yaml && .venv-mem0/bin/python scripts/run_memorybank_longmemeval.py --config configs/experiments/memorybank_mab_lme_14b.yaml && .venv-mem0/bin/python scripts/run_memorybank_locomo.py --config configs/experiments/memorybank_locomo_14b.yaml && .venv/bin/python scripts/run_rerank_rag_longmemeval.py --config configs/experiments/rerank_rag_mab_lme_14b.yaml --device cuda:0 --reranker-device cuda:0 && .venv/bin/python scripts/run_rerank_rag_locomo.py --config configs/experiments/rerank_rag_locomo_14b.yaml --device cuda:0 --reranker-device cuda:0 && .venv/bin/python scripts/run_naive_rag_longmemeval.py --config configs/experiments/naive_rag_mab_lme_14b.yaml --device cuda:0 && .venv/bin/python scripts/run_naive_rag_locomo.py --config configs/experiments/naive_rag_locomo_14b.yaml --device cuda:0 && .venv/bin/python scripts/run_react_longmemeval.py --config configs/experiments/react_mab_lme_14b.yaml && .venv/bin/python scripts/run_react_locomo.py --config configs/experiments/react_locomo_14b.yaml
```

## Queue 8007

```bash
cd /home/lhz/code/LLM-KnowledgeArena && export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0 && .venv-raptor/bin/python scripts/run_raptor_longmemeval.py --config configs/experiments/raptor_mab_lme_14b.yaml --device cuda:0 && .venv-raptor/bin/python scripts/run_raptor_locomo.py --config configs/experiments/raptor_locomo_14b.yaml --device cuda:0 && .venv-amem/bin/python scripts/run_memoryos_longmemeval.py --config configs/experiments/memoryos_mab_lme_14b.yaml && .venv-amem/bin/python scripts/run_memoryos_locomo.py --config configs/experiments/memoryos_locomo_14b.yaml && .venv-graphrag/bin/python scripts/run_graphrag_ms_longmemeval.py --config configs/experiments/graphrag_ms_mab_lme_14b.yaml && .venv-graphrag/bin/python scripts/run_graphrag_ms_locomo.py --config configs/experiments/graphrag_ms_locomo_14b.yaml && .venv/bin/python scripts/run_adaptive_rag_longmemeval.py --config configs/experiments/adaptive_rag_mab_lme_14b.yaml --device cuda:0 && .venv/bin/python scripts/run_adaptive_rag_locomo.py --config configs/experiments/adaptive_rag_locomo_14b.yaml --device cuda:0 && .venv/bin/python scripts/run_subquery_rag_longmemeval.py --config configs/experiments/subquery_rag_mab_lme_14b.yaml --device cuda:0 && .venv/bin/python scripts/run_subquery_rag_locomo.py --config configs/experiments/subquery_rag_locomo_14b.yaml --device cuda:0
```

## Queue 8008

```bash
cd /home/lhz/code/LLM-KnowledgeArena && export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0 && .venv/bin/python scripts/run_rat_longmemeval.py --config configs/experiments/rat_mab_lme_14b.yaml --device cuda:0 && .venv/bin/python scripts/run_rat_locomo.py --config configs/experiments/rat_locomo_14b.yaml --device cuda:0 && .venv-letta/bin/python scripts/run_memgpt_letta_longmemeval.py --config configs/experiments/memgpt_letta_workflow_mab_lme_14b.yaml && .venv-letta/bin/python scripts/run_memgpt_letta_locomo.py --config configs/experiments/memgpt_letta_workflow_locomo_14b.yaml && .venv-zep/bin/python scripts/run_zep_longmemeval.py --config configs/experiments/zep_mab_lme_14b.yaml && .venv-zep/bin/python scripts/run_zep_locomo.py --config configs/experiments/zep_locomo_14b.yaml && .venv-amem/bin/python scripts/run_memochat_longmemeval.py --config configs/experiments/memochat_mab_lme_14b.yaml && .venv-amem/bin/python scripts/run_memochat_locomo.py --config configs/experiments/memochat_locomo_14b.yaml && .venv/bin/python scripts/run_ircot_rag_longmemeval.py --config configs/experiments/ircot_rag_mab_lme_14b.yaml --device cuda:0 && .venv/bin/python scripts/run_ircot_rag_locomo.py --config configs/experiments/ircot_rag_locomo_14b.yaml --device cuda:0 && .venv-mem0/bin/python scripts/run_mem0_longmemeval.py --config configs/experiments/mem0_mab_lme_14b.yaml && .venv-mem0/bin/python scripts/run_mem0_locomo.py --config configs/experiments/mem0_locomo_14b.yaml
```

`mem0_g` 不在本轮范围：当前 8006--8008 服务未开启 tool-call。
