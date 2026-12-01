# NQ-REAR Document QA

## Protocol

NQ-REAR is the fixed shared-corpus NQ setting released with HippoRAG2. It
contains 1,000 questions and a shared corpus of 9,633 passages. The questions
are a sampled subset of the NQ-Open dev pool; the released file also contains
query-local contexts and `is_supporting` labels.

The files are from the official [HippoRAG2 dataset release](https://huggingface.co/datasets/osunlp/HippoRAG_2/tree/main):
`nq_rear.json` and `nq_rear_corpus.json`. The local corpus is therefore the
fixed REAR/HippoRAG2 corpus, not a truncated prefix of the 21M-passage
FlashRAG Wikipedia corpus.

The loader is `nq_rear` in `configs/datasets/nq_rear.yaml`. Methods receive
only the shared `nq_rear_corpus.json` passages. The query-local `contexts` are
used only to populate `Sample.supporting_doc_ids` and evaluation metadata, so
they do not leak retrieval evidence into the method.

This setting is separate from the full NQ-Open protocol. NQ-Open uses its
question file together with a large Wikipedia retrieval corpus such as
FlashRAG's `wiki18_100w.jsonl`; NQ-REAR keeps the query pool comparable while
fixing a much smaller, reproducible corpus. NQ-HTML remains a question-local
HTML protocol and should not be mixed with either shared-corpus setting.

## Shared-corpus lifecycle

All document-QA memory methods should use `--scope shared`. The corpus is
prepared once per run, then all 1,000 questions are answered against that
method's index:

```bash
cd /home/lhz/code/LLM-KnowledgeArena
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results
.venv-mem0/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/mem0_docqa_nq_rear.yaml \
  --output-dir "$R" \
  --scope shared \
  --llm-base-url http://localhost:8006/v1 \
  --memory-llm-base-url http://localhost:8006/v1
```

For a smoke run, add `--n-samples 1 --max-corpus-docs 100`. The same
`nq_rear` dataset config can be used by MemoryBank, Mem0, Mem0-G, A-MEM,
MemoChat, MemoryOS, Letta, and Zep experiment configs.

## Current Mem0 + Zep run isolation

This run includes only Mem0 and Zep; MemoryOS is not included. The two existing
Qwen2.5-7B vLLM services are reused independently: Mem0 uses `8006`, and Zep
uses `8008`. Mem0 uses the local `all-MiniLM-L6-v2` model and does not need an
embedding API or Neo4j.

Zep uses a new CPU embedding API on `7995` and a dedicated Neo4j instance on
Bolt `7718` / HTTP `7518`, with data under
`/raid5/lhz/neo4j/zep-docqa-nq-rear`. These ports are separate from the active
NQ-HTML Neo4j on `7708` and the active 2Wiki Zep run.

```bash
mkdir -p /raid5/lhz/neo4j/zep-docqa-nq-rear/data \
  /raid5/lhz/neo4j/zep-docqa-nq-rear/logs
docker run -d --name neo4j-zep-docqa-nq-rear \
  -p 7718:7687 -p 7518:7474 \
  -e NEO4J_AUTH=neo4j/neo4jneo4j \
  -v /raid5/lhz/neo4j/zep-docqa-nq-rear/data:/data \
  -v /raid5/lhz/neo4j/zep-docqa-nq-rear/logs:/logs neo4j:5

TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 \
  .venv-zep/bin/python -u scripts/serve_openai_embeddings.py \
  --model /raid5/zhiyangli/model/all-MiniLM-L6-v2 \
  --host 127.0.0.1 --port 7995 --device cpu
```

The Mem0 and Zep runners can use their separate LLM ports concurrently, but
each method must remain single-run and its storage must not be shared.
