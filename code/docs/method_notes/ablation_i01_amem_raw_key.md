# I01: A-MEM Raw-Key

## Status

Implemented as separate `AMemRawKeyMethod` and
`AMemRawKeyDocumentQAMethod` readers. The write/evolution path remains the
original A-MEM path; this document defines the runnable intervention, not a
claim about its eventual result.

## Intervention

Reuse the original A-MEM fixed memory snapshot: original note content,
LLM-derived context/keywords/tags, links, note order, source mapping, and all
memory-evolution results. Change only the vector-index input used by the
reader's root dense retrieval:

| Condition | Vector-index text |
| --- | --- |
| Original A-MEM | `content + context + keywords + tags` |
| I01 | raw `note.content` only |

The reader must otherwise retain the original note rendering and linked-neighbor
expansion. I01 is not Naive RAG: it still retrieves A-MEM notes and still reads
the A-MEM graph.

## Verified source boundary

The installed upstream version includes semantic fields in both corpus update
paths. `AgenticMemorySystem.add_note` indexes a string containing content,
context, keywords, and tags. When memory evolution triggers
`consolidate_memories`, the retriever is rebuilt over the full memory corpus
using the same content-plus-context/keywords/tags representation. Therefore
this I01 is well-defined for the checked revision and replaces the final
corpus representation regardless of which upstream path produced it.

The adapter implementation is in
`src/ragbench/methods/memory/amem_no_link_read.py`. After normal A-MEM
preparation (or fixed-snapshot loading), it replaces only the retriever's
`corpus`, `embeddings`, and `document_ids` with keys generated from
`note.content`. The `MemoryNote` objects are not modified. The inherited
reader still formats content/context/keywords/tags and retains link expansion.

## Reproducibility requirement

I01 uses the same fixed post-evolution snapshot protocol as I02. Formal runs
load the baseline snapshot from the matching dataset/model directory, then
re-encode only the loaded notes' raw content. This means baseline and I01 share
the same notes, links, evolution, note order, source map, embedding model, and
input fingerprint; they differ only in the reader index text. Snapshot loading
does not call `add_note`, evolution, or the memory LLM.

Formal snapshot directories are:

- LoCoMo: `/raid5/zhiyangli/LLM-KnowledgeArena-Results/amem_snapshots/locomo/qwen25-7b-instruct/`
- HotpotQA: `/raid5/zhiyangli/LLM-KnowledgeArena-Results/amem_snapshots/hotpotqa/qwen25-7b-instruct/`

The HotpotQA snapshot is complete (1,000 `.json` + 1,000 `.npz` files, zero
build errors). The I01 document-QA run should load this directory:

```bash
TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 \
.venv-amem/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/amem_docqa_i01_raw_key_hotpotqa.yaml \
  --llm-base-url http://127.0.0.1:8006/v1 \
  --memory-llm-base-url http://127.0.0.1:8006/v1 \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id amem_docqa_i01_raw_key__hotpotqa__qwen25-7b__llm8006__snapshot-load
```

The paired I02 command uses the same snapshot and `8009`; both commands use
the existing `.venv-amem` CPU-only embedding path, matching the A-MEM
document-QA baseline environment:

```bash
TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 \
.venv-amem/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/amem_docqa_i02_no_link_read_hotpotqa.yaml \
  --llm-base-url http://127.0.0.1:8009/v1 \
  --memory-llm-base-url http://127.0.0.1:8009/v1 \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id amem_docqa_i02_no_link_read__hotpotqa__qwen25-7b__llm8009__snapshot-load
```

The runnable I01 experiments are
`configs/experiments/amem_i01_raw_key_locomo.yaml` and
`configs/experiments/amem_docqa_i01_raw_key_hotpotqa.yaml`. LoCoMo keeps the
classic category filter `[1, 2, 3, 4]`, excluding c5; HotpotQA keeps the
existing 28k answer-input fitting policy.

## LoCoMo formal run

The LoCoMo snapshot is complete: ten conversation snapshots, each with a
`.json` metadata file and a matching `.npz` embedding file, under
`/raid5/zhiyangli/LLM-KnowledgeArena-Results/amem_snapshots/locomo/qwen25-7b-instruct/`.
The formal I01 run should load this snapshot and must not reconstruct memories:

```bash
tmux new-session -d -s amem-i01-locomo-8012 -c /home/lhz/code/LLM-KnowledgeArena
tmux send-keys -t amem-i01-locomo-8012:0 \
  'cd /home/lhz/code/LLM-KnowledgeArena && TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 .venv-amem/bin/python -u scripts/run_amem_locomo.py --config configs/experiments/amem_i01_raw_key_locomo.yaml --llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct --llm-base-url http://127.0.0.1:8012/v1 --memory-llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct --memory-llm-base-url http://127.0.0.1:8012/v1 --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results --run-id amem_i01_raw_key__locomo__qwen25-7b__llm8012__snapshot-load' C-m
```

Attach with:

```bash
tmux attach -t amem-i01-locomo-8012
```

The expected trace invariant is `memory_snapshot_mode=load`, ten snapshot
loads, zero memory additions/evolution calls, and no category-5 questions.

The run completed successfully (`10/10` snapshots, `1540` traces, zero
prepare errors, zero memory-LLM calls). The 8012 simplification was run in
tmux session `amem-i01-locomo-simplify-8012` and produced overall raw EM/F1
`0.0838/0.2878`, simplified EM/F1 `0.1409/0.3215`, simplified BERT-F1
`0.3911`, and embedding similarity `0.6988`.

## Required trace fields

- snapshot path and input fingerprint (the build/evaluation run IDs are kept in
  the resolved experiment configuration);
- retrieval-key mode (`raw_content`) and exact indexed field (`note.content`);
- number of raw keys and their note order;
- root retrieved note IDs and source IDs;
- link-expanded note IDs/source IDs; and
- reader token fitting and actual sent evidence.

I01 versus original A-MEM can assess a retrieval-representation contribution;
it does not estimate an interaction with link access. No combined I01+I02
condition is currently planned.
