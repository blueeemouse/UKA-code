# I03: RAPTOR Source-Read

## Status

Implemented as `RAPTORSourceRead` with
`RAPTORSourceReadConfig`. The intervention is applied only in `answer()` after
the original tree has been built or loaded.

## Intervention

Retain the original RAPTOR tree, summaries, embeddings, collapsed retrieval,
retrieval parameters, and order of originally selected tree nodes. A selected
leaf remains unchanged. A selected summary is replaced only at evidence-read
time by leaves in that summary's recursive descendant set.

For each selected summary, rank only its descendant leaves by relevance to the
same question, de-duplicate leaves, then fill the shared retrieval token budget.
It must not perform a new global corpus retrieval. Record the summary-to-leaf
mapping, relevance ordering, de-duplication, and token-budget truncation.

The implementation calls the vendored `TreeRetriever.retrieve()` with the same
`top_k`, `retrieval_max_tokens`, and `collapse_tree=true` settings as the
baseline. It preserves the returned hit order. For each hit, recursive
descendant leaves are ranked by cosine similarity to the query embedding using
only that descendant set. A leaf hit is retained directly. Evidence is then
deduplicated in hit order and inserted under the same retrieval token budget;
if the final leaf crosses the budget, its token prefix is emitted and the
partial leaf plus dropped leaves are recorded. No global leaf/index search is
performed.

This assesses a source-read evidence policy after summary-based localization.
It is not a pure summary-compression-loss measurement: descendant-leaf choice
and changed evidence length can also affect the result. Whether the original
summary contained the necessary fact and whether selected leaves restore it
must be checked separately.

## Exclusions

Do not use `--leaf-only` as I03. In the current adapter that option changes
tree/retriever construction parameters; I03 must reuse the original tree and
the original retrieval hits.

## Required trace fields

- tree cache/snapshot identity;
- original selected node IDs and order;
- selected summaries and their recursive leaf descendants;
- per-leaf query relevance score and final order;
- duplicate removals, token-budget removals, and sent leaf IDs; and
- source-document mapping quality/ambiguities for each sent leaf.

The trace names these quantities explicitly: `source_read_sent_leaf_count`
counts unique leaves actually sent to the reader, while
`source_read_duplicate_removed_count` counts candidate leaves skipped because
they had already been sent. Each hit also records its
`dedup_skipped_indices`; these must not be inferred from the sent-leaf count.
For every sent leaf, `source_read_source_mapping_audit` records the matched
source IDs, heuristic mapping quality, match count, and ambiguity issue:
`unmapped`/`empty`, `heuristic_single_match`, or
`heuristic_multi_match`/`multiple`. The same mapping object is attached to
the sent document metadata.
The query embedding used to rank all descendant sets is computed once per
source-read stage (the baseline collapsed retrieval itself still performs its
own single query encoding); this removes the previous one-extra-encoding-per
summary-hit overhead without changing ranking.

The runnable method/config are
`configs/methods/raptor_i03_source_read.yaml` and
`configs/experiments/raptor_i03_source_read_locomo.yaml`. The runner now loads
the method and config classes dynamically, so this experiment can reuse the
same runner and tree-cache namespace as baseline RAPTOR. I03 rejects
`leaf_only=true` and `collapse_tree=false` to prevent accidental changes to
tree construction or retrieval mode.

For LoCoMo, the formal invocation is embedding-API aligned with the RAPTOR
baseline:

```bash
CUDA_VISIBLE_DEVICES=4 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 \
.venv-raptor/bin/python -u scripts/run_raptor_locomo.py \
  --config configs/experiments/raptor_i03_source_read_locomo.yaml \
  --llm-base-url http://127.0.0.1:8010/v1 \
  --embed-model /raid5/zhiyangli/model/all-MiniLM-L6-v2 \
  --embed-base-url http://127.0.0.1:8019/v1 \
  --include-category 1 --include-category 2 --include-category 3 --include-category 4 \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id raptor_i03_source_read__locomo__qwen25-7b__llm8010__embed8019__api-gpu4__allcache
```

The embedding API was served by `.venv-zep` on physical GPU4 (visible as
`cuda:0`), matching the baseline pattern of `.venv-raptor` calling a separate
MiniLM API. The earlier local-DenseRetriever LoCoMo run is retained only as a
diagnostic and is not the canonical baseline-aligned result.

The API-aligned run was launched in the visible tmux session
`raptor-i03-locomo-api`, with `embed-8019` serving embeddings and `run-i03`
running the benchmark:

```bash
tmux attach -t raptor-i03-locomo-api
```

The exact run command was:

```bash
CUDA_VISIBLE_DEVICES=4 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 \
.venv-raptor/bin/python -u scripts/run_raptor_locomo.py \
  --config configs/experiments/raptor_i03_source_read_locomo.yaml \
  --llm-base-url http://127.0.0.1:8010/v1 \
  --embed-model /raid5/zhiyangli/model/all-MiniLM-L6-v2 \
  --embed-base-url http://127.0.0.1:8019/v1 \
  --include-category 1 --include-category 2 --include-category 3 --include-category 4 \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id raptor_i03_source_read__locomo__qwen25-7b__llm8010__embed8019__api-gpu4__allcache
```

For LoCoMo lexical simplification, use the same 8010 Qwen endpoint and only
the C1–C4 predictions:

```bash
CUDA_VISIBLE_DEVICES=4 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 \
bash scripts/eval_memory_predictions.sh \
  --benchmark locomo --categories 1,2,3,4 \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/raptor_i03_source_read__locomo__qwen25-7b__llm8010__embed8019__api-gpu4__allcache.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --simplify --simplify-base-url http://127.0.0.1:8010/v1 \
  --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

This evaluation was run in tmux session `raptor-i03-locomo-simplify-8010`:

```bash
tmux attach -t raptor-i03-locomo-simplify-8010
```

It completed with exit code 0. The aggregate C1–C4 results are raw
EM/F1 `0.0623/0.2615` and simplified EM/F1 `0.1494/0.3405`; simplified
semantic BERT-F1 is `0.4123` and embedding similarity is `0.7104`. The report
files are the matching `.memory_eval.json` and `.memory_eval.md` under the
results `reports/` directory.

HotpotQA uses the independent QA adapter
`ragbench.methods.structure.raptor_qa_adapter:RAPTORSourceReadQA` and the
document-QA runner/config `configs/experiments/raptor_i03_source_read_hotpotqa.yaml`.
The adapter loads the already-built main-branch per-question trees directly;
it does not alter the core RAPTOR implementation or rebuild the trees. The
tree directory is fixed to:

```text
/raid5/zhiyangli/LLM-KnowledgeArena/runs/shared7b_20260912/indexes/raptor/hotpotqa
```

The previous formal invocation was:

> **Historical run — prompt not aligned.** This command reused the correct
> main-branch HotpotQA trees and the I03 source-read logic, but the QA adapter
> still used the shared memory-benchmark reader prompt rather than the
> main-branch RAPTOR reader prompt. Do not use this run as the final
> prompt-aligned I03 result.

```bash
CUDA_VISIBLE_DEVICES=4 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 \
.venv-raptor/bin/python -u scripts/run_raptor_document_qa.py \
  --config configs/experiments/raptor_i03_source_read_hotpotqa.yaml \
  --llm-base-url http://127.0.0.1:8010/v1 \
  --device cuda:0 \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id raptor_i03_source_read__hotpotqa__qwen25-7b__llm8010__gpu4__main-tree
```

This run used `.venv-raptor` with the project-standard `pyarrow==22.0.0` and
the local `DenseRetriever` on `cuda:0` (physical GPU4 under
`CUDA_VISIBLE_DEVICES=4`). A direct post-run check confirms that this venv's
SentenceTransformer selects `cuda:0`; the earlier CUDA-negative probe was run
without the GPU-enabled execution context. It processed 1000/1000 samples
with zero prepare or prediction errors and zero prepare-time LLM calls (all
trees were reused).
Metrics were EM `0.422` and F1 `0.5757045593`. These metrics remain useful as
the historical implementation result, but must be superseded for the final
comparison by the prompt-aligned rerun below.

### HotpotQA prompt-aligned rerun

The QA adapter originally used the memory-benchmark prompt from the shared
RAPTOR adapter. The main-branch QA runner uses the following reader prompt and
system message instead:

```text
system: You are a helpful assistant.
user: using the folloing information {context}. Answer the following question in less than 5-7 words, if possible: {question}
```

The QA adapter is now configurable and `raptor_i03_source_read_qa.yaml` sets
these exact main-branch prompt strings. Other checked parameters remain
aligned with the main runner: `top_k=0`, retrieval budget `2000`,
`answer_max_tokens=128`, `summary_max_tokens=100`, `tree_max_tokens=100`,
`tree_num_layers=5`, `tree_top_k=5`, `collapse_tree=true`, `leaf_only=false`,
and `temperature=0`. The existing per-question trees are reused unchanged.

The reference main-branch HotpotQA command used CPU MiniLM embeddings, so the
rerun should explicitly use `--device cpu` and does not require an embedding
server:

```bash
TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 \
/raid5/lhz/venvs/LLM-KnowledgeArena/.venv-raptor/bin/python -u scripts/run_raptor_document_qa.py \
  --config configs/experiments/raptor_i03_source_read_hotpotqa.yaml \
  --llm-base-url http://127.0.0.1:8011/v1 \
  --embed-model /raid5/zhiyangli/model/all-MiniLM-L6-v2 \
  --device cpu \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id raptor_i03_source_read__hotpotqa__qwen25-7b__llm8011__cpu-embed__prompt-aligned
```

The 8011 endpoint must be running before launch. The current environment did
not have a listener on 8011, so this rerun has not yet been started.

The QA adapter smoke and formal run both verified the main-branch tree
metadata/digest and loaded the matching per-question `.pkl` tree. The result
artifacts are under
`/raid5/zhiyangli/LLM-KnowledgeArena-Results/{metrics,predictions,traces,metadata}/`
with the run ID above.

An I03 run can reuse a baseline RAPTOR tree only when dataset sample IDs,
context text, embedding model, summary model, RAPTOR source fingerprint, and
tree-building parameters are identical. The cache namespace generated by both
runners is `raptor__<dataset>__<answer-model>__<summary-model>`. LoCoMo can
therefore reuse an existing matching baseline cache; HotpotQA must first have
that matching baseline tree built (the existing A-MEM snapshots are unrelated
and cannot be reused).

## LoCoMo cache migration record

The earlier baseline RAPTOR trees were stored under
`/raid5/zhiyangli/LLM-KnowledgeArena-Results/artifacts/raptor/locomo/ctx-ts-v1/raptor-trees/`.
The current adapter uses
`/raid5/zhiyangli/LLM-KnowledgeArena-Results/raptor_cache/trees/` (with the
`.raptor_tree_cache/<namespace>/` layout). The metadata for `conv-26` through
`conv-50` confirmed that the old and current tree digests/configurations match;
the difference was cache layout, not tree content.

During the first formal I03 LoCoMo run, seven trees loaded from the migrated
cache and `conv-48`, `conv-49`, and `conv-50` were rebuilt because their legacy
entries were not picked up by the new layout. Their newly generated artifacts
are now saved at:

```text
/raid5/zhiyangli/LLM-KnowledgeArena-Results/raptor_cache/trees/raptor__locomo__qwen2-5-7b-instruct__qwen2-5-7b-instruct/conv-48__9a6ef3d7831a2775.pkl
/raid5/zhiyangli/LLM-KnowledgeArena-Results/raptor_cache/trees/raptor__locomo__qwen2-5-7b-instruct__qwen2-5-7b-instruct/conv-49__68fa3d32eebda941.pkl
/raid5/zhiyangli/LLM-KnowledgeArena-Results/raptor_cache/trees/raptor__locomo__qwen2-5-7b-instruct__qwen2-5-7b-instruct/conv-50__8a4f141d87861584.pkl
```

The paired rerun should use this unified cache directory and verify
`tree_cache_hit=true` for all ten LoCoMo samples before being treated as the
final I03 result.

Run RAPTOR/I03 with the dedicated `.venv-raptor` environment. It provides the
RAPTOR dependency set, including `umap-learn==0.5.5`; `.venv-amem` is not a
valid substitute for RAPTOR tree construction.
