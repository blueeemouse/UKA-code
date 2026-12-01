# MAGMA Method Note

## Status and scope

`magma` is the conversation-memory adapter for LoCoMo and MemoryAgentBench
LongMemEval (MAB-LME). `magma_docqa` is a separate LLM-KnowledgeArena
document-QA extension, not an upstream benchmark protocol. Its six configured
QA benchmarks are GraphRAG-Bench Medical and Novel, HotpotQA, MSRS-Story,
NQ-REAR, and 2WikiMultiHopQA.

MAGMA is training-free, not LLM-free: construction extracts event metadata
with an LLM.  The answer LLM is kept separate from the memory-construction
LLM, as in the A-MEM adapter.

## Upstream provenance

| Item | Value |
|---|---|
| Repository | `https://github.com/FredJiang0324/MAGMA` |
| Vendored location | `third_party/magma` |
| License | MIT |
| Revision | `467cb70b67ac337b22fdb42194d37c04ad701b62` (pinned by the parent-repository gitlink). |
| Core components | `TemporalResonanceGraphMemory`, `MemoryBuilder`, `QueryEngine` |

The adapter must use the upstream multi-stage retrieval algorithm rather than
reducing MAGMA to an A-MEM-style linked-neighbor search.

## Table 1 module profile (paper-design scope)

For the paper-oriented taxonomy in
`latex-ustc/tables/method_taxonomy.tex`, MAGMA is classified as an
**Agentic Memory** method.  This profile follows the architecture claimed in
MAGMA Section 3---in particular, its LLM-based slow-path structural
consolidation---rather than treating the word ``agentic'' in the title as a
classification by itself.

| Table 1 field | MAGMA (paper-design profile) | Rationale |
|---|---|---|
| Category | Agentic Memory | The slow path gives an LLM the local event neighborhood and writes the latent causal/entity links it selects back into persistent memory. |
| K1--Ext. | `Raw+Sem+Struct` | Raw interaction/event content is retained; event summaries and facts provide semantic content; entities, relations, timestamps, and temporal cues provide structured fields. |
| K1--Org. | `Graph` | The persistent representation is a multi-relational event graph (semantic, temporal, causal, and entity views). The vector and keyword indices are access structures for the same graph, not a second chunk organization. |
| K2--Maint. | `Cons` | Fast ingestion appends/indexes an event; asynchronous structural consolidation augments the existing graph with inferred causal/entity links. This is consolidation, not `RCH` or retention-based `FE`. A temporal backbone alone is not `TV`. |
| Query processing | `Pr` | The raw user query is not rewritten, expanded, or decomposed. Intent classification is a retrieval-policy input, rather than a transformation of the query itself. |
| Retrieval | `Lex+Emb+Str` | Keyword, vector, temporal/structural signals identify anchors; policy-guided traversal accesses the relation graph. |
| Evidence processing | `Agg+Tr` | RRF aggregates anchor signals; the selected subgraph is topologically ordered and linearized with provenance for the answering prompt. |
| Generation \& reasoning | `Ans` | The answer LLM consumes the linearized evidence context and generates the response. |
| Control policy | `KM:Link+Evo` | The agentic decision is slow-path LLM inference over local persistent-memory links. Intent-conditioned retrieval weights are an algorithmic retrieval mechanism, not an agentic QA control policy. |

Proposed compact Table 1 row, using the current Table 1 terminology:

```tex
& MAGMA & Raw+Sem+Struct & Graph & Cons & Pr &
Lex+Emb+Str & Agg+Tr & Ans & KM:Link+Evo \\
```

### Runtime qualification

The table above is deliberately a **paper-design** profile. The currently
executed Arena adapter instead follows the upstream repository's default
`MemoryBuilder.build_memory()` path (`add_event()` followed by batch rule-based
link construction). It does not call the paper's `fast_path_ingestion()` /
`slow_path_consolidation()` pair, and the latter's checked-in implementation
does not actually send its constructed latent-edge prompt to an LLM. Thus this
paper-oriented `Cons` and `KM:Link+Evo` row must not be read as evidence that
the current benchmark runs exercised LLM structural consolidation. The
runtime-aligned alternative would be `K2=--`, `Control=No`; it is retained
here as an implementation qualification, not the requested paper taxonomy.

## Arena lifecycle

Each benchmark `Sample` owns a separate graph and all state is cleared before
the next sample:

1. `prepare_sample()` maps turns (or document chunks for `magma_docqa`) to
   event nodes and writes source attribution.
2. It builds the upstream graph and indexes. For conversation memory, the
   graph retains MAGMA's session and temporal signals. For `magma_docqa`, the
   adapter removes session-only signals and fallback-time artifacts after the
   upstream build; see the DocQA policy below.
3. `answer()` runs MAGMA retrieval, maps final EventNodes to Arena `Document`
   objects, and calls the answer LLM.
4. `Trace` records the prompt, final retrieved documents, source attribution,
   answer latency/token usage, and query metadata exposed by MAGMA's
   `QueryEngine`. Prepare metadata records memory-LLM usage and link counts.

No graph, vector index, keyword index, entity map, or session map may leak
between samples.

## Embedding and LLM backends

All first-party experiments use the common local embedding checkpoint:

```yaml
memory_embedding_model: /raid5/zhiyangli/model/all-MiniLM-L6-v2
embedding_backend: sentence_transformers
```

The adapter passes this checkpoint explicitly to MAGMA's vector encoder.  It
must not silently select the upstream OpenAI embedding branch.

The memory LLM receives an OpenAI-compatible controller that accepts the
Arena `memory_llm_model`, `memory_llm_base_url`, API key, temperature, token
limit, and extra body. It is distinct from the answer LLM. Formal configurations
use the same local Qwen2.5-7B-Instruct server on port 8010 for both stages.
The memory LLM's call count, latency, and token usage are included in prepare
metadata.

## Environment

MAGMA uses the same dependency family already installed in the project
`/raid5/lhz/venvs/LLM-KnowledgeArena/.venv-amem` environment: NetworkX,
FAISS, SentenceTransformers, SciPy/scikit-learn, OpenAI client, and the
project package.  The adapter therefore uses the repository `.venv-amem`
symlink and does not create a duplicate `.venv-magma` environment.  Validate
the environment with:

```bash
.venv-amem/bin/python -c 'import faiss, networkx, sentence_transformers, openai'
```

The canonical interpreter is
`/raid5/lhz/venvs/LLM-KnowledgeArena/.venv-amem/bin/python`. In the smoke
environment PyTorch was `2.4.1+cpu` and reported CUDA unavailable, so the
embedding encoder ran on CPU. This is an environment limitation; no GPU
environment change is part of the MAGMA adapter.

## Answer prompts and generation parameters

For conversation memory, `MAGMAMemoryMethod.answer()` calls the upstream
`third_party/magma/memory/answer_formatter.py::AnswerFormatter.build_qa_prompt`
with `use_enhanced_answer_prompt: true`. The upstream formatter selects a
prompt by question category (for example, multi-hop, temporal, single-hop, or
adversarial), then `AnswerFormatter.extract_answer()` normalizes the returned
text. Memory-construction prompts are also the upstream `MemoryBuilder`
prompts; the adapter injects a local LLM controller rather than replacing them.

`magma_docqa` is intentionally different: its external-answer prompt comes
from the shared Arena extension in
`src/ragbench/methods/memory/document_qa.py`. The short-answer template is
`Context: {context}\n\nQuestion: {question}\nAnswer:` with a system
instruction to ground answers in the supplied context. MSRS-Story selects the
shared long-form answer profile. Neither QA prompt is claimed to be the
upstream MAGMA conversation prompt.

All formal experiment configs use `seed: 42`, but the seed is not sent to vLLM
as a generation seed. Memory construction uses temperature `0` and
`max_tokens: 1024`; answer generation uses temperature `0` and
`max_tokens: 128`, except MSRS-Story, which uses `1024`. The optional
`--disable-thinking` runner flag sends
`chat_template_kwargs.enable_thinking=false`. The current Qwen2.5-7B-Instruct
tokenizer template does not reference `enable_thinking`, so for this model the
flag does not toggle a separate reasoning mode; smoke and formal runs use the
same default chat template. The flag is not a MAGMA requirement and is omitted
from formal commands.

## Snapshot policy

All formal MAGMA experiment configs set `memory_snapshot_mode: save` and give
each benchmark/model its own directory below
`/raid5/zhiyangli/LLM-KnowledgeArena-Results/magma_snapshots/`. A snapshot
contains upstream TRG state plus the Arena keyword index, source map,
embedding-model identity, and input fingerprint. A save failure fails the
sample/run; the snapshot mode and path are included in prepare metadata.
Snapshot loading is available through `memory_snapshot_mode: load`, but formal
benchmark runs build and save rather than reuse snapshots.

The earlier smoke runs were executed before this save policy was added and did
not produce snapshots. The next formal runs use the updated configs. Snapshot
save/load behavior has also been validated separately with a small fixture.

## Formal run commands

Run one command at a time with the canonical `.venv-amem` interpreter. These
are full benchmark runs (not smoke limits); the experiment configs select the
seed, top-k, answer-token budget, output directory, and snapshot path. The
8006 batch below overrides both answer and memory LLM endpoints for that run.

```bash
PY=/raid5/lhz/venvs/LLM-KnowledgeArena/.venv-amem/bin/python

$PY scripts/run_magma_locomo.py --config configs/experiments/magma_locomo.yaml
$PY scripts/run_magma_mab_lme.py --config configs/experiments/magma_mab_lme.yaml

$PY scripts/run_document_qa_memory.py --config configs/experiments/magma_docqa_graphrag_bench_medical.yaml
$PY scripts/run_document_qa_memory.py --config configs/experiments/magma_docqa_graphrag_bench_novel.yaml
$PY scripts/run_document_qa_memory.py --config configs/experiments/magma_docqa_hotpotqa.yaml
$PY scripts/run_document_qa_memory.py --config configs/experiments/magma_docqa_msrs_story.yaml
$PY scripts/run_document_qa_memory.py --config configs/experiments/magma_docqa_nq_rear.yaml
$PY scripts/run_document_qa_memory.py --config configs/experiments/magma_docqa_twowikimultihopqa.yaml
```

### Serial batch on port 8006

Launched 2026-10-22 in tmux session `magma-8006-serial`. The following four
full runs are chained serially; `&&` stops the batch if any run fails. Both
LLM roles use `http://localhost:8006/v1`. Each experiment config saves a
benchmark-specific snapshot under the configured `magma_snapshots/` directory.
The tmux batch captures combined output in `/tmp/magma_formal_8006_serial.log`.
The initial LoCoMo attempt was interrupted during first-sample memory building
and restarted after correcting the runner's initialization label; the active
rerun is `magma__locomo__qwen2.5-7b-instruct__seed42__top10__20261022-1332`.
The log is append-only and therefore also contains the interrupted attempt.

```bash
PY=/raid5/lhz/venvs/LLM-KnowledgeArena/.venv-amem/bin/python
BASE_URL=http://localhost:8006/v1

$PY scripts/run_magma_locomo.py --config configs/experiments/magma_locomo.yaml --llm-base-url "$BASE_URL" --memory-llm-base-url "$BASE_URL" &&
$PY scripts/run_document_qa_memory.py --config configs/experiments/magma_docqa_hotpotqa.yaml --llm-base-url "$BASE_URL" --memory-llm-base-url "$BASE_URL" &&
$PY scripts/run_document_qa_memory.py --config configs/experiments/magma_docqa_nq_rear.yaml --llm-base-url "$BASE_URL" --memory-llm-base-url "$BASE_URL" &&
$PY scripts/run_document_qa_memory.py --config configs/experiments/magma_docqa_msrs_story.yaml --llm-base-url "$BASE_URL" --memory-llm-base-url "$BASE_URL"
```

### Second serial batch on port 8007

Launched 2026-10-22 in tmux session `magma-8007-serial`, concurrently with
the 8006 batch. Within this session the four full runs are serial and stop on
the first failure. Both LLM roles use `http://localhost:8007/v1`; each config
saves its own benchmark snapshot. Combined output is captured in
`/tmp/magma_formal_8007_serial.log`.

```bash
PY=/raid5/lhz/venvs/LLM-KnowledgeArena/.venv-amem/bin/python
BASE_URL=http://localhost:8007/v1

$PY scripts/run_magma_mab_lme.py --config configs/experiments/magma_mab_lme.yaml --llm-base-url "$BASE_URL" --memory-llm-base-url "$BASE_URL" &&
$PY scripts/run_document_qa_memory.py --config configs/experiments/magma_docqa_graphrag_bench_medical.yaml --llm-base-url "$BASE_URL" --memory-llm-base-url "$BASE_URL" &&
$PY scripts/run_document_qa_memory.py --config configs/experiments/magma_docqa_graphrag_bench_novel.yaml --llm-base-url "$BASE_URL" --memory-llm-base-url "$BASE_URL" &&
$PY scripts/run_document_qa_memory.py --config configs/experiments/magma_docqa_twowikimultihopqa.yaml --llm-base-url "$BASE_URL" --memory-llm-base-url "$BASE_URL"
```

The shared LoCoMo and MAB-LME runners now print the configured method name
when initializing it, rather than the stale hard-coded `A-MEM` label.

### DocQA policy rerun on ports 8006/8007/8012

Launched 2026-10-23 after the QA session/time policy change and post-change
multi-sample smoke runs. Each port has one tmux session and runs its two full
QA benchmarks serially (`&&`, stop on failure); the three ports run
concurrently. Both answer and memory LLM roles use the local Qwen endpoint for
that port. Outputs use distinct run IDs under
`/raid5/zhiyangli/LLM-KnowledgeArena-Results`; policy-specific snapshots are
under `magma_snapshots/docqa_policy_20261023/<benchmark>/`, avoiding reuse of
the previous QA snapshots. The configured sample counts are used (1,000 for
HotpotQA, NQ-REAR, GraphRAG Medical/Novel, and 2Wiki; 260 for MSRS-Story).

| Port | tmux session | Serial order |
|---|---|---|
| 8006 | `magma-docqa-policy-8006-20261023` | HotpotQA → NQ-REAR |
| 8007 | `magma-docqa-policy-8007-20261023` | MSRS-Story → GraphRAG-Bench Medical |
| 8012 | `magma-docqa-policy-8012-20261023` | GraphRAG-Bench Novel → 2WikiMultiHopQA |

The exact runner commands sent to the tmux sessions:

```bash
PY=/raid5/lhz/venvs/LLM-KnowledgeArena/.venv-amem/bin/python
BASE_URL=http://localhost:8006/v1
$PY scripts/run_document_qa_memory.py --config configs/experiments/magma_docqa_hotpotqa.yaml --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results --run-id magma_docqa__hotpotqa__qwen25-7b-instruct__qa-policy-20261023 --llm-base-url "$BASE_URL" --memory-llm-base-url "$BASE_URL" --memory-snapshot-mode save --memory-snapshot-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results/magma_snapshots/docqa_policy_20261023/hotpotqa &&
$PY scripts/run_document_qa_memory.py --config configs/experiments/magma_docqa_nq_rear.yaml --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results --run-id magma_docqa__nq_rear__qwen25-7b-instruct__qa-policy-20261023 --llm-base-url "$BASE_URL" --memory-llm-base-url "$BASE_URL" --memory-snapshot-mode save --memory-snapshot-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results/magma_snapshots/docqa_policy_20261023/nq_rear
```

```bash
PY=/raid5/lhz/venvs/LLM-KnowledgeArena/.venv-amem/bin/python
BASE_URL=http://localhost:8007/v1
$PY scripts/run_document_qa_memory.py --config configs/experiments/magma_docqa_msrs_story.yaml --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results --run-id magma_docqa__msrs_story__qwen25-7b-instruct__qa-policy-20261023 --llm-base-url "$BASE_URL" --memory-llm-base-url "$BASE_URL" --memory-snapshot-mode save --memory-snapshot-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results/magma_snapshots/docqa_policy_20261023/msrs_story &&
$PY scripts/run_document_qa_memory.py --config configs/experiments/magma_docqa_graphrag_bench_medical.yaml --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results --run-id magma_docqa__graphrag_bench_medical__qwen25-7b-instruct__qa-policy-20261023 --llm-base-url "$BASE_URL" --memory-llm-base-url "$BASE_URL" --memory-snapshot-mode save --memory-snapshot-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results/magma_snapshots/docqa_policy_20261023/graphrag_bench_medical
```

```bash
PY=/raid5/lhz/venvs/LLM-KnowledgeArena/.venv-amem/bin/python
BASE_URL=http://localhost:8012/v1
$PY scripts/run_document_qa_memory.py --config configs/experiments/magma_docqa_graphrag_bench_novel.yaml --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results --run-id magma_docqa__graphrag_bench_novel__qwen25-7b-instruct__qa-policy-20261023 --llm-base-url "$BASE_URL" --memory-llm-base-url "$BASE_URL" --memory-snapshot-mode save --memory-snapshot-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results/magma_snapshots/docqa_policy_20261023/graphrag_bench_novel &&
$PY scripts/run_document_qa_memory.py --config configs/experiments/magma_docqa_twowikimultihopqa.yaml --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results --run-id magma_docqa__twowikimultihopqa__qwen25-7b-instruct__qa-policy-20261023 --llm-base-url "$BASE_URL" --memory-llm-base-url "$BASE_URL" --memory-snapshot-mode save --memory-snapshot-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results/magma_snapshots/docqa_policy_20261023/twowikimultihopqa
```

Each run writes metrics, predictions, traces, prepare metadata, and the
resolved invocation/config under the configured results directory. The
document-QA runner records effective method/dataset/LLM/embedder configs and
argv; the conversation runner additionally records parent-repository Git
provenance. The MAGMA upstream revision is pinned by the submodule gitlink,
but is not separately copied into each run log. The two runners' records are
equivalent parameter records, not byte-identical JSON schemas.

## Retrieval contract

`top_k` means the number of final EventNodes supplied as answer evidence; it
is not any pre-retrieval candidate count.

| Method | Final `top_k` | Scope |
|---|---:|---|
| `magma` | 10 | memory benchmarks |
| `magma_docqa` | 5 | document-QA extension |

The initial defaults reproduce the published repository's query-engine
widths.  They must be explicit configuration fields so comparisons remain
auditable.

| Query type | Vector candidates | Keyword candidates | Full-scan candidates | Traversal anchors |
|---|---:|---:|---:|---:|
| `multi_hop` | 30 | 30 | 40 | 30 |
| `temporal` | 15 | 15 | 20 | 15 |
| all other types | 20 | 20 | 25 | 15 |

Candidate lists are fused with reciprocal-rank fusion (`rrf_k: 60`).
Traversal limits are `max_nodes: 800` after candidate fusion (the initial
TRG vector query uses `max_nodes: 500`).  Query-specific traversal defaults:

| Query type | Max depth | Similarity threshold | Preferred graph views |
|---|---:|---:|---|
| `multi_hop` | 12 | 0.10 | semantic, causal, temporal |
| `temporal` | 5 | 0.25 | temporal |
| `entity` | 4 | 0.30 | semantic |
| `activity` | 4 | 0.28 | causal, temporal |
| `causal` | 5 | 0.25 | causal |
| `relationship` | 5 | 0.25 | semantic |
| `general` | 4 | 0.30 | none |
| `counting` | 6 | 0.10 | semantic |

The adapter records final retrieved documents, source attribution, and query
metadata exposed by the upstream engine in `Trace`; it does not promise to
serialize every internal candidate or traversal node.

## Reranking

For ordinary queries, MAGMA first applies a conservative hard filter: a
capitalized entity mentioned in the question must occur in the node text, and
an explicit temporal year constraint must also occur.  If this leaves fewer
than `top_k // 2` nodes, it falls back to all candidates.

Each remaining node gets a weighted heuristic score:

```text
keyword * w_keyword + entity * w_entity + temporal * w_temporal
+ phrase * w_phrase + person_boost + 2 * speaker_match
+ 1.5 * context_bonus + session_match + dia_id_match
+ 10 * vector_or_RRF_similarity * w_similarity
```

The weights depend on detected query type. For conversation memory, session
matching contributes `+15` for an exact target session, `+5` for an adjacent
session ID (distance at most one), and `-5` otherwise. `magma_docqa` removes
session nodes and event `session_id` attributes before retrieval, so this
session-based routing/reranking is not active for document QA. Multi-hop
questions use MAGMA's separate evidence selector: it first retains coverage for entities and inferred
fact types, then scores the remaining candidates and truncates to final
`top_k`.  The first implementation keeps this upstream behavior; it does not
replace it with an external neural reranker.  A later `magma_*_flat` ablation
may disable traversal, but must not masquerade as the baseline.

## Source attribution

`source_ids` are Arena-only provenance metadata.  They are not passed to
MAGMA's LLM prompts, do not affect graph construction or ranking, and are not
needed by the upstream algorithm.  They support evidence recall metrics,
inspection of graph-traversed evidence, and diagnosis when a prediction uses
the wrong session or document.

| Input | EventNode `source_ids` |
|---|---|
| LoCoMo turn | original `turn_id`; retain `session_id` separately |
| LongMemEval turn | `haystack_session_id`; retain message/turn ID when present |
| QA document | original `Document.doc_id` |
| QA document chunk | original `Document.doc_id`; chunk ordinal is separate metadata |

For QA, source IDs therefore always exist: the loader's context documents have
stable `doc_id`s.  All final nodes, including nodes added through graph
traversal, contribute their source IDs to trace-level evidence attribution.

## Document-QA extension

`magma_docqa` turns each context document into an EventNode. The graph is still
sample-local. It uses final `top_k: 5` and preserves the original document ID
in source attribution. Its answer prompt is the shared Arena document-QA
prompt, not the upstream conversation prompt. The six QA runs are execution
smokes only; no benchmark calibration or quality claim is implied.

MAGMA's builder requires a session grouping while constructing events, so the
adapter temporarily groups each source document under an internal
`document_{index}` key. The upstream builder may look for a summary for these
temporary groups (and log `No summary found for session document_*`); this is
benign because QA supplies no session summaries. After building (and again
after snapshot load), the adapter removes Session nodes and event
`session_id` attributes; they therefore cannot route candidates, affect
reranking, or supply session context to QA. The upstream empty-date fallback
is `datetime.now()`. Because this can make unrelated documents appear
temporally close, DocQA removes `TEMPORALLY_CLOSE` links, event timestamps,
and parsed date metadata before retrieval and snapshot save. Original date
text remains in the event content. The upstream input-order
`PRECEDES`/`SUCCEEDS` and `CONTEXT_NEIGHBOR` links are retained for now; they
encode corpus input order, not real-world chronology, and should be revisited
if a benchmark's document order is not meaningful.

## Current implementation state

The Arena adapter converts `Sample.conversation_turns` into MAGMA's
LoCoMo-shaped session/turn objects and calls the official
`MemoryBuilder.build_memory()` end to end.  Link creation and keyword indexing
remain inside the upstream builder; the adapter does not reimplement or select
individual link rules.  The upstream `QueryEngine` handles retrieval, while
`AnswerFormatter` supplies the default QA prompt and answer normalization.  An
explicit `prompt_template` remains available for controlled prompt ablations.

The only MAGMA-source changes are dependency-injection/configuration seams in
`MemoryBuilder`: callers may provide the existing TRG and LLM controller, pass
the local encoder checkpoint, and have session/semantic-link embedding work
reuse `trg.encoder`.  This preserves MAGMA's graph algorithms while preventing
an implicit OpenAI encoder from overriding the configured all-MiniLM model.
The adapter imports only MAGMA runtime modules, avoiding unrelated
judge/evaluator imports without a `MAGMA_MINIMAL_LOCAL_RUNTIME` source mode.

## Async causal-inference full-run batch (2026-10-27)

The adapter now exposes upstream `TemporalResonanceGraphMemory.enable_async`.
For these runs the experiment config sets `enable_async: true`; the adapter
executes the official `MemoryBuilder.build_memory()` inside an asyncio loop,
then awaits `wait_for_async_tasks()` before applying the DocQA policy and
saving the snapshot. This exercises upstream `add_event()` scheduling and
`_async_causal_inference()` / `_infer_causality()` calls, which add LLM-inferred
causal links to the graph. It does not call `fast_path_ingestion()` or
`slow_path_consolidation()`; those are separate upstream methods and remain
outside this run path. `enable_async` stays false by default, so only runs
whose experiment configs explicitly opt in use this behavior.

The first full rerun selects HotpotQA and GraphRAG-Bench Medical for a serial
batch of about one day. The previous non-async HotpotQA run took 53,217 s
(14 h 47 min; 1,000 samples, 19,884 prepare LLM calls). The previous Medical
run took 9,763 s (2 h 43 min; 1,000 questions, one 687-event shared graph,
1,375 prepare calls). Async smoke measurements showed one causal inference
per event; adding roughly 10,000 HotpotQA and 687 Medical causal calls gives
an estimated total near 25 hours at the previous 8006 service throughput.
This is a planning estimate; actual time depends on vLLM load and response
length.

Launched serially in tmux session `magma-async-full-8006-20261027` on
2026-10-27. The pane is captured at
`/tmp/magma_async_full_8006_20261027.log`; HotpotQA is first and
GraphRAG-Bench Medical starts only after HotpotQA exits successfully.
Startup verification: the first HotpotQA snapshot was saved with
`events_added: 10`, `causal_inferences: 10`, and `links_created: 10`.

The runs use the same fixed MAGMA environment as the previous formal batch:
`/raid5/lhz/venvs/LLM-KnowledgeArena/.venv-amem/bin/python` (PyTorch
2.4.1+cpu; the MiniLM encoder therefore runs on CPU in this environment).
Both answer and memory LLMs use the Qwen2.5-7B-Instruct service on port 8006.
Outputs and snapshots use new async-specific run IDs/directories so the
previous non-async artifacts remain intact. The exact serial tmux command is:

```bash
PY=/raid5/lhz/venvs/LLM-KnowledgeArena/.venv-amem/bin/python
BASE_URL=http://localhost:8006/v1
RESULTS=/raid5/zhiyangli/LLM-KnowledgeArena-Results

"$PY" scripts/run_document_qa_memory.py \
  --config configs/experiments/magma_docqa_hotpotqa_async_causal.yaml \
  --output-dir "$RESULTS" \
  --run-id magma_docqa__hotpotqa__qwen25-7b-instruct__async-causal-20261027 \
  --llm-base-url "$BASE_URL" --memory-llm-base-url "$BASE_URL" \
  --memory-snapshot-mode save \
  --memory-snapshot-dir "$RESULTS/magma_snapshots/enable_async_20261027/hotpotqa" &&
"$PY" scripts/run_document_qa_memory.py \
  --config configs/experiments/magma_docqa_graphrag_bench_medical_async_causal.yaml \
  --output-dir "$RESULTS" \
  --run-id magma_docqa__graphrag_bench_medical__qwen25-7b-instruct__async-causal-20261027 \
  --llm-base-url "$BASE_URL" --memory-llm-base-url "$BASE_URL" \
  --memory-snapshot-mode save \
  --memory-snapshot-dir "$RESULTS/magma_snapshots/enable_async_20261027/graphrag_bench_medical"
```

LoCoMo session summaries are forwarded as supplied.  If an input has no
session summary, MAGMA's own builder does not create a session node for it;
the adapter does not fabricate a summary.  Snapshots persist the official TRG
graph and vectors together with the builder keyword index, source map, model
identity, session summaries, and input fingerprint.

LoCoMo and MAB-LME expose session-level timestamps repeated on each turn. The
adapter uses the session timestamp as supplied; when absent, it leaves the
field empty so MAGMA's own `TemporalParser.parse_session_timestamp()` applies
its native `datetime.now()` fallback. No synthetic 2000-based dates are
introduced. The upstream TRG constructor is given `llm_backend=None` to avoid
initializing its built-in OpenAI/Ollama controller; the adapter then injects
the OpenAI-compatible local Qwen controller and passes that same controller
to `MemoryBuilder`, so upstream event extraction still uses the configured
local LLM.

Validation completed: `tests/unit/test_methods/test_magma.py` passes (7 tests).
With Qwen2.5-7B-Instruct, post-policy QA smokes ran on ports 8006/8007/8012:
HotpotQA (3 samples, up to 4 documents/sample), GraphRAG Medical (3 questions,
12-chunk shared corpus), and 2WikiMultiHopQA (3 samples, up to 5 documents per
sample). All three completed with `n_errors: 0` and `prepare_errors: 0`; each
saved the expected snapshot(s) under `/tmp/magma_smoke_20261023/`. In the
ingest metadata, DocQA removed 6/63/10 `TEMPORALLY_CLOSE` edges respectively,
cleared event timestamps, and preserved input-order/context links. These are
execution checks only, not benchmark-quality results. The sentence-transformers
`FutureWarning` about a renamed embedding-dimension accessor and LiteLLM's
timed-out remote price-map lookup (followed by local-cache fallback) were
non-fatal; local inference, accounting, and snapshot saving completed normally.
A separate snapshot load smoke also completed successfully. The async-causal
HotpotQA and GraphRAG-Bench Medical full runs completed on 2026-10-28; a second
serial batch for NQ-Rear and 2WikiMultiHopQA is recorded below.

## Async causal-inference second full-run batch (2026-10-28)

The remaining high-cost DocQA benchmarks selected for this batch are NQ-Rear
and 2WikiMultiHopQA. Historical MAGMA runs took 56,684 s (15.7 h) for NQ-Rear
and 45,434 s (12.6 h) for 2Wiki. NQ-Rear builds one shared graph from 9,633
documents, while 2Wiki builds a separate 10-document graph for each question.
The async-causal reruns completed on 2026-10-29: NQ-Rear took 80,629 s
(22 h 24 min) and 2Wiki took 56,072 s (15 h 34 min), 136,701 s total.

They use the same fixed environment and local service as the first batch:
`/raid5/lhz/venvs/LLM-KnowledgeArena/.venv-amem/bin/python` and Qwen2.5-7B on
port 8006 for both answering and memory construction. Both configs set
`enable_async: true`, `memory_snapshot_mode: save`, and use new run IDs and
snapshot roots. The command launched in tmux session
`magma-async-heavy-8006-20261028` is:

```bash
set -euo pipefail
PY=/raid5/lhz/venvs/LLM-KnowledgeArena/.venv-amem/bin/python
BASE_URL=http://localhost:8006/v1
RESULTS=/raid5/zhiyangli/LLM-KnowledgeArena-Results

"$PY" scripts/run_document_qa_memory.py \
  --config configs/experiments/magma_docqa_nq_rear_async_causal.yaml \
  --output-dir "$RESULTS" \
  --run-id magma_docqa__nq_rear__qwen25-7b-instruct__async-causal-20261028 \
  --llm-base-url "$BASE_URL" --memory-llm-base-url "$BASE_URL" \
  --memory-snapshot-mode save \
  --memory-snapshot-dir "$RESULTS/magma_snapshots/enable_async_20261028/nq_rear" &&
"$PY" scripts/run_document_qa_memory.py \
  --config configs/experiments/magma_docqa_twowikimultihopqa_async_causal.yaml \
  --output-dir "$RESULTS" \
  --run-id magma_docqa__twowikimultihopqa__qwen25-7b-instruct__async-causal-20261028 \
  --llm-base-url "$BASE_URL" --memory-llm-base-url "$BASE_URL" \
  --memory-snapshot-mode save \
  --memory-snapshot-dir "$RESULTS/magma_snapshots/enable_async_20261028/twowikimultihopqa"
```

## Async causal-inference final conversation-memory batch (2026-10-30)

The final two full benchmarks are LoCoMo and MAB-LME, run serially after the
DocQA batches. They use the fixed A-MEM environment
`/raid5/lhz/venvs/LLM-KnowledgeArena/.venv-amem/bin/python`; both answer and
memory LLM requests use Qwen at `http://localhost:8006/v1`. The upstream
MAGMA `enable_async` option is enabled, and snapshots are saved separately at
`magma_snapshots/enable_async_20261030/locomo` and
`magma_snapshots/enable_async_20261030/mab_lme`. LoCoMo retains categories
1–4; both benchmarks use seed 42 and top-k 10. The command is running in tmux
session `magma-async-locomo-mab-8006-20261030`, with combined output captured
in `/tmp/magma_async_locomo_mab_8006_20261030.log`.

For a single lookup, the saved graph snapshot directories for all eight
async-causal full benchmarks are:

| Benchmark | Snapshot directory |
|---|---|
| HotpotQA | `/raid5/zhiyangli/LLM-KnowledgeArena-Results/magma_snapshots/enable_async_20261027/hotpotqa` |
| GraphRAG-Bench Medical | `/raid5/zhiyangli/LLM-KnowledgeArena-Results/magma_snapshots/enable_async_20261027/graphrag_bench_medical` |
| NQ-Rear | `/raid5/zhiyangli/LLM-KnowledgeArena-Results/magma_snapshots/enable_async_20261028/nq_rear` |
| 2Wiki | `/raid5/zhiyangli/LLM-KnowledgeArena-Results/magma_snapshots/enable_async_20261028/twowikimultihopqa` |
| GraphRAG-Bench Novel | `/raid5/zhiyangli/LLM-KnowledgeArena-Results/magma_snapshots/enable_async_20261030/graphrag_bench_novel` |
| MSRS-Story | `/raid5/zhiyangli/LLM-KnowledgeArena-Results/magma_snapshots/enable_async_20261030/msrs_story` |
| LoCoMo | `/raid5/zhiyangli/LLM-KnowledgeArena-Results/magma_snapshots/enable_async_20261030/locomo` |
| MAB-LME | `/raid5/zhiyangli/LLM-KnowledgeArena-Results/magma_snapshots/enable_async_20261030/mab_lme` |

```bash
set -euo pipefail
PY=/raid5/lhz/venvs/LLM-KnowledgeArena/.venv-amem/bin/python
BASE_URL=http://localhost:8006/v1
RESULTS=/raid5/zhiyangli/LLM-KnowledgeArena-Results

"$PY" scripts/run_magma_locomo.py \
  --config configs/experiments/magma_locomo_async_causal.yaml \
  --output-dir "$RESULTS" \
  --run-id magma__locomo__qwen25-7b-instruct__async-causal-20261030 \
  --llm-base-url "$BASE_URL" --memory-llm-base-url "$BASE_URL" &&
"$PY" scripts/run_magma_mab_lme.py \
  --config configs/experiments/magma_mab_lme_async_causal.yaml \
  --output-dir "$RESULTS" \
  --run-id magma__mab_lme__qwen25-7b-instruct__async-causal-20261030 \
  --llm-base-url "$BASE_URL" --memory-llm-base-url "$BASE_URL"
```

## Async causal-inference third full-run batch (2026-10-30)

The next serial DocQA batch is GraphRAG-Bench Novel followed by MSRS-Story.
Their historical runs took 29,682 s (8.2 h; 1,000 questions, 3,264 shared
documents) and 8,675 s (2.4 h; 260 questions, 1,138 shared documents),
respectively. Applying the 1.18–1.42 runtime multiplier observed across the
completed async QA reruns gives a planning estimate of about 12.5–15.5 h for
the pair. Both use the same MAGMA DocQA configuration family and local Qwen
service; MSRS retains its 1,024 answer-token budget.

The fixed environment is
`/raid5/lhz/venvs/LLM-KnowledgeArena/.venv-amem/bin/python`; both answer and
memory LLM requests use `http://localhost:8006/v1`. Each config sets
`enable_async: true` and snapshot mode `save`; the snapshots are stored under
separate paths in `magma_snapshots/enable_async_20261030/`. The command is
running serially in tmux session `magma-async-novel-msrs-8006-20261030`:

```bash
set -euo pipefail
PY=/raid5/lhz/venvs/LLM-KnowledgeArena/.venv-amem/bin/python
BASE_URL=http://localhost:8006/v1
RESULTS=/raid5/zhiyangli/LLM-KnowledgeArena-Results

"$PY" scripts/run_document_qa_memory.py \
  --config configs/experiments/magma_docqa_graphrag_bench_novel_async_causal.yaml \
  --output-dir "$RESULTS" \
  --run-id magma_docqa__graphrag_bench_novel__qwen25-7b-instruct__async-causal-20261030 \
  --llm-base-url "$BASE_URL" --memory-llm-base-url "$BASE_URL" \
  --memory-snapshot-mode save \
  --memory-snapshot-dir "$RESULTS/magma_snapshots/enable_async_20261030/graphrag_bench_novel" &&
"$PY" scripts/run_document_qa_memory.py \
  --config configs/experiments/magma_docqa_msrs_story_async_causal.yaml \
  --output-dir "$RESULTS" \
  --run-id magma_docqa__msrs_story__qwen25-7b-instruct__async-causal-20261030 \
  --llm-base-url "$BASE_URL" --memory-llm-base-url "$BASE_URL" \
  --memory-snapshot-mode save \
  --memory-snapshot-dir "$RESULTS/magma_snapshots/enable_async_20261030/msrs_story"
```

## Simplified evaluation of async-causal conversation benchmarks (2026-10-31)

LoCoMo and MAB-LME predictions are simplified and scored serially using the
standard `scripts/eval_memory_predictions.sh` wrapper. Evaluation uses
`/raid5/lhz/venvs/LLM-KnowledgeArena/.venv-eval/bin/python`; this is the
canonical evaluation environment, while `.venv-amem` is reserved for MAGMA
runtime runs. The Qwen2.5-7B simplifier is served locally on port 8006. The
evaluation process is CPU-only and runs with Hugging Face offline flags.
LoCoMo is restricted to categories 1–4, matching the benchmark's reported
scope; MAB-LME uses its default `longmemeval_s` category. Reports are written
to `reports/<run_id>.memory_eval.{json,md}` and the serial tmux log is
`/tmp/magma_async_simplify_8006_20261031.log`.

```bash
cd /home/lhz/code/LLM-KnowledgeArena
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=''
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results
URL=http://127.0.0.1:8006/v1
MODEL=/raid5/zhiyangli/model/Qwen2.5-7B-Instruct

bash scripts/eval_memory_predictions.sh \\
  --benchmark locomo --categories 1,2,3,4 \\
  --predictions "$R/predictions/magma__locomo__qwen25-7b-instruct__async-causal-20261030.jsonl" \\
  --output-dir "$R" --simplify \\
  --simplify-base-url "$URL" --simplify-model "$MODEL" &&
bash scripts/eval_memory_predictions.sh \\
  --benchmark mab_lme \\
  --predictions "$R/predictions/magma__mab_lme__qwen25-7b-instruct__async-causal-20261030.jsonl" \\
  --output-dir "$R" --simplify \\
  --simplify-base-url "$URL" --simplify-model "$MODEL"
```

## Qwen3.5-27B answer runs reusing async Qwen2.5-7B snapshots (2026-11-19)

The eight full benchmark runs reuse the async-causal 7B MAGMA snapshots listed
above and use the Qwen3.5-27B answer service (`qwen35-27b`, port 8013). All
eight experiment configs explicitly retain `enable_async: true` and set
`memory_snapshot_mode: load`. Thus async causal inference is present in the
reused 7B-built graphs; the 27B run loads those graphs and does not rebuild
them or issue new memory-construction calls. The MiniLM query encoder uses the
documented CPU-only `.venv-amem` PyTorch build. The launcher sets
`CUDA_VISIBLE_DEVICES=0` so local embedding is constrained to GPU 0 if this
environment is later changed to a CUDA-enabled build.

HotpotQA has snapshots for 999 of its 1,000 samples. The missing sample is
`5ac119335542992a796dede4`; its 7B prepare record failed with
`AttributeError("'int' object has no attribute 'lower'")`. Its 7B prediction
is empty and is already scored EM=0/F1=0. The 27B snapshot-load run will retain
that sample as a prepare error with zero score; no snapshot rebuild is needed.
All other snapshot counts match their input graph scope: NQ-Rear, Medical,
Novel, and MSRS-Story each use one shared-corpus snapshot; 2Wiki uses 1,000;
LoCoMo uses 10; MAB-LME uses 5.

The experiment configs are:

| Benchmark | Config |
|---|---|
| HotpotQA | `configs/experiments/magma_docqa_hotpotqa_qwen35_27b_reuse7b_async.yaml` |
| NQ-Rear | `configs/experiments/magma_docqa_nq_rear_qwen35_27b_reuse7b_async.yaml` |
| 2WikiMultiHopQA | `configs/experiments/magma_docqa_twowikimultihopqa_qwen35_27b_reuse7b_async.yaml` |
| GraphRAG-Bench Medical | `configs/experiments/magma_docqa_graphrag_bench_medical_qwen35_27b_reuse7b_async.yaml` |
| GraphRAG-Bench Novel | `configs/experiments/magma_docqa_graphrag_bench_novel_qwen35_27b_reuse7b_async.yaml` |
| MSRS-Story | `configs/experiments/magma_docqa_msrs_story_qwen35_27b_reuse7b_async.yaml` |
| LoCoMo | `configs/experiments/magma_locomo_qwen35_27b_reuse7b_async.yaml` |
| MAB-LME | `configs/experiments/magma_mab_lme_qwen35_27b_reuse7b_async.yaml` |

On 2026-11-19, the serial batch was launched in tmux session
`magma-qwen35-27b-reuse7b-async-20261119`. The combined log is
`/tmp/magma_qwen35_27b_reuse7b_async_20261119.log`. HotpotQA is first; the
remaining seven runs start only after it exits successfully. The exact
launcher and tmux command are:

```bash
tmux new-session -d \\
  -s magma-qwen35-27b-reuse7b-async-20261119 \\
  'cd /home/lhz/code/LLM-KnowledgeArena && \\
   bash scripts/run_magma_qwen35_27b_reuse7b_async.sh \\
   > /tmp/magma_qwen35_27b_reuse7b_async_20261119.log 2>&1'
```

The launcher is `scripts/run_magma_qwen35_27b_reuse7b_async.sh`; it runs the
six DocQA benchmarks, then LoCoMo and MAB-LME, using distinct 2026-11-19 run
IDs. The Qwen3.5-27B endpoint responded on port 8013. All eight prediction
runs completed on 2026-11-19. The `progress` pane remains open on the final
log output. Six DocQA runs have in-run EM/F1 metrics; LoCoMo and MAB-LME
prediction generation completed with zero snapshot-prepare errors, and both
have since completed simplified memory evaluation.

| Benchmark | Samples | Prepare errors | EM | F1 |
|---|---:|---:|---:|---:|
| HotpotQA | 1,000 | 1 | 0.365 | 0.4710 |
| NQ-Rear | 1,000 | 0 | 0.375 | 0.4822 |
| 2WikiMultiHopQA | 1,000 | 0 | 0.359 | 0.3961 |
| GraphRAG-Bench Medical | 1,000 | 0 | 0.000 | 0.1527 |
| GraphRAG-Bench Novel | 1,000 | 0 | 0.015 | 0.1803 |
| MSRS-Story | 260 | 0 | 0.000 | 0.2368 |
| LoCoMo | 10 conversations / 1,540 questions | 0 | 0.1929 | 0.4202 |
| MAB-LME | 5 conversations / 300 questions | 0 | 0.1767 | 0.2578 |

HotpotQA's single error is the known missing 7B snapshot/sample described
above; it remains in the 1,000-sample evaluation with an empty prediction
and zero score.

### Simplified evaluation of Qwen3.5-27B LoCoMo and MAB-LME predictions

The standard `scripts/eval_memory_predictions.sh` wrapper is used with
`/raid5/zhiyangli/model/Qwen2.5-7B-Instruct` served from port 8005. Evaluation
is CPU-only with Hugging Face offline flags. LoCoMo is restricted to
categories 1–4, and MAB-LME uses its default `longmemeval_s` category. The
serial evaluation ran in tmux session
`magma-qwen35-27b-simplify-8005-20261119`; the combined log is
`/tmp/magma_qwen35_27b_reuse7b_simplify_8005_20261119.log`.
It completed successfully. Simplified lexical EM/F1 were 19.29/42.02 for
LoCoMo and 17.67/25.78 for MAB-LME. Reports are
`reports/magma__locomo__qwen35-27b__reuse-7b-async-20261119.memory_eval.{json,md}`
and
`reports/magma__mab_lme__qwen35-27b__reuse-7b-async-20261119.memory_eval.{json,md}`.

```bash
bash scripts/eval_magma_qwen35_27b_reuse7b_simplify_8005.sh
```

A `progress` window was opened in the same tmux session to follow the combined
log:

```bash
tmux new-window -t magma-qwen35-27b-reuse7b-async-20261119 \\
  -n progress \\
  'tail -F /tmp/magma_qwen35_27b_reuse7b_async_20261119.log'
```

At 2026-11-19 07:56 UTC, HotpotQA had reached 585/1,000 samples; the tmux
client was attached to the `progress` window.

