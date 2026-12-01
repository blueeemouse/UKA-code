# I02: A-MEM No-Link-Read

## Status

Implemented as the separate `AMemNoLinkReadMethod` and
`AMemNoLinkReadDocumentQAMethod` readers. The write path is inherited from the
original A-MEM adapter.

## Intervention

I02 uses the original method's knowledge snapshot and disables only the
query-time route that adds `root_memory.links` to the reader candidate pool.
It retains note content, context/keywords/tags, write-time neighbor discovery,
memory evolution, and stored links.

Instead of reducing evidence from roots-plus-neighbors to roots only, it widens
the direct dense root search by the original method's **observed average**
number of de-duplicated link additions:

```text
direct_candidate_limit = top_k + round(mean(n_link_added_per_query))
```

`n_link_added_per_query` is the actual number of non-root notes that enter the
reader candidate pool after de-duplication, equivalently
`n_context_memories - n_retrieved`; it is not the raw link-list length and not
the theoretical per-root maximum. A corpus smaller than the direct limit can
produce fewer candidates.

## Current calibration

The calibration below uses the existing Qwen2.5-7B original A-MEM traces. It
is descriptive evidence for these exact benchmark/model/configuration pairs;
it must be recomputed if the baseline write path, `top_k`, link cap, note
format, or model changes.

| Benchmark | Source trace | Queries | Mean added links | Median | P95 | Mean total candidates | I02 direct limit |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LoCoMo | `amem__locomo__qwen2.5-7b-instruct__seed42__top10__20260721-0411.jsonl` | 1,540 | 20.15 | 21 | 31 | 30.15 | 30 |
| MAB-LME | `amem__mab_lme__qwen2.5-7b-instruct__seed42__top10__20260811-1123.jsonl` | 300 | 22.40 | 22 | 35 | 32.40 | 32 |
| HotpotQA | `amem_docqa__hotpotqa__qwen2.5-7b-instruct__n1000__seed42__top5__20260818-1547.jsonl` | 1,000 | 3.38 | 3 | 5 | 8.36 | 8 |

LoCoMo's added-link count ranges from 0 to 43, so a fixed `K=30` matches the
overall mean candidate count rather than every individual query. The I02
implementation requires `direct_candidate_limit` to be supplied explicitly by
the benchmark experiment; it never derives the former 110/55 theoretical cap.
For MAB-LME, the corresponding calibrated value is `K=32`; its added-link
count ranges from 4 to 42 in the profiling trace.

## Answer-context protocol by benchmark

- **LoCoMo / conversation memory:** retain the current A-MEM protocol with no
  answer-context truncation. In the calibration trace, answer prompt tokens
  were mean 2,876, P95 4,324, and maximum 6,035; none approached a 28k input
  threshold. The optional generic fitting code remains disabled.
- **HotpotQA / document QA:** retain the existing `AMemDocumentQAMethod`
  tokenizer-aware fitting with `answer_input_budget_tokens=28000`. Both its
  original baseline and I02 use the same fitting policy, preserving the
  established document-QA context-window safeguard.

This compares link-provided candidates against direct semantic candidates at a
matched average candidate capacity. It is not a comparison that merely removes
context. Candidate capacity does not guarantee equal evidence token length, so
candidate and sent-context token distributions must still be reported.

## Code boundary

- New implementation: `src/ragbench/methods/memory/amem_no_link_read.py`.
- I02 temporarily supplies its calibrated direct candidate limit to the
  inherited reader and forces `expand_linked_neighbors=false`.
- The original `AMemMemoryMethod` and `AMemDocumentQAMethod` retain baseline
  behavior.

## Required trace fields

The snapshot-capable baseline reader records root note IDs/source-ID groups and
the actual linked note IDs/source-ID groups. I02 records its direct note
IDs/source-ID groups, together with the read mode, baseline root `top_k`,
direct candidate cap, actual direct candidate count, and `n_link_expanded=0`.
Thus a post-run join by sample/query and fixed snapshot can report the removed
link-source IDs and inserted direct-source IDs; these are not inferred from a
raw link-list. When input fitting is enabled (HotpotQA), traces also record the
complete retrieved evidence, sent note IDs, partial-note usage, dropped ranks,
and request/context token audits.

## Optional fixed prepare snapshots

I02 supports `memory_snapshot_mode: save|load` and `memory_snapshot_dir`. A
saved snapshot contains the post-evolution notes, note order, note-to-source
mapping, the original semantic retrieval corpus, and its precomputed vectors.
Loading validates the sample input fingerprint and embedding-model identifier,
then restores those artifacts without invoking `add_note`, memory evolution, or
the memory LLM. The query embedding model is still loaded to embed questions.

### Snapshot path and provenance convention

The snapshot directory is an explicit experiment configuration field. All
formal paired runs use the common root
`/raid5/zhiyangli/LLM-KnowledgeArena-Results/amem_snapshots/`, with one
dataset/model subdirectory:

| Dataset | Snapshot directory | Build configuration |
| --- | --- | --- |
| LoCoMo | `/raid5/zhiyangli/LLM-KnowledgeArena-Results/amem_snapshots/locomo/qwen25-7b-instruct/` | `configs/experiments/amem_snapshot_build_locomo.yaml` |
| LoCoMo + no-link temporal | `/raid5/zhiyangli/LLM-KnowledgeArena-Results/amem_snapshots/locomo/qwen25-7b-instruct-temporal/` | `configs/experiments/amem_no_link_temporal_snapshot_build_locomo.yaml` |
| MAB-LME + no-link temporal | `/raid5/zhiyangli/LLM-KnowledgeArena-Results/amem_snapshots/mab_lme/qwen25-7b-instruct-temporal/` | `configs/experiments/amem_no_link_temporal_snapshot_build_mab_lme.yaml` |
| HotpotQA | `/raid5/zhiyangli/LLM-KnowledgeArena-Results/amem_snapshots/hotpotqa/qwen25-7b-instruct/` | `configs/experiments/amem_docqa_hotpotqa_snapshot_build.yaml` |

The HotpotQA snapshot build is complete: 1,000 matching `.json`/`.npz` pairs
with zero prepare errors. The formal I02 load run is:

```bash
TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 \
.venv-amem/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/amem_docqa_i02_no_link_read_hotpotqa.yaml \
  --llm-base-url http://127.0.0.1:8009/v1 \
  --memory-llm-base-url http://127.0.0.1:8009/v1 \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id amem_docqa_i02_no_link_read__hotpotqa__qwen25-7b__llm8009__snapshot-load
```

The paired I01 run uses the same snapshot with answer/memory LLM endpoint
`http://127.0.0.1:8006/v1` and run ID
`amem_docqa_i01_raw_key__hotpotqa__qwen25-7b__llm8006__snapshot-load`.

The corresponding baseline-load and I02-load configurations use exactly the
same directory as their build configuration. The 8012 smoke tests deliberately
use the isolated temporary directory
`/tmp/amem_i02_hotpotqa_snapshot_smoke_8012/`; it is not a formal result
location and must not be mixed with the HotpotQA production snapshots.

### Formal snapshot-build commands

The following are the exact commands used to create the fixed snapshots. Both
commands use the project `.venv-amem` environment and explicitly point memory
and answer LLM requests to the selected local vLLM endpoint. The environment's
PyTorch build is CPU-only, so no `CUDA_VISIBLE_DEVICES` assignment is used.

LoCoMo was run with the classic category filter `[1, 2, 3, 4]`, which excludes
c5 through the experiment configuration:

```bash
TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 \
.venv-amem/bin/python -u scripts/run_amem_locomo.py \
  --config configs/experiments/amem_snapshot_build_locomo.yaml \
  --run-id amem-snapshot-build-locomo-qwen25-7b-gpu4 \
  --llm-base-url http://localhost:8010/v1 \
  --memory-llm-base-url http://localhost:8010/v1 \
  > /tmp/amem-formal-locomo-gpu4.log 2>&1
```

LoCoMo artifacts were written under
`/raid5/zhiyangli/LLM-KnowledgeArena-Results/`, and its snapshots are in the
`locomo/qwen25-7b-instruct/` subdirectory.

HotpotQA was run over all 1,000 configured validation samples:

```bash
TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 \
.venv-amem/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/amem_docqa_hotpotqa_snapshot_build.yaml \
  --run-id amem-snapshot-build-hotpotqa-qwen25-7b-8008 \
  --llm-base-url http://localhost:8008/v1 \
  --memory-llm-base-url http://localhost:8008/v1 \
  > /tmp/amem-formal-hotpotqa-8008.log 2>&1
```

HotpotQA artifacts are written under the same result root, with snapshots in
the `hotpotqa/qwen25-7b-instruct/` subdirectory. The long-running command is
managed in tmux session `amem-formal-hotpotqa-8008`, window `progress` displays
`/tmp/amem-formal-hotpotqa-8008.log`.

Each sample is stored as a matching pair
`{sample_id}__{input_fingerprint[:16]}.json` and
`{sample_id}__{input_fingerprint[:16]}.npz`. The JSON records the full input
fingerprint, sample ID, embedding model, note/source map, and vector filename;
the prepare trace additionally records `memory_snapshot_mode`, the exact JSON
path, and the full input fingerprint. Consequently, a result can be traced
back to the dataset, model, snapshot directory, and exact post-evolution
memory state used by the run.

For a formal paired comparison, create snapshots with the snapshot-capable
baseline method in `save` mode, then run `AMemSnapshot*Method` (baseline) and
`AMemNoLinkRead*Method` (I02) in `load` mode from the same directory. Both
classes now expose the same snapshot protocol; experiment YAMLs wire this
three-step build/baseline/I02 sequence for HotpotQA and LoCoMo.

The no-link temporal reader extends this protocol with a sidecar named
`{sample_id}__{input_fingerprint[:16]}.temporal.json`. It stores one validated
`valid_at`/`invalid_at` annotation per A-MEM note, plus the observation time,
status, and extraction error if any. Temporal extraction is performed only in
`save`/`off` preparation; `load` restores the sidecar together with the A-MEM
snapshot and makes zero temporal-extraction calls. The temporal sidecar does
not modify notes, embeddings, links, or the calibrated I02 candidate set.
