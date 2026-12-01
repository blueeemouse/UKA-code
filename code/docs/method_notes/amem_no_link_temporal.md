# A-MEM No-Link Temporal

## Overview

`amem_no_link_temporal` is an additive A-MEM instance that combines two
reader-side choices:

1. retrieve a calibrated number of dense candidates directly, without reading
   `root_memory.links`; and
2. extract Zep-style temporal annotations from each prepared A-MEM note.

The instance is named by its behavior rather than by an ablation ID. It is
implemented as `AMemNoLinkTemporalMethod` with
`AMemNoLinkTemporalConfig` in
`src/ragbench/methods/memory/amem_temporal.py`.

The same temporal layer is also exposed as the separate baseline reader
`AMemTemporalMethod` with `AMemTemporalConfig`. It inherits the original
A-MEM root-plus-linked-neighbor read policy, while
`AMemNoLinkTemporalMethod` keeps the calibrated direct-dense no-link policy.
The baseline configuration is `configs/methods/amem_temporal.yaml`.

## Read policy

The write/evolution path remains the original A-MEM path. At query time, link
expansion is disabled and the dense candidate limit is set explicitly by the
benchmark configuration:

```text
top_k = 10
LoCoMo direct_candidate_limit = 30
MAB-LME direct_candidate_limit = 32
```

The limits match the observed mean number of link-added candidates in the
corresponding original A-MEM traces:

| Benchmark | Mean link-added candidates | Direct dense limit |
| --- | ---: | ---: |
| LoCoMo | 20.15 | 30 |
| MAB-LME | 22.40 | 32 |

For the document-QA extension, `top_k` remains the established A-MEM DocQA
value of 5. Only `direct_candidate_limit` changes, using the same
`top_k + round(mean(n_context_memories - n_retrieved))` rule:

| Benchmark | Original A-MEM trace | Mean added links | Direct dense limit |
| --- | --- | ---: | ---: |
| HotpotQA | `amem_docqa__hotpotqa__qwen2.5-7b-instruct__n1000__seed42__top5__20260818-1547` | 3.377 | 8 |
| 2WikiMultihopQA | `amem_docqa__2wikimultihopqa-dev__qwen2.5-7b-instruct__n1000__seed42__top5__20260820-1728` | 3.058 | 8 |
| GraphRAG-Bench medical | `amem_docqa__graphrag_bench_medical__qwen2.5-7b-instruct__n1000__seed42__top5__20260822-1759` | 13.602 | 19 |
| GraphRAG-Bench novel | `amem_docqa__graphrag_bench_novel__qwen2.5-7b-instruct__n1000__seed42__top5__20260822-2013` | 16.263 | 21 |
| MSRS-Story | `amem_docqa__msrs_story__qwen25-7b__full__8007__20260913_retry` | 18.955 | 24 |
| NQ-REAR | `amem_docqa__nq_rear__qwen25-7b__full__8006__20260910` | 9.292 | 14 |

The MSRS trace supplied 243 successful query traces from a 260-sample run;
its value is therefore a provisional calibration and should be reported with
that coverage caveat.

These calibrated `direct_candidate_limit` values apply only to the No-Link
reader. The paired baseline-temporal DocQA control uses
`configs/methods/amem_temporal_docqa.yaml` with `top_k=5`,
`expand_linked_neighbors=true`, and `max_linked_neighbors=10`; it does not
use a direct-candidate cap. Thus the comparison is between average-equivalent
dense retrieval (No-Link + Temporal) and the original root-plus-link policy
(A-MEM + Temporal), while keeping the same DocQA root `top_k=5`.

The QA runs use separate prepare caches so they cannot be confused with the
conversation-memory snapshots:

| Dataset | QA temporal snapshot directory |
| --- | --- |
| HotpotQA | `/raid5/zhiyangli/LLM-KnowledgeArena-Results/amem_snapshots/hotpotqa/qwen25-7b-instruct-temporal-docqa/` |
| 2WikiMultihopQA | `/raid5/zhiyangli/LLM-KnowledgeArena-Results/amem_snapshots/2wikimultihopqa/qwen25-7b-instruct-temporal-docqa/` |
| GraphRAG-Bench medical | `/raid5/zhiyangli/LLM-KnowledgeArena-Results/amem_snapshots/graphrag_bench_medical/qwen25-7b-instruct-temporal-docqa/` |
| GraphRAG-Bench novel | `/raid5/zhiyangli/LLM-KnowledgeArena-Results/amem_snapshots/graphrag_bench_novel/qwen25-7b-instruct-temporal-docqa/` |
| MSRS-Story | `/raid5/zhiyangli/LLM-KnowledgeArena-Results/amem_snapshots/msrs_story/qwen25-7b-instruct-temporal-docqa/` |
| NQ-REAR | `/raid5/zhiyangli/LLM-KnowledgeArena-Results/amem_snapshots/nq_rear/qwen25-7b-instruct-temporal-docqa/` |

Temporal annotations do not filter, rerank, invalidate, or expand the
retrieval candidate set in this first version. They are appended to retrieved
memory text and exposed in retrieved-document metadata for the answer prompt
and trace analysis.

## Document-QA extension

The QA instance is implemented separately as
`AMemNoLinkTemporalDocumentQAMethod` with
`AMemNoLinkTemporalDocumentQAConfig`. It reuses the original A-MEM DocQA
ingestion, tokenizer-aware answer-context fitting, and baseline answer
prompt. The temporal layer only appends normalized fields to a retrieved note
when extraction finds a date or interval; a note with no extracted time is
rendered exactly as ordinary A-MEM content.

The six QA experiment files are:

- `configs/experiments/amem_no_link_temporal_docqa_hotpotqa.yaml`
- `configs/experiments/amem_no_link_temporal_docqa_twowikimultihopqa.yaml`
- `configs/experiments/amem_no_link_temporal_docqa_graphrag_bench_medical.yaml`
- `configs/experiments/amem_no_link_temporal_docqa_graphrag_bench_novel.yaml`
- `configs/experiments/amem_no_link_temporal_docqa_msrs_story.yaml`
- `configs/experiments/amem_no_link_temporal_docqa_nq_rear.yaml`

The full QA rerun is launched sequentially against Qwen2.5-7B-Instruct on
port 8008 with the same `.venv-amem` environment as the established A-MEM QA
runs. That environment has `torch 2.4.1+cpu`, so the local
`all-MiniLM-L6-v2` embedding actually runs on CPU; setting
`CUDA_VISIBLE_DEVICES=4` at launch has no effect and is not part of the
effective compute configuration. The reproducible queue script is
`scripts/run_amem_no_link_temporal_docqa_8008.sh`; its run IDs use the
`amem_no_link_temporal_docqa__<dataset>__qwen25-7b__llm8008__seed42__top5__20261009`
prefix. This rerun starts HotpotQA from the complete 1,000-sample dataset,
thereby replacing the earlier 455-sample partial run, and then processes
2WikiMultihopQA, GraphRAG-Bench medical, GraphRAG-Bench novel, MSRS-Story, and
NQ-REAR.

Each configuration uses `memory_snapshot_mode: save`. Thus the run produces
the prediction/trace files as well as the complete prepare artifact under the
dataset-specific directory in the table above. Existing partial HotpotQA
files are overwritten by the same sample/fingerprint names as the full rerun
reaches them; the new run ID keeps the old partial prediction file separately
identifiable.

## Completed QA results and baseline comparison

The following five runs have completed; NQ-REAR is still excluded because its
9,633-document shared-corpus prepare is ongoing. The baseline is the existing
Qwen2.5-7B A-MEM DocQA run for the same benchmark. HotpotQA and 2Wiki use
lexical EM/F1; GraphRAG-Bench and MSRS-Story use F1/ROUGE-L.

| Benchmark | n | A-MEM baseline metric-1 / metric-2 (%) | No-Link + Temporal metric-1 / metric-2 (%) | Delta metric-1 (pp) | Temporal run |
| --- | ---: | ---: | ---: | ---: | --- |
| HotpotQA | 1,000 | 51.90 / 65.44 | 52.10 / 64.52 | -0.92 | [`metrics`](</raid5/zhiyangli/LLM-KnowledgeArena-Results/metrics/amem_no_link_temporal_docqa__hotpotqa__qwen25-7b__llm8008__seed42__top5__20261009.json>) |
| 2WikiMultihopQA | 1,000 | 39.50 / 47.64 | 39.20 / 47.73 | +0.09 | [`metrics`](</raid5/zhiyangli/LLM-KnowledgeArena-Results/metrics/amem_no_link_temporal_docqa__2wikimultihopqa-dev__qwen25-7b__llm8008__seed42__top5__20261009.json>) |
| GraphRAG-Bench medical | 1,000 | 27.21 / 25.63 | 27.76 / 26.06 | +0.55 | [`metrics`](</raid5/zhiyangli/LLM-KnowledgeArena-Results/metrics/amem_no_link_temporal_docqa__graphrag_bench_medical__qwen25-7b__llm8008__seed42__top5__20261009.json>) |
| GraphRAG-Bench novel | 1,000 | 25.67 / 23.97 | 26.68 / 24.42 | +1.01 | [`metrics`](</raid5/zhiyangli/LLM-KnowledgeArena-Results/metrics/amem_no_link_temporal_docqa__graphrag_bench_novel__qwen25-7b__llm8008__seed42__top5__20261009.json>) |
| MSRS-Story | 260 | 28.90 / 16.28 | 28.94 / 16.38 | +0.04 F1 | [`metrics`](</raid5/zhiyangli/LLM-KnowledgeArena-Results/metrics/amem_no_link_temporal_docqa__msrs_story__qwen25-7b__llm8008__seed42__top5__20261009.json>) |

For HotpotQA and 2Wiki, the two columns are EM/F1. For GraphRAG-Bench and
MSRS-Story, they are F1/ROUGE-L. Relative to the corresponding A-MEM baseline,
the temporal/no-link reader therefore does not show a systematic QA drop in
these completed runs: HotpotQA is down 0.92 F1 points, 2Wiki is flat, both
GraphRAG subsets improve, and MSRS-Story is effectively unchanged.

### Runtime and token accounting

The resource comparison below uses the completed prediction traces. Prepare
latency is total memory construction time (one value per QA sample for
HotpotQA/2Wiki and one shared-corpus value for the other three). QA latency is
the mean per-question trace latency. Tokens in the final column are answer
request prompt plus completion tokens.

| Benchmark | Prepare latency: baseline → temporal | Mean QA latency: baseline → temporal | Answer tokens: baseline → temporal | Temporal-only prepare tokens |
| --- | ---: | ---: | ---: | ---: |
| HotpotQA | 10.95 h → 19.33 h (+76.6%) | 209.5 → 295.4 ms (+41.0%) | 1.990M → 2.836M (+42.5%) | 4.905M |
| 2WikiMultihopQA | 9.45 h → 17.14 h (+81.3%) | 220.1 → 310.4 ms (+41.1%) | 2.026M → 2.899M (+43.1%) | 4.848M |
| GraphRAG-Bench medical | 2.00 h → 2.34 h (+17.1%) | 825.6 → 1,110.4 ms (+34.5%) | 9.942M → 11.400M (+14.7%) | 0.486M |
| GraphRAG-Bench novel | 7.16 h → 8.86 h (+23.8%) | 1,145.6 → 1,458.9 ms (+27.3%) | 11.430M → 12.648M (+10.7%) | 2.451M |
| MSRS-Story | 2.33 h → 2.98 h (+28.1%) | 5,016.1 → 5,574.5 ms (+11.1%) | 5.869M → 6.505M (+10.8%) | 1.358M |

The temporal-only prepare column is the sum of
`temporal_extraction_prompt_tokens` and
`temporal_extraction_completion_tokens`; it is the direct token cost of the
new extraction stage. The temporal prepare totals, including the unchanged
A-MEM memory-LLM tokens, are approximately 31.30M, 29.35M, 4.21M, 19.59M,
and 10.53M for the five rows respectively. The top-level `prepare_*_tokens`
fields in the new metrics JSON currently do not propagate these per-trace
values, so the table is deliberately derived from the trace `extra` fields.

These latency numbers are operational rather than a strict controlled timing
ablation: the historical baselines used earlier 7B server runs, whereas the
new instance used port 8008. The performance comparison uses the same dataset
protocol and sample counts, but latency should not be interpreted as a pure
port-independent causal effect.

QA datasets do not provide a conversation query timestamp. The A-MEM
document adapter therefore does not fabricate one; extraction uses the
available A-MEM observation timestamp only as a reference for resolving
relative expressions. The source document's explicit absolute dates remain
the only basis for `valid_at`/`invalid_at`. If extraction fails or returns
`null`, the QA run continues with the original no-link note.

This boundary matches the existing Zep document-QA path: it assigns all
coeval reference documents a fixed reference time (`2024-01-01`), lets
Graphiti produce temporal fields during graph extraction/search, and does not
add an adapter-side temporal filter or reranker. Zep's QA answer context is
still assembled from its per-granularity edges/nodes/episodes result limits;
the A-MEM QA extension keeps the A-MEM DocQA context protocol instead.

## Temporal extraction

Preparation performs one structured extraction request per A-MEM note. The
extractor returns:

```json
{"valid_at": "<ISO-8601 UTC timestamp or null>",
 "invalid_at": "<ISO-8601 UTC timestamp or null>"}
```

Relative expressions are resolved against the note observation time when that
time is available. Unclear or unresolvable temporal information becomes
`null`; it is not inferred from storage order. No confidence score is used,
and A-MEM note content, embeddings, links, and evolution history are not
modified.

Each annotation also records `reference_time`, `status`, and an optional
extraction error. Possible statuses include `ok`, `no_temporal`,
`invalid_output`, and `failed`. Extraction failures degrade to the normal
no-link reader behavior for that note.

## Snapshot reuse

When `memory_snapshot_mode: save`, preparation writes:

- the normal A-MEM snapshot pair: `.json` and `.npz`;
- a temporal sidecar: `.temporal.json`.

The sidecar is keyed by the same sample input fingerprint as the A-MEM
snapshot. With `memory_snapshot_mode: load`, both artifacts are restored and
temporal extraction is skipped. This permits answer-only reruns and paired
comparisons without repeating A-MEM evolution or temporal extraction.

### Snapshot directory map

The ordinary A-MEM snapshot directory and the no-link temporal snapshot
directory are intentionally separate. The temporal directory is a combined
directory: it contains the ordinary A-MEM `.json`/`.npz` pair plus the
`.temporal.json` sidecar.

Although the LoCoMo and MAB-LME directories below were built through the
no-link temporal class, the saved prepare state is reader-policy agnostic: it
contains the post-evolution notes, links, embeddings, and temporal sidecar.
The baseline temporal class can load the same directory and differ only at
query time by restoring root-plus-link expansion.

| Dataset | Ordinary A-MEM snapshot directory | No-link temporal snapshot directory |
| --- | --- | --- |
| LoCoMo | `/raid5/zhiyangli/LLM-KnowledgeArena-Results/amem_snapshots/locomo/qwen25-7b-instruct/` | `/raid5/zhiyangli/LLM-KnowledgeArena-Results/amem_snapshots/locomo/qwen25-7b-instruct-temporal/` |
| MAB-LME | `/raid5/zhiyangli/LLM-KnowledgeArena-Results/amem_snapshots/mab_lme/qwen25-7b-instruct/` | `/raid5/zhiyangli/LLM-KnowledgeArena-Results/amem_snapshots/mab_lme/qwen25-7b-instruct-temporal/` |

The current MAB-LME formal run writes to the last column. Each temporal
directory should contain matching files with the same sample/fingerprint stem:

```text
{sample_id}__{input_fingerprint[:16]}.json
{sample_id}__{input_fingerprint[:16]}.npz
{sample_id}__{input_fingerprint[:16]}.temporal.json
```

## Configurations

The method definition is:

```text
configs/methods/amem_no_link_temporal.yaml
```

Main benchmark configurations:

- `configs/experiments/amem_no_link_temporal_locomo.yaml`
- `configs/experiments/amem_no_link_temporal_mab_lme.yaml`

Snapshot build/load configurations are provided as:

- `amem_no_link_temporal_snapshot_build_{locomo,mab_lme}.yaml`
- `amem_no_link_temporal_snapshot_load_{locomo,mab_lme}.yaml`
- `amem_temporal_snapshot_load_{locomo,mab_lme}.yaml` for the paired baseline
  A-MEM + temporal reader

The 8008 smoke configurations use `max_turns: 2` only to bound the cost of a
connectivity check. Formal configurations do not set `max_turns` and process
the complete benchmark samples.

## LoCoMo formal run

The current formal LoCoMo snapshot-building run uses Qwen2.5-7B-Instruct on
port 8008:

```bash
TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 \
.venv-amem/bin/python -u scripts/run_amem_locomo.py \
  --config configs/experiments/amem_no_link_temporal_snapshot_build_locomo.yaml \
  --llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct \
  --llm-base-url http://127.0.0.1:8008/v1 \
  --memory-llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct \
  --memory-llm-base-url http://127.0.0.1:8008/v1 \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id amem_no_link_temporal_snapshot_build__locomo__qwen25-7b__llm8008__seed42__top10__20260929
```

The detached session is `amem-no-link-temporal-locomo-8008`; its log is
`/tmp/amem-no-link-temporal-locomo-8008.log`. Snapshots are written under:

```text
/raid5/zhiyangli/LLM-KnowledgeArena-Results/
  amem_snapshots/locomo/qwen25-7b-instruct-temporal/
```

For this run, the exact provenance is:

```text
run_id:
  amem_no_link_temporal_snapshot_build__locomo__qwen25-7b__llm8008__seed42__top10__20260929
memory_snapshot_dir:
  /raid5/zhiyangli/LLM-KnowledgeArena-Results/amem_snapshots/locomo/qwen25-7b-instruct-temporal/
snapshot artifacts:
  {sample_id}__{input_fingerprint[:16]}.json
  {sample_id}__{input_fingerprint[:16]}.npz
  {sample_id}__{input_fingerprint[:16]}.temporal.json
```

The first two files are the A-MEM snapshot pair; the `.temporal.json` file is
the temporal annotation sidecar and must be kept with the pair for a complete
`memory_snapshot_mode: load` rerun.

The formal MAB-LME snapshot-building run has completed with the following
provenance:

```text
run_id:
  amem_no_link_temporal_snapshot_build__mab_lme__qwen25-7b__llm8008__seed42__top10__20260930
memory_snapshot_dir:
  /raid5/zhiyangli/LLM-KnowledgeArena-Results/amem_snapshots/mab_lme/qwen25-7b-instruct-temporal/
metrics:
  /raid5/zhiyangli/LLM-KnowledgeArena-Results/metrics/amem_no_link_temporal_snapshot_build__mab_lme__qwen25-7b__llm8008__seed42__top10__20260930.json
```

It contains 5 samples and 300 questions, with zero preparation errors. The
snapshot directory contains 15 artifacts: three files per sample (A-MEM JSON,
A-MEM vectors, and temporal sidecar).

## Simplified evaluation

The completed MAB-LME predictions were simplified with the same Qwen2.5-7B
Instruct endpoint on port 8008:

```bash
CUDA_VISIBLE_DEVICES='' TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 \
bash scripts/eval_memory_predictions.sh \
  --benchmark mab_lme \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/amem_no_link_temporal_snapshot_build__mab_lme__qwen25-7b__llm8008__seed42__top10__20260930.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --simplify \
  --simplify-base-url http://127.0.0.1:8008/v1 \
  --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

The report is
`/raid5/zhiyangli/LLM-KnowledgeArena-Results/reports/amem_no_link_temporal_snapshot_build__mab_lme__qwen25-7b__llm8008__seed42__top10__20260930.memory_eval.json`.
For all 300 questions, the simplified scores are:

| Metric | Score |
| --- | ---: |
| Exact match | 0.2033 |
| F1 | 0.3804 |
| ROUGE-L F1 | 0.3778 |
| BERTScore F1 | 0.4769 |
| Semantic similarity | 0.7227 |

## Trace fields

Preparation traces include temporal extraction call/retry/failure counts,
counts of notes with temporal information, token usage, snapshot mode/path,
and the A-MEM prepare statistics. Query traces include the direct candidate
limit, selected note IDs/source groups, `n_link_expanded=0`, and temporal
metadata for retrieved notes.

## Current scope

### TCR variants: per-question direct counts and A-MEM prompt

The per-question direct variant uses the original A-MEM trace field
`extra.n_context_memories` as the dense retrieval count for the matching
question. Build the mapping before inference with
`scripts/build_amem_context_count_map.py`. The checked-in-source traces used
for the current 7B main-table A-MEM runs produce these shared result files:

| Benchmark | Source A-MEM trace | Mapping file | Entries |
| --- | --- | --- | ---: |
| LoCoMo | `amem__locomo__qwen2.5-7b-instruct__seed42__top10__20260721-0411.jsonl` | `/raid5/zhiyangli/LLM-KnowledgeArena-Results/metadata/amem_context_counts_locomo.json` | 1,540 |
| MAB-LME | `amem__mab_lme__qwen2.5-7b-instruct__seed42__top10__20260811-1123.jsonl` | `/raid5/zhiyangli/LLM-KnowledgeArena-Results/metadata/amem_context_counts_mab_lme.json` | 300 |

Mapping keys are `sample_id::qid`, since MAB-LME qids repeat across samples.
At inference the wrapper looks up the count for each Query and fails on a
missing key; it does not silently fall back to a fixed limit. The generated
workspace copies are `results/metadata/amem_context_counts_{locomo,mab_lme}.json`.
The maps were copied to the shared paths above for experiment use.

The experiment configs are
`amem_no_link_temporal_per_query_snapshot_load_{locomo,mab_lme}.yaml` and
`amem_temporal_amem_prompt_snapshot_load_{locomo,mab_lme}.yaml`. The latter
keeps linked A-MEM retrieval and temporal note annotations while using the
original A-MEM answer prompt. Both variants load the existing temporal
snapshots and use separate run names.

#### Full 7B results and artifacts (2026-11-21)

All four runs used Qwen2.5-7B-Instruct on port 8005, `.venv-amem`, the
existing temporal snapshots, and serial execution. Simplification used
Qwen2.5-7B-Instruct on the same endpoint via `.venv-eval` and
`eval_memory_predictions.sh --simplify`. Scores below are simplified lexical
metrics in percent; LoCoMo categories 1-4 and all 300 MAB-LME questions were
included.

| Variant | Benchmark | n | EM | F1 | ROUGE-L F1 | Run ID |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| TCR + A-Mem prompt | LoCoMo | 1,540 | 14.94 | 33.65 | 33.78 | `tcr_amem_prompt__locomo__qwen25-7b__llm8005__seed42__top10__20261121` |
| TCR per-query direct | LoCoMo | 1,540 | 16.36 | 40.36 | 40.49 | `tcr_per_query__locomo__qwen25-7b__llm8005__seed42__top10__20261121` |
| TCR + A-Mem prompt | MAB-LME | 300 | 17.67 | 34.45 | 33.01 | `tcr_amem_prompt__mab_lme__qwen25-7b__llm8005__seed42__top10__20261121` |
| TCR per-query direct | MAB-LME | 300 | 22.33 | 39.12 | 38.76 | `tcr_per_query__mab_lme__qwen25-7b__llm8005__seed42__top10__20261121` |

LoCoMo category F1 (1/2/3/4) was 30.51/22.24/13.70/41.33 for TCR + A-Mem
prompt and 30.62/39.89/21.17/46.00 for TCR per-query direct.

The metrics artifacts also record query-time cost. “Input tok./q.” is the
inference prompt-token total divided by the number of questions; “total
tok./q.” includes prompt and completion tokens. Latency is the mean per-query
inference latency. Prepare used `memory_snapshot_mode=load`, so the prepare
latency below is snapshot-load overhead and prepare LLM token counts are zero;
it excludes the original snapshot construction cost.

| Variant | Benchmark | Input tok./q. | Total tok./q. | Mean latency (ms/q) | Snapshot-load prepare latency (s total) |
| --- | --- | ---: | ---: | ---: | ---: |
| TCR + A-Mem prompt | LoCoMo | 5,439.0 | 5,455.9 | 642.4 | 5.11 |
| TCR per-query direct | LoCoMo | 5,008.6 | 5,063.5 | 1,040.3 | 4.79 |
| TCR + A-Mem prompt | MAB-LME | 12,635.7 | 12,657.5 | 1,385.6 | 5.23 |
| TCR per-query direct | MAB-LME | 10,883.1 | 10,948.8 | 1,776.8 | 5.36 |

For each run ID, the matching artifacts are under
`/raid5/zhiyangli/LLM-KnowledgeArena-Results/{predictions,traces,metrics,reports,logs}/`:
`<run_id>.jsonl` in predictions and traces, `<run_id>.json` in metrics,
`<run_id>.memory_eval.json` and `<run_id>.memory_eval.md` in reports, and
`<run_id>.config.json` in logs. The resolved configs record the selected
method config, snapshot path, answer endpoint, and run ID. All four runs
completed with full question coverage and zero answer or prepare errors.

The simplification command pattern was:

```bash
CUDA_VISIBLE_DEVICES='' TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 \
bash scripts/eval_memory_predictions.sh \
  --benchmark <locomo|mab_lme> \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/<run_id>.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --simplify --simplify-base-url http://127.0.0.1:8005/v1 \
  --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

This instance intentionally does not implement temporal fact versioning,
invalidation, temporal filtering, or temporal reranking. Those would be
separate follow-up additions. The current experiment isolates the effect of
adding normalized temporal information to an otherwise fixed no-link reader.
