# ETC HotpotQA smoke reproduction

Source: `/raid5/zhiyangli/CompareMethod/ETC`, commit
`facd465538d91a3c9017f002fe235aefb96389b8`.

The adapter executes the author's `Generator.generate`, `ETC.inference`,
`hallucination_check`, and `generate_retrieve_qry` directly. It preserves token
entropy, content-word first/second differences, dynamic smoothing, attention
weighting, threshold 1.3 (positive, not absolute), 128-token generation limit,
top-35 query words, top-3 retrieval, and the first eight original Hotpot demos.

This is a Qwen2.5-7B-Instruct / HotpotQA **distractor adaptation**, not a claim
of reproducing the paper's global-Wikipedia scores. Each sample indexes only
its provided context documents with BM25S 0.2.0 defaults (title + text); retrieval
returns document text. The original retriever uses Elasticsearch best_fields
BM25 over a global Wikipedia index, so both scope and lexical ranking differ.
No gold answer or supporting-fact selection is used in inference.

ETC needs full-vocabulary generation scores and attention tensors. It runs a
local bf16 model with eager attention on physical GPU7, not through a chat API.
The two redundant author model loads share one instance. Decoding is greedy,
seed 0. Qwen's byte-BPE boundary is `Ġ`; the author's Llama-specific boundary
selection and indexing an empty no-BOS token sequence are adapted. The original
prompt formatting is retained without adding a chat template.

The baseline `--answer-mode author` scoring executes the original `regenerate_answer` function from
`evaluate_.py` (including its optional 20-token continuation) and
`HotpotQA.get_real_prediction`. Extracting only that function avoids the
upstream evaluator's import of the nonexistent `COVID` class. Generation token
counts include the optional evaluation continuation; attention-only forwards
are not counted as additional generated tokens.

## Run

```bash
python -m venv --system-site-packages .venv-etc
.venv-etc/bin/python -m pip install -r configs/experiments/etc-smoke-requirements.txt
CUDA_VISIBLE_DEVICES=GPU-c384d0e7-f210-c5d6-052d-7396cb611a50 \
  HF_HUB_OFFLINE=1 .venv-etc/bin/python scripts/run_etc_hotpotqa.py \
  --answer-mode shared_short --n 5 --run-id etc_hotpotqa_shared_short_new_run
```

Use a fresh run ID for every execution; existing result files are protected.
Predictions, metrics and full traces are written under
`/raid5/zhiyangli/LLM-KnowledgeArena-Results`.
Traces contain source hashes, author demonstrations, all generation prompts
and outputs, word entropies and smoothed differences, attention weights,
retrieval queries/document IDs/texts, counters and final answer extraction.
A smoke run validates execution, not benchmark accuracy. Empty author-parser
answers are reported separately rather than silently replaced.

## Observed smoke results (2026-09-19)

The 1-question gate succeeded but did not retrieve. The first-five-question
smoke then passed with 5 nonempty predictions, no runtime errors, and 14 native
retrievals across 4 questions. Total inference was 49.50 seconds (9.90 seconds
per question), excluding model loading, with 23,408 input and 1,884 output
tokens. EM was 0%; benchmark generic F1 was 31.23%; the author's yes/no-aware
Hotpot F1 was 25.52%. No output cleanup was added to improve scores.

This validates the code path, not accuracy reproduction. Verbose answer spans,
incorrect answers and generation of subsequent questions are visible in raw
traces. The original evaluation truncation/extraction rules remain in use.

Run ID: `etc__hotpotqa__qwen25_7b__n5__smoke_20260919`.
Validation and full environment versions: `runs/etc_smoke_20260919/`.


## Shared final-answer prompt (default from 2026-09-19)

`--answer-mode shared_short` is now the default. ARM and ETC both call
`ragbench.methods.short_answer.short_answer_messages`, so their final system
and user message templates are identical. ARM's rendered messages are unchanged.
ETC's author entropy/attention/retrieval prompts remain method-specific. After
ETC finishes, the shared reader consumes the union of documents actually
retrieved, deduplicated in original corpus order, using the Qwen chat template,
greedy decoding, and max_new_tokens=256 (the ARM setting). This **replaces** the
author evaluation continuation/parser with a separate evidence-based answer
call. It is not merely string cleanup. The call is recorded and included in
latency/token totals. No gold, supporting labels, or extra retrieval is used.
If ETC never retrieves, the shared reader receives an empty Documents section;
this can lose useful information from the native draft, which is retained only
in the trace. This matches the shared reader input policy, not a guarantee of
improved answers on every question.

Same-five-question comparison:

| Final answer mode | EM % | Generic F1 % | Total inference s | Mean s/question | Input / output tokens |
|---|---:|---:|---:|---:|---:|
| Author baseline | 0.00 | 31.23 | 49.50 | 9.90 | 23,408 / 1,884 |
| Shared ARM short-answer reader | 40.00 | 52.54 | 50.68 | 10.13 | 25,992 / 1,941 |

All five native raw completions, entropy arrays, trigger decisions, and
retrieval records were verified identical to the baseline (14 retrievals).
The difference is isolated to the final reader. The first zero-retrieval
question regressed from a verbose correct yes to an incorrect no. The
position question still gave an incorrect verbose answer despite the shared
instruction; the instruction is not a format validator. Five samples remain
only a smoke comparison, not a benchmark-quality estimate.

Run: `etc__hotpotqa__qwen25_7b__n5__shared_short_20260919`.
Validation: `runs/etc_smoke_20260919/shared_prompt_validation.json`.
The original results are retained; use `--answer-mode author` to reproduce
that configuration with a fresh run ID.
