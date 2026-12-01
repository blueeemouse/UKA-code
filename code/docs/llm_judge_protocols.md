# LLM-Judge Evaluation Protocols

This document records the LLM-judge design used by this repository for the
current benchmark suite. The implementation is post-processing over existing
prediction JSONL files; it does not change generation, retrieval, or the
deterministic EM/F1/ROUGE-L evaluators.

## Scope

The current scope is:

- Original LoCoMo C1-C4 with the LoCoMo-Refined-style judge as the primary
  protocol; the Mem0-style original-LoCoMo J-score is retained only as a
  diagnostic/comparability protocol;
- MAB-LME;
- HotpotQA;
- 2WikiMultihopQA;
- NQ-REAR;
- MSRS-Story reference-based G-Eval relevance;
- GraphRAG-Bench Medical and Novel.

`nq_open` and `nq_html` are intentionally out of scope.

## Current batch override (2026-09-29)

The currently active cross-benchmark batch uses `unified_llm_score` with the
local `qwen25-32b-judge` endpoint at `http://127.0.0.1:8014/v1`. ETC is
excluded from the active runs. For LoCoMo and MAB-LME, the judge input is the
already-exported simplified prediction JSONL under
`results/llm_judge_inputs_existing_simplified_20260929/`; the raw prediction
artifacts and historical benchmark-native commands below are not the active
batch input. The canonical serial command is recorded in
`docs/llm_judge_batch_commands.md` and
`scripts/queue_post_graphrag_unified_20260929.sh`.

There is one default evaluator per benchmark family. GraphRAG-Bench also
exposes an explicitly named secondary protocol so the official metric remains
the default.

In addition, every benchmark can opt into the cross-benchmark protocol
`unified_llm_score_v1`. This is a separate comparison layer and does not
replace any benchmark's native metric.

| Benchmark | Evaluator | Output range |
| --- | --- | --- |
| Original LoCoMo C1-C4 | LoCoMo-Refined-style binary judge (primary); Mem0-style J-score (diagnostic only) | `{0, 1}` |
| MAB-LME | MAB/LongMemEval-style binary memory judge | `{0, 1}` |
| HotpotQA | Short-QA semantic-match judge | `{0, 1}` |
| 2WikiMultihopQA | Short-QA semantic-match judge | `{0, 1}` |
| NQ-REAR | Short-QA semantic-match judge | `{0, 1}` |
| MSRS-Story | Official-style reference-based G-Eval relevance judge | raw `1-5`; normalized `[0, 1]` and percentage `[0, 100]` |
| GraphRAG-Bench Medical/Novel | Official factuality component (default), or A-RAG-style LLM-Acc | `[0, 1]` |

| Any of the eight benchmarks | `unified_llm_score_v1` (explicit opt-in) | raw `1-5`; normalized `[0, 1]` and percentage `[0, 100]` |

## Cross-benchmark unified 1-5 judge

The unified protocol is intended for one common comparison table across the
eight benchmark families. It is deliberately a correctness/coverage score,
not a lexical-similarity score. Every row supplies the question, reference
answer(s), and generated answer to the same judge prompt. The judge considers
factual correctness, essential-fact coverage, contradictions, and materially
unsupported additions, then returns one discrete score:

```text
5 = fully correct and complete; concise answers are allowed
4 = core answer correct and almost complete; only a minor issue
3 = partially correct, with a substantial omission or mixed correctness
2 = some relevant overlap, but mostly incorrect or substantially incomplete
1 = incorrect, irrelevant, empty, or materially contradictory
```

The exact prompt is versioned in `scripts/eval_memory_llm_judge.py` as
`UNIFIED_LLM_SCORE_PROMPT` and the evaluator identifier is
`unified_llm_score_v1`. The reported normalized score is
`(raw_score_1_5 - 1) / 4`; `score_percent` is the normalized value times 100.
The raw 1-5 score is retained in every row so the transformation is auditable.

Reference handling is fixed as follows: MSRS-Story's multiple reference
summaries are complementary and are judged collectively; multiple references
for QA/memory benchmarks are alternative acceptable candidates, so the answer
does not have to match every alias or formulation. A concise exact entity or
fact can therefore receive 5 when it fully answers the question.

This design is informed by G-Eval's rubric-based 1-5 scoring and by RAGAS's
separation of factual overlap from semantic similarity. It should be reported
as a secondary unified score because a local judge model is prompt- and
model-dependent, and because GraphRAG-Bench's native factuality F1 measures
atomic claim precision/recall rather than the same construct.

Run it for any benchmark with:

```bash
python scripts/eval_memory_llm_judge.py \
  --benchmark graphrag_bench_medical \
  --predictions /path/to/predictions.jsonl \
  --output results/llm_judge/graphrag_medical_unified.jsonl \
  --judge-protocol unified_llm_score \
  --base-url http://127.0.0.1:8014/v1
```

For a manifest suite, set `judge_protocol: unified_llm_score` at the
benchmark block (or on an individual method). The new outputs should be
stored in a new directory; old binary/A-RAG results must not be reused because
the cache key includes the evaluator revision.

## Reference implementations

### Original LoCoMo with a LoCoMo-Refined-style judge

The LoCoMo path keeps this project's existing original LoCoMo data, prediction
files, and C1-C4 evaluation scope. It does not claim to be the official
LoCoMo-Refined benchmark, whose dataset contains cleaned and revised QA items.
Instead, it adapts the judge prompt and decision principles from the public
LoCoMo-Refined implementation:

- Repository: <https://github.com/mem-eval-suite/LoCoMo_refined>
- Prompt and rules: <https://github.com/mem-eval-suite/LoCoMo_refined/blob/main/src/llm_judge.py>
- Runtime reference: <https://github.com/mem-eval-suite/LoCoMo_refined/blob/main/src/llm_judge_runtime.py>

The adopted principles are “inclusive without contradiction, complete without
overreach”, strict time-granularity matching, no unsupported temporal
conversion, complete coverage of required list facts, and rejection of
unsupported extra items. Gold-answer lists are treated as alternative complete
answer candidates. Preference/benefit questions retain the Refined exception
that any one valid reason/aspect is sufficient.

The judge model remains the project's local Qwen2.5-32B-Instruct endpoint,
and the data remain original LoCoMo. Therefore the protocol identifier is
`locomo_refined_style_judge_v1`, not the official `LoCoMo-Refined` benchmark
result. Existing generation outputs do not need to be regenerated; only the
post-hoc LLM judge should be rerun after this prompt change.

#### Mem0-style original-LoCoMo J-score

The repository's LoCoMo data configuration points to the original
`locomo10.json` dataset from Snap Research, and the current judge scope is
already categories 1--4. This matches the public Mem0 benchmark runner, which
downloads the original Snap dataset, calls its metric “J-score”, evaluates
categories 1--4, and excludes category 5 adversarial questions:

- Dataset and runner: <https://raw.githubusercontent.com/mem0ai/memory-benchmarks/main/benchmarks/locomo/run.py>
- Judge prompt: <https://raw.githubusercontent.com/mem0ai/memory-benchmarks/main/benchmarks/locomo/prompts.py>
- Original dataset: <https://github.com/snap-research/locomo>

The Mem0-style prompt is a single pointwise question/gold/generated-answer
judge returning JSON with `reasoning` and `label`. Its important rules are:

- one correct item from a multi-item gold answer is sufficient;
- semantic paraphrases and equivalent referents are accepted;
- additional non-contradictory detail is not penalized;
- dates and durations receive bounded tolerance;
- the normalized score is `1` for `CORRECT` and `0` for `WRONG`.

This differs materially from the current `locomo_refined_style_judge_v1`:

| Aspect | Refined-style currently used | Mem0-style candidate |
| --- | --- | --- |
| Dataset alignment | Original LoCoMo rows, but Refined judging rules | Original LoCoMo rows and original-LoCoMo J-score rules |
| Multi-fact answers | Usually requires complete coverage | Any one correct gold item can suffice |
| Extra details | Unsupported additions can be wrong | Extra non-contradictory detail is generally fine |
| Time | Strict granularity; no relative/absolute conversion | Bounded date/duration tolerance and relative-date equivalence |
| Output | Binary `CORRECT`/`WRONG` | Binary `CORRECT`/`WRONG` with reasoning |

The Mem0 runner also has an optional evidence-aware variant. For this
repository's post-hoc judge, the no-evidence prompt should be the default so
the score depends on the question, gold answer, and generated answer rather
than on method-specific retrieval traces. Evidence-aware judging can be
reported separately only when every method has comparable evidence artifacts.

Although the data are the original LoCoMo rows rather than the separate
LoCoMo-Refined dataset, this project uses the Refined-style decision rules as
its primary LoCoMo judge. The stricter rules provide better discrimination for
missing facts, unsupported additions, and temporal errors. The protocol
identifier is `locomo_refined_style_judge_v1`; it must not be presented as an
official LoCoMo-Refined dataset result.

The Mem0-style protocol (`locomo_mem0_j_score_v1`, selectable with
`--judge-protocol mem0` or `locomo_mem0_j_score`) is retained only for
diagnostic/comparability analysis with papers that report Mem0-style J-scores.
It is not the primary LoCoMo score and should not replace the Refined-style
result in the main table.

#### Initial paired pilot

On 2026-09-29, we evaluated the first 50 C1--C4 rows of three main-table
artifacts with the same `qwen25-32b-judge` model at `http://127.0.0.1:8014/v1`:

| Method | Mem0-style J-score | Refined-style score |
| --- | ---: | ---: |
| Naive RAG | 40% | 18% |
| Mem0 | 72% | 26% |
| Zep | 72% | 36% |

The Mem0-style increase is concentrated in temporal questions and is partly
caused by over-acceptance of date answers. For example, the pilot accepted
`August 27, 2023` for a gold answer of `June 2023`, and `October 13, 2023` for
`July 2023`. These are not desirable consequences of a bounded date tolerance;
they show that the judge model generalized the Mem0 temporal rule too broadly.
The pilot outputs are preserved under
`results/llm_judge/locomo_mem0_pilot/` and
`results/llm_judge/locomo_refined_pilot/`.

Decision: keep `locomo_refined_style_judge_v1` as the LoCoMo primary score.
The raw Mem0-style protocol remains diagnostic/comparability-only because the
pilot accepted clearly incompatible dates and did not distinguish Mem0 from
Zep. On the same pilot, Refined-style ranked the methods `Zep > Mem0 > Naive
RAG`, matching the ordering of the existing full-artifact F1 scores
(`37.43 > 31.92 > 29.48`).

### MAB-LME

The MAB-LME evaluator follows the task-specific judge logic in the official
MemoryAgentBench evaluator:

<https://raw.githubusercontent.com/HUST-AI-HYZ/MemoryAgentBench/main/llm_based_eval/longmem_qa_evaluate.py>

The reference uses question type-specific prompts for single-session,
multi-session, temporal reasoning, knowledge update, preference, and
unanswerable questions. It uses deterministic generation and a short yes/no
completion. We retain the prompt and decision logic, but use the local
OpenAI-compatible Qwen2.5-32B-Instruct judge endpoint instead of GPT-4o. This
is a model substitution, not a change to the benchmark's answer-checking
protocol.

MAB prediction rows currently expose the broad category `longmemeval_s`; the
question-specific type is recovered from the original MAB JSONL using
`(sample_id, qid)`. This is required to select the reference prompt.

### HotpotQA, 2WikiMultihopQA, and NQ-REAR

These are evaluated with one short-answer semantic-match prompt. The primary
reference is ReSearch's public judge, which evaluates HotpotQA and 2Wiki using
a question, a list of acceptable answers, and a prediction, then accepts the
prediction when it is semantically equivalent to at least one reference:

- Repository: <https://github.com/Agent-RL/ReCall/tree/re-search>
- Judge implementation: <https://github.com/Agent-RL/ReCall/blob/re-search/scripts/evaluation/llm_judge.py>
- Paper: <https://openreview.net/pdf?id=OuGAwwAT8G>

The NQ reference independently uses the same semantic-match idea: accept minor
wording differences, return 1 for semantic equivalence, and return 0 for an
incomplete or divergent answer:

<https://aclanthology.org/2026.acl-srw.41.pdf>

NQ-REAR has no separate canonical public LLM-judge protocol in the material
surveyed for this project, so it inherits the NQ/short-QA protocol. The judge
does not receive retrieved context; it evaluates the final answer against the
question and acceptable gold answers.

### MSRS-Story reference-based G-Eval relevance

The MSRS-Story protocol follows the official MSRS generation-evaluation setup:
the judge compares each prediction with the reference summary using the
relevance rubric, and the Story row is evaluated against all four reference
summaries. The judge requests token logprobs for score tokens `1` through `5`
and computes their probability-weighted score. Per-row output preserves the
raw continuous score in `1-5`, stores `judge.score` as `(raw-1)/4` for the
shared suite, and stores the official-style percentage in `score_percent`.

The local OpenAI-compatible judge endpoint must expose chat completion
`logprobs`/`top_logprobs` for strict probability-weighted scoring. If a server
omits logprobs, the evaluator records a direct-text fallback explicitly in
`reference_scores[].score_source`; that fallback is not numerically identical
to official G-Eval.

The protocol identifier is `msrs_geval_relevance` and can be selected with
`--judge-protocol msrs` or `--judge-protocol msrs_geval_relevance`. It is
isolated from the binary judge protocols used by the other benchmarks.

### GraphRAG-Bench factuality

The current implementation uses only the LLM-derived factuality component from
the official GraphRAG-Bench answer-correctness code:

<https://raw.githubusercontent.com/GraphRAG-Bench/GraphRAG-Benchmark/main/Evaluation/metrics/answer_accuracy.py>

The official code first asks an LLM to break the prediction and reference into
atomic statements. It then asks an LLM to classify answer statements and
reference statements as TP, FP, and FN. With `beta=1`, it computes ordinary F1:

```text
precision = TP / (TP + FP)
recall    = TP / (TP + FN)
f1        = 2 * precision * recall / (precision + recall)
```

The resulting `factuality_f1` is in `[0, 1]`. The official final
`answer_correctness` additionally combines it with embedding similarity using
weights `[0.75, 0.25]`; that semantic component is intentionally deferred. The
saved factuality outputs are sufficient to add semantic similarity later
without repeating the LLM calls.

#### A-RAG-style secondary protocol

GraphRAG-Bench can additionally be evaluated with `arag_llm_acc`, an explicit
binary answer-vs-gold protocol adapted from [A-RAG's public evaluator](https://github.com/Ayanami0730/arag/blob/main/scripts/eval.py).
The pointwise judge compares the generated answer with the gold answer and
marks it `correct` when it contains the gold answer's key information, is
factually consistent, and contains no contradiction. Concise answers are
allowed when they already identify the requested entity, fact, or value; the
answer is not required to restate the question or surrounding context. The
normalized score is `1` for `CORRECT` and `0` for `WRONG`; this is a pointwise
LLM-Acc, not the official GraphRAG-Bench `factuality_f1` or `answer_correctness`,
so the two numbers must not be compared as if they were the same metric.

The current prompt revision is recorded as `arag_llm_acc_v3`. It explicitly
provides the question to the judge and requires the generated answer to answer
that question, cover the essential gold information, and avoid substantive
omissions or contradictions. The previous `v2` prompt accidentally passed a
`question` formatting argument without rendering it in the template; its
results should not be reused as the corrected protocol. Changing the evaluator
revision also invalidates cached rows when `--resume` is used.

The default remains `factuality_f1`. Select the secondary protocol for one
prediction file with:

```bash
python scripts/eval_memory_llm_judge.py \
  --benchmark graphrag_bench_medical \
  --predictions /path/to/predictions.jsonl \
  --output results/llm_judge/graphrag_medical_arag.jsonl \
  --judge-protocol arag_llm_acc
```

For the manifest-driven suite, set `judge_protocol: arag_llm_acc` on a
GraphRAG-Bench block (or on one method to override the block). The output
records preserve the raw verdict, parsed label, reason, model, and protocol
identifier so every binary decision is auditable.

Long runs can be resumed with `--resume`. A cached row is reused only when its
benchmark, protocol, model, question, gold answer, and prediction fingerprint
still match; changing the judge model or protocol therefore forces fresh calls.

## Prompt policy

### LoCoMo

Use the Refined-style prompt and decision rules above while retaining the
original LoCoMo C1-C4 rows. The evaluator is binary. It accepts paraphrases
and concise answers that contain the required content, but it rejects
contradictions, missing required facts, unsupported additions, temporal
granularity mismatches, and relative/absolute time conversion. The local
Qwen2.5-32B-Instruct model is a model substitution for the Refined reference
judge, not a change to the data protocol.

### MAB-LME

Use the official task-specific prompt wording and rules. The output is parsed
as yes/no and normalized to a numeric score. The local Qwen judge is called
with `temperature=0` and a short completion budget.

### Short QA

HotpotQA, 2WikiMultihopQA, and NQ-REAR use one prompt. Its essential rules are:

1. judge semantic equivalence rather than exact string equality;
2. accept paraphrases, aliases, abbreviations, and minor wording differences;
3. require all essential parts of a multi-part answer;
4. reject contradictions, incomplete answers, and answers to another question;
5. do not use outside knowledge to repair a missing answer;
6. return JSON with a binary `score` and a short reason.

### GraphRAG factuality

The statement-generation and TP/FP/FN classification prompts follow the
official templates rather than the short-QA prompt. This metric is LLM-only;
embedding similarity is a separate future post-processing stage.

## Output and reproducibility

Each judged row records:

- benchmark and evaluator name;
- sample/qid/category identifiers;
- question, gold answer(s), and prediction;
- normalized score;
- judge protocol identifier;
- raw judge response(s);
- parsed rationale/classification where applicable;
- judge model, endpoint, and prompt version.

The summary records overall and category-level means, scored/error counts, the
model, evaluator version, and input prediction path. Binary scores are reported
as accuracy (mean of 0/1 values). GraphRAG factuality is reported as a mean in
`[0,1]`; multiply by 100 only for percentage-style tables.

## Deferred extension

When an embedding runtime is available, add a separate post-processing command
that computes `semantic_similarity` from the already saved prediction and
ground-truth text and then derives the official GraphRAG-Bench score:

```text
answer_correctness = 0.75 * factuality_f1 + 0.25 * semantic_similarity
```

The initial LLM-judge run itself should not be rerun for that extension.

## Batch suite runner

`eval_memory_llm_judge.py` evaluates one prediction JSONL. For evaluating the
same benchmark across multiple methods, use the manifest-driven runner:

```bash
python scripts/run_llm_judge_suite.py \
  --manifest configs/llm_judge_suite.example.yaml \
  --output-dir results/llm_judge/suite
```

The manifest can contain one or several benchmark blocks:

```yaml
benchmarks:
  - benchmark: hotpotqa
    methods:
      - name: zep
        predictions: /path/to/zep.jsonl
      - name: memorybank
        predictions: /path/to/memorybank.jsonl
  - benchmark: mab_lme
    mab_source: /path/to/longmemeval_s.jsonl
    methods:
      - name: letta
        predictions: /path/to/letta.jsonl
```

The runner writes one judged JSONL and one method summary under a directory
named after each benchmark, plus a normalized manifest and a global
`suite_summary.json`. Prediction paths are explicit by design. The existing
LoCoMo suite remains as a compatibility wrapper because it additionally parses
historical `SUMMARY.md` links, filters non-main-table methods, and applies
artifact overrides; those are experiment bookkeeping rules, not LoCoMo judge
rules.

For the MAB-LME main table, the artifact index can be consumed directly. The
Markdown table is converted into an explicit manifest in memory; only the
`Prediction` column is used, while reports, metrics, and traces are ignored:

```bash
python scripts/run_llm_judge_suite.py \
  --artifact-index \
  /raid5/zhiyangli/LLM-KnowledgeArena-Results/mab_lme_7b_artifacts.md \
  --benchmark mab_lme \
  --output-dir results/llm_judge/mab_lme_7b
```

The MAB question-type mapping uses the default
`/raid5/zhiyangli/benchmark/MemoryAgentBench/data/longmemeval_s.jsonl`; pass
`--mab-source` if a different source snapshot is intended.
