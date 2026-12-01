# DRAG HotpotQA smoke

The adapter imports `model/drag.py` directly from
`/raid5/zhiyangli/CompareMethod/Debate-Augmented-RAG`, revision
`c035ee1b7e6bc9fa67d5a104df1c2175a8300666`. No upstream file is edited or
copied into a rewritten method. Importing only the method module avoids eager
imports of unrelated baselines from `model/__init__.py`.

## Preserved behavior

- Original `DebateAugmentedRAG.run`, prompts, query-pool parser and Levenshtein matching.
- Two agents; query stage up to three rounds with the original moderator stop rule.
- Three full answer-debate rounds, including the knowledge-only opponent and final moderator.
- FlashRAG 0.1.4.dev20250111 `BasicPipeline`, `Item` and `PromptTemplate`.
- Original 4096-token prompt limit, greedy generation, 256 new tokens per request.
- E5-base-v2, masked mean pooling, L2 normalization, query/passage prefixes,
  inner-product ranking, top 3. No reranking or ground-truth filtering.

## Explicit environment/data differences

The local Qwen2.5-7B-Instruct at `http://localhost:7010/v1` replaces the default
Llama-3.1-8B model. The adapter sends FlashRAG's already-formatted prompt to
`/completions`, avoiding a second chat-template application.

Retrieval uses the ten paragraphs attached to each HotpotQA distractor validation
question, instead of the original global `wiki18_100w` index. This is a
question-local smoke test, not a reproduction of the paper's open-domain scores.
E5 runs on CPU in float32 instead of GPU fp16. Exact matrix multiplication replaces
FAISS flat inner-product search. Query length is 128 (upstream config), passage
length is 180 (installed FlashRAG index-builder CLI default); the original
downloaded index's build parameters are not supplied in this repository.

The adapter uses the original generator/retriever injection points. EM/F1 and
result serialization use the benchmark runner with FlashRAG evaluation disabled;
gold answers never enter the method. Traces retain original output keys, all
generation/retrieval calls, finish reasons, token usage and source SHA256 hashes.
Per-item latency includes context embedding; wall time excludes model loading.

## Run

From `/raid5/zhiyangli/LLM-KnowledgeArena`:

```bash
.venv-drag/bin/python -m scripts.run_drag_hotpotqa \
  --n 1 --llm-base-url http://localhost:7010/v1 \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id drag_smoke_hotpotqa_1_7010_20260917
```

The entrypoint refuses to overwrite existing results and fails if any prediction
has an error or an empty answer. Default settings run all original debate rounds;
there is no smoke-only simplification. Change the run ID when repeating a run.

Dependencies are in `configs/experiments/drag-smoke-requirements.txt`; E5 files
are downloaded from `intfloat/e5-base-v2` into `.reference_models/e5-base-v2`.

## Verified result (2026-09-17)

Run `drag_smoke_hotpotqa_1_7010_20260917` passed on validation sample
`5a8b57f25542995d1e6f1371`. Prediction `Yes`, gold `yes`; EM/F1 = 100% / 100%.
All three query rounds and all three answer rounds executed: 18 LLM requests,
four top-3 retrieval calls, 8,052 input tokens and 689 output tokens. Every
generation ended with `finish_reason=stop`. Wall time was 8.953 seconds,
excluding model loading. No prediction errors; upstream git status remained clean.
This single example establishes execution success, not benchmark accuracy.

Predictions, metrics and complete traces are under
`/raid5/zhiyangli/LLM-KnowledgeArena-Results/{predictions,metrics,traces}/`
using the run ID above. Resolved environment versions are recorded in
`runs/drag_smoke_20260917/environment.txt`. The environment installs only the
FlashRAG dependencies exercised by this adapter; unrelated optional baseline
dependencies are not installed. The smoke confirms the used data-loading and
generation path works despite the inherited datasets package declaring a newer
PyArrow minimum than the installed version.

## User-requested one-round evaluation

After pausing the three-round run at 50 completed samples for diagnosis, the user
requested one debate round. Both original constructor parameters are now exposed
through `--max-query-debate-rounds` and `--max-answer-debate-rounds` (defaults
remain 3). The replacement run passes `1` for each. Original upstream source,
moderator prompts, retrieval settings, and generation settings are unchanged;
the diagnostic short-answer prompt is not used.

One-round smoke `drag_smoke_hotpotqa_q1a1_1_7010_20260917` passed with six model
calls, exactly one query and one answer round, EM/F1 1.0 on one sample, and
4.342 seconds wall time. The 1000-question replacement is supervised by
`runs/drag_hotpotqa_q1a1_1000_20260917/run.py`; that directory contains status,
logs, sample alignment and, once successful, the final report. The previous
three-round run's 50 predictions remain intact in their original files.
