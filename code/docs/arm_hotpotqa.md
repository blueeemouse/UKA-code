# ARM on HotpotQA: reproduction adapter

Upstream: `/raid5/zhiyangli/CompareMethod/arm`, commit
`bfc725ac332f1b52eaf816d6d1d03f54dfa59ee1`.
The upstream repository is not edited. The benchmark adapter imports and executes
its information alignment, structural expansion, MIP filtering, self-verification,
and aggregation functions directly.

## Preserved method components

- Original three WikiHop few-shot examples and their training documents from the
  author's linked `data.zip`; fetched with HTTP Range requests and ZIP member reads.
- Qwen2.5-7B-Instruct loaded as bfloat16 with the original `Execute.inference`.
  Original sampling configuration and the `<>` stop marker are preserved. Direct
  model access is required for nested keyword beam search and token-logit voting.
- Original constrained keyword beam search (beam size 5), keyword stem handling,
  0.9 dense + 0.1 BM25 base-object lookup, and five base objects.
- Author-supported Snowflake/snowflake-arctic-embed-m-v2.0 embedding model,
  `query: ` prefix for all input types, and cosine similarity.
- WikiHop document compatibility, expansion sizes 1/2/3, original MIP objective and
  budget `ilp_k=10`, constrained verification, and original weighted-logit/vote
  aggregation with threshold -0.11. No short-answer prompt is substituted inside ARM.

## Explicit adaptations and limitations

1. HotpotQA is not an upstream dataset. The adapter maps each question's ten
   distractor paragraphs into the WikiHop document schema. Document titles supply
   the entity label, Hotpot sentence boundaries supply sentence units, and the
   original tokenizer derives the corpus vocabulary. Gold answers/supporting facts
   are not passed into retrieval; an empty supporting-facts field only satisfies
   the upstream base-object reporting schema.
2. The upstream `get_vocab_for_q` takes the first 50 ranked documents but asserts
   exactly 50 exist. At module load, only that assertion is changed in memory to
   `min(50, len(vocab_dict))`. The vocabulary construction and decoder are unchanged.
3. With only ten local documents, the original MIP budget of ten may retain all
   expanded objects. This is an inherent limitation of applying the original
   global-corpus settings to question-local distractor data; no tuned smaller
   budget is silently introduced.
4. Snowflake uses CPU float32 and its supplied standard attention implementation
   (`use_memory_efficient_attention=False`, `unpad_inputs=False`) instead of GPU
   xformers. The Qwen model uses GPU 0 with PyTorch SDPA. At setup time 7010 was
   offline, so the same local model weights are used directly.
5. Upstream ARM outputs **retrieved document IDs**, not a final HotpotQA answer.
   The adapter adds an explicitly separate greedy short-answer readout over the
   retrieved full paragraphs (256-token budget). EM/F1 therefore measure ARM
   retrieval plus this answer step, not an upstream released QA pipeline.
6. Generation-call token counts do not include the nested beam-search forward
   passes. Non-verification completion counts are re-tokenized from decoded output
   and may omit special tokens. Wall/per-item time includes embedding and all ARM
   stages but excludes initial model loading. Do not compare token totals with
   ordinary API-only RAG as if they were complete compute accounting.

## Files and execution

- Method adapter: `src/ragbench/methods/agentic/arm.py`
- CLI: `scripts/run_arm_hotpotqa.py`
- Author examples and download provenance: `runs/arm_reproduction_20260917/author_data/`
- Each sample's native stage files: `<work-dir>/<run-id>/<qid>/`
- Predictions, metrics, traces: standard LLM-KnowledgeArena-Results directories.

```bash
.venv-arm/bin/python -u -m scripts.run_arm_hotpotqa \
  --n 1 --device cuda:0 --run-id arm_smoke_unique_id
```

Use a fresh run ID on each attempt. The CLI refuses to overwrite predictions;
each sample retains all native JSON and token/logit pickle artifacts for audit.
The default run uses the original source and original example files rather than
regenerated few-shot examples. Dependency versions are archived in the run folder.

## Verified smoke

`arm_smoke_hotpotqa_1_20260917_v4` passed on HotpotQA validation item
`5a8b57f25542995d1e6f1371`: retrieved `Ed Wood` and `Scott Derrickson`, final
answer `yes`, EM/F1 1.0/1.0, wall time 39.620 seconds. There were four constrained
ARM generation calls (information alignment and three verification drafts) plus
one separate QA call. All three verification artifacts contain token IDs and four
rows of token scores; source SHA256 checks passed. Earlier v1/v2 attempts failed
at embedding initialization; v3 failed at the original producer/consumer path
mismatch. These attempts are not successful evaluation results.

The upstream `obtain_base_search_objects` writes `results/.../base.json` while
`expand_base_search_objects` reads `keyword_objects/.../base.json`. The adapter
copies that intermediate file between the two expected paths without altering
its contents. Python imports generated only untracked bytecode caches in the
upstream checkout; tracked method source was not changed.

The aligned 1000-question evaluation is supervised by
`runs/arm_hotpotqa_1000_20260917/run.py`, with status and logs in that directory.
It rechecks IDs, order, questions and gold answers against the same Naive/Rerank
1000-question references used for DRAG. The completed run is registered only after
all 1000 predictions pass coverage/error checks.
