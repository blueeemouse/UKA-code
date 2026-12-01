# NQ-Open Document QA

## Protocol

NQ-Open is the open-domain version of Natural Questions: each row contains a
question and acceptable short-answer strings, while retrieval is performed
against a shared Wikipedia passage database. This repository uses the
standard DPR passage shape (`id`, `text`, `title`), normally the 100-word
`psgs_w100.tsv` split.

The loader is `nq_open` in `configs/datasets/nq_open.yaml`. It keeps one
shared `Document` list attached to every `Sample`; the document-QA runner
therefore ingests the corpus once and answers all questions against that same
corpus. The default configuration uses the existing 21,015,324-passage
`wiki18_100w.jsonl` corpus under `FlashRAG_datasets`; its `{id, contents}`
format is normalized by the loader. `--max-corpus-docs` is available for smoke
tests and is applied while the corpus is read.

This is intentionally separate from the historical `nq_html` protocol. NQ-HTML
uses one rendered Wikipedia page per question and is question-local; NQ-Open
must not use those HTML snapshots as its retrieval corpus.

## Data

The official NQ-Open files use the fields `question` and `answer`, with the
original dev split containing 3,610 rows. The retrieval-based baselines use
100-word Wikipedia passages and distinguish full Wikipedia from a question-
relevant subset. Put the downloaded NQ-Open JSONL and DPR Wikipedia TSV at the
paths in the dataset config, or override them in a copied config.

If only the raw NQ JSONL used by the old HTML experiment is available, create
the question file with `scripts/prepare_nq_open.py`. This reproduces the
official short-answer filter (at most five tokens) and does not create a
Wikipedia corpus; the shared DPR corpus still needs to be downloaded or
provided separately.

Example smoke run:

```bash
cd /home/lhz/code/LLM-KnowledgeArena
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results
.venv-mem0/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/mem0_docqa_nq_open.yaml \
  --output-dir "$R" \
  --n-samples 5 \
  --max-corpus-docs 10000 \
  --llm-base-url http://localhost:8006/v1 \
  --memory-llm-base-url http://localhost:8006/v1
```

The default scope for `nq_open` is `shared`; pass `--scope sample` only when
intentionally testing an isolated question-local corpus.
