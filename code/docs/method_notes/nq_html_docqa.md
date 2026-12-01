# NQ-HTML Document QA

## Protocol

This integration uses the current main-worktree NQ protocol only:

- source: `/raid5/zhiyangli/benchmark/NaturalQuestions/nq-dev-all.jsonl`;
- 1000 valid samples by default, with `skip_empty: true`;
- each JSONL row supplies one question and its own local `document_html` snapshot;
- the full HTML snapshot is cleaned and deduplicated into paragraph-level `Document` objects;
- each question is isolated and prepared through `run_document_qa_benchmark`;
- no cross-question corpus is constructed;
- the historical long-answer-only (`nq`) and shared knowledge-base (`nq-kb`) variants are out of scope.

The `document_url` field is retained as metadata only; the run does not fetch the
web.  The loader is `nq_html` in `configs/datasets/nq_html.yaml`.

## Dependency

HTML cleaning uses BeautifulSoup, matching main's loader.  The main lock records
`beautifulsoup4==4.15.0` and its direct dependency `soupsieve==2.9.2`.  If an
existing method environment already contains another version, leave it
unchanged so old experiments remain reproducible.  Fixed-fixture and NQ sample
comparisons showed identical outputs between the available 4.14.3 and 4.15.0
versions.  For environments that previously lacked the parser, the two pinned
packages were added with `--no-deps` to `.venv-amem`,
`.venv-mem0`, `.venv-mem0_g`, `.venv-raptor`, and `.venv-zep`.  No other package
was installed or upgraded.  Environments that already contained BeautifulSoup
4.14.3 were left unchanged to preserve their prior dependency state.

Port, tmux, Docker, and vLLM checks must be performed on the real server host;
the restricted execution environment may not see the host's processes or
listening sockets.

## Runner template

The generic runner is:

```bash
cd /home/lhz/code/LLM-KnowledgeArena
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results
.venv-mem0/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/mem0_docqa_nq_html.yaml \
  --output-dir "$R" \
  --llm-base-url http://localhost:8006/v1 \
  --memory-llm-base-url http://localhost:8006/v1
```

The same loader/runner can be used by the Mem0-G configuration
`configs/experiments/mem0_g_docqa_nq_html.yaml`; use its dedicated method
environment and a tool-call LLM endpoint.
