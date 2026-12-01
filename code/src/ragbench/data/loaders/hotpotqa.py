"""HotpotQA loader.

Reads the HuggingFace `hotpot_qa` parquet dump (distractor or fullwiki config)
and converts each row to a unified :class:`Sample`.

Distractor split: each row already carries 10 paragraphs (2 supporting + 8
distractors) in `context`. We attach them as `sample.context_docs` so that
methods that don't need an external corpus (e.g. NaiveRAG on distractor) can
build a per-sample mini-index directly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from ragbench.core.types import Document, Sample


def _flatten_context(row_context) -> list[Document]:
    """`row_context` is a dict-like with parallel arrays:
    {"title": [t0, t1, ...], "sentences": [[s0_0, s0_1, ...], [...], ...]}.
    Each title+joined-sentences becomes one Document (one paragraph per doc).
    """
    titles = list(row_context["title"])
    sentence_lists = list(row_context["sentences"])
    docs: list[Document] = []
    for title, sents in zip(titles, sentence_lists):
        text = " ".join(list(sents)).strip()
        if not text:
            continue
        docs.append(
            Document(
                doc_id=str(title),
                text=text,
                title=str(title),
                metadata={"sentences": [str(s) for s in sents]},
            )
        )
    return docs


def _supporting_titles(supporting_facts) -> list[str]:
    titles = list(supporting_facts["title"])
    # Deduplicate while preserving order.
    seen: set[str] = set()
    out: list[str] = []
    for t in titles:
        t = str(t)
        if t in seen:
            continue
        seen.add(t)
        out.append(t)
    return out


def load_hotpotqa(
    parquet_path: str | Path,
    n_samples: int | None = None,
) -> list[Sample]:
    """Load HotpotQA samples from a parquet file.

    Args:
        parquet_path: e.g. ``benchmark/HotpotQA/distractor/validation-00000-of-00001.parquet``.
        n_samples: optional cap (useful for smoke tests).
    """
    df = pd.read_parquet(str(parquet_path))
    if n_samples is not None:
        df = df.head(n_samples)

    samples: list[Sample] = []
    for _, row in df.iterrows():
        context_docs = _flatten_context(row["context"])
        supporting = _supporting_titles(row["supporting_facts"])
        samples.append(
            Sample(
                qid=str(row["id"]),
                question=str(row["question"]),
                answers=[str(row["answer"])],
                supporting_doc_ids=supporting,
                context_docs=context_docs,
                metadata={
                    "type": str(row.get("type", "")),
                    "level": str(row.get("level", "")),
                },
            )
        )
    return samples


def iter_hotpotqa(
    parquet_path: str | Path,
    batch_size: int = 64,
) -> Iterable[list[Sample]]:
    """Stream samples in batches (for memory-bounded runs)."""
    df = pd.read_parquet(str(parquet_path))
    for start in range(0, len(df), batch_size):
        chunk = df.iloc[start : start + batch_size]
        batch: list[Sample] = []
        for _, row in chunk.iterrows():
            batch.append(
                Sample(
                    qid=str(row["id"]),
                    question=str(row["question"]),
                    answers=[str(row["answer"])],
                    supporting_doc_ids=_supporting_titles(row["supporting_facts"]),
                    context_docs=_flatten_context(row["context"]),
                    metadata={
                        "type": str(row.get("type", "")),
                        "level": str(row.get("level", "")),
                    },
                )
            )
        yield batch
