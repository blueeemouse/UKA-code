"""Bamboogle loader.

Bamboogle provides only question/answer pairs. To keep RAG-style drivers
compatible without leaking gold answers, each sample gets a single context
document containing the question text and an explicit no-evidence note.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ragbench.core.types import Document, Sample


DEFAULT_ROOT = Path("/raid5/zhiyangli/benchmark/bamboogle")
DEFAULT_PARQUET = DEFAULT_ROOT / "data" / "test-00000-of-00001-fd9def31e0acf72c.parquet"


def load_bamboogle(
    parquet_path: str | Path = DEFAULT_PARQUET,
    n_samples: int | None = None,
) -> list[Sample]:
    """Load Bamboogle samples from the local parquet dump."""
    df = pd.read_parquet(str(parquet_path))
    if n_samples is not None:
        df = df.head(n_samples)

    samples: list[Sample] = []
    for i, row in df.iterrows():
        qid = f"bamboogle-{int(i):03d}"
        question = str(row["Question"]).strip()
        answer = str(row["Answer"]).strip()
        context = (
            "No external evidence document is provided for this Bamboogle item. "
            f"Question: {question}"
        )
        samples.append(
            Sample(
                qid=qid,
                question=question,
                answers=[answer],
                supporting_doc_ids=[],
                context_docs=[
                    Document(
                        doc_id=f"{qid}:question",
                        title="Bamboogle question-only context",
                        text=context,
                        metadata={"source": "question_only"},
                    )
                ],
                metadata={
                    "dataset": "bamboogle",
                    "type": "question_only",
                    "level": "compositional",
                },
            )
        )
    return samples
