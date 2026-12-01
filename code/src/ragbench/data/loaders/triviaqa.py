"""TriviaQA loader.

Reads the TriviaQA dataset parquet format and converts each row to a
unified :class:`Sample`.

TriviaQA provides:
- question: The trivia question
- search_results: Search results with descriptions that can serve as context
- answer: Answer aliases and other information

We extract:
- question as the query
- answer aliases as ground truth
- search result descriptions as context documents
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from ragbench.core.types import Document, Sample


def load_triviaqa(
    parquet_path: str | Path,
    n_samples: int | None = None,
    max_search_results: int = 10,
) -> list[Sample]:
    """Load TriviaQA samples from a parquet file.

    Args:
        parquet_path: Path to TriviaQA parquet file (e.g. rc/validation-*.parquet).
        n_samples: Optional cap (useful for smoke tests).
        max_search_results: Maximum number of search results to include as context.
    """
    df = pd.read_parquet(str(parquet_path))
    if n_samples is not None:
        df = df.head(n_samples)

    samples: list[Sample] = []
    for _, row in df.iterrows():
        question = str(row["question"])
        qid = str(row.get("question_id", ""))

        # Extract answer from aliases (prioritize aliases over value)
        answer_dict = row["answer"]
        aliases = answer_dict.get("aliases", [])

        # Convert to list of strings
        if isinstance(aliases, list):
            answers = [str(a) for a in aliases if a and str(a).strip()]
        elif isinstance(aliases, list) and len(aliases) > 0:
            # Handle numpy array
            answers = [str(a) for a in aliases if a and str(a).strip()]
        else:
            answers = []

        # Fallback to value if no aliases
        if not answers:
            value = answer_dict.get("value", "")
            if value and value != "<unk>":
                answers = [str(value)]

        if not answers:
            answers = [""]  # Empty answer if nothing available

        # Extract context from search results descriptions
        context_docs = []
        search_results = row["search_results"]

        descriptions = search_results.get("description", [])
        titles = search_results.get("title", [])

        # Use descriptions as context documents
        for i, desc in enumerate(descriptions[:max_search_results]):
            if desc and isinstance(desc, str) and len(desc.strip()) > 0:
                title = titles[i] if i < len(titles) and isinstance(titles[i], str) else ""
                context_docs.append(
                    Document(
                        doc_id=f"{qid}_search_{i}",
                        text=str(desc).strip(),
                        title=str(title) if title else f"Search Result {i+1}",
                    )
                )

        samples.append(
            Sample(
                qid=qid,
                question=question,
                answers=answers,
                context_docs=context_docs,
                metadata={
                    "question_source": str(row.get("question_source", "")),
                },
            )
        )

    print(f"Loaded {len(samples)} TriviaQA samples")
    if samples:
        avg_docs = sum(len(s.context_docs) for s in samples) / len(samples)
        print(f"Average {avg_docs:.1f} search results per sample")

    return samples


def iter_triviaqa(
    parquet_path: str | Path,
    batch_size: int = 64,
    n_samples: int | None = None,
    max_search_results: int = 10,
) -> Iterable[list[Sample]]:
    """Stream samples in batches (for memory-bounded runs)."""
    df = pd.read_parquet(str(parquet_path))
    if n_samples is not None:
        df = df.head(n_samples)

    batch: list[Sample] = []
    for _, row in df.iterrows():
        question = str(row["question"])
        qid = str(row.get("question_id", ""))

        # Extract answer
        answer_dict = row["answer"]
        aliases = answer_dict.get("aliases", [])

        if isinstance(aliases, list):
            answers = [str(a) for a in aliases if a]
        else:
            answers = [str(aliases)] if aliases else []

        if not answers:
            value = answer_dict.get("value", "")
            if value and value != "<unk>":
                answers = [str(value)]

        if not answers:
            answers = [""]

        # Extract context
        context_docs = []
        search_results = row["search_results"]
        descriptions = search_results.get("description", [])
        titles = search_results.get("title", [])

        for i, desc in enumerate(descriptions[:max_search_results]):
            if desc and isinstance(desc, str) and len(desc.strip()) > 0:
                title = titles[i] if i < len(titles) and isinstance(titles[i], str) else ""
                context_docs.append(
                    Document(
                        doc_id=f"{qid}_search_{i}",
                        text=str(desc).strip(),
                        title=str(title) if title else f"Search Result {i+1}",
                    )
                )

        batch.append(
            Sample(
                qid=qid,
                question=question,
                answers=answers,
                context_docs=context_docs,
                metadata={
                    "question_source": str(row.get("question_source", "")),
                },
            )
        )

        if len(batch) >= batch_size:
            yield batch
            batch = []

    if batch:
        yield batch
