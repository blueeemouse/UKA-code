"""Loader for the HippoRAG2/REAR shared-corpus NQ setting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ragbench.core.types import Document, Sample


def _clean_text(value: Any) -> str:
    """Normalize whitespace in a dataset field."""
    return " ".join(str(value or "").split())


def _first_value(row: dict[str, Any], *names: str) -> Any:
    """Return the first present, non-null field from ``names``."""
    for name in names:
        if name in row and row[name] is not None:
            return row[name]
    return None


def load_nq_rear(
    questions_path: str | Path,
    corpus_path: str | Path,
    n_samples: int | None = None,
    skip_empty: bool = True,
    corpus_max_docs: int | None = None,
) -> list[Sample]:
    """Load NQ-REAR questions and their shared Wikipedia corpus.

    The released question file stores supporting contexts inline, while the
    retrieval corpus is provided as a separate JSON list. Supporting contexts
    are used only to recover ground-truth document IDs; every sample receives
    the same shared corpus for retrieval.
    """
    if corpus_max_docs is not None and corpus_max_docs <= 0:
        raise ValueError("corpus_max_docs must be positive or None")

    with Path(corpus_path).open("r", encoding="utf-8") as file_obj:
        raw_corpus = json.load(file_obj)
    if not isinstance(raw_corpus, list):
        raise ValueError(f"NQ-REAR corpus must be a JSON list: {corpus_path}")

    corpus_documents: list[Document] = []
    corpus_keys: dict[tuple[str, str], list[str]] = {}
    for row_index, row in enumerate(raw_corpus):
        if not isinstance(row, dict):
            continue

        text = _clean_text(row.get("text"))
        if not text:
            continue

        doc_id = _first_value(row, "idx", "id", "doc_id")
        if doc_id is None:
            doc_id = f"passage-{row_index:05d}"
        doc_id = str(doc_id)
        title = _clean_text(row.get("title")) or "Wikipedia"

        corpus_documents.append(
            Document(
                doc_id=doc_id,
                title=title,
                text=text,
                metadata={
                    "dataset": "nq_rear",
                    "corpus_scope": "shared",
                    "passage_index": len(corpus_documents),
                },
            )
        )
        corpus_keys.setdefault((title, text), []).append(doc_id)

        if corpus_max_docs is not None and len(corpus_documents) >= corpus_max_docs:
            break

    if not corpus_documents:
        raise ValueError(f"NQ-REAR corpus contains no usable passages: {corpus_path}")

    with Path(questions_path).open("r", encoding="utf-8") as file_obj:
        raw_questions = json.load(file_obj)
    if not isinstance(raw_questions, list):
        raise ValueError(f"NQ-REAR questions must be a JSON list: {questions_path}")

    samples: list[Sample] = []
    for row_index, data in enumerate(raw_questions):
        if n_samples is not None and len(samples) >= n_samples:
            break
        if not isinstance(data, dict):
            continue

        question = _clean_text(data.get("question"))
        raw_answers = data.get("reference", [])
        if isinstance(raw_answers, str):
            raw_answers = [raw_answers]
        if not isinstance(raw_answers, (list, tuple)):
            raw_answers = []
        answers = [_clean_text(answer) for answer in raw_answers if _clean_text(answer)]
        if skip_empty and (not question or not answers):
            continue

        supporting_titles: set[str] = set()
        supporting_doc_ids: list[str] = []
        for context in data.get("contexts", []):
            if not isinstance(context, dict) or not context.get("is_supporting"):
                continue

            title = _clean_text(context.get("title")) or "Wikipedia"
            text = _clean_text(context.get("text"))
            supporting_titles.add(title)
            for doc_id in corpus_keys.get((title, text), []):
                if doc_id not in supporting_doc_ids:
                    supporting_doc_ids.append(doc_id)

        samples.append(
            Sample(
                qid=f"nq-rear-{row_index:04d}",
                question=question,
                answers=answers or [""],
                supporting_doc_ids=supporting_doc_ids,
                context_docs=corpus_documents,
                metadata={
                    "dataset": "nq_rear",
                    "corpus_scope": "shared",
                    "corpus_documents": len(corpus_documents),
                    "question_row": row_index,
                    "supporting_titles": sorted(supporting_titles),
                    "supporting_context_count": len(supporting_doc_ids),
                },
            )
        )

    print(
        f"Loaded {len(samples)} NQ-REAR samples with "
        f"{len(corpus_documents)} shared passages"
    )
    return samples
