"""Load the shared-corpus MSRS benchmark.

The released MSRS repository stores Story and Meet as separate directories
under ``data``.  This module currently exposes the Story subset because it is
the selected benchmark for the project.  Every sample shares one chapter
corpus, while the query file carries the gold document ids and reference
summaries.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ...core.types import Document, Sample

DEFAULT_ROOT = Path("/raid5/lhz/bench-audit/msrs-code/data")


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file_obj:
        payload = json.load(file_obj)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected an object keyed by query id: {path}")
    return payload


def _split_filename(split: str) -> str:
    normalized = split.lower()
    if normalized == "validation":
        normalized = "dev"
    if normalized not in {"train", "dev", "test"}:
        raise ValueError("MSRS-Story split must be train, dev/validation, or test")
    return f"queries_{normalized}.json"


def load_msrs_story_corpus(root: str | Path = DEFAULT_ROOT) -> list[Document]:
    """Load the complete shared MSRS-Story chapter corpus."""
    documents_dir = Path(root) / "story" / "documents"
    if not documents_dir.is_dir():
        raise FileNotFoundError(f"MSRS-Story documents directory not found: {documents_dir}")

    documents: list[Document] = []
    for path in sorted(documents_dir.glob("*.txt")):
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        doc_id = path.stem
        documents.append(
            Document(
                doc_id=doc_id,
                title=doc_id,
                text=text,
                metadata={
                    "dataset": "msrs",
                    "subset": "story",
                    "corpus_scope": "shared",
                    "source_file": path.name,
                },
            )
        )

    if not documents:
        raise ValueError(f"MSRS-Story corpus contains no usable documents: {documents_dir}")
    return documents


def load_msrs_story(
    root: str | Path = DEFAULT_ROOT,
    *,
    split: str = "test",
    n_samples: int | None = None,
) -> list[Sample]:
    """Load MSRS-Story queries against one shared chapter corpus.

    ``Sample.answers`` contains the four reference summaries supplied by
    MSRS.  The selected global document-QA runner currently scores the first
    reference for its lightweight long-form metric; all references remain in
    ``metadata`` for a future multi-reference evaluator.
    """
    root = Path(root)
    corpus_documents = load_msrs_story_corpus(root)
    corpus_ids = {document.doc_id for document in corpus_documents}
    query_path = root / "story" / _split_filename(split)
    queries = _read_json(query_path)

    samples: list[Sample] = []
    for row_index, (raw_qid, row) in enumerate(queries.items()):
        if n_samples is not None and len(samples) >= n_samples:
            break
        if not isinstance(row, dict):
            raise ValueError(f"Malformed MSRS-Story query {raw_qid!r} in {query_path}")

        question = str(row.get("query") or "").strip()
        raw_answers = row.get("answer") or []
        if isinstance(raw_answers, str):
            raw_answers = [raw_answers]
        if not question or not isinstance(raw_answers, list) or not raw_answers:
            raise ValueError(f"MSRS-Story query {raw_qid!r} has no question/reference answer")

        gold_documents = [str(doc_id) for doc_id in (row.get("gold_documents") or [])]
        missing = [doc_id for doc_id in gold_documents if doc_id not in corpus_ids]
        if missing:
            raise ValueError(
                f"MSRS-Story query {raw_qid!r} references missing documents: {missing[:3]}"
            )

        answers = [str(answer).strip() for answer in raw_answers if str(answer).strip()]
        samples.append(
            Sample(
                qid=f"msrs-story-{raw_qid}",
                question=question,
                answers=answers,
                supporting_doc_ids=gold_documents,
                context_docs=corpus_documents,
                metadata={
                    "dataset": "msrs",
                    "subset": "story",
                    "split": "dev" if split.lower() == "validation" else split.lower(),
                    "type": "story",
                    "level": "multi-source-summary",
                    "corpus_scope": "shared",
                    "corpus_documents": len(corpus_documents),
                    "query_row": row_index,
                    "source_qid": str(raw_qid),
                    "squality_query": row.get("squality_query"),
                    "reference_answers": answers,
                    "reference_count": len(answers),
                    "answer_type": "reference_summaries",
                },
            )
        )

    if not samples:
        raise ValueError(f"MSRS-Story split contains no samples: {query_path}")
    return samples
