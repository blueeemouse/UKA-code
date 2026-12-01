"""2WikiMultihopQA loader for per-question document QA.

This is intentionally aligned with the main-worktree 2Wiki protocol: the dev
split carries one local paragraph corpus per question, so no cross-question
corpus may be constructed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from ...core.types import Document, Sample


def _parse_json_array(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return []
        parsed = json.loads(value)
        return parsed if isinstance(parsed, list) else []
    return []


def _context_docs(qid: str, raw_context: Any) -> list[Document]:
    docs: list[Document] = []
    for index, item in enumerate(_parse_json_array(raw_context)):
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        title = str(item[0]).strip()
        sentences = [str(sentence).strip() for sentence in _parse_json_array(item[1])]
        text = " ".join(sentence for sentence in sentences if sentence).strip()
        if not text:
            continue
        docs.append(
            Document(
                doc_id=f"{qid}:ctx:{index}",
                title=title or f"2Wiki context {index}",
                text=text,
                metadata={
                    "source": "2wikimultihopqa_context",
                    "sentences": sentences,
                },
            )
        )
    return docs


def _supporting_titles(raw_supporting_facts: Any) -> list[str]:
    seen: set[str] = set()
    titles: list[str] = []
    for item in _parse_json_array(raw_supporting_facts):
        if not isinstance(item, (list, tuple)) or not item:
            continue
        title = str(item[0]).strip()
        if not title or title in seen:
            continue
        seen.add(title)
        titles.append(title)
    return titles


def load_twowiki(parquet_path: str | Path, n_samples: int | None = None) -> list[Sample]:
    """Load scored 2Wiki rows with their local paragraph corpus.

    ``parquet_path`` should point at the development split for scored runs: the
    local test split has blank answers.  ``n_samples`` uses deterministic file
    order, matching the existing main-RAG n=1000 artifacts.
    """
    frame = pd.read_parquet(str(parquet_path))
    if n_samples is not None:
        frame = frame.head(n_samples)

    samples: list[Sample] = []
    for _, row in frame.iterrows():
        answer = str(row.get("answer", "")).strip()
        if not answer:
            continue
        qid = str(row.get("_id", "")).strip()
        question_type = str(row.get("type", "")).strip()
        samples.append(
            Sample(
                qid=qid,
                question=str(row["question"]).strip(),
                answers=[answer],
                supporting_doc_ids=_supporting_titles(row.get("supporting_facts")),
                context_docs=_context_docs(qid, row.get("context")),
                metadata={
                    "dataset": "2wikimultihopqa",
                    "split": "dev",
                    "type": question_type,
                    "level": question_type,
                    "evidences": _parse_json_array(row.get("evidences")),
                },
            )
        )
    return samples
