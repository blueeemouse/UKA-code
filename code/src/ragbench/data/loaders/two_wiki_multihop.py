"""2WikiMultihopQA loader.

The local parquet dump stores context/supporting facts/evidences as JSON
strings. Each row carries its own distractor/evidence documents, so callers
should usually build a per-sample mini index rather than one global corpus.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from ragbench.core.types import Document, Sample


DEFAULT_ROOT = Path("/raid5/zhiyangli/benchmark/2WikiMultihopQA")
DEFAULT_SPLIT = "dev"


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


def load_2wiki_multihop(
    root: str | Path = DEFAULT_ROOT,
    split: str = DEFAULT_SPLIT,
    n_samples: int | None = None,
) -> list[Sample]:
    """Load 2WikiMultihopQA from the local parquet split.

    Args:
        root: Directory containing ``train.parquet``, ``dev.parquet``, and
            ``test.parquet``.
        split: Dataset split. Use ``dev`` for scored evaluations because the
            local test split has blank answers.
        n_samples: Optional cap for smoke or partial runs.
    """
    root = Path(root)
    parquet_path = root / f"{split}.parquet"
    df = pd.read_parquet(str(parquet_path))
    if n_samples is not None:
        df = df.head(n_samples)

    samples: list[Sample] = []
    for _, row in df.iterrows():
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
                    "split": split,
                    "type": question_type,
                    "level": question_type,
                    "evidences": _parse_json_array(row.get("evidences")),
                },
            )
        )
    return samples
