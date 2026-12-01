"""Loader for GraphRAG-Bench medical/novel subsets."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ...core.types import Document, Sample


DEFAULT_ROOT = Path("/raid5/zhiyangli/benchmark/GraphRAG-Bench")


def _read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as fin:
        return json.load(fin)


def _paragraphs(text: str) -> list[str]:
    parts = re.split(r"\n\s*\n+", text)
    if len(parts) <= 1:
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text)
    return [re.sub(r"\s+", " ", p).strip() for p in parts if p.strip()]


def _chunk_text(
    text: str,
    *,
    doc_prefix: str,
    title: str,
    max_chars: int,
    overlap_chars: int,
) -> list[Document]:
    units = _paragraphs(text)
    chunks: list[Document] = []
    buf: list[str] = []
    buf_len = 0

    def flush() -> None:
        nonlocal buf, buf_len
        if not buf:
            return
        chunk_text = "\n".join(buf).strip()
        if chunk_text:
            chunk_id = f"{doc_prefix}::chunk{len(chunks):05d}"
            chunks.append(
                Document(
                    doc_id=chunk_id,
                    title=title,
                    text=chunk_text,
                    metadata={
                        "source_doc_id": doc_prefix,
                        "chunk_index": len(chunks),
                        "corpus_name": title,
                    },
                )
            )
        if overlap_chars <= 0:
            buf = []
            buf_len = 0
            return
        tail = chunk_text[-overlap_chars:].strip()
        buf = [tail] if tail else []
        buf_len = len(tail)

    for unit in units:
        if len(unit) > max_chars:
            flush()
            start = 0
            while start < len(unit):
                end = min(start + max_chars, len(unit))
                piece = unit[start:end].strip()
                if piece:
                    chunk_id = f"{doc_prefix}::chunk{len(chunks):05d}"
                    chunks.append(
                        Document(
                            doc_id=chunk_id,
                            title=title,
                            text=piece,
                            metadata={
                                "source_doc_id": doc_prefix,
                                "chunk_index": len(chunks),
                                "corpus_name": title,
                            },
                        )
                    )
                if end >= len(unit):
                    break
                start = max(end - overlap_chars, start + 1)
            continue

        projected = buf_len + len(unit) + (1 if buf else 0)
        if projected > max_chars:
            flush()
        buf.append(unit)
        buf_len += len(unit) + (1 if buf_len else 0)

    flush()
    return chunks


def load_graphrag_bench_corpus(
    root: str | Path = DEFAULT_ROOT,
    *,
    subset: str,
    max_chars: int = 1800,
    overlap_chars: int = 200,
) -> list[Document]:
    """Load and chunk the GraphRAG-Bench corpus for one subset."""
    subset = subset.lower()
    if subset not in {"medical", "novel"}:
        raise ValueError(f"Unknown GraphRAG-Bench subset: {subset}")

    corpus_path = Path(root) / "Datasets" / "Corpus" / f"{subset}.json"
    corpus = _read_json(corpus_path)

    docs: list[Document] = []
    for i, item in enumerate(corpus):
        corpus_name = str(item.get("corpus_name") or subset.title())
        text = str(item.get("context") or "")
        docs.extend(
            _chunk_text(
                text,
                doc_prefix=f"{subset}:{i:03d}",
                title=corpus_name,
                max_chars=max_chars,
                overlap_chars=overlap_chars,
            )
        )
    return docs


def load_graphrag_bench(
    root: str | Path = DEFAULT_ROOT,
    *,
    subset: str,
    n_samples: int | None = None,
    max_chars: int = 1800,
    overlap_chars: int = 200,
) -> list[Sample]:
    """Load GraphRAG-Bench questions as Sample objects with shared corpus chunks."""
    subset = subset.lower()
    corpus_docs = load_graphrag_bench_corpus(
        root,
        subset=subset,
        max_chars=max_chars,
        overlap_chars=overlap_chars,
    )
    question_path = Path(root) / "Datasets" / "Questions" / f"{subset}_questions.json"
    questions = _read_json(question_path)
    if n_samples is not None:
        questions = questions[:n_samples]

    samples: list[Sample] = []
    for row in questions:
        qid = str(row["id"])
        answer = str(row.get("answer") or "")
        evidence = row.get("evidence") or []
        if isinstance(evidence, str):
            evidence = [evidence]
        samples.append(
            Sample(
                qid=qid,
                question=str(row["question"]),
                answers=[answer],
                supporting_doc_ids=[],
                context_docs=corpus_docs,
                metadata={
                    "dataset": "graphrag-bench",
                    "subset": subset,
                    "source": row.get("source"),
                    "type": row.get("question_type"),
                    "level": row.get("question_type"),
                    "evidence": evidence,
                    "evidence_relations": row.get("evidence_relations"),
                    "corpus_chunks": len(corpus_docs),
                },
            )
        )
    return samples
