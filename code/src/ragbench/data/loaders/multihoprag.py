"""MultiHop-RAG loader aligned with the main RAG worktree.

MultiHop-RAG contains a shared news corpus and query-level evidence metadata.
Each sample therefore points to the same chunked corpus; a shared-corpus
runner should ingest those chunks once before answering the queries.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ...core.types import Document, Sample


DEFAULT_ROOT = Path("/raid5/zhiyangli/benchmark/MultiHopRAG")


def _clean_text(value: Any) -> str:
    return " ".join(str(value or "").split())


def _chunk_text(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    text = str(text or "").strip()
    if not text:
        return []
    if max_chars <= 0 or len(text) <= max_chars:
        return [text]

    chunks: list[str] = []
    start = 0
    overlap = max(0, min(overlap_chars, max_chars // 2))
    while start < len(text):
        end = min(len(text), start + max_chars)
        if end < len(text):
            boundary = max(text.rfind("\n", start, end), text.rfind(". ", start, end))
            if boundary > start + max_chars // 2:
                end = boundary + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def load_multihoprag_corpus(
    root: str | Path = DEFAULT_ROOT,
    *,
    max_chars: int = 1800,
    overlap_chars: int = 200,
) -> list[Document]:
    """Load and chunk the shared MultiHop-RAG news corpus."""
    root = Path(root)
    rows = json.loads((root / "corpus.json").read_text(encoding="utf-8"))
    documents: list[Document] = []
    seen: set[tuple[str, str]] = set()

    for doc_index, row in enumerate(rows):
        title = _clean_text(row.get("title")) or f"MultiHopRAG document {doc_index}"
        url = _clean_text(row.get("url"))
        body = str(row.get("body") or "").strip()
        prefix_parts = [
            f"Title: {title}",
            f"Source: {_clean_text(row.get('source'))}",
            f"Author: {_clean_text(row.get('author'))}",
            f"Published at: {_clean_text(row.get('published_at'))}",
            f"Category: {_clean_text(row.get('category'))}",
        ]
        prefix = "\n".join(part for part in prefix_parts if not part.endswith(": "))

        for chunk_index, chunk in enumerate(_chunk_text(body, max_chars, overlap_chars)):
            key = (title, chunk)
            if key in seen:
                continue
            seen.add(key)
            documents.append(
                Document(
                    doc_id=f"multihoprag-doc-{doc_index:04d}-chunk-{chunk_index:03d}",
                    title=title,
                    text=f"{prefix}\n\n{chunk}".strip(),
                    metadata={
                        "dataset": "multihoprag",
                        "source": _clean_text(row.get("source")),
                        "author": _clean_text(row.get("author")),
                        "published_at": _clean_text(row.get("published_at")),
                        "category": _clean_text(row.get("category")),
                        "url": url,
                        "doc_index": doc_index,
                        "chunk_index": chunk_index,
                    },
                )
            )
    return documents


def load_multihoprag(
    root: str | Path = DEFAULT_ROOT,
    *,
    n_samples: int | None = None,
    max_chars: int = 1800,
    overlap_chars: int = 200,
    attach_corpus: bool = True,
) -> list[Sample]:
    """Load queries without dropping official insufficient-evidence rows."""
    root = Path(root)
    rows = json.loads((root / "MultiHopRAG.json").read_text(encoding="utf-8"))
    if n_samples is not None:
        rows = rows[:n_samples]

    corpus_documents = (
        load_multihoprag_corpus(root, max_chars=max_chars, overlap_chars=overlap_chars)
        if attach_corpus
        else []
    )

    samples: list[Sample] = []
    for index, row in enumerate(rows):
        answer = _clean_text(row.get("answer"))
        # null_query rows intentionally use "Insufficient information." as
        # their answer. Only malformed rows with no answer are omitted.
        if not answer:
            continue

        evidence = row.get("evidence_list") or []
        supporting_doc_ids: list[str] = []
        evidence_titles: list[str] = []
        evidence_urls: list[str] = []
        for item in evidence:
            if not isinstance(item, dict):
                continue
            title = _clean_text(item.get("title"))
            url = _clean_text(item.get("url"))
            if title:
                evidence_titles.append(title)
                supporting_doc_ids.append(title)
            if url:
                evidence_urls.append(url)
                supporting_doc_ids.append(url)

        samples.append(
            Sample(
                qid=f"multihoprag-{index:04d}",
                question=str(row.get("query") or "").strip(),
                answers=[answer],
                supporting_doc_ids=supporting_doc_ids,
                context_docs=corpus_documents,
                metadata={
                    "dataset": "multihoprag",
                    "split": "full",
                    "type": _clean_text(row.get("question_type")),
                    "level": _clean_text(row.get("question_type")),
                    "evidence_titles": evidence_titles,
                    "evidence_urls": evidence_urls,
                    "evidence_list": evidence,
                    "corpus_scope": "shared",
                },
            )
        )
    return samples
