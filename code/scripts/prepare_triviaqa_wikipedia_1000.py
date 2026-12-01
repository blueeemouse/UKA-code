"""Freeze a reproducible 1,000-question TriviaQA Wikipedia benchmark.

The frozen benchmark is built from the local Hugging Face-style
``rc.wikipedia`` validation parquet.  Question selection is deterministic:
questions are ranked by ``SHA256(seed + "\\0" + question_id)`` and the first
``n_samples`` are selected.  This avoids depending on Python's random-number
implementation or parquet row order.

The script writes three related artifacts:

* ``questions.jsonl``: the fixed question/answer manifest;
* ``evidence_documents.jsonl``: deduplicated full evidence documents;
* ``corpus_chunks.jsonl``: the shared chunked corpus used by retrieval.

The generated corpus is an evidence-pooled TriviaQA corpus, not a full
Wiki-2018 corpus.  It should therefore be described as a derived shared
corpus in experiment reports.

Example::

    .venv-graphrag/bin/python scripts/prepare_triviaqa_wikipedia_1000.py \
        --input /raid5/zhiyangli/benchmark/trivia_qa/rc.wikipedia/validation-00000-of-00001.parquet \
        --output-dir /raid5/zhiyangli/benchmark/TriviaQA_rc.wikipedia_validation_1000
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


DEFAULT_INPUT = Path(
    "/raid5/zhiyangli/benchmark/trivia_qa/rc.wikipedia/"
    "validation-00000-of-00001.parquet"
)
DEFAULT_OUTPUT = Path(
    "/raid5/zhiyangli/benchmark/TriviaQA_rc.wikipedia_validation_1000"
)
DEFAULT_SEED = "42"
DEFAULT_CHUNK_MAX_CHARS = 800


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk_size):
            digest.update(block)
    return digest.hexdigest()


def _sha1_text(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def _clean(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _field_values(collection: Any, field: str) -> list[Any]:
    """Read both Arrow's struct-of-lists and list-of-structs representations."""
    if not collection:
        return []
    if isinstance(collection, dict):
        values = collection.get(field) or []
        return list(values)
    if isinstance(collection, list):
        return [item.get(field) if isinstance(item, dict) else None for item in collection]
    return []


def _iter_rows(
    path: Path,
    batch_size: int,
    columns: list[str] | None = None,
) -> Iterable[dict[str, Any]]:
    try:
        import pyarrow.parquet as parquet
    except ImportError as error:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "This script requires pyarrow. Use an environment containing pyarrow, "
            "for example .venv-graphrag."
        ) from error

    parquet_file = parquet.ParquetFile(path)
    selected_columns = columns or [
        "question_id",
        "question",
        "answer",
        "entity_pages",
        "search_results",
    ]
    for batch in parquet_file.iter_batches(columns=selected_columns, batch_size=batch_size):
        yield from batch.to_pylist()


def _selection_key(seed: str, qid: str) -> str:
    return hashlib.sha256(f"{seed}\0{qid}".encode("utf-8")).hexdigest()


def _answer_aliases(answer: Any) -> list[str]:
    if not isinstance(answer, dict):
        return []
    values: list[str] = []
    for field in ("value", "normalized_value", "aliases", "normalized_aliases"):
        raw = answer.get(field)
        candidates = raw if isinstance(raw, list) else [raw]
        for candidate in candidates:
            value = _clean(candidate)
            if value and value not in values:
                values.append(value)
    return values


def _chunk_long_text(text: str, max_chars: int) -> list[str]:
    step = max(1, max_chars - max(80, max_chars // 5))
    chunks: list[str] = []
    start = 0
    while start < len(text):
        chunk = text[start : start + max_chars].strip()
        if chunk:
            chunks.append(chunk)
        if start + max_chars >= len(text):
            break
        start += step
    return chunks


def _chunk_text(text: str, max_chars: int) -> list[str]:
    """Use the same sentence-aware, 800-character style as S2G-RAG."""
    cleaned = _clean(text)
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    sentences = [
        part.strip()
        for part in re.split(r"(?<=[.!?])\s+", cleaned)
        if part and part.strip()
    ]
    if len(sentences) <= 1:
        return _chunk_long_text(cleaned, max_chars)

    chunks: list[str] = []
    start = 0
    while start < len(sentences):
        current: list[str] = []
        current_len = 0
        end = start
        while end < len(sentences):
            sentence = sentences[end]
            sentence_len = len(sentence) + (1 if current else 0)
            if current and current_len + sentence_len > max_chars:
                break
            if not current and len(sentence) > max_chars:
                chunks.extend(_chunk_long_text(sentence, max_chars))
                end += 1
                break
            current.append(sentence)
            current_len += sentence_len
            end += 1
        if current:
            chunks.append(" ".join(current).strip())
        if end >= len(sentences):
            break
        start = end

    return list(dict.fromkeys(chunk for chunk in chunks if chunk))


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _collect_page_records(
    row: dict[str, Any],
    qid: str,
    include_search_context: bool,
) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []

    def add_collection(
        collection_name: str,
        collection: Any,
        text_field: str,
        source_type: str,
    ) -> None:
        titles = _field_values(collection, "title")
        filenames = _field_values(collection, "filename")
        doc_sources = _field_values(collection, "doc_source")
        urls = _field_values(collection, "url")
        texts = _field_values(collection, text_field)
        for index, text_value in enumerate(texts):
            text = _clean(text_value)
            title = _clean(titles[index] if index < len(titles) else "")
            filename = _clean(filenames[index] if index < len(filenames) else "")
            if not text or not title and not filename:
                continue
            records.append(
                {
                    "source_type": source_type,
                    "title": title,
                    "filename": filename,
                    "doc_source": _clean(doc_sources[index] if index < len(doc_sources) else ""),
                    "url": _clean(urls[index] if index < len(urls) else ""),
                    "text": text,
                    "source_qid": qid,
                    "source_collection": collection_name,
                }
            )

    add_collection(
        "entity_pages",
        row.get("entity_pages"),
        "wiki_context",
        "entity_page",
    )
    if include_search_context:
        add_collection(
            "search_results",
            row.get("search_results"),
            "search_context",
            "search_result",
        )
    return records


def _build_artifacts(
    selected_rows: list[dict[str, Any]],
    seed: str,
    chunk_max_chars: int,
    include_search_context: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    # Match S2G-RAG's corpus semantics: a document is identified globally by
    # its cleaned (title, text) pair, regardless of source filename/type.
    documents_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    qid_to_document_keys: dict[str, list[tuple[str, str]]] = defaultdict(list)
    source_counts = defaultdict(int)

    for row in selected_rows:
        qid = _clean(row.get("question_id"))
        for record in _collect_page_records(row, qid, include_search_context):
            key = (record["title"], record["text"])

            if key not in documents_by_key:
                doc_hash = _sha1_text(f"{record['title']}\n{record['text']}")
                documents_by_key[key] = {
                    "doc_id": f"triviaqa_doc_{doc_hash[:20]}",
                    "title": record["title"],
                    "filename": record["filename"],
                    "doc_source": record["doc_source"],
                    "url": record["url"],
                    "source_type": record["source_type"],
                    "text": record["text"],
                    "source_qids": [],
                }
            document = documents_by_key[key]
            if qid not in document["source_qids"]:
                document["source_qids"].append(qid)
            if key not in qid_to_document_keys[qid]:
                qid_to_document_keys[qid].append(key)
            source_counts[record["source_type"]] += 1

    documents = sorted(documents_by_key.values(), key=lambda item: item["doc_id"])
    key_to_document = documents_by_key
    chunks: list[dict[str, Any]] = []
    qid_to_chunk_ids: dict[str, list[str]] = defaultdict(list)
    for document in documents:
        document["source_qids"] = sorted(document["source_qids"])
        for chunk_index, text in enumerate(_chunk_text(document["text"], chunk_max_chars)):
            chunk_id = f"{document['doc_id']}_chunk_{chunk_index:04d}"
            chunk = {
                "chunk_id": chunk_id,
                "doc_id": document["doc_id"],
                "chunk_index": chunk_index,
                "title": document["title"],
                "filename": document["filename"],
                "doc_source": document["doc_source"],
                "url": document["url"],
                "source_type": document["source_type"],
                "text": text,
            }
            chunks.append(chunk)
            for qid in document["source_qids"]:
                qid_to_chunk_ids[qid].append(chunk_id)

    questions: list[dict[str, Any]] = []
    for rank, row in enumerate(selected_rows):
        qid = _clean(row.get("question_id"))
        document_ids = sorted(
            key_to_document[key]["doc_id"] for key in qid_to_document_keys.get(qid, [])
        )
        chunk_ids = sorted(qid_to_chunk_ids.get(qid, []))
        questions.append(
            {
                "qid": qid,
                "question": _clean(row.get("question")),
                "answers": _answer_aliases(row.get("answer")),
                "split": "validation",
                "dataset": "mandarjoshi/trivia_qa",
                "config": "rc.wikipedia",
                "selection_rank": rank,
                "selection_key": _selection_key(seed, qid),
                "evidence_doc_ids": document_ids,
                "evidence_chunk_ids": chunk_ids,
                "n_evidence_docs": len(document_ids),
                "n_evidence_chunks": len(chunk_ids),
            }
        )

    stats = {
        "source_records_before_dedup": dict(sorted(source_counts.items())),
        "unique_evidence_documents": len(documents),
        "unique_corpus_chunks": len(chunks),
        "empty_evidence_questions": [
            row["qid"] for row in questions if not row["evidence_doc_ids"]
        ],
        "total_document_characters": sum(len(row["text"]) for row in documents),
        "total_chunk_characters": sum(len(row["text"]) for row in chunks),
    }
    return questions, documents, chunks, stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--n-samples", type=int, default=1000)
    parser.add_argument("--seed", default=DEFAULT_SEED)
    parser.add_argument("--chunk-max-chars", type=int, default=DEFAULT_CHUNK_MAX_CHARS)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument(
        "--include-search-context",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also include non-empty search_results.search_context, matching S2G-RAG's parser.",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not args.input.is_file():
        parser.error(f"Input parquet does not exist: {args.input}")
    if args.n_samples <= 0 or args.chunk_max_chars <= 0 or args.batch_size <= 0:
        parser.error("n-samples, chunk-max-chars, and batch-size must be positive")
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.overwrite:
        parser.error(f"Output directory is non-empty; pass --overwrite: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    qids: list[str] = []
    for row in _iter_rows(args.input, args.batch_size, columns=["question_id"]):
        qid = _clean(row.get("question_id"))
        if not qid:
            raise ValueError("Encountered a TriviaQA row without question_id")
        qids.append(qid)

    if len(qids) != len(set(qids)):
        raise ValueError("Input contains duplicate question_id values")

    if len(qids) < args.n_samples:
        raise ValueError(
            f"Input contains only {len(qids)} unique questions, "
            f"cannot select {args.n_samples}"
        )

    selected_qids = sorted(
        qids,
        key=lambda qid: (_selection_key(args.seed, qid), qid),
    )[: args.n_samples]
    selected_qids.sort()
    selected_qid_set = set(selected_qids)
    rows_by_qid: dict[str, dict[str, Any]] = {}
    for row in _iter_rows(args.input, args.batch_size):
        qid = _clean(row.get("question_id"))
        if qid in selected_qid_set:
            rows_by_qid[qid] = row
    if len(rows_by_qid) != len(selected_qids):
        missing = sorted(selected_qid_set - rows_by_qid.keys())
        raise ValueError(f"Selected question IDs could not be reloaded: {missing[:10]}")
    selected_rows = [rows_by_qid[qid] for qid in selected_qids]

    questions, documents, chunks, stats = _build_artifacts(
        selected_rows,
        seed=args.seed,
        chunk_max_chars=args.chunk_max_chars,
        include_search_context=args.include_search_context,
    )
    if stats["empty_evidence_questions"]:
        raise ValueError(
            "Selected questions without evidence: "
            + ", ".join(stats["empty_evidence_questions"])
        )

    questions_path = args.output_dir / "questions.jsonl"
    documents_path = args.output_dir / "evidence_documents.jsonl"
    chunks_path = args.output_dir / "corpus_chunks.jsonl"
    _write_jsonl(questions_path, questions)
    _write_jsonl(documents_path, documents)
    _write_jsonl(chunks_path, chunks)

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "dataset": "mandarjoshi/trivia_qa",
        "config": "rc.wikipedia",
        "split": "validation",
        "source_input": str(args.input.resolve()),
        "source_input_sha256": _sha256_file(args.input),
        "sampling": {
            "population_size": len(qids),
            "sample_size": len(questions),
            "seed": args.seed,
            "algorithm": "sort by SHA256(seed + NUL + question_id), take first n",
            "question_order_in_output": "question_id ascending",
            "question_ids": [row["qid"] for row in questions],
        },
        "evidence": {
            "include_entity_pages_wiki_context": True,
            "include_search_results_search_context": args.include_search_context,
            "deduplication": "global (title, text), matching S2G-RAG",
        },
        "chunking": {
            "max_chars": args.chunk_max_chars,
            "sentence_aware": True,
            "overlap_sentences": 0,
            "implementation": "S2G-RAG-compatible sentence-aware chunking",
        },
        "stats": stats,
        "output_files": {
            "questions.jsonl": {
                "path": str(questions_path),
                "sha256": _sha256_file(questions_path),
            },
            "evidence_documents.jsonl": {
                "path": str(documents_path),
                "sha256": _sha256_file(documents_path),
            },
            "corpus_chunks.jsonl": {
                "path": str(chunks_path),
                "sha256": _sha256_file(chunks_path),
            },
        },
    }
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    readme = args.output_dir / "README.md"
    readme.write_text(
        "# Frozen TriviaQA Wikipedia 1000\n\n"
        "This is a reproducible evidence-pooled corpus derived from the "
        "TriviaQA `rc.wikipedia` validation split. It is not the full "
        "Wiki-2018 open-domain corpus. See `manifest.json` for the exact "
        "input hash, question IDs, sampling algorithm, and output hashes.\n\n"
        f"- Questions: {len(questions)}\n"
        f"- Evidence documents: {len(documents)}\n"
        f"- Corpus chunks: {len(chunks)}\n"
        f"- Chunk max chars: {args.chunk_max_chars}\n"
        f"- Search-context option enabled: {args.include_search_context}\n"
        f"- Non-empty search-context records: "
        f"{stats['source_records_before_dedup'].get('search_result', 0)}\n",
        encoding="utf-8",
    )

    print(json.dumps({"output_dir": str(args.output_dir), **stats}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
