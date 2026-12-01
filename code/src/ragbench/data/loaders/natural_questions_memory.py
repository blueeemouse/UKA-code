"""Load the repository's Natural Questions document-QA variants.

The module keeps the question-local ``nq-html`` protocol separate from the
shared-corpus ``nq_open`` and HippoRAG2/REAR ``nq_rear`` protocols.  The latter
two loaders attach one shared ``Document`` list to every ``Sample`` so runners
can prepare a corpus once per experiment.
"""

from __future__ import annotations

import csv
import gzip
import itertools
import json
from pathlib import Path
from typing import Any, Iterable, Iterator

from ...core.types import Document, Sample


def _open_text(path: str | Path):
    """Open plain-text or gzip-compressed benchmark files."""
    path = Path(path)
    if path.name.endswith(".gz"):
        return gzip.open(path, mode="rt", encoding="utf-8", newline="")
    return path.open("r", encoding="utf-8", newline="")


def _clean_text(value: Any) -> str:
    return " ".join(str(value or "").split())


def _first_value(row: dict[str, Any], *names: str) -> Any:
    for name in names:
        if name in row and row[name] is not None:
            return row[name]
    return None


def _infer_corpus_format(path: str | Path, corpus_format: str) -> str:
    if corpus_format != "auto":
        return corpus_format.lower()
    name = Path(path).name.lower()
    if name.endswith(".parquet"):
        return "parquet"
    if name.endswith(".jsonl") or name.endswith(".jsonl.gz"):
        return "jsonl"
    return "tsv"


def _iter_tsv_rows(path: str | Path) -> Iterator[dict[str, str]]:
    """Read DPR's ``id<TAB>text<TAB>title`` passage format.

    The public DPR/Wikipedia split uses a header.  Supporting a headerless
    three-column file as well makes locally prepared smoke corpora convenient
    without changing the standard format.
    """
    with _open_text(path) as file_obj:
        reader = csv.reader(file_obj, delimiter="\t")
        try:
            first_row = next(reader)
        except StopIteration:
            return

        normalized = {str(value).strip().lower() for value in first_row}
        has_header = {"id", "text", "title"}.issubset(normalized)
        if has_header:
            header = [str(value).strip().lower() for value in first_row]
            for row in reader:
                if not row:
                    continue
                yield {
                    header[index]: value
                    for index, value in enumerate(row)
                    if index < len(header)
                }
            return

        rows = itertools.chain([first_row], reader)
        for row in rows:
            if len(row) < 2:
                continue
            yield {
                "id": row[0],
                "text": row[1],
                "title": row[2] if len(row) > 2 else "",
            }


def _iter_corpus_rows(path: str | Path, corpus_format: str) -> Iterator[dict[str, Any]]:
    if corpus_format == "tsv":
        yield from _iter_tsv_rows(path)
        return
    if corpus_format == "jsonl":
        with _open_text(path) as file_obj:
            for line in file_obj:
                if line.strip():
                    row = json.loads(line)
                    if isinstance(row, dict):
                        yield row
        return
    if corpus_format == "parquet":
        try:
            import pandas as pd
        except ModuleNotFoundError as exc:  # pragma: no cover - optional format guard
            raise ModuleNotFoundError(
                "NQ-Open parquet corpora require pandas and a parquet engine."
            ) from exc
        frame = pd.read_parquet(str(path))
        for row in frame.to_dict(orient="records"):
            yield row
        return
    raise ValueError(
        f"Unsupported NQ-Open corpus format: {corpus_format!r}; "
        "expected auto, tsv, jsonl, or parquet"
    )


def _load_nq_open_corpus(
    corpus_path: str | Path,
    *,
    corpus_format: str = "auto",
    max_docs: int | None = None,
) -> list[Document]:
    """Load a shared Wikipedia passage corpus used by NQ-Open retrievers."""
    if max_docs is not None and max_docs <= 0:
        raise ValueError("max_docs must be positive or None")

    resolved_format = _infer_corpus_format(corpus_path, corpus_format)
    documents: list[Document] = []
    for row_index, row in enumerate(_iter_corpus_rows(corpus_path, resolved_format)):
        passage_id = _first_value(row, "id", "doc_id", "passage_id")
        title = _clean_text(_first_value(row, "title", "document_title"))
        text_value = _first_value(row, "text", "passage")
        if text_value is None and "contents" in row:
            # FlashRAG's wiki18_100w corpus stores the page title as the first
            # line of ``contents`` rather than exposing a separate ``title``.
            raw_contents = str(row.get("contents") or "")
            first_line, separator, remainder = raw_contents.partition("\n")
            if not title:
                title = _clean_text(first_line).strip('"')
            text_value = remainder if separator else raw_contents
        text = _clean_text(text_value)
        if not text:
            continue
        if passage_id is None or not str(passage_id).strip():
            passage_id = f"passage-{row_index:08d}"
        if not title:
            title = "Wikipedia"

        documents.append(
            Document(
                doc_id=str(passage_id),
                title=title,
                text=text,
                metadata={
                    "dataset": "nq_open",
                    "corpus_scope": "shared",
                    "passage_index": len(documents),
                    "source_format": resolved_format,
                    # Standard open-domain systems represent title and text
                    # separately; retrievers can use this without duplicating
                    # the title in the answer context.
                    "retrieval_text": f"{title}\n{text}",
                },
            )
        )
        if max_docs is not None and len(documents) >= max_docs:
            break

    if not documents:
        raise ValueError(f"NQ-Open corpus contains no usable passages: {corpus_path}")
    return documents


def load_nq_open(
    jsonl_path: str | Path,
    corpus_path: str | Path,
    n_samples: int | None = None,
    skip_empty: bool = True,
    corpus_format: str = "auto",
    corpus_max_docs: int | None = None,
) -> list[Sample]:
    """Load the open-domain NQ setting with one shared Wikipedia corpus.

    NQ-Open rows contain only a question and a list of acceptable short
    answers.  Unlike NQ-HTML, they do not contain a question-local document;
    retrieval must therefore run over the supplied shared Wikipedia passage
    database (normally DPR's ``psgs_w100.tsv``).
    """
    corpus_documents = _load_nq_open_corpus(
        corpus_path,
        corpus_format=corpus_format,
        max_docs=corpus_max_docs,
    )
    samples: list[Sample] = []
    total = 0

    with _open_text(jsonl_path) as file_obj:
        for line in file_obj:
            if n_samples is not None and len(samples) >= n_samples:
                break
            if not line.strip():
                continue
            total += 1
            data = json.loads(line)
            question = _clean_text(data.get("question"))
            raw_answers = data.get("answer", data.get("answers", []))
            if isinstance(raw_answers, str):
                raw_answers = [raw_answers]
            elif not isinstance(raw_answers, (list, tuple)):
                raw_answers = []
            answers = [_clean_text(answer) for answer in raw_answers if _clean_text(answer)]
            if skip_empty and (not question or not answers):
                continue

            raw_qid = _first_value(data, "id", "question_id", "example_id")
            qid = str(raw_qid) if raw_qid is not None else f"nq-open-{total - 1:06d}"
            samples.append(
                Sample(
                    qid=qid,
                    question=question,
                    answers=answers or [""],
                    context_docs=corpus_documents,
                    metadata={
                        "dataset": "nq_open",
                        "corpus_scope": "shared",
                        "corpus_format": _infer_corpus_format(corpus_path, corpus_format),
                        "corpus_documents": len(corpus_documents),
                        "question_row": total - 1,
                    },
                )
            )

    print(
        f"Loaded {len(samples)} NQ-Open samples from {total} rows "
        f"with {len(corpus_documents)} shared passages"
    )
    return samples


def load_nq_rear(
    questions_path: str | Path,
    corpus_path: str | Path,
    n_samples: int | None = None,
    skip_empty: bool = True,
    corpus_max_docs: int | None = None,
) -> list[Sample]:
    """Load HippoRAG2/REAR's fixed NQ shared-corpus setting.

    The released question file contains query-local ``contexts`` with
    supporting labels.  Those contexts are retained only as evaluation
    metadata; methods receive the independent shared corpus file.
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
        title = _clean_text(row.get("title")) or "Wikipedia"
        corpus_documents.append(
            Document(
                doc_id=str(doc_id),
                title=title,
                text=text,
                metadata={
                    "dataset": "nq_rear",
                    "corpus_scope": "shared",
                    "passage_index": len(corpus_documents),
                    "retrieval_text": f"{title}\n{text}",
                },
            )
        )
        corpus_keys.setdefault((title, text), []).append(str(doc_id))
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

        supporting_titles = set()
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


def iter_nq_open(
    jsonl_path: str | Path,
    corpus_path: str | Path,
    batch_size: int = 64,
    n_samples: int | None = None,
    skip_empty: bool = True,
    corpus_format: str = "auto",
    corpus_max_docs: int | None = None,
) -> Iterable[list[Sample]]:
    """Yield NQ-Open samples in batches while preserving shared corpus identity."""
    samples = load_nq_open(
        jsonl_path,
        corpus_path,
        n_samples=n_samples,
        skip_empty=skip_empty,
        corpus_format=corpus_format,
        corpus_max_docs=corpus_max_docs,
    )
    for start in range(0, len(samples), batch_size):
        yield samples[start : start + batch_size]


def _extract_tokens(tokens: list[dict], start_idx: int, end_idx: int) -> str:
    """Extract non-HTML tokens whose byte ranges fall in ``[start_idx,end_idx)``."""
    selected_tokens = []
    for token in tokens:
        if token.get("html_token", False):
            continue
        if start_idx <= token.get("start_byte", 0) < end_idx:
            selected_tokens.append(token.get("token", ""))
    return " ".join(selected_tokens)


def _extract_answer_text(data: dict) -> list[str]:
    """Extract the first annotation's short answer, with long-answer fallback."""
    if not data.get("annotations"):
        return [""]

    annotation = data["annotations"][0]
    html = data.get("document_html", "")
    tokens = data.get("document_tokens", [])

    short_answers = annotation.get("short_answers", [])
    if short_answers and tokens:
        answers = []
        for short in short_answers:
            start = short.get("start_byte", 0)
            end = short.get("end_byte", len(html))
            text = _extract_tokens(tokens, start, end)
            if text:
                answers.append(text)
        if answers:
            return answers

    long_answer = annotation.get("long_answer", {})
    candidate_index = long_answer.get("candidate_index", -1)
    candidates = data.get("long_answer_candidates", [])
    if 0 <= candidate_index < len(candidates) and tokens:
        candidate = candidates[candidate_index]
        start = candidate.get("start_byte", 0)
        end = candidate.get("end_byte", len(html))
        text = _extract_tokens(tokens, start, end)
        if text:
            first_sentence = text.split(". ")[0]
            if first_sentence:
                return [first_sentence if first_sentence.endswith(".") else f"{first_sentence}."]

    return [""]


def _extract_all_paragraphs_from_html(html: str) -> list[str]:
    """Clean one NQ HTML snapshot and return unique paragraph-level text.

    BeautifulSoup is imported lazily so importing the framework does not make
    every environment install an NQ-only parser.  The main-worktree lock
    currently records BeautifulSoup 4.15.0; the exact parser version should
    be pinned in the dedicated NQ environment for a reproducible rerun.
    """
    try:
        from bs4 import BeautifulSoup
    except ModuleNotFoundError as exc:  # pragma: no cover - environment guard
        raise ModuleNotFoundError(
            "NQ-HTML loading requires beautifulsoup4; install it before "
            "running this benchmark."
        ) from exc

    soup = BeautifulSoup(html, "html.parser")
    for script in soup(["script", "style", "nav", "footer", "header", "aside"]):
        script.decompose()

    paragraphs = []
    for tag in soup.find_all(
        ["p", "div", "article", "section", "li", "h1", "h2", "h3", "h4", "h5", "h6"]
    ):
        text = tag.get_text(separator=" ", strip=True)
        if text and len(text) > 20:
            paragraphs.append(text)

    seen: set[str] = set()
    unique_paragraphs = []
    for paragraph in paragraphs:
        if paragraph not in seen:
            seen.add(paragraph)
            unique_paragraphs.append(paragraph)
    return unique_paragraphs


def _build_sample(data: dict, fallback_qid: int, *, skip_empty: bool) -> Sample | None:
    """Convert one raw JSONL row to a sample, or skip an empty-answer row."""
    question = data.get("question_text", "")
    answers = _extract_answer_text(data)
    if skip_empty and not any(answers):
        return None

    paragraphs = _extract_all_paragraphs_from_html(data.get("document_html", ""))
    qid = str(data.get("example_id", fallback_qid))
    context_docs = [
        Document(
            doc_id=f"{qid}_p{index}",
            text=paragraph,
            title=data.get("document_title", ""),
        )
        for index, paragraph in enumerate(paragraphs)
    ]
    return Sample(
        qid=qid,
        question=question,
        answers=answers,
        context_docs=context_docs,
        metadata={
            "dataset": "nq_html",
            "document_url": data.get("document_url", ""),
            "document_title": data.get("document_title", ""),
            "input_mode": "document_qa",
            "corpus_scope": "sample",
        },
    )


def load_natural_questions(
    jsonl_path: str | Path,
    n_samples: int | None = None,
    skip_empty: bool = True,
) -> list[Sample]:
    """Load the current main-worktree NQ-HTML protocol.

    ``n_samples`` counts valid, non-empty-answer samples, matching main's
    loader.  Each sample retains only its own cleaned HTML paragraphs.
    """
    samples: list[Sample] = []
    processed = 0
    total = 0

    with Path(jsonl_path).open(encoding="utf-8") as file_obj:
        for line in file_obj:
            if n_samples is not None and processed >= n_samples:
                break
            total += 1
            sample = _build_sample(json.loads(line), total, skip_empty=skip_empty)
            if sample is None:
                continue
            samples.append(sample)
            processed += 1

    print(f"Loaded {len(samples)} valid NQ-HTML samples from {total} total")
    return samples


def iter_natural_questions(
    jsonl_path: str | Path,
    batch_size: int = 64,
    n_samples: int | None = None,
    skip_empty: bool = True,
) -> Iterable[list[Sample]]:
    """Yield NQ-HTML samples in bounded batches as main's public API."""
    batch: list[Sample] = []
    processed = 0
    total = 0
    with Path(jsonl_path).open(encoding="utf-8") as file_obj:
        for line in file_obj:
            if n_samples is not None and processed >= n_samples:
                break
            total += 1
            sample = _build_sample(json.loads(line), total, skip_empty=skip_empty)
            if sample is None:
                continue
            batch.append(sample)
            processed += 1
            if len(batch) >= batch_size:
                yield batch
                batch = []
    if batch:
        yield batch
