"""Natural Questions loader.

Reads the Natural Questions dataset JSONL format and converts each row to a
unified :class:`Sample`.

Natural Questions provides:
- question_text: The question
- document_html: The HTML document containing the answer
- annotations: Multiple annotations with long/short answers

We extract:
- question as the query
- short answers as ground truth (from the first annotation)
- long answer as context document (cleaned HTML)
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable
import re

import json
from bs4 import BeautifulSoup

from ragbench.core.types import Document, Sample


def _extract_tokens(tokens: list[dict], start_idx: int, end_idx: int) -> str:
    """Extract text from token list using index ranges."""
    selected_tokens = []
    for token in tokens:
        if token.get("html_token", False):
            continue
        if start_idx <= token.get("start_byte", 0) < end_idx:
            selected_tokens.append(token.get("token", ""))
    return " ".join(selected_tokens)


def _extract_answer_text(data: dict) -> list[str]:
    """Extract answers from the first annotation.

    Uses token-based extraction for cleaner results.
    """
    if not data.get("annotations"):
        return [""]

    annotation = data["annotations"][0]
    html = data["document_html"]
    tokens = data.get("document_tokens", [])

    # Try short answers first using tokens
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

    # Fall back to long answer candidate using tokens
    long_answer = annotation.get("long_answer", {})
    idx = long_answer.get("candidate_index", -1)
    candidates = data.get("long_answer_candidates", [])

    if idx >= 0 and idx < len(candidates) and tokens:
        candidate = candidates[idx]
        start = candidate.get("start_byte", 0)
        end = candidate.get("end_byte", len(html))
        text = _extract_tokens(tokens, start, end)
        if text:
            # Take first sentence as answer
            sentences = text.split('. ')
            if sentences:
                answer = sentences[0]
                if not answer.endswith('.'):
                    answer += '.'
                return [answer]

    return [""]


def _extract_long_answer_text(data: dict) -> str:
    """Extract the long answer as context text using tokens."""
    if not data.get("annotations"):
        return ""

    annotation = data["annotations"][0]
    long_answer = annotation.get("long_answer", {})

    if not long_answer or long_answer.get("candidate_index", -1) < 0:
        return ""

    html = data["document_html"]
    tokens = data.get("document_tokens", [])
    idx = long_answer.get("candidate_index", -1)
    candidates = data.get("long_answer_candidates", [])

    if idx >= 0 and idx < len(candidates):
        candidate = candidates[idx]
        start = candidate.get("start_byte", 0)
        end = candidate.get("end_byte", len(html))

        # Use token extraction for clean text
        if tokens:
            return _extract_tokens(tokens, start, end)

        # Fallback to HTML
        text = html[start:end]
        soup = BeautifulSoup(text, "html.parser")
        return soup.get_text(separator=" ", strip=True)

    return ""


def _split_paragraphs(text: str) -> list[str]:
    """Split text into paragraphs."""
    paragraphs = []
    current = []

    for line in text.split("\n"):
        line = line.strip()
        if line:
            current.append(line)
        elif current:
            paragraphs.append(" ".join(current))
            current = []

    if current:
        paragraphs.append(" ".join(current))

    return [p for p in paragraphs if p]


def _extract_all_paragraphs_from_html(html: str) -> list[str]:
    """Extract all paragraphs from HTML document.

    This parses the HTML and extracts text from <p> tags and other
    paragraph-level elements to create a searchable context.
    """
    soup = BeautifulSoup(html, "html.parser")

    # Remove script and style elements
    for script in soup(["script", "style", "nav", "footer", "header", "aside"]):
        script.decompose()

    paragraphs = []

    # Extract from common paragraph-level tags
    for tag in soup.find_all(['p', 'div', 'article', 'section', 'li', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6']):
        text = tag.get_text(separator=" ", strip=True)
        if text and len(text) > 20:  # Filter out very short elements
            paragraphs.append(text)

    # Remove duplicates while preserving order
    seen = set()
    unique_paragraphs = []
    for p in paragraphs:
        if p not in seen:
            seen.add(p)
            unique_paragraphs.append(p)

    return unique_paragraphs


def load_natural_questions(
    jsonl_path: str | Path,
    n_samples: int | None = None,
    skip_empty: bool = True,
    include_context: bool = True,  # NEW: if True, include context_docs from sample's HTML
    use_full_html: bool = True,  # NEW: if True, extract all paragraphs from HTML
) -> list[Sample]:
    """Load Natural Questions samples from a JSONL file.

    Args:
        jsonl_path: Path to the NQ JSONL file.
        n_samples: optional cap (useful for smoke tests).
        skip_empty: skip samples with empty answers.
        include_context: if False, don't include context_docs (for external KB).
        use_full_html: if True, extract all paragraphs from HTML; if False, only long answer.
    """
    samples: list[Sample] = []
    processed = 0
    total = 0

    with open(jsonl_path) as f:
        for line in f:
            if n_samples is not None and processed >= n_samples:
                break

            data = json.loads(line)
            total += 1

            # Extract question and answers
            question = data.get("question_text", "")
            answers = _extract_answer_text(data)

            # Skip samples with empty answers if requested
            if skip_empty and not any(answers):
                continue

            processed += 1

            # Create context documents from paragraphs
            context_docs = []
            if include_context:
                if use_full_html:
                    # Extract all paragraphs from the full HTML document
                    html = data.get("document_html", "")
                    paragraphs = _extract_all_paragraphs_from_html(html)
                else:
                    # Use only long answer as context (old behavior)
                    long_answer_text = _extract_long_answer_text(data)
                    paragraphs = _split_paragraphs(long_answer_text) if long_answer_text else []

                for j, para in enumerate(paragraphs):
                    context_docs.append(
                        Document(
                            doc_id=f"{data.get('example_id', total)}_p{j}",
                            text=para,
                            title=data.get("document_title", ""),
                        )
                    )

            samples.append(
                Sample(
                    qid=str(data.get("example_id", total)),
                    question=question,
                    answers=answers,
                    context_docs=context_docs,
                    metadata={
                        "document_url": data.get("document_url", ""),
                        "document_title": data.get("document_title", ""),
                    },
                )
            )

    print(f"Loaded {len(samples)} valid samples from {total} total")
    return samples


def iter_natural_questions(
    jsonl_path: str | Path,
    batch_size: int = 64,
    n_samples: int | None = None,
    skip_empty: bool = True,
    include_context: bool = True,
    use_full_html: bool = True,
) -> Iterable[list[Sample]]:
    """Stream samples in batches (for memory-bounded runs).

    Args:
        include_context: if False, don't include context_docs (for external KB).
        use_full_html: if True, extract all paragraphs from HTML.
    """
    batch: list[Sample] = []
    processed = 0
    total = 0

    with open(jsonl_path) as f:
        for line in f:
            if n_samples is not None and processed >= n_samples:
                break

            data = json.loads(line)
            total += 1

            question = data.get("question_text", "")
            answers = _extract_answer_text(data)

            # Skip samples with empty answers if requested
            if skip_empty and not any(answers):
                continue

            processed += 1

            # Create context documents from paragraphs
            context_docs = []
            if include_context:
                if use_full_html:
                    # Extract all paragraphs from the full HTML document
                    html = data.get("document_html", "")
                    paragraphs = _extract_all_paragraphs_from_html(html)
                else:
                    # Use only long answer as context (old behavior)
                    long_answer_text = _extract_long_answer_text(data)
                    paragraphs = _split_paragraphs(long_answer_text) if long_answer_text else []

                for j, para in enumerate(paragraphs):
                    context_docs.append(
                        Document(
                            doc_id=f"{data.get('example_id', total)}_p{j}",
                            text=para,
                            title=data.get("document_title", ""),
                        )
                    )

            batch.append(
                Sample(
                    qid=str(data.get("example_id", total)),
                    question=question,
                    answers=answers,
                    context_docs=context_docs,
                    metadata={
                        "document_url": data.get("document_url", ""),
                        "document_title": data.get("document_title", ""),
                    },
                )
            )

            if len(batch) >= batch_size:
                yield batch
                batch = []

    if batch:
        yield batch

# Additional shared-corpus loaders used by memory experiments.
from .natural_questions_memory import load_nq_open, load_nq_rear, iter_nq_open
