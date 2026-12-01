"""LOCOMO loader compatible with the agentic-suite data protocol."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ragbench.core.types import Document, Sample

from ._timestamped_text import format_timestamped_turn


def _session_keys(conversation: dict[str, Any]) -> list[str]:
    keys = [
        key
        for key, value in conversation.items()
        if key.startswith("session_")
        and not key.endswith("_date_time")
        and isinstance(value, list)
    ]
    return sorted(keys, key=lambda key: int(key.split("_")[1]))


def _conversation_documents(
    sample_id: str,
    conversation: dict[str, Any],
) -> list[Document]:
    documents: list[Document] = []
    for session_key in _session_keys(conversation):
        timestamp = conversation.get(f"{session_key}_date_time")
        for turn in conversation.get(session_key, []):
            text = str(turn.get("text") or "")
            caption = str(turn.get("blip_caption") or "").strip()
            if caption:
                text += f" (image description: {caption})"
            text = text.strip()
            if not text:
                continue

            speaker = turn.get("speaker")
            doc_id = str(turn.get("dia_id") or f"{session_key}:{len(documents)}")
            documents.append(
                Document(
                    doc_id=doc_id,
                    text=format_timestamped_turn(speaker, text, timestamp),
                    title=session_key,
                    metadata={
                        "dataset": "locomo",
                        "sample_id": sample_id,
                        "speaker": speaker,
                        "session_id": session_key,
                        "timestamp": timestamp,
                    },
                )
            )
    return documents


def load_locomo(path: str | Path, n_samples: int | None = None) -> list[Sample]:
    """Load LOCOMO as one flat ``Sample`` per non-adversarial question.

    This matches ``runs/agentic_suite_20260918/data.py``: all questions from
    one conversation share the same conversation-local document list, and
    category 5 is excluded from the benchmark protocol.
    """

    records = json.loads(Path(path).read_text(encoding="utf-8"))
    samples: list[Sample] = []
    for record in records:
        sample_id = str(record.get("sample_id") or f"sample_{len(samples)}")
        conversation = dict(record.get("conversation") or {})
        documents = _conversation_documents(sample_id, conversation)
        for qa_index, qa in enumerate(record.get("qa") or []):
            if str(qa.get("category")) == "5":
                continue
            if n_samples is not None and len(samples) >= n_samples:
                return samples
            question = str(qa.get("question") or "")
            answer = str(qa.get("answer") or "")
            category = qa.get("category")
            samples.append(
                Sample(
                    qid=f"{sample_id}_q{qa_index}",
                    question=question,
                    answers=[answer],
                    context_docs=documents,
                    metadata={
                        "dataset": "locomo",
                        "sample_id": sample_id,
                        "type": category,
                        "category": category,
                    },
                )
            )
    return samples
