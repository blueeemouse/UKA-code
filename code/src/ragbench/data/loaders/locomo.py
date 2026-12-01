"""LOCOMO loader.

The loader reads raw LOCOMO JSON directly and returns one ``Sample`` per
conversation. Each returned sample stores all questions for that conversation in
``qa_items`` and exposes turn-level ``context_docs`` for RAG baselines.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ragbench.core.types import Document, Sample

from ._timestamped_text import format_timestamped_turn


def _with_image_caption(text: str, turn: dict[str, Any]) -> str:
    caption = str(turn.get("blip_caption") or "").strip()
    if caption:
        return f"{text} (image description: {caption})"
    return text


def _session_keys(conversation: dict[str, Any]) -> list[str]:
    keys = [
        key
        for key, value in conversation.items()
        if key.startswith("session_")
        and not key.endswith("_date_time")
        and isinstance(value, list)
    ]
    return sorted(keys, key=lambda key: int(key.split("_")[1]))


def _build_turns_and_docs(
    sample_id: str,
    conversation: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[Document]]:
    turns: list[dict[str, Any]] = []
    docs: list[Document] = []
    speaker_a = conversation.get("speaker_a")
    speaker_b = conversation.get("speaker_b")

    for session_key in _session_keys(conversation):
        timestamp = conversation.get(f"{session_key}_date_time")
        for turn_index, raw_turn in enumerate(conversation.get(session_key, [])):
            speaker = raw_turn.get("speaker")
            text = _with_image_caption(str(raw_turn.get("text") or ""), raw_turn).strip()
            if not text:
                continue

            turn_id = str(raw_turn.get("dia_id") or f"{session_key}:{turn_index}")
            role = "user" if speaker == speaker_a else "assistant" if speaker == speaker_b else None
            metadata = {
                key: value
                for key, value in raw_turn.items()
                if key not in {"speaker", "dia_id", "text"}
            }
            turn_record = {
                "turn_id": turn_id,
                "content": text,
                "speaker": speaker,
                "role": role,
                "session_id": session_key,
                "timestamp": timestamp,
                "metadata": metadata,
            }
            turns.append(turn_record)
            docs.append(
                Document(
                    doc_id=turn_id,
                    text=format_timestamped_turn(speaker, text, timestamp),
                    title=session_key,
                    metadata={
                        "sample_id": sample_id,
                        "speaker": speaker,
                        "role": role,
                        "session_id": session_key,
                        "timestamp": timestamp,
                        **metadata,
                    },
                )
            )

    return turns, docs


def _build_qa_items(sample_id: str, qa_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for qa_index, qa in enumerate(qa_items):
        answer = qa.get("answer")
        adversarial_answer = qa.get("adversarial_answer")
        category = qa.get("category")
        if str(category) == "5":
            continue
        answers = [str(adversarial_answer if str(category) == "5" and adversarial_answer else answer or "")]
        supporting_doc_ids = [str(evidence) for evidence in qa.get("evidence", [])]
        normalized.append(
            {
                "qid": f"{sample_id}_q{qa_index}",
                "question": str(qa.get("question") or ""),
                "answers": answers,
                "category": category,
                "supporting_doc_ids": supporting_doc_ids,
                "metadata": {
                    "qa_index": qa_index,
                    "evidence": supporting_doc_ids,
                    **{
                        key: value
                        for key, value in qa.items()
                        if key not in {"question", "answer", "adversarial_answer", "category", "evidence"}
                    },
                },
            }
        )
    return normalized


def _sample_from_record(record: dict[str, Any], index: int) -> Sample:
    sample_id = str(record.get("sample_id") or f"sample_{index}")
    conversation = record.get("conversation") or {}
    conversation_turns, context_docs = _build_turns_and_docs(sample_id, conversation)
    qa_items = _build_qa_items(sample_id, list(record.get("qa") or []))
    return Sample(
        qid=sample_id,
        question="",
        answers=[],
        context_docs=context_docs,
        metadata={
            "dataset": "locomo",
            "sample_id": sample_id,
            "speaker_a": conversation.get("speaker_a"),
            "speaker_b": conversation.get("speaker_b"),
            "event_summary": record.get("event_summary"),
            "observation": record.get("observation"),
            "session_summary": record.get("session_summary"),
        },
        sample_id=sample_id,
        qa_items=qa_items,
        conversation_turns=conversation_turns,
    )


def load_locomo(path: str | Path, n_samples: int | None = None) -> list[Sample]:
    """Load raw LOCOMO samples as conversation-level ``Sample`` objects."""

    input_path = Path(path)
    with input_path.open("r", encoding="utf-8") as file_obj:
        payload = json.load(file_obj)

    if isinstance(payload, dict):
        if "samples" in payload:
            records = payload["samples"]
        elif "qa" in payload and "conversation" in payload:
            records = [payload]
        else:
            raise ValueError(f"Unsupported LOCOMO payload at {input_path}")
    elif isinstance(payload, list):
        records = payload
    else:
        raise ValueError(f"Unsupported LOCOMO payload at {input_path}")

    if n_samples is not None:
        records = records[:n_samples]

    return [_sample_from_record(record, index) for index, record in enumerate(records)]
