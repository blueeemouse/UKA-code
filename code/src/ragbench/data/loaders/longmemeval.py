"""LongMemEval loader.

The loader reads raw LongMemEval JSON directly and returns one ``Sample`` per
question. Each sample stores that question in ``qa_items`` and keeps the
question-specific haystack sessions as ``conversation_turns`` and
``context_docs``. This preserves LongMemEval's per-question retrieval scope and
avoids mixing haystacks across questions.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ragbench.core.types import Document, Sample


def _records_from_payload(payload: Any, input_path: Path) -> list[dict[str, Any]]:
    if isinstance(payload, dict):
        if isinstance(payload.get("samples"), list):
            records = payload["samples"]
        elif isinstance(payload.get("data"), list):
            records = payload["data"]
        elif "question" in payload and "haystack_sessions" in payload:
            records = [payload]
        else:
            raise ValueError(f"Unsupported LongMemEval payload at {input_path}")
    elif isinstance(payload, list):
        records = payload
    else:
        raise ValueError(f"Unsupported LongMemEval payload at {input_path}")

    return [record for record in records if isinstance(record, dict)]


def _session_id(record: dict[str, Any], session_index: int) -> str:
    session_ids = record.get("haystack_session_ids") or []
    if session_index < len(session_ids) and session_ids[session_index] is not None:
        return str(session_ids[session_index])
    return f"session_{session_index}"


def _session_date(record: dict[str, Any], session_index: int) -> str | None:
    session_dates = record.get("haystack_dates") or []
    if session_index < len(session_dates) and session_dates[session_index] is not None:
        return str(session_dates[session_index])
    return None


def _build_turns_and_docs(
    sample_id: str,
    record: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[Document]]:
    turns: list[dict[str, Any]] = []
    docs: list[Document] = []
    haystack_sessions = record.get("haystack_sessions") or []

    for session_index, session in enumerate(haystack_sessions):
        if not isinstance(session, list):
            continue

        session_id = _session_id(record, session_index)
        timestamp = _session_date(record, session_index)
        for turn_index, raw_turn in enumerate(session):
            if not isinstance(raw_turn, dict):
                continue
            role = str(raw_turn.get("role") or "").strip()
            content = str(raw_turn.get("content") or "").strip()
            if not role or not content:
                continue

            turn_id = f"{session_id}:{turn_index}"
            metadata = {
                key: value
                for key, value in raw_turn.items()
                if key not in {"role", "content"}
            }
            turn_record = {
                "turn_id": turn_id,
                "content": content,
                "speaker": role,
                "role": role,
                "session_id": session_id,
                "timestamp": timestamp,
                "metadata": {
                    "haystack_session_index": session_index,
                    "haystack_turn_index": turn_index,
                    **metadata,
                },
            }
            turns.append(turn_record)
            docs.append(
                Document(
                    doc_id=turn_id,
                    text=f"{role}: {content}",
                    title=session_id,
                    metadata={
                        "dataset": "longmemeval",
                        "sample_id": sample_id,
                        "speaker": role,
                        "role": role,
                        "session_id": session_id,
                        "timestamp": timestamp,
                        "haystack_session_index": session_index,
                        "haystack_turn_index": turn_index,
                        **metadata,
                    },
                )
            )

    return turns, docs


def _answers(record: dict[str, Any]) -> list[str]:
    answer = record.get("answer")
    if isinstance(answer, list):
        return [str(item) for item in answer]
    return [str(answer or "")]


def _sample_from_record(record: dict[str, Any], index: int) -> Sample:
    sample_id = str(record.get("question_id") or f"longmemeval_{index}")
    question_type = record.get("question_type")
    answer_session_ids = [str(item) for item in record.get("answer_session_ids") or []]
    conversation_turns, context_docs = _build_turns_and_docs(sample_id, record)
    qa_item = {
        "qid": sample_id,
        "question": str(record.get("question") or ""),
        "answers": _answers(record),
        "category": question_type,
        "supporting_doc_ids": answer_session_ids,
        "metadata": {
            "question_type": question_type,
            "question_date": record.get("question_date"),
            "answer_session_ids": answer_session_ids,
            "haystack_session_ids": [str(item) for item in record.get("haystack_session_ids") or []],
            "haystack_dates": [str(item) for item in record.get("haystack_dates") or []],
            **{
                key: value
                for key, value in record.items()
                if key
                not in {
                    "question_id",
                    "question_type",
                    "question",
                    "answer",
                    "question_date",
                    "haystack_dates",
                    "haystack_session_ids",
                    "haystack_sessions",
                    "answer_session_ids",
                }
            },
        },
    }
    return Sample(
        qid=sample_id,
        question=str(record.get("question") or ""),
        answers=_answers(record),
        supporting_doc_ids=answer_session_ids,
        context_docs=context_docs,
        metadata={
            "dataset": "longmemeval",
            "sample_id": sample_id,
            "question_type": question_type,
            "question_date": record.get("question_date"),
            "speaker_a": "user",
            "speaker_b": "assistant",
        },
        sample_id=sample_id,
        qa_items=[qa_item],
        conversation_turns=conversation_turns,
    )


def load_longmemeval(path: str | Path, n_samples: int | None = None) -> list[Sample]:
    """Load raw LongMemEval samples as question-level ``Sample`` objects."""

    input_path = Path(path)
    # Historical runners call this loader directly.  Preserve compatibility
    # with the context-level MAB JSONL shape, while leaving official
    # LongMemEval JSON arrays (whose first non-empty character is ``[``) on
    # the normal ``json.load`` path below.
    with input_path.open("r", encoding="utf-8") as probe_file:
        first_line = next((line for line in probe_file if line.strip()), "")
    if first_line.lstrip().startswith("{"):
        first_record = json.loads(first_line)
        if isinstance(first_record, dict) and {
            "conversation_turns",
            "qa_items",
        }.issubset(first_record):
            from .memoryagentbench_longmemeval_s import load_memoryagentbench_longmemeval_s

            return load_memoryagentbench_longmemeval_s(input_path, n_samples=n_samples)

    with input_path.open("r", encoding="utf-8") as file_obj:
        payload = json.load(file_obj)

    records = _records_from_payload(payload, input_path)
    if n_samples is not None:
        records = records[:n_samples]

    return [_sample_from_record(record, index) for index, record in enumerate(records)]
