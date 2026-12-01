"""Loader for MemoryAgentBench's LongMemEval-S subset."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ragbench.core.types import Document, Sample

from ._timestamped_text import format_timestamped_turn


def _sample_from_record(record: dict[str, Any], index: int) -> Sample:
    sample_id = str(record.get("sample_id") or f"memoryagentbench_longmemeval_s_{index}")
    conversation_turns = list(record.get("conversation_turns") or [])
    context_docs = []
    for turn in conversation_turns:
        turn_id = str(turn.get("turn_id") or f"{sample_id}:turn_{len(context_docs)}")
        role = str(turn.get("role") or turn.get("speaker") or "unknown")
        content = str(turn.get("content") or "").strip()
        if not content:
            continue
        metadata = {
            "sample_id": sample_id,
            "role": role,
            "session_id": turn.get("session_id"),
            "timestamp": turn.get("timestamp"),
            **dict(turn.get("metadata") or {}),
            # Keep internal method semantics aligned with LongMemEval. The
            # experiment-level dataset_name is `mab_lme`, so output/run IDs
            # remain distinct from official LongMemEval runs.
            "dataset": "longmemeval",
        }
        context_docs.append(
            Document(
                doc_id=turn_id,
                text=format_timestamped_turn(role, content, turn.get("timestamp")),
                title=str(turn.get("session_id") or "history"),
                metadata=metadata,
            )
        )

    qa_items = []
    for qa_index, raw_qa in enumerate(record.get("qa_items") or []):
        qa = dict(raw_qa)
        qa_items.append(
            {
                "qid": str(qa.get("qid") or f"{sample_id}:q{qa_index}"),
                "question": str(qa.get("question") or ""),
                "answers": [str(answer) for answer in qa.get("answers") or []],
                "category": "longmemeval_s",
                "supporting_doc_ids": [],
                "metadata": dict(qa.get("metadata") or {}),
            }
        )

    first_question = str(qa_items[0]["question"]) if qa_items else ""
    first_answers = list(qa_items[0]["answers"]) if qa_items else []
    return Sample(
        qid=sample_id,
        question=first_question,
        answers=first_answers,
        context_docs=context_docs,
        metadata={
            "sample_id": sample_id,
            "source": record.get("source"),
            # Memory adapters use the generic speaker_a/speaker_b fields.
            # MAB LongMemEval-S is a two-role dialogue, so preserve its roles
            # directly instead of inventing participant names.
            "speaker_a": "user",
            "speaker_b": "assistant",
            **dict(record.get("metadata") or {}),
            "dataset": "longmemeval",
            "mab_lme_compat": True,
        },
        sample_id=sample_id,
        qa_items=qa_items,
        conversation_turns=conversation_turns,
    )


def load_memoryagentbench_longmemeval_s(
    path: str | Path, n_samples: int | None = None
) -> list[Sample]:
    """Load one Sample per MAB LongMemEval-S context."""

    input_path = Path(path)
    records = []
    with input_path.open("r", encoding="utf-8") as input_file:
        for line in input_file:
            if line.strip():
                records.append(json.loads(line))
    if n_samples is not None:
        records = records[:n_samples]
    return [_sample_from_record(record, index) for index, record in enumerate(records)]
