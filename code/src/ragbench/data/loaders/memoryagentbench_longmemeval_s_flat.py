"""MemoryAgentBench LongMemEval-S loader compatible with agentic-suite."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ragbench.core.types import Document, Sample

from ._timestamped_text import format_timestamped_turn


def _conversation_documents(sample_id: str, turns: list[dict[str, Any]]) -> list[Document]:
    documents: list[Document] = []
    for turn in turns:
        content = str(turn.get("content") or "").strip()
        if not content:
            continue
        role = turn.get("role") or turn.get("speaker") or "unknown"
        timestamp = turn.get("timestamp")
        documents.append(
            Document(
                doc_id=str(turn.get("turn_id") or f"{sample_id}:turn_{len(documents)}"),
                text=format_timestamped_turn(role, content, timestamp),
                title=str(turn.get("session_id") or "history"),
                metadata={
                    "dataset": "mab-lme",
                    "sample_id": sample_id,
                    "role": role,
                    "session_id": turn.get("session_id"),
                    "timestamp": timestamp,
                },
            )
        )
    return documents


def load_memoryagentbench_longmemeval_s(
    path: str | Path,
    n_samples: int | None = None,
) -> list[Sample]:
    """Load MAB-LME as one flat ``Sample`` per question."""

    samples: list[Sample] = []
    with Path(path).open(encoding="utf-8") as input_file:
        for line in input_file:
            if not line.strip():
                continue
            record = json.loads(line)
            sample_id = str(record.get("sample_id") or f"sample_{len(samples)}")
            documents = _conversation_documents(
                sample_id,
                list(record.get("conversation_turns") or []),
            )
            for qa in record.get("qa_items") or []:
                if n_samples is not None and len(samples) >= n_samples:
                    return samples
                qa_metadata = dict(qa.get("metadata") or {})
                source_qid = str(qa.get("qid") or f"q{len(samples)}")
                samples.append(
                    Sample(
                        qid=f"{sample_id}:{source_qid}",
                        question=str(qa.get("question") or ""),
                        answers=[str(answer) for answer in qa.get("answers") or []],
                        context_docs=documents,
                        metadata={
                            "dataset": "mab-lme",
                            "sample_id": sample_id,
                            "type": qa_metadata.get("question_type"),
                            "category": "longmemeval_s",
                            "source_qid": source_qid,
                        },
                    )
                )
    return samples
