"""Convert the local MemoryAgentBench LongMemEval-S Dataset to JSONL.

This script intentionally uses the system ``datasets`` package only during
the one-time conversion. Runtime benchmark environments can then consume the
plain JSONL file without adding HuggingFace datasets as a dependency.
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
from typing import Any


def _parse_context(raw_context: str, sample_id: str) -> list[dict[str, Any]]:
    payload = ast.literal_eval(raw_context)
    if not isinstance(payload, list):
        raise ValueError(f"Expected list context for {sample_id}")

    turns: list[dict[str, Any]] = []
    session_index = 0
    index = 0
    while index < len(payload):
        timestamp = payload[index] if isinstance(payload[index], str) else None
        messages = payload[index + 1] if index + 1 < len(payload) else None
        if not isinstance(messages, list):
            index += 1
            continue
        for turn_index, message in enumerate(messages):
            if not isinstance(message, dict):
                continue
            role = str(message.get("role") or "").strip()
            content = str(message.get("content") or "").strip()
            if not role or not content:
                continue
            turn_id = f"{sample_id}:session_{session_index}:turn_{turn_index}"
            turns.append(
                {
                    "turn_id": turn_id,
                    "content": content,
                    "speaker": role,
                    "role": role,
                    "session_id": f"session_{session_index}",
                    "timestamp": timestamp,
                    "metadata": {
                        "session_index": session_index,
                        "turn_index": turn_index,
                    },
                }
            )
        session_index += 1
        index += 2
    return turns


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else ([] if value is None else [value])


def convert(input_path: Path, output_path: Path) -> dict[str, int]:
    from datasets import load_from_disk

    dataset = load_from_disk(str(input_path))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    contexts = 0
    questions = 0

    with output_path.open("w", encoding="utf-8") as output_file:
        for row_index, row in enumerate(dataset):
            metadata = dict(row.get("metadata") or {})
            if metadata.get("source") != "longmemeval_s*":
                continue
            sample_id = f"memoryagentbench_longmemeval_s_{row_index}"
            conversation_turns = _parse_context(str(row.get("context") or ""), sample_id)
            raw_questions = _as_list(row.get("questions"))
            raw_answers = _as_list(row.get("answers"))
            qa_pair_ids = _as_list(metadata.get("qa_pair_ids"))
            question_dates = _as_list(metadata.get("question_dates"))
            question_types = _as_list(metadata.get("question_types"))
            previous_events = _as_list(metadata.get("previous_events"))
            qa_items = []
            for qa_index, question in enumerate(raw_questions):
                answers = raw_answers[qa_index] if qa_index < len(raw_answers) else []
                if not isinstance(answers, list):
                    answers = [answers]
                qa_items.append(
                    {
                        "qid": str(qa_pair_ids[qa_index]) if qa_index < len(qa_pair_ids) else f"{sample_id}:q{qa_index}",
                        "question": str(question or ""),
                        "answers": [str(answer) for answer in answers if answer is not None],
                        "metadata": {
                            "qa_index": qa_index,
                            "question_date": question_dates[qa_index] if qa_index < len(question_dates) else None,
                            "question_type": question_types[qa_index] if qa_index < len(question_types) else None,
                            "previous_event": previous_events[qa_index] if qa_index < len(previous_events) else None,
                        },
                    }
                )
            record = {
                "sample_id": sample_id,
                "source": metadata.get("source"),
                "conversation_turns": conversation_turns,
                "qa_items": qa_items,
                "metadata": {
                    "dataset": "memoryagentbench_longmemeval_s",
                    "source": metadata.get("source"),
                    "source_row_index": row_index,
                },
            }
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            contexts += 1
            questions += len(qa_items)

    return {"contexts": contexts, "questions": questions}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(convert(args.input, args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
