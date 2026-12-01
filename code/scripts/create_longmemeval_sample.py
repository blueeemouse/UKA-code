"""Create a deterministic compact LongMemEval subset.

The script writes a derived JSON file outside the official benchmark clone. It
keeps each selected question's evidence sessions and samples a small number of
distractor sessions, preserving the original chronological session order.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any


DEFAULT_INPUT = "/raid5/zhiyangli/benchmark/LongMemEval/data/longmemeval_s_cleaned.json"
DEFAULT_OUTPUT = (
    "/raid5/zhiyangli/LLM-KnowledgeArena-Results/derived_datasets/longmemeval/"
    "longmemeval_s_sample100_seed42.json"
)


def _load_records(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file_obj:
        payload = json.load(file_obj)
    if not isinstance(payload, list):
        raise ValueError(f"Expected LongMemEval JSON list at {path}")
    return [record for record in payload if isinstance(record, dict)]


def _is_abstention(record: dict[str, Any]) -> bool:
    return str(record.get("question_id") or "").endswith("_abs")


def _parse_longmemeval_datetime(value: Any) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None
    normalized = re.sub(r" \([A-Za-z]{3}\)", "", text)
    try:
        return datetime.strptime(normalized, "%Y/%m/%d %H:%M")
    except ValueError:
        return None


def _haystack_span_days(record: dict[str, Any]) -> int | None:
    dates = [
        parsed
        for value in record.get("haystack_dates") or []
        if (parsed := _parse_longmemeval_datetime(value)) is not None
    ]
    if not dates:
        return None
    return (max(dates) - min(dates)).days


def _candidate_records(
    records: list[dict[str, Any]],
    *,
    exclude_question_types: set[str],
    exclude_abstention: bool,
    max_temporal_span_days: int | None,
) -> list[dict[str, Any]]:
    candidates = []
    for record in records:
        question_type = str(record.get("question_type") or "")
        if exclude_abstention and _is_abstention(record):
            continue
        if question_type in exclude_question_types:
            continue
        if question_type == "temporal-reasoning" and max_temporal_span_days is not None:
            span_days = _haystack_span_days(record)
            if span_days is None or span_days > max_temporal_span_days:
                continue
        candidates.append(record)
    return candidates


def _sample_records(
    records: list[dict[str, Any]],
    *,
    n_questions: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    if n_questions > len(records):
        raise ValueError(f"Requested {n_questions} questions but only {len(records)} candidates")
    selected = rng.sample(records, n_questions)
    return sorted(selected, key=lambda record: str(record.get("question_id") or ""))


def _session_indexes(record: dict[str, Any]) -> dict[str, int]:
    return {
        str(session_id): index
        for index, session_id in enumerate(record.get("haystack_session_ids") or [])
    }


def _compact_record(
    record: dict[str, Any],
    *,
    min_sessions: int,
    max_sessions: int,
    rng: random.Random,
) -> dict[str, Any]:
    session_ids = [str(item) for item in record.get("haystack_session_ids") or []]
    answer_session_ids = [str(item) for item in record.get("answer_session_ids") or []]
    index_by_id = _session_indexes(record)
    evidence_indexes = [index_by_id[item] for item in answer_session_ids if item in index_by_id]
    if not evidence_indexes:
        raise ValueError(f"Record {record.get('question_id')} has no evidence sessions in haystack")

    lower = max(min_sessions, len(evidence_indexes))
    upper = max(max_sessions, lower)
    target_sessions = rng.randint(lower, upper)
    n_distractors = max(0, target_sessions - len(evidence_indexes))
    evidence_set = set(evidence_indexes)
    distractor_pool = [index for index in range(len(session_ids)) if index not in evidence_set]
    selected_distractors = rng.sample(distractor_pool, min(n_distractors, len(distractor_pool)))
    selected_indexes = sorted(evidence_indexes + selected_distractors)

    compact = dict(record)
    compact["haystack_session_ids"] = [record["haystack_session_ids"][index] for index in selected_indexes]
    compact["haystack_dates"] = [record["haystack_dates"][index] for index in selected_indexes]
    compact["haystack_sessions"] = [record["haystack_sessions"][index] for index in selected_indexes]
    compact["sampling_metadata"] = {
        "source_question_id": record.get("question_id"),
        "source_n_sessions": len(session_ids),
        "sampled_n_sessions": len(selected_indexes),
        "sampled_session_indexes": selected_indexes,
        "evidence_session_indexes": evidence_indexes,
    }
    return compact


def _write_outputs(
    output_path: Path,
    records: list[dict[str, Any]],
    metadata: dict[str, Any],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    meta_path = output_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=DEFAULT_INPUT, help="Source LongMemEval JSON path.")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Derived output JSON path.")
    parser.add_argument("--n-questions", type=int, default=100, help="Number of questions to sample.")
    parser.add_argument("--min-sessions", type=int, default=3, help="Minimum sessions per question.")
    parser.add_argument("--max-sessions", type=int, default=6, help="Maximum sessions per question.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic sampling seed.")
    parser.add_argument(
        "--exclude-question-type",
        action="append",
        default=["single-session-assistant"],
        help="Question type to exclude. May be repeated.",
    )
    parser.add_argument(
        "--max-temporal-span-days",
        type=int,
        default=45,
        help="Exclude temporal-reasoning questions whose haystack date span exceeds this value.",
    )
    parser.add_argument(
        "--keep-abstention",
        action="store_true",
        help="Keep abstention questions instead of excluding *_abs question IDs.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    rng = random.Random(args.seed)
    input_path = Path(args.input)
    output_path = Path(args.output)

    records = _load_records(input_path)
    exclude_question_types = {str(item) for item in args.exclude_question_type or []}
    candidates = _candidate_records(
        records,
        exclude_question_types=exclude_question_types,
        exclude_abstention=not args.keep_abstention,
        max_temporal_span_days=args.max_temporal_span_days,
    )
    selected = _sample_records(candidates, n_questions=args.n_questions, rng=rng)
    compact_records = [
        _compact_record(
            record,
            min_sessions=args.min_sessions,
            max_sessions=args.max_sessions,
            rng=rng,
        )
        for record in selected
    ]

    metadata = {
        "source_path": str(input_path),
        "output_path": str(output_path),
        "seed": args.seed,
        "n_source_records": len(records),
        "n_candidate_records": len(candidates),
        "n_sampled_records": len(compact_records),
        "min_sessions": args.min_sessions,
        "max_sessions": args.max_sessions,
        "exclude_question_types": sorted(exclude_question_types),
        "exclude_abstention": not args.keep_abstention,
        "max_temporal_span_days": args.max_temporal_span_days,
        "question_type_counts": dict(Counter(record["question_type"] for record in compact_records)),
        "session_count_counts": dict(
            Counter(len(record.get("haystack_sessions") or []) for record in compact_records)
        ),
    }
    _write_outputs(output_path, compact_records, metadata)
    print(json.dumps(metadata, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
