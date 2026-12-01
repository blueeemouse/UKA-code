#!/usr/bin/env python
"""Evaluate retrieval recall from trace files.

This script computes Recall@K by aligning retrieved document source-ids
against gold evidence ids. It supports two alignment modes:

- **turn-level** (LoCoMo): gold evidence is ``dia_id`` (e.g. ``D1:3``),
  retrieved docs carry ``metadata.source_ids`` (memory methods) or
  ``doc_id`` (RAG methods) in the same namespace.

- **session-level** (LongMemEval): gold evidence is ``answer_session_ids``
  (e.g. ``answer_280352e9``), retrieved docs carry ``metadata.source_ids``
  as turn-level ids (``{session_id}:{turn_index}``) from which the session
  prefix is extracted, or ``metadata.session_id`` directly (RAG methods).

The script reads trace JSONL and prediction JSONL files, matches them by
``qid``, and outputs per-query and aggregate recall metrics.

Usage:
    python scripts/eval_retrieval_recall.py \
        --benchmark locomo \
        --predictions /raid5/.../predictions/mem0__locomo__....jsonl \
        --traces /raid5/.../traces/mem0__locomo__....jsonl \
        --output-dir /raid5/.../LLM-KnowledgeArena-Results

    python scripts/eval_retrieval_recall.py \
        --benchmark longmemeval \
        --predictions /raid5/.../predictions/mem0__longmemeval__....jsonl \
        --traces /raid5/.../traces/mem0__longmemeval__....jsonl \
        --output-dir /raid5/.../LLM-KnowledgeArena-Results
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ragbench.metrics.retrieval_recall import (
    build_lme_gold_index,
    build_locomo_gold_index,
    calculate_recall_any_all,
    calculate_recall_metrics,
    calculate_text_match_recall,
    dedupe_preserve_order,
    extract_doc_ids_from_trace,
    extract_retrieved_texts_from_trace,
    extract_session_id,
    extract_session_ids_from_trace,
    extract_source_id_groups_from_trace,
    normalize_source_ids,
)


BENCHMARK_CONFIGS = {
    "locomo": {
        "display_name": "LOCOMO",
        "session_level": False,
        "categories": {"1", "2", "3", "4"},
    },
    "longmemeval": {
        "display_name": "LongMemEval",
        "session_level": True,
        "categories": {
            "multi-session",
            "temporal-reasoning",
            "knowledge-update",
            "single-session-user",
            "single-session-assistant",
            "single-session-preference",
        },
    },
}

DEFAULT_K_VALUES = (1, 5, 10)
DEFAULT_OUTPUT_DIR = "/raid5/zhiyangli/LLM-KnowledgeArena-Results"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _run_id_from_path(path: Path) -> str:
    name = path.name
    return name[:-6] if name.endswith(".jsonl") else name.stem


def _git_info(path: Path) -> dict[str, Any]:
    def git(args: list[str]) -> str:
        return subprocess.check_output(
            ["git", "-C", str(path), *args],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()

    try:
        status = git(["status", "--short"])
        return {
            "path": str(path),
            "branch": git(["rev-parse", "--abbrev-ref", "HEAD"]),
            "commit": git(["rev-parse", "HEAD"]),
            "dirty": bool(status),
            "status_short": status,
        }
    except Exception as exc:
        return {"path": str(path), "error": repr(exc)}


def _invocation() -> dict[str, Any]:
    return {
        "command": " ".join([sys.executable, *sys.argv]),
        "argv": [sys.executable, *sys.argv],
        "cwd": os.getcwd(),
        "python_executable": sys.executable,
    }


def _detect_retrieval_mode(trace_record: dict[str, Any], benchmark: str) -> str:
    """Detect whether a trace uses source_ids (memory method) or doc_id (RAG).

    Returns "episode_source_ids", "memorydata_historical_source_ids",
    "source_ids", "doc_id", "session_id", or "none".

    Priority:
    0. episode_source_id_groups (zep episode-only recall) — always preferred if present.
    1. memorydata_historical_source_id_groups (MemoryOS historical-page recall).
    2. source_ids on retrieved docs (legacy memory-method fallback).
    3. For LoCoMo: doc_id (turn-level dia_id).
    4. For LongMemEval: metadata.session_id (session-level).
    """
    extra = trace_record.get("extra") or {}
    if extra.get("episode_source_id_groups"):
        return "episode_source_ids"
    if "memorydata_historical_source_id_groups" in extra:
        return "memorydata_historical_source_ids"
    docs = trace_record.get("retrieved_docs") or []
    if not docs:
        return "none"
    first = docs[0]
    if not isinstance(first, dict):
        return "none"
    metadata = first.get("metadata") or {}
    if metadata.get("source_ids"):
        return "source_ids"
    if benchmark == "longmemeval":
        if metadata.get("session_id"):
            return "session_id"
    if first.get("doc_id"):
        return "doc_id"
    return "none"


def _compute_recall_for_trace(
    trace_record: dict[str, Any],
    gold_ids: list[str],
    *,
    benchmark: str,
    session_level: bool,
    k_values: tuple[int, ...],
) -> dict[str, float]:
    """Compute recall metrics for a single trace record."""
    extra = trace_record.get("extra") or {}
    if extra.get("episode_source_id_groups"):
        groups = extra["episode_source_id_groups"]
        groups = [normalize_source_ids(g) for g in (groups or [])]
        recall = calculate_recall_metrics(
            groups, gold_ids, k_values=k_values, session_level=session_level,
        )
        recall_any_all = calculate_recall_any_all(
            groups, gold_ids, k_values=k_values, session_level=session_level,
        )
        return {**recall, **recall_any_all}

    if "memorydata_historical_source_id_groups" in extra:
        groups = extra["memorydata_historical_source_id_groups"]
        groups = [normalize_source_ids(g) for g in (groups or [])]
        recall = calculate_recall_metrics(
            groups, gold_ids, k_values=k_values, session_level=session_level,
        )
        recall_any_all = calculate_recall_any_all(
            groups, gold_ids, k_values=k_values, session_level=session_level,
        )
        return {**recall, **recall_any_all}

    mode = _detect_retrieval_mode(trace_record, benchmark)

    if mode == "source_ids":
        groups = extract_source_id_groups_from_trace(trace_record)
        recall = calculate_recall_metrics(
            groups, gold_ids, k_values=k_values, session_level=session_level,
        )
        recall_any_all = calculate_recall_any_all(
            groups, gold_ids, k_values=k_values, session_level=session_level,
        )
    elif mode == "doc_id":
        doc_ids = extract_doc_ids_from_trace(trace_record)
        if session_level:
            doc_ids = [extract_session_id(did) for did in doc_ids]
        groups = [[did] for did in doc_ids]
        recall = calculate_recall_metrics(
            groups, gold_ids, k_values=k_values, session_level=False,
        )
        recall_any_all = calculate_recall_any_all(
            groups, gold_ids, k_values=k_values, session_level=False,
        )
    elif mode == "session_id":
        session_ids = extract_session_ids_from_trace(trace_record)
        groups = [[sid] for sid in session_ids]
        recall = calculate_recall_metrics(
            groups, gold_ids, k_values=k_values, session_level=False,
        )
        recall_any_all = calculate_recall_any_all(
            groups, gold_ids, k_values=k_values, session_level=False,
        )
    else:
        recall = {f"recall@{k}": 0.0 for k in k_values}
        recall_any_all = {}
        for k in k_values:
            recall_any_all[f"recall_any@{k}"] = 0.0
            recall_any_all[f"recall_all@{k}"] = 0.0
            recall_any_all[f"coverage@{k}"] = 0.0

    return {**recall, **recall_any_all}


def _aggregate_metrics(records: list[dict[str, Any]]) -> dict[str, float]:
    if not records:
        return {}
    metric_names = sorted({k for r in records for k in r if k != "mode"})
    return {
        name: sum(r.get(name, 0.0) for r in records) / len(records)
        for name in metric_names
    }


def _build_statistics(
    records: list[dict[str, Any]],
    *,
    has_simplified: bool = False,
) -> dict[str, Any]:
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_sample: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_category[str(record["category"])].append(record["metrics"])
        by_sample[str(record["sample_id"])].append(record["metrics"])

    return {
        "summary": {
            "total_samples": len(by_sample),
            "total_questions": len(records),
            "category_totals": {
                cat: len(cat_records)
                for cat, cat_records in sorted(by_category.items())
            },
        },
        "overall": _aggregate_metrics(records=[r["metrics"] for r in records]),
        "categories": {
            cat: _aggregate_metrics(cat_records)
            for cat, cat_records in sorted(by_category.items())
        },
        "samples": {
            sid: _aggregate_metrics(s_records)
            for sid, s_records in sorted(by_sample.items())
        },
    }


def _write_markdown(
    path: Path,
    run_id: str,
    benchmark: str,
    statistics: dict[str, Any],
) -> None:
    cfg = BENCHMARK_CONFIGS[benchmark]
    lines = [
        f"# Retrieval Recall: {run_id}",
        "",
        f"Benchmark: {cfg['display_name']}",
        f"Alignment: {'session-level' if cfg['session_level'] else 'turn-level'}",
        "",
        "## Summary",
        f"- Total samples: {statistics['summary']['total_samples']}",
        f"- Total questions: {statistics['summary']['total_questions']}",
        "",
        "## Overall",
    ]

    overall = statistics.get("overall", {})
    for name in sorted(overall):
        lines.append(f"- {name}: {overall[name]:.4f}")

    lines.extend(["", "## By Category"])
    for category, cat_stats in sorted(statistics["categories"].items()):
        lines.append(f"- Category {category}: n={statistics['summary']['category_totals'].get(category, 0)}")
        for name in sorted(cat_stats):
            lines.append(f"  - {name}: {cat_stats[name]:.4f}")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parse_categories(raw: str | None, benchmark: str) -> set[str] | None:
    if raw is None:
        return set(BENCHMARK_CONFIGS[benchmark]["categories"])
    if raw.strip().lower() in {"all", "none", ""}:
        return None
    return {item.strip() for item in raw.split(",") if item.strip()}


def _parse_k_values(raw: str) -> tuple[int, ...]:
    values = []
    for part in raw.split(","):
        part = part.strip()
        if part:
            values.append(int(part))
    return tuple(sorted(set(values)))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark",
        choices=sorted(BENCHMARK_CONFIGS),
        required=True,
    )
    parser.add_argument("--predictions", required=True, help="Prediction JSONL path.")
    parser.add_argument("--traces", required=True, help="Trace JSONL path.")
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help="Result root containing reports/.",
    )
    parser.add_argument(
        "--categories",
        default=None,
        help="Comma-separated categories to evaluate, or 'all'.",
    )
    parser.add_argument(
        "--k-values",
        default=",".join(str(k) for k in DEFAULT_K_VALUES),
        help=f"Comma-separated K values. Default: {','.join(str(k) for k in DEFAULT_K_VALUES)}",
    )
    parser.add_argument(
        "--data-path",
        default=None,
        help="Path to raw benchmark data (enables text-matching recall: "
        "LoCoMo raw JSON or LongMemEval cleaned JSON).",
    )
    parser.add_argument(
        "--no-text-match",
        action="store_true",
        default=False,
        help="Disable text-matching recall (only use id-based alignment).",
    )
    return parser.parse_args()


def _load_lme_gold_index(
    data_path: str,
    question_ids: set[str],
) -> dict[str, dict[str, Any]]:
    """Load LongMemEval raw data and build gold index per question.

    Returns a dict mapping question_id -> gold_index (from
    ``build_lme_gold_index``).
    """
    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected JSON list in {data_path}")

    gold_indices: dict[str, dict[str, Any]] = {}
    for entry in data:
        qid = str(entry.get("question_id") or "")
        if qid not in question_ids:
            continue
        gold_indices[qid] = build_lme_gold_index(
            entry.get("haystack_session_ids") or [],
            entry.get("haystack_sessions") or [],
            entry.get("answer_session_ids") or [],
        )
    return gold_indices


def _load_locomo_gold_index(
    data_path: str,
    question_ids: set[str],
) -> dict[str, dict[str, Any]]:
    """Load LoCoMo raw data and build gold index per question.

    Uses the LoCoMo loader to get standardized ``conversation_turns``,
    then builds a text-match gold index per QA item from the specific
    gold turns (``supporting_doc_ids`` / evidence).
    """
    from ragbench.data.loaders.locomo import load_locomo

    samples = load_locomo(data_path)
    gold_indices: dict[str, dict[str, Any]] = {}
    for sample in samples:
        sample_id = sample.sample_id or sample.qid
        for qa_index, qa in enumerate(sample.qa_items or []):
            qid = str(qa.get("qid") or f"{sample_id}_q{qa_index}")
            if qid not in question_ids:
                continue
            evidence = qa.get("supporting_doc_ids") or []
            gold_indices[qid] = build_locomo_gold_index(
                sample.conversation_turns, evidence
            )
    return gold_indices


def main() -> int:
    args = _parse_args()
    k_values = _parse_k_values(args.k_values)
    session_level = BENCHMARK_CONFIGS[args.benchmark]["session_level"]

    predictions_path = Path(args.predictions)
    traces_path = Path(args.traces)
    output_dir = Path(args.output_dir)
    reports_dir = output_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    run_id = _run_id_from_path(predictions_path)
    predictions = _read_jsonl(predictions_path)
    traces = _read_jsonl(traces_path)

    trace_by_qid: dict[str, dict[str, Any]] = {}
    for tr in traces:
        qid = str(tr.get("qid") or "")
        if qid:
            trace_by_qid[qid] = tr

    include_categories = _parse_categories(args.categories, args.benchmark)

    # Load gold index for text-matching recall
    gold_indices: dict[str, dict[str, Any]] | None = None
    text_match_enabled = (
        not args.no_text_match
        and args.data_path is not None
    )
    if text_match_enabled:
        question_ids = {str(p.get("qid") or "") for p in predictions}
        if args.benchmark == "longmemeval":
            gold_indices = _load_lme_gold_index(args.data_path, question_ids)
            print(f"Loaded LME gold index for {len(gold_indices)} questions from {args.data_path}")
        elif args.benchmark == "locomo":
            gold_indices = _load_locomo_gold_index(args.data_path, question_ids)
            print(f"Loaded LoCoMo gold index for {len(gold_indices)} questions from {args.data_path}")
    elif not args.no_text_match and args.data_path is None:
        print(f"Warning: --data-path not provided, text-matching recall will be skipped for {args.benchmark}")

    records: list[dict[str, Any]] = []
    modes_seen: dict[str, int] = defaultdict(int)

    for pred in predictions:
        category = str(pred.get("category") or "unknown")
        if include_categories is not None and category not in include_categories:
            continue

        qid = str(pred.get("qid") or "")
        gold_ids = normalize_source_ids(pred.get("supporting_doc_ids"))
        if not gold_ids:
            continue

        trace_record = trace_by_qid.get(qid)
        if trace_record is None:
            continue

        mode = _detect_retrieval_mode(trace_record, args.benchmark)
        modes_seen[mode] += 1

        metrics = _compute_recall_for_trace(
            trace_record,
            gold_ids,
            benchmark=args.benchmark,
            session_level=session_level,
            k_values=k_values,
        )

        # Text-matching recall (LoCoMo turn-level, LongMemEval turn+session-level)
        if gold_indices is not None and qid in gold_indices:
            retrieved_texts = extract_retrieved_texts_from_trace(trace_record)
            text_metrics = calculate_text_match_recall(
                retrieved_texts,
                gold_indices[qid],
                k_values=k_values,
            )
            metrics.update(text_metrics)

        records.append({
            "sample_id": pred.get("sample_id"),
            "qid": qid,
            "question": pred.get("question"),
            "category": int(category) if category.isdigit() else category,
            "gold_source_ids": gold_ids,
            "n_retrieved": len(trace_record.get("retrieved_docs") or []),
            "retrieval_mode": mode,
            "metrics": metrics,
        })

    statistics = _build_statistics(records)

    payload = {
        "run_id": run_id,
        "benchmark": args.benchmark,
        "predictions": str(predictions_path),
        "traces": str(traces_path),
        "session_level": session_level,
        "k_values": list(k_values),
        "include_categories": sorted(include_categories) if include_categories is not None else None,
        "modes_seen": dict(modes_seen),
        "text_match_recall": {
            "enabled": text_match_enabled,
            "data_path": args.data_path if text_match_enabled else None,
            "n_gold_indices": len(gold_indices) if gold_indices else 0,
        },
        "n_evaluated": len(records),
        "n_skipped_no_gold": sum(
            1 for p in predictions
            if not normalize_source_ids(p.get("supporting_doc_ids"))
        ),
        "n_skipped_no_trace": sum(
            1 for p in predictions
            if str(p.get("qid", "")) not in trace_by_qid
            and normalize_source_ids(p.get("supporting_doc_ids"))
        ),
        "eval": {
            "invocation": _invocation(),
            "git": {
                "root": _git_info(ROOT),
            },
        },
        "statistics": statistics,
        "records": records,
    }

    json_path = reports_dir / f"{run_id}.retrieval_recall.json"
    md_path = reports_dir / f"{run_id}.retrieval_recall.md"
    json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    _write_markdown(md_path, run_id, args.benchmark, statistics)

    print(f"Saved retrieval recall report to {json_path}")
    print(f"Saved retrieval recall summary to {md_path}")
    print(f"Evaluated {len(records)} queries (modes: {dict(modes_seen)})")
    print(json.dumps(statistics["overall"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
