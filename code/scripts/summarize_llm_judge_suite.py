#!/usr/bin/env python3
"""Create one compact, cross-benchmark result file from suite summaries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _method_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "method": row.get("method"),
        "family": row.get("family"),
        "predictions": row.get("predictions"),
        "n_total": row.get("n_protocol", row.get("n_input")),
        "n_llm_judged": row.get("n_llm_judged", row.get("n_scored")),
        "n_skipped_zero": row.get("n_skipped_zero", 0),
        "n_judge_errors": row.get("n_errors", 0),
        "llm_judge_score": row.get("score"),
        "llm_judge_score_percent": row.get("score_percent"),
        "raw_score_1_5": row.get("raw_score_1_5"),
        "labels": row.get("labels", {}),
        "by_category": row.get("by_category", {}),
        "judge_output": row.get("judge_output"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite-summary",
        type=Path,
        action="append",
        required=True,
        help="Suite summary JSON; repeat once per benchmark/suite.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    benchmarks: dict[str, dict[str, Any]] = {}
    for summary_path in args.suite_summary:
        suite = json.loads(summary_path.read_text(encoding="utf-8"))
        suite_benchmarks = suite.get("benchmarks", [])
        if not suite_benchmarks:
            raise ValueError(f"No benchmark recorded in {summary_path}")
        for benchmark in suite_benchmarks:
            if benchmark in benchmarks:
                raise ValueError(f"Duplicate benchmark {benchmark!r} across suite summaries")
            benchmark_rows = [
                row for row in suite.get("methods", [])
                if row.get("benchmark") == benchmark
            ]
            methods = [_method_row(row) for row in benchmark_rows]
            ranked = sorted(
                methods,
                key=lambda row: (
                    row["llm_judge_score_percent"] is None,
                    -(row["llm_judge_score_percent"] or 0),
                ),
            )
            rank_by_method = {
                row["method"]: index for index, row in enumerate(ranked, 1)
            }
            for row in methods:
                row["llm_judge_rank"] = rank_by_method[row["method"]]
            benchmarks[benchmark] = {
                "evaluator": next(
                    (
                        row.get("evaluator")
                        for row in benchmark_rows
                        if row.get("benchmark") == benchmark
                    ),
                    None,
                ),
                "model": suite.get("model"),
                "base_url": suite.get("base_url"),
                "manifest": suite.get("manifest"),
                "methods": methods,
            }

    output = {
        "schema_version": 2,
        "evaluator": "unified_llm_judge_suite_v1",
        "score_definition": "benchmark-specific normalized score over protocol rows; binary judges use 0/1, MSRS-Story uses (mean raw 1-5 G-Eval score - 1) / 4, and empty or generation-error predictions are assigned 0 without an LLM request",
        "benchmarks": benchmarks,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"output": str(args.output), "methods": len(methods)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
