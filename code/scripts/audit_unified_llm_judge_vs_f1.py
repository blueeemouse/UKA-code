#!/usr/bin/env python3
"""Compare the new unified judge score with the main-table lexical F1."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


DEFAULT_SUMMARY = Path("results/llm_judge/unified_qwen25_32b_20260930.json")
DEFAULT_OUTPUT = Path("results/llm_judge/unified_qwen25_32b_20260930_f1_audit.json")

SPECS = {
    "graphrag_bench_medical": (Path("results/graphrag_bench_7b_artifacts.md"), "medical", 0),
    "graphrag_bench_novel": (Path("results/graphrag_bench_7b_artifacts.md"), "novel", 0),
    "nq_rear": (Path("results/nq_rear_7b_artifacts.md"), None, 1),
    "msrs_story": (Path("results/msrs_story_7b_artifacts.md"), None, 0),
    "locomo": (Path("results/locomo_7b_artifacts.md"), None, 1),
    "mab_lme": (Path("results/mab_lme_7b_artifacts.md"), None, 1),
}


def parse_f1_table(path: Path, section: str | None, f1_position: int) -> dict[str, float]:
    current_section = None
    values: dict[str, float] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        heading = re.match(r"^##\s+GraphRAG-Bench\s+(Medical|Novel)", line, re.I)
        if heading:
            current_section = heading.group(1).lower()
            continue
        if section and current_section != section:
            continue
        if not (line.startswith("| ") and "[prediction]" in line):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) < 2:
            continue
        numbers = re.findall(r"\d+(?:\.\d+)?", cells[1])
        if len(numbers) != 2:
            continue
        values[cells[0]] = float(numbers[f1_position])
    return values


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--threshold", type=float, default=10.0)
    args = parser.parse_args()

    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    missing: list[dict[str, str]] = []
    anomalies: list[dict[str, Any]] = []
    checks: list[dict[str, Any]] = []

    for benchmark, benchmark_data in summary["benchmarks"].items():
        artifact, section, f1_position = SPECS[benchmark]
        f1_values = parse_f1_table(artifact, section, f1_position)
        methods = benchmark_data.get("methods", [])
        checks.append({
            "benchmark": benchmark,
            "artifact": str(artifact),
            "judge_methods": len(methods),
            "f1_methods": len(f1_values),
            "judge_errors": sum(int(row.get("n_judge_errors") or 0) for row in methods),
            "judge_rows": sorted({int(row["n_total"]) for row in methods}),
        })
        for row in methods:
            method = row["method"]
            f1 = f1_values.get(method)
            judge = row.get("llm_judge_score_percent")
            item = {
                "benchmark": benchmark,
                "method": method,
                "lexical_f1_percent": f1,
                "unified_judge_percent": judge,
                "delta_judge_minus_f1": (judge - f1) if f1 is not None and judge is not None else None,
                "n_total": row.get("n_total"),
                "n_scored": row.get("n_llm_judged"),
                "n_errors": row.get("n_judge_errors"),
            }
            rows.append(item)
            if f1 is None or judge is None:
                missing.append({"benchmark": benchmark, "method": method})
            elif abs(item["delta_judge_minus_f1"]) > args.threshold:
                anomalies.append(item)

    output = {
        "summary": str(args.summary),
        "comparison_note": "Unified judge percent minus main-table lexical F1 percentage; this is a diagnostic gap, not a metric equivalence test.",
        "threshold_percent_points": args.threshold,
        "checks": checks,
        "anomaly_count": len(anomalies),
        "anomalies": sorted(anomalies, key=lambda x: (x["benchmark"], -abs(x["delta_judge_minus_f1"]))),
        "missing_alignments": missing,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "anomaly_count": len(anomalies), "missing": len(missing)}, ensure_ascii=False))
    for item in output["anomalies"]:
        print(
            f"{item['benchmark']} | {item['method']} | "
            f"judge={item['unified_judge_percent']:.2f} | "
            f"f1={item['lexical_f1_percent']:.2f} | "
            f"delta={item['delta_judge_minus_f1']:+.2f}"
        )


if __name__ == "__main__":
    main()
