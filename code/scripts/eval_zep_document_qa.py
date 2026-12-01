"""Post-hoc lexical evaluation for predictions from the Zep Document-QA runner.

The sample-scoped Zep runner has a Graphiti-specific lifecycle and therefore
writes predictions without inline QA scores.  This script intentionally uses
the same ``best_score`` implementation as the regular Document-QA pipeline,
so its EM/F1 values are directly comparable with the other QA methods.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from tqdm import tqdm

from ragbench.metrics.em_f1 import best_score


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected an object at {path}:{line_number}")
            rows.append(row)
    return rows


def evaluate_predictions(predictions_path: Path) -> dict[str, Any]:
    rows = _read_jsonl(predictions_path)
    em_scores: list[float] = []
    f1_scores: list[float] = []
    error_count = 0
    empty_prediction_count = 0
    category_counts: Counter[str] = Counter()
    category_scores: dict[str, dict[str, Any]] = {}
    records: list[dict[str, Any]] = []

    for row in tqdm(rows, desc=f"Evaluating {predictions_path.stem}"):
        category = str(row.get("category")) if row.get("category") is not None else "unknown"
        category_counts[category] += 1
        prediction = str(row.get("prediction") or "")
        gold_answers = [
            str(answer)
            for answer in (row.get("gold_answers") or [])
            if str(answer).strip()
        ]
        error = row.get("error")
        if error:
            error_count += 1
        if not prediction.strip():
            empty_prediction_count += 1

        # This is deliberately the canonical project scorer, not a local
        # reimplementation.  It takes the best score over acceptable golds.
        em, f1 = best_score(prediction, gold_answers)
        em_scores.append(em)
        f1_scores.append(f1)

        bucket = category_scores.setdefault(category, {"em": [], "f1": []})
        bucket["em"].append(em)
        bucket["f1"].append(f1)
        records.append({
            "sample_id": row.get("sample_id"),
            "qid": row.get("qid"),
            "category": row.get("category"),
            "em": em,
            "f1": f1,
        })

    n = len(rows)
    qa = {
        "em": sum(em_scores) / n if n else 0.0,
        "f1": sum(f1_scores) / n if n else 0.0,
        "n": n,
    }
    by_category = {
        category: {
            "n": len(scores["em"]),
            "em": sum(scores["em"]) / len(scores["em"]),
            "f1": sum(scores["f1"]) / len(scores["f1"]),
        }
        for category, scores in sorted(category_scores.items())
        if scores["em"]
    }
    return {
        "predictions": str(predictions_path),
        "run_id": predictions_path.stem,
        "scorer": "ragbench.metrics.em_f1.best_score",
        "n_predictions": n,
        "n_errors": error_count,
        "n_empty_predictions": empty_prediction_count,
        "category_counts": dict(sorted(category_counts.items())),
        "qa": qa,
        "qa_by_category": by_category,
        "records": records,
    }


def _write_markdown(report: dict[str, Any], path: Path) -> None:
    qa = report["qa"]
    lines = [
        f"# Zep Document-QA evaluation: `{report['run_id']}`",
        "",
        "This is a post-hoc evaluation of the existing prediction JSONL. "
        "Scores are computed with `ragbench.metrics.em_f1.best_score`, "
        "taking the best score over all acceptable gold answers.",
        "",
        f"- Predictions: `{report['predictions']}`",
        f"- Rows: {report['n_predictions']}",
        f"- Errors: {report['n_errors']}",
        f"- Empty predictions: {report['n_empty_predictions']}",
        f"- EM: {qa['em']:.6f} ({qa['em'] * 100:.2f}%)",
        f"- F1: {qa['f1']:.6f} ({qa['f1'] * 100:.2f}%)",
        "",
        "## By category",
        "",
        "| Category | N | EM | F1 |",
        "|---|---:|---:|---:|",
    ]
    for category, values in report["qa_by_category"].items():
        lines.append(
            f"| {category} | {values['n']} | "
            f"{values['em'] * 100:.2f}% | {values['f1'] * 100:.2f}% |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="Result root; reports are written under <output-dir>/reports.",
    )
    args = parser.parse_args()

    report = evaluate_predictions(args.predictions)
    reports_dir = args.output_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = reports_dir / f"{report['run_id']}.docqa_eval.json"
    markdown_path = reports_dir / f"{report['run_id']}.docqa_eval.md"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    _write_markdown(report, markdown_path)
    print(json.dumps({
        "run_id": report["run_id"],
        "n_predictions": report["n_predictions"],
        "n_errors": report["n_errors"],
        "n_empty_predictions": report["n_empty_predictions"],
        "qa": report["qa"],
        "json_report": str(json_path),
        "markdown_report": str(markdown_path),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
