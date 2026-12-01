#!/usr/bin/env python3
"""Project ETC native checkpoints into direct prediction JSONL artifacts.

The historical ETC suite stored native outputs separately and then replaced
the public prediction with a shared answer-reader output.  This utility keeps
the native answer unchanged and writes a new local artifact directory.
"""

from __future__ import annotations

import argparse
import json
from collections import OrderedDict
from pathlib import Path
from statistics import mean
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_NATIVE_DIR = Path("/raid5/zhiyangli/LLM-KnowledgeArena/runs/etc_suite_20260919/native")
DEFAULT_OUTPUT_DIR = ROOT / "results" / "etc_raw_native_20260929"

DATASETS = OrderedDict(
    (
        ("nq-rear", "nq_rear"),
        ("hotpotqa", "hotpotqa"),
        ("graphrag-bench-medical", "graphrag_bench_medical"),
        ("graphrag-bench-novel", "graphrag_bench_novel"),
        ("2wikimultihopqa", "twowikimultihopqa"),
        ("msrs-story", "msrs_story"),
        ("locomo", "locomo"),
        ("mab-lme", "mab_lme"),
    )
)


def read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected object in {path}")
    return value


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def project_record(record: dict[str, Any], source: Path, prediction_id: str) -> dict[str, Any]:
    metadata = record.get("metadata") or {}
    raw = record.get("raw_native")
    if raw is None:
        raise ValueError(f"Missing raw_native in {source}")
    prediction = str(raw)
    error = record.get("native_error")
    if not prediction.strip() and not error:
        error = "empty_native_output"
    return {
        "qid": record.get("qid"),
        "source_qid": metadata.get("source_qid", record.get("qid")),
        "question": record.get("question"),
        "gold_answers": record.get("gold_answers", []),
        "prediction": prediction,
        "error": error,
        "type": metadata.get("type"),
        "category": metadata.get("category", metadata.get("type")),
        "prediction_id": prediction_id,
        "artifact_id": f"etc_native::{source.stem}",
        "source_artifact": "ETC native checkpoint raw_native",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-dir", type=Path, default=DEFAULT_NATIVE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    predictions_dir = args.output_dir / "predictions"
    summaries: dict[str, Any] = OrderedDict()
    manifest_blocks: list[dict[str, Any]] = []

    for dataset, benchmark in DATASETS.items():
        sources = sorted(args.native_dir.glob(f"{dataset}__*.json"))
        if not sources:
            raise FileNotFoundError(f"No native checkpoints found for {dataset} in {args.native_dir}")
        prediction_id = f"etc__{dataset}__qwen25_7b__n{len(sources)}__native_only__20260929"
        rows = [project_record(read_json(source), source, prediction_id) for source in sources]
        rows.sort(key=lambda row: str(row.get("qid")))
        output = predictions_dir / f"{prediction_id}.jsonl"
        write_jsonl(output, rows)
        errors = sum(bool(row.get("error")) for row in rows)
        empty = sum(not str(row.get("prediction") or "").strip() for row in rows)
        summaries[dataset] = {
            "benchmark": benchmark,
            "n": len(rows),
            "n_errors": errors,
            "n_empty_predictions": empty,
            "avg_prediction_chars": mean(len(str(row.get("prediction") or "")) for row in rows),
            "prediction_id": prediction_id,
            "predictions": str(output),
            "source_native_dir": str(args.native_dir),
        }
        manifest_blocks.append(
            {
                "benchmark": benchmark,
                "methods": [{"name": "etc", "predictions": str(output)}],
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "manifest.json").write_text(
        json.dumps({"benchmarks": manifest_blocks}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "export_summary.json").write_text(
        json.dumps(
            {
                "protocol": "etc_native_only",
                "source_native_dir": str(args.native_dir),
                "output_dir": str(args.output_dir),
                "benchmarks": summaries,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summaries, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
