#!/usr/bin/env python3
"""Export already-computed simplified answers for LoCoMo and MAB-LME.

This is deliberately an artifact-organizing script: it never calls an LLM and
never simplifies an answer.  It joins report ``records[].prediction_simplified``
with the selected prediction artifact and writes a judge-ready JSONL whose
``prediction`` field is the existing simplified answer.

ETC is excluded from the valid export because its historical simplification was
computed from the shared-reader output.  That output is not a valid
raw_native-based input after the ETC reader issue was found.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


DEFAULT_RESULT_ROOT = Path("/raid5/zhiyangli/LLM-KnowledgeArena-Results")
DEFAULT_OUT = Path("results/llm_judge_inputs_existing_simplified_20260929")


def link_target(cell: str) -> str | None:
    match = re.search(r"\(([^)]+)\)", cell)
    return match.group(1) if match else None


def parse_artifact_table(path: Path, benchmark: str | None = None) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    lines = path.read_text().splitlines()
    has_benchmark_sections = any(
        line.startswith("## ")
        and line[3:].strip().lower().replace("-", "_") in {"locomo", "mab_lme", "mab lme"}
        for line in lines
    )
    method_col: int | None = None
    prediction_col: int | None = None
    report_col: int | None = None
    active_benchmark: str | None = None
    for line in lines:
        if line.startswith("## "):
            heading = line[3:].strip().lower().replace("-", "_")
            if heading == "locomo":
                active_benchmark = "locomo"
            elif heading in {"mab_lme", "mab lme", "mab-lme"}:
                active_benchmark = "mab_lme"
            else:
                active_benchmark = "other" if has_benchmark_sections else None
            method_col = prediction_col = report_col = None
            continue
        if not line.startswith("| "):
            continue
        if benchmark and has_benchmark_sections and active_benchmark != benchmark:
            continue
        cells = [part.strip() for part in line.strip("|").split("|")]

        # Accept both the legacy 7B tables and the compact 27B artifact index:
        # | Method | ... | Prediction | Eval report | ... |
        lowered = [re.sub(r"[^a-z]+", " ", cell.lower()).strip() for cell in cells]
        if "method" in lowered and "prediction" in lowered:
            method_col = lowered.index("method")
            prediction_col = lowered.index("prediction")
            report_col = next(
                (i for i, name in enumerate(lowered)
                 if name in {"eval report", "evaluation", "report"}),
                None,
            )
            continue

        if method_col is None or prediction_col is None:
            continue
        if len(cells) <= max(method_col, prediction_col):
            continue
        if all(set(cell) <= {"-", ":"} for cell in cells):
            continue
        method = cells[method_col]
        prediction = link_target(cells[prediction_col])
        report = (
            link_target(cells[report_col])
            if report_col is not None and len(cells) > report_col
            else None
        )
        if not prediction:
            continue
        rows.append({
            "method": method,
            "prediction_ref": prediction,
            "report_ref": report or "",
        })
    return rows


def resolve_ref(ref: str, result_root: Path) -> Path | None:
    if not ref or ref == "—":
        return None
    path = Path(ref)
    return path if path.is_absolute() else result_root / path


def choose_report(row: dict[str, str], result_root: Path) -> Path | None:
    explicit = resolve_ref(row["report_ref"], result_root)
    if explicit and explicit.exists():
        return explicit

    prediction = resolve_ref(row["prediction_ref"], result_root)
    if not prediction:
        return None
    candidates = sorted((result_root / "reports").glob(prediction.stem + ".memory*.json"))
    # Exclude retrieval-recall reports when a memory evaluation exists.
    candidates = [p for p in candidates if "retrieval_recall" not in p.name]
    return candidates[0] if candidates else None


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open() as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_no}: {exc}") from exc
            if isinstance(value, dict):
                rows.append(value)
    return rows


def qid_of(row: dict[str, Any]) -> str | None:
    for key in ("qid", "question_id", "id"):
        value = row.get(key)
        if value is not None:
            return str(value)
    return None


def category_of(row: dict[str, Any]) -> Any:
    return row.get("category", row.get("type"))


def lookup_keys(row: dict[str, Any]) -> list[str]:
    qid = qid_of(row)
    if qid is None:
        return []
    keys = [qid]
    sample_id = row.get("sample_id")
    if sample_id is not None:
        keys.append(f"{sample_id}:{qid}")
    # MAB-LME reports store qid as ``longmemeval_s*_no0`` while prediction
    # artifacts store the globally unique ``sample_id:qid`` form.
    if ":" in qid:
        keys.append(qid.split(":", 1)[1])
    return list(dict.fromkeys(keys))


def index_by_qid(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for row in rows:
        for key in lookup_keys(row):
            indexed.setdefault(key, row)
    return indexed


def report_records(report: dict[str, Any], result_root: Path) -> tuple[list[dict[str, Any]], str]:
    records = report.get("records")
    if isinstance(records, list) and records:
        return [r for r in records if isinstance(r, dict)], "report.records"

    simplified = report.get("simplified_records")
    if isinstance(simplified, list):
        return [r for r in simplified if isinstance(r, dict)], "report.simplified_records"
    if isinstance(simplified, str):
        path = resolve_ref(simplified, result_root)
        if path and path.exists():
            return load_jsonl(path), str(path)
    return [], ""


def normalize_category(value: Any) -> Any:
    if isinstance(value, str) and value.isdigit():
        return int(value)
    return value


def export_benchmark(
    benchmark: str,
    table_path: Path,
    result_root: Path,
    out_dir: Path,
) -> dict[str, Any]:
    expected = 1540 if benchmark == "locomo" else 300
    benchmark_dir = out_dir / benchmark
    benchmark_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []

    for row in parse_artifact_table(table_path, benchmark):
        method = row["method"]
        prediction_path = resolve_ref(row["prediction_ref"], result_root)
        report_path = choose_report(row, result_root)
        status: dict[str, Any] = {
            "method": method,
            "prediction": str(prediction_path) if prediction_path else None,
            "report": str(report_path) if report_path else None,
            "valid_for_unified_judge": False,
            "exported_rows": 0,
            "expected_rows": expected,
            "missing_qids": [],
            "reason": None,
        }

        # The old ETC simplified records were generated from shared_reader,
        # while the corrected ETC prediction is raw_native.  Do not mix them.
        if method == "ETC":
            status["reason"] = (
                "excluded: existing simplification was generated from the historical "
                "shared_reader output; raw_native requires a new simplification"
            )
            manifest.append(status)
            continue

        if not prediction_path or not prediction_path.exists():
            status["reason"] = "prediction artifact missing"
            manifest.append(status)
            continue
        if not report_path or not report_path.exists():
            status["reason"] = "simplification report missing"
            manifest.append(status)
            continue

        source_rows = load_jsonl(prediction_path)
        report = json.loads(report_path.read_text())
        simplified_rows, simplification_source = report_records(report, result_root)
        source_by_qid = index_by_qid(source_rows)

        output_rows: list[dict[str, Any]] = []
        for simplified_row in simplified_rows:
            qid = qid_of(simplified_row)
            if qid is None:
                continue
            source = next((source_by_qid[key] for key in lookup_keys(simplified_row) if key in source_by_qid), {})
            category = normalize_category(
                simplified_row.get("category", simplified_row.get("type", category_of(source)))
            )
            if benchmark == "locomo" and category not in {1, 2, 3, 4}:
                continue
            if "prediction_simplified" not in simplified_row:
                continue
            output_rows.append({
                "qid": qid_of(source) or qid,
                "question": simplified_row.get("question", source.get("question")),
                "gold_answers": simplified_row.get("gold_answers", source.get("gold_answers")),
                "prediction": simplified_row["prediction_simplified"],
                "prediction_raw": simplified_row.get("prediction", source.get("prediction")),
                "category": category,
                "type": simplified_row.get("type", source.get("type")),
                "method": method,
                "benchmark": benchmark,
                "simplification_source": "existing",
                "source_prediction": str(prediction_path),
                "source_report": str(report_path),
                "source_records": simplification_source,
            })

        output_rows.sort(key=lambda item: item["qid"])
        out_path = benchmark_dir / (prediction_path.stem + ".simplified.jsonl")
        with out_path.open("w") as handle:
            for item in output_rows:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")

        expected_qids = {
            qid_of(source) for source in source_rows
            if qid_of(source) is not None
            and (benchmark != "locomo" or normalize_category(category_of(source)) in {1, 2, 3, 4})
        }
        exported_qids = {item["qid"] for item in output_rows}
        status.update({
            "valid_for_unified_judge": len(output_rows) == expected and expected_qids == exported_qids,
            "exported_rows": len(output_rows),
            "missing_qids": sorted(expected_qids - exported_qids),
            "output": str(out_path),
            "simplification_source": simplification_source,
        })
        if len(output_rows) != expected:
            status["reason"] = f"row count mismatch: expected {expected}, got {len(output_rows)}"
        manifest.append(status)

    manifest_path = out_dir / f"manifest.{benchmark}.json"
    manifest_path.write_text(json.dumps({"benchmark": benchmark, "methods": manifest}, indent=2, ensure_ascii=False) + "\n")
    return {"benchmark": benchmark, "methods": manifest}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, default=DEFAULT_RESULT_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--locomo-table", type=Path, default=Path("results/locomo_7b_artifacts.md"))
    parser.add_argument("--mab-table", type=Path, default=Path("results/mab_lme_7b_artifacts.md"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summaries = [
        export_benchmark("locomo", args.locomo_table, args.result_root, args.out_dir),
        export_benchmark("mab_lme", args.mab_table, args.result_root, args.out_dir),
    ]
    summary = {
        "mode": "organize_existing_simplified_outputs",
        "llm_called": False,
        "benchmarks": summaries,
    }
    (args.out_dir / "export_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    for item in summaries:
        valid = sum(1 for method in item["methods"] if method["valid_for_unified_judge"])
        print(f"{item['benchmark']}: {valid}/{len(item['methods'])} valid exports")


if __name__ == "__main__":
    main()
