#!/usr/bin/env python3
"""Build a row-level provenance index for LLM-J scores in Table 2."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


BENCHMARKS = [
    "hotpotqa", "nq_rear", "graphrag_bench_medical", "graphrag_bench_novel",
    "twowikimultihopqa", "msrs_story", "locomo", "mab_lme",
]
DEFAULT_REPO = Path("/home/lhz/code/LLM-KnowledgeArena")
DEFAULT_LATEX = Path("/raid5/zhiyangli/LLM-KnowledgeArena-Results/latex-ustc")


def _normalize(value: str) -> str:
    value = re.sub(r"\$\^\{g\}\$", "-G", value)
    normalized = re.sub(r"[^a-z0-9]+", "", value.lower())
    if normalized.startswith("instructrag"):
        return "instructragicl"
    if normalized.startswith("memgpt"):
        return "memgpt"
    return normalized


def _score(item: dict[str, Any]) -> float | None:
    for key in ("score_percent", "llm_judge_score_percent"):
        value = item.get(key)
        if isinstance(value, (int, float)):
            return float(value)
    value = item.get("llm_judge_score")
    if isinstance(value, (int, float)):
        return float(value) * 100
    value = item.get("score")
    if isinstance(value, (int, float)):
        return float(value) * 100
    return None


def _rows(path: Path) -> list[tuple[str, dict[str, Any]]]:
    data = json.loads(path.read_text())
    result: list[tuple[str, dict[str, Any]]] = []
    if isinstance(data.get("benchmarks"), dict):
        for benchmark, block in data["benchmarks"].items():
            for item in block.get("methods", []):
                result.append((benchmark, item))
    else:
        for item in data.get("methods", []):
            result.append((str(item.get("benchmark", "")), item))
    return result


def _table_rows(tex: str) -> list[dict[str, Any]]:
    result = []
    model = None
    category = None
    for line_number, line in enumerate(tex.splitlines(), 1):
        model_match = re.search(r"\\multicolumn\{\d+\}.*?\\textbf\{(Qwen[^}]+)\}", line)
        if model_match:
            model = model_match.group(1)
            category = None
            continue
        if "\\textbf{Non-Agentic}" in line and "\\textbf{RAG}" in line:
            category = "RAG"
        elif "\\textbf{Agentic}" in line and "\\textbf{RAG}" in line:
            category = "RAG"
        elif "\\textbf{Non-Agentic}" in line and "\\textbf{LMEM}" in line:
            category = "LMEM"
        elif "\\textbf{Agentic}" in line and "\\textbf{LMEM}" in line:
            category = "LMEM"
        if not model or "&" not in line or "\\\\" not in line:
            continue
        cells = line.strip().rstrip("\\").split("&")
        if len(cells) < 26:
            continue
        method = cells[1].strip()
        values = []
        for cell in cells[2:26]:
            cell = re.sub(r"\\(?:textbf|underline)\{([^{}]*)\}", r"\1", cell).strip()
            try:
                values.append(None if cell == "--" else float(cell))
            except ValueError:
                values.append(None)
        if len(values) != 24 or not any(value is not None for value in values):
            continue
        result.append({
            "table_line": line_number,
            "model_block": model,
            "category": category,
            "method": method,
            "benchmarks": {b: values[index * 3 + 2] for index, b in enumerate(BENCHMARKS)},
        })
    return result


def _preferred(summary: str, model: str, category: str, method: str) -> int:
    name = Path(summary).as_posix()
    points = 0
    if model == "Qwen3.5-27B":
        if "magma" in _normalize(method) and "magma_qwen35_27b_reuse7b_8014_20261120" in name:
            points += 100
        if _normalize(method) == "raptor" and "qwen35_27b_raptor_refresh_8014_20261020" in name:
            points += 100
        if category == "RAG" and "qwen35_27b_unified_8014_rag" in name:
            points += 20
        if category == "LMEM" and "qwen35_27b_unified_8014_memory" in name:
            points += 20
    elif model == "Qwen2.5-7B-Instruct":
        if "hotpotqa_2wiki_unified_8013_v1" in name and "hotpotqa_2wiki" in name:
            points += 20
        if "unified_qwen25_32b_20260930.json" in name:
            points += 20
    return points


def build(repo: Path, latex_repo: Path) -> dict[str, Any]:
    tex = (latex_repo / "tables/main_result.tex").read_text()
    summary_paths = sorted((repo / "results/llm_judge").rglob("suite_summary.json"))
    summary_paths.append(repo / "results/llm_judge/unified_qwen25_32b_20260930.json")
    source_rows = []
    for summary_path in summary_paths:
        for benchmark, item in _rows(summary_path):
            source_rows.append((summary_path.relative_to(repo).as_posix(), benchmark, item))

    cells = []
    for table_row in _table_rows(tex):
        for benchmark, table_score in table_row["benchmarks"].items():
            if table_score is None:
                cells.append({
                    "table_line": table_row["table_line"],
                    "model_block": table_row["model_block"],
                    "category": table_row["category"],
                    "method": table_row["method"],
                    "benchmark": benchmark,
                    "table_score_percent": None,
                    "status": "not_reported_in_table",
                })
                continue
            candidates = []
            for summary, source_benchmark, item in source_rows:
                if source_benchmark != benchmark or _normalize(str(item.get("method", ""))) != _normalize(table_row["method"]):
                    continue
                prediction = str(item.get("predictions") or item.get("prediction") or "")
                if table_row["model_block"] == "Qwen3.5-27B" and "qwen35" not in prediction.lower() and "magma" not in prediction.lower():
                    continue
                if table_row["model_block"] == "Qwen2.5-7B-Instruct" and "qwen35" in prediction.lower():
                    continue
                source_score = _score(item)
                if source_score is None:
                    continue
                # The LaTeX table historically uses Python's two-decimal
                # formatting, so half-cent values can round down (e.g. 25.525
                # may display as 25.52 due to the underlying float).
                if abs(source_score - table_score) <= 0.0050001:
                    candidates.append((summary, item, source_score))
            candidates.sort(key=lambda c: _preferred(c[0], table_row["model_block"], table_row["category"] or "", table_row["method"]), reverse=True)
            selected = candidates[0] if candidates else None
            status = "matched" if selected else "unmatched"
            if len(candidates) > 1:
                top_priority = _preferred(candidates[0][0], table_row["model_block"], table_row["category"] or "", table_row["method"])
                tied = [c for c in candidates if _preferred(c[0], table_row["model_block"], table_row["category"] or "", table_row["method"]) == top_priority]
                if len(tied) > 1:
                    status = "multiple_exact_candidates"
            summary, item, source_score = selected if selected else (None, {}, None)
            cells.append({
                "table_line": table_row["table_line"],
                "model_block": table_row["model_block"],
                "category": table_row["category"],
                "method": table_row["method"],
                "benchmark": benchmark,
                "table_score_percent": table_score,
                "source_score_percent": source_score,
                "source_summary": summary,
                "judge_protocol": item.get("judge_protocol") or item.get("evaluator"),
                "judge_model": item.get("model"),
                "n_input": item.get("n_input", item.get("n_total")),
                "n_llm_judged": item.get("n_llm_judged"),
                "n_skipped_zero": item.get("n_skipped_zero"),
                "prediction_input": item.get("predictions") or item.get("prediction"),
                "judge_output": item.get("judge_output"),
                "status": status,
                "candidate_count": len(candidates),
            })

    source_inventory = {}
    for cell in cells:
        summary = cell.get("source_summary")
        if not summary:
            continue
        entry = source_inventory.setdefault(summary, {"cells": 0, "benchmarks": set(), "methods": set()})
        entry["cells"] += 1
        entry["benchmarks"].add(cell["benchmark"])
        entry["methods"].add(cell["method"])
    source_inventory = {
        path: {
            "cells": value["cells"],
            "benchmarks": sorted(value["benchmarks"]),
            "methods": sorted(value["methods"]),
        }
        for path, value in sorted(source_inventory.items())
    }

    return {
        "registry_version": 1,
        "purpose": "Row-level provenance for current LLM-J cells in Table 2.",
        "table_file": "tables/main_result.tex",
        "score_scale": "0-100; source values matched to the displayed two-decimal score.",
        "judge_model": "qwen25-32b-judge",
        "selection_policy": [
            "For Qwen3.5-27B, prefer the RAG or memory suite matching the table category.",
            "Use the dedicated Qwen3.5-27B RAPTOR refresh when its score matches the table.",
            "Use the dedicated MAGMA Qwen3.5-27B suite for MAGMA cells.",
            "All other exact-score matches are retained with candidate counts for audit.",
        ],
        "source_inventory": source_inventory,
        "cells": cells,
        "audit": {
            "cells_with_scores": sum(c.get("table_score_percent") is not None for c in cells),
            "matched": sum(c["status"] == "matched" for c in cells),
            "multiple_exact_candidates": sum(c["status"] == "multiple_exact_candidates" for c in cells),
            "unmatched": sum(c["status"] == "unmatched" for c in cells),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--latex-repo", type=Path, default=DEFAULT_LATEX)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.latex_repo / "docs/main_table2_llm_judge_artifact_registry.json"
    registry = build(args.repo, args.latex_repo)
    output.write_text(json.dumps(registry, indent=2, ensure_ascii=False) + "\n")
    markdown = [
        "# Table 2 LLM-J artifact registry",
        "",
        "This index maps every displayed LLM-J cell in `tables/main_result.tex` to its selected judge summary, prediction input, and per-method judge output. Scores are on a 0–100 scale.",
        "",
        f"Audit: **{registry['audit']['matched']}/{registry['audit']['cells_with_scores']} scored cells matched**, {registry['audit']['unmatched']} unmatched.",
        "",
        "## Selected summary artifacts",
        "",
        "| Summary | Cells | Benchmarks | Methods |",
        "|---|---:|---|---|",
    ]
    for path, item in registry["source_inventory"].items():
        markdown.append(
            f"| `{path}` | {item['cells']} | {', '.join(item['benchmarks'])} | {', '.join(item['methods'])} |"
        )
    markdown.extend([
        "",
        "## Reading the row-level index",
        "",
        "The adjacent `main_table2_llm_judge_artifact_registry.json` has one entry per model × method × benchmark cell, including table score, selected run summary, prediction input, judge output, judge model/protocol, and scored/skipped counts. Cells shown as `--` are included with `not_reported_in_table` status.",
        "",
        "The source selection records the current table’s overrides explicitly: Qwen2.5-7B RAPTOR and RAT use the 2026-10-19 refresh suite; Qwen3.5-27B RAPTOR uses the 2026-10-20 refresh suite; Qwen3.5-27B MAGMA uses the 2026-11-20 suite. Qwen3.5-27B RAG and memory cells otherwise use their respective unified 8014 suites.",
        "",
        "The generator is `/home/lhz/code/LLM-KnowledgeArena/scripts/build_table2_llm_judge_registry.py`; rerun it after changing Table 2 scores or judge artifacts.",
    ])
    output.with_suffix(".md").write_text("\n".join(markdown) + "\n")
    print(json.dumps(registry["audit"], ensure_ascii=False))


if __name__ == "__main__":
    main()
