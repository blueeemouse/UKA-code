#!/usr/bin/env python3
"""Fill GPT-6-sol LLM-J cells in the Table-2 LaTeX file.

Updates:
* 7B LoCoMo: fill the LLM-J cell for methods whose judge output has no errors
  (10 methods at the 2026-11-26 snapshot); leave the rest as ``---``.
* 27B: fill the LLM-J cells for every benchmark whose GPT-6-sol column is
  complete and paper-eligible (currently 5 benchmarks); MSRS-Story, LoCoMo and
  MAB-LME remain ``---``.  Methods whose judge run had errors are left ``---``.
* 7B's other seven benchmarks are already filled and are only checked, not
  rewritten unless a value differs.

Only the LLM-J column (the third metric of each benchmark triple) is touched.
F1, EM, ROUGE-L, category cells and all row formatting are preserved.
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BENCHMARKS = [
    "hotpotqa",
    "nq_rear",
    "graphrag_bench_medical",
    "graphrag_bench_novel",
    "twowikimultihopqa",
    "msrs_story",
    "locomo",
    "mab_lme",
]
LLM_OFFSETS = [2, 5, 8, 11, 14, 17, 20, 23]

METHODS = {
    "7b": [
        "Naive RAG",
        "SubQuery RAG",
        "Rerank RAG",
        "GraphRAG",
        "RAPTOR",
        "InstructRAG",
        "RAT",
        "Adaptive-RAG",
        "ReasonRAG",
        "DRAG",
        "Search-R1",
        "StepSearch",
        "MemoChat",
        "Zep",
        "MemoryBank",
        "MemoryOS",
        "Mem0",
        "Mem0$^{g}$",
        "MemGPT",
        "A-Mem",
        "MAGMA",
        "Memory-R2",
    ],
    "27b": [
        "Naive RAG",
        "SubQuery RAG",
        "Rerank RAG",
        "GraphRAG",
        "RAPTOR",
        "InstructRAG",
        "RAT",
        "Adaptive-RAG",
        "DRAG",
        "MemoChat",
        "Zep",
        "MemoryBank",
        "MemoryOS",
        "Mem0",
        "Mem0$^{g}$",
        "MemGPT",
        "A-Mem",
        "MAGMA",
    ],
}


def number(value: str) -> float | None:
    value = re.sub(r"\\(?:textbf|underline)\{([^}]*)\}", r"\1", value.strip())
    if value in ("---", "-", ""):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def patch(text: str, snapshot: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    changes: list[dict[str, Any]] = []
    size: str | None = None
    out: list[str] = []

    for line in text.splitlines():
        if "\\textbf{Qwen2.5-7B-Instruct}" in line:
            size = "7b"
        elif "\\textbf{Qwen3.5-27B}" in line:
            size = "27b"
        elif "\\end{tabular}" in line:
            size = None

        if (
            size is None
            or not line.rstrip().endswith("\\\\")
            or "&" not in line
            or "\\multicolumn" in line
        ):
            out.append(line)
            continue

        stripped = line.rstrip()
        body = stripped[:-2]
        suffix = stripped[len(body) :]
        parts = body.split("&")
        method = None
        method_index = None
        for index, part in enumerate(parts):
            candidate = re.sub(
                r"\\(?:textbf|underline)\{([^}]*)\}", r"\1", part
            ).strip()
            if candidate in METHODS[size]:
                method = candidate
                method_index = index
                break
        if method is None or method_index is None:
            out.append(line)
            continue

        for bench_index, key in enumerate(BENCHMARKS):
            block = snapshot["models"][size]["benchmarks"].get(key, {})
            row = block.get("methods", {}).get(method, {})
            score = row.get("score_percent")
            if score is None:
                continue
            # Any cell whose judge run had errors is intentionally left as ---.
            if (row.get("n_errors") or 0) > 0:
                continue

            # General rule: only complete, paper-eligible columns.
            fill = bool(block.get("paper_eligible"))
            # Special case: 7B LoCoMo is incomplete as a column, but the user
            # wants the methods that finished with zero judge errors.
            if (
                size == "7b"
                and key == "locomo"
                and (row.get("n_errors") or 0) == 0
            ):
                fill = True
            if not fill:
                continue

            cell_index = method_index + 1 + LLM_OFFSETS[bench_index]
            if cell_index >= len(parts):
                continue
            old_value = number(parts[cell_index])
            new_value = round(float(score), 2)
            if old_value is not None and abs(old_value - new_value) < 1e-9:
                continue
            parts[cell_index] = f" {new_value:.2f} "
            changes.append(
                {
                    "model": snapshot["models"][size]["answer_model"],
                    "benchmark": block.get("label", key),
                    "method": method,
                    "old": "" if old_value is None else f"{old_value:.2f}",
                    "new": f"{new_value:.2f}",
                }
            )
        out.append("&".join(parts) + suffix)

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    header = (
        f"% GPT-6-sol LLM-J cells updated {stamp}: 7B LoCoMo filled for "
        "fully-judged methods only; 27B filled for completed benchmarks only; "
        "remaining cells ---.\n"
    )
    return header + "\n".join(out) + "\n", changes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(
            "/raid5/zhiyangli/LLM-KnowledgeArena-Results/"
            "latex-ustc/tables/main_result.tex"
        ),
    )
    parser.add_argument(
        "--scores",
        type=Path,
        default=Path(
            "results/llm_judge/gpt6_sol_full_table2/"
            "artifact/gpt6_sol_llm_judge_scores.json"
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--changes-csv",
        type=Path,
        default=None,
        help="Optional CSV path for the cell-level change log.",
    )
    args = parser.parse_args()

    snapshot = json.loads(args.scores.read_text(encoding="utf-8"))
    patched, changes = patch(args.input.read_text(encoding="utf-8"), snapshot)
    args.output.write_text(patched, encoding="utf-8")

    if args.changes_csv:
        import csv

        with args.changes_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=["model", "benchmark", "method", "old", "new"]
            )
            writer.writeheader()
            writer.writerows(changes)

    print(
        json.dumps(
            {"output": str(args.output), "n_changes": len(changes)},
            ensure_ascii=False,
        )
    )
    for change in changes:
        print(
            f"{change['model']} | {change['benchmark']} | {change['method']} | "
            f"{change['old'] or '---'} -> {change['new']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
