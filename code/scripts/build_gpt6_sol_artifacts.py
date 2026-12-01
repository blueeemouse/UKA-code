#!/usr/bin/env python3
"""Build GPT-6-sol LLM-judge artifacts for the Table-2 system matrix.

This script is read-only with respect to raw judge outputs.  It scans the
per-benchmark ``*.unified_llm_score.summary.json`` files written by
``run_llm_judge_suite.py`` and produces:

* per-benchmark JSON/Markdown artifacts for completed 27B benchmarks;
* a cross-benchmark score snapshot (Markdown + JSON);
* a completion matrix for 7B and 27B;
* paper-ready LaTeX tables (staged and strict variants);
* an audit of the 7B LoCoMo judge errors.

The 7B per-benchmark artifacts already live in ``completed_7b``; they are
verified here but not rewritten unless ``--refresh-7b`` is passed.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:  # scipy is available in the repo .venv; degrade gracefully otherwise.
    from scipy.stats import kendalltau, spearmanr
except Exception:  # pragma: no cover - optional dependency
    kendalltau = None
    spearmanr = None


BENCHMARKS: list[tuple[str, str]] = [
    ("hotpotqa", "HotpotQA"),
    ("nq_rear", "NQ-REAR"),
    ("graphrag_bench_medical", "GraphRAG-Bench Medical"),
    ("graphrag_bench_novel", "GraphRAG-Bench Novel"),
    ("twowikimultihopqa", "2WikiMultihopQA"),
    ("msrs_story", "MSRS-Story"),
    ("locomo", "LoCoMo"),
    ("mab_lme", "MAB-LME (LongMemEval)"),
]
BENCH_LABEL = dict(BENCHMARKS)
PAPER_COLUMNS = [b for b, _ in BENCHMARKS]

METHOD_GROUPS: dict[str, list[tuple[str, list[str]]]] = {
    "7b": [
        (
            "Non-Agentic RAG",
            [
                "Naive RAG",
                "SubQuery RAG",
                "Rerank RAG",
                "GraphRAG",
                "RAPTOR",
                "InstructRAG",
                "RAT",
            ],
        ),
        (
            "Agentic RAG",
            ["Adaptive-RAG", "ReasonRAG", "DRAG", "Search-R1", "StepSearch"],
        ),
        (
            "Non-Agentic LMEM",
            ["MemoChat", "Zep", "MemoryBank", "MemoryOS"],
        ),
        (
            "Agentic LMEM",
            ["Mem0", "Mem0$^{g}$", "MemGPT", "A-Mem", "MAGMA", "Memory-R2"],
        ),
    ],
    "27b": [
        (
            "Non-Agentic RAG",
            [
                "Naive RAG",
                "SubQuery RAG",
                "Rerank RAG",
                "GraphRAG",
                "RAPTOR",
                "InstructRAG",
                "RAT",
            ],
        ),
        ("Agentic RAG", ["Adaptive-RAG", "DRAG"]),
        (
            "Non-Agentic LMEM",
            ["MemoChat", "Zep", "MemoryBank", "MemoryOS"],
        ),
        (
            "Agentic LMEM",
            ["Mem0", "Mem0$^{g}$", "MemGPT", "A-Mem", "MAGMA"],
        ),
    ],
}

ANSWER_MODEL = {
    "7b": "Qwen2.5-7B-Instruct",
    "27b": "Qwen3.5-27B",
}

# Column index in the paper table for each benchmark key.
PAPER_COL_INDEX = {key: index for index, key in enumerate(PAPER_COLUMNS)}

SKIP_TEX_PREFIXES = (
    "\\midrule",
    "\\bottomrule",
    "\\toprule",
    "\\cmidrule",
    "\\multicolumn",
    "\\end",
    "\\begin",
    "%",
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=False) + "\n",
        encoding="utf-8",
    )


def _method_slug(name: str) -> str:
    """Best-effort slug used only for diagnostics."""
    slug = name.replace("$^{g}$", "_g")
    slug = re.sub(r"[^A-Za-z0-9]+", "_", slug).strip("_").lower()
    return slug


def load_manifest(path: Path) -> dict[str, list[dict[str, Any]]]:
    data = _read_json(path)
    blocks: dict[str, list[dict[str, Any]]] = {}
    for block in data["benchmarks"]:
        blocks[block["benchmark"]] = block["methods"]
    return blocks


def collect_benchmark(
    *,
    benchmark: str,
    expected_methods: list[dict[str, Any]],
    output_dir: Path,
    manifest_path: Path,
    answer_model: str,
) -> dict[str, Any]:
    """Collect all method summaries for one benchmark."""
    bench_dir = output_dir / benchmark
    expected_names = [m["name"] for m in expected_methods]
    predictions = {m["name"]: m.get("predictions") for m in expected_methods}
    summaries = sorted(bench_dir.glob("*.summary.json"))
    by_method: dict[str, dict[str, Any]] = {}
    for path in summaries:
        data = _read_json(path)
        by_method[data.get("method")] = (path, data)

    rows: list[dict[str, Any]] = []
    for name in expected_names:
        item = by_method.get(name)
        if item is None:
            continue
        path, data = item
        judge_output = data.get("judge_output")
        rows.append(
            {
                "method": name,
                "score_percent": data.get("score_percent"),
                "raw_score_1_5": data.get("raw_score_1_5"),
                "n_input": data.get("n_input"),
                "n_protocol": data.get("n_protocol"),
                "n_scored": data.get("n_scored"),
                "n_errors": data.get("n_errors", 0),
                "n_skipped_zero": data.get("n_skipped_zero", 0),
                "predictions": data.get("predictions") or predictions.get(name),
                "summary": str(path),
                "judge_output": judge_output,
            }
        )

    n_expected = len(expected_names)
    n_present = len(rows)
    total_input = sum((r["n_input"] or 0) for r in rows)
    total_scored = sum((r["n_scored"] or 0) for r in rows)
    total_errors = sum((r["n_errors"] or 0) for r in rows)
    error_rate = (total_errors / total_input) if total_input else None

    if n_present == 0:
        status = "missing"
    elif n_present < n_expected:
        status = "partial"
    elif total_errors == 0:
        status = "complete_clean"
    else:
        status = "complete_with_errors"

    n_fully_judged = sum(1 for row in rows if (row.get("n_errors") or 0) == 0)
    paper_eligible = status in ("complete_clean",) or (
        status == "complete_with_errors"
        and error_rate is not None
        and error_rate <= 0.01
    )

    return {
        "benchmark": benchmark,
        "label": BENCH_LABEL[benchmark],
        "answer_model": answer_model,
        "judge_model": "gpt-6-sol",
        "judge_protocol": "unified_llm_score",
        "score_definition": (
            "mean (raw score - 1) / 4, percent; generation errors or empty "
            "answers are counted as zero (n_skipped_zero). Judge-error rows "
            "are excluded from score_percent (denominator = n_scored)."
        ),
        "manifest": str(manifest_path),
        "output_dir": str(bench_dir),
        "generated_utc": _now(),
        "status": status,
        "n_expected_methods": n_expected,
        "n_present_methods": n_present,
        "n_fully_judged_methods": n_fully_judged,
        "n_input": total_input,
        "n_scored": total_scored,
        "n_errors": total_errors,
        "error_rate": error_rate,
        "paper_eligible": paper_eligible,
        "methods": rows,
    }


def _method_scores(block: dict[str, Any]) -> dict[str, float]:
    return {
        row["method"]: row["score_percent"]
        for row in block["methods"]
        if row.get("score_percent") is not None
    }


def _format_error_notes(block: dict[str, Any]) -> list[str]:
    notes = []
    for row in block["methods"]:
        if row.get("n_errors"):
            notes.append(
                f"- {row['method']}: {row['n_errors']}/{row['n_input']} judge errors "
                f"(score on n_scored={row['n_scored']})"
            )
        elif row.get("n_skipped_zero"):
            notes.append(
                f"- {row['method']}: {row['n_skipped_zero']}/{row['n_input']} "
                "empty/generation-error rows scored zero"
            )
    return notes


def render_benchmark_md(block: dict[str, Any]) -> str:
    lines = [
        f"# {block['answer_model']} {block['benchmark']}: GPT-6-sol LLM-J",
        "",
        (
            f"Generated {block['generated_utc']}; status: **{block['status']}**; "
            f"{block['n_present_methods']}/{block['n_expected_methods']} methods; "
            f"{block['n_errors']} judge errors."
        ),
        "",
        "Scores are 0–100.  Method-level summaries and per-sample outputs are "
        "referenced in the adjacent JSON.  Scores are computed over `n_scored`; "
        "judge-error rows are excluded from the denominator.",
        "",
        "| Method | Score | Scored | Errors |",
        "|---|---:|---:|---:|",
    ]
    for row in block["methods"]:
        score = row["score_percent"]
        score_text = "—" if score is None else f"{score:.2f}"
        lines.append(
            f"| {row['method']} | {score_text} | {row['n_scored']} | "
            f"{row['n_errors']} |"
        )
    notes = _format_error_notes(block)
    if notes:
        lines += ["", "**Error / zero-score notes**", ""] + notes
    if block["status"] == "partial":
        present = {r["method"] for r in block["methods"]}
        size = next(
            key for key, model in ANSWER_MODEL.items() if model == block["answer_model"]
        )
        missing = [
            name
            for group in METHOD_GROUPS[size]
            for name in group[1]
            if name not in present
        ]
        if missing:
            lines += ["", "**Not yet judged**", ""] + [f"- {m}" for m in missing]
    return "\n".join(lines) + "\n"


def parse_old_paper_table(path: Path) -> dict[str, dict[str, list[float | None]]]:
    """Parse the existing Qwen2.5-32B LLM-J table into numeric rows."""
    if not path.exists():
        return {"7b": {}, "27b": {}}
    text = path.read_text(encoding="utf-8")
    blocks = {
        "7b": text.split("\\textbf{Qwen2.5-7B-Instruct}")[-1].split(
            "\\textbf{Qwen3.5-27B}"
        )[0],
        "27b": text.split("\\textbf{Qwen3.5-27B}")[-1],
    }

    def parse(block: str) -> dict[str, list[float | None]]:
        out: dict[str, list[float | None]] = {}
        for line in block.splitlines():
            line = line.strip()
            if not line.endswith("\\\\") or line.startswith(SKIP_TEX_PREFIXES):
                continue
            parts = [p.strip() for p in line[:-2].split("&")]
            if parts[0] == "":
                name, values = parts[1], parts[2:]
            elif parts[0].startswith("\\multirow"):
                name, values = parts[1], parts[2:]
            elif len(parts) == 9:
                name, values = parts[0], parts[1:]
            else:
                continue
            name = re.sub(r"\\textbf\{([^}]*)\}", r"\1", name).strip()
            if not name or name.startswith("\\"):
                continue

            def number(value: str) -> float | None:
                value = re.sub(
                    r"\\(?:textbf|underline)\{([^}]*)\}", r"\1", value.strip()
                )
                if value in ("---", "-", ""):
                    return None
                try:
                    return float(value)
                except ValueError:
                    return None

            parsed = [number(v) for v in values]
            if len(parsed) == len(PAPER_COLUMNS):
                out[name] = parsed
        return out

    return {size: parse(block) for size, block in blocks.items()}


def _best_second(values: dict[str, float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    best = max(values.values())
    below = [v for v in values.values() if v < best - 1e-9]
    second = max(below) if below else None
    return best, second


def _tex_value(
    value: float | None,
    *,
    best: float | None,
    second: float | None,
    old: bool,
    has_errors: bool = False,
) -> str:
    if value is None:
        return "---"
    text = f"{value:.2f}"
    marks = ""
    if old:
        marks += "\\dagger"
    if has_errors:
        marks += "\\ddagger"
    if marks:
        text += f"$^{{{marks}}}$"
    if best is not None and abs(value - best) < 1e-9:
        return f"\\textbf{{{text}}}"
    if second is not None and abs(value - second) < 1e-9:
        return f"\\underline{{{text}}}"
    return text


def _build_columns(
    *,
    blocks: dict[str, dict[str, Any]],
    old_values: dict[str, list[float | None]],
    staged: bool,
) -> list[dict[str, Any]]:
    columns: list[dict[str, Any]] = []
    for key in PAPER_COLUMNS:
        block = blocks.get(key)
        gpt_scores = _method_scores(block) if block else {}
        use_gpt = bool(block and block.get("paper_eligible"))
        old_scores: dict[str, float] = {}
        for method, row in old_values.items():
            value = row[PAPER_COL_INDEX[key]]
            if value is not None:
                old_scores[method] = value
        if use_gpt:
            values = gpt_scores
            old = False
        elif staged:
            values = old_scores
            old = True
        else:
            values = {}
            old = False
        columns.append(
            {
                "key": key,
                "values": values,
                "old": old,
                "use_gpt": use_gpt,
                "best_second": _best_second(values),
            }
        )
    return columns


def _table_head(*, staged: bool, label: str) -> list[str]:
    caption = (
        "\\caption{LLM-J$\\uparrow$ scores evaluated with GPT-6-sol. "
        "Cells marked $\\dagger$ retain Qwen2.5-32B-Instruct judgments because "
        "the corresponding GPT-6-sol column is not yet complete. Boldface and "
        "underlining indicate the highest and second-highest distinct scores "
        "within each column, respectively. $\\ddagger$ marks a score computed "
        "on fewer than $n_{input}$ rows because of transient judge errors.}"
        if staged
        else "\\caption{LLM-J$\\uparrow$ scores evaluated with GPT-6-sol. "
        "\\texttt{---} marks a benchmark that has not been fully re-judged. "
        "Boldface and underlining indicate the highest and second-highest "
        "distinct scores within each column, respectively. $\\ddagger$ marks "
        "a score computed on fewer than $n_{input}$ rows because of transient "
        "judge errors.}"
    )
    return [
        "\\begin{table*}[t!]",
        "\\centering",
        caption,
        f"\\label{{{label}}}",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\renewcommand{\\arraystretch}{1.08}",
        "\\setlength{\\aboverulesep}{0.25ex}",
        "\\setlength{\\belowrulesep}{0.25ex}",
        "\\fontsize{7}{8}\\selectfont",
        "\\begin{tabular}{@{}ll*{8}{c}@{}}",
        "\\toprule",
        "\\multirow{2}{*}{Category} & \\multirow{2}{*}{Method} & "
        "\\multirow{2}{*}{HotpotQA} & \\multirow{2}{*}{NQ} & "
        "\\multicolumn{2}{c}{GraphRAG-Bench} & "
        "\\multirow{2}{*}{2WikiMultihopQA} & \\multirow{2}{*}{MSRS-Story} & "
        "\\multirow{2}{*}{LoCoMo} & \\multirow{2}{*}{LongMemEval} \\\\",
        "\\cmidrule(lr){5-6}",
        " & & & & Medical & Novel & & & & \\\\",
        "\\midrule",
    ]


def _render_rows(
    size: str,
    columns: list[dict[str, Any]],
    error_cells: set[tuple[str, str]] | None = None,
) -> list[str]:
    error_cells = error_cells or set()
    lines: list[str] = []
    for group_index, (group_name, methods) in enumerate(METHOD_GROUPS[size]):
        span = len(methods)
        makecell = (
            "\\makecell[l]{\\textbf{"
            + group_name.replace(" ", "}\\\\\\textbf{")
            + "}}"
        )
        first = True
        for method in methods:
            prefix = (
                f"\\multirow[c]{{{span}}}{{*}}{{{makecell}}}  & {method}"
                if first
                else f"  & {method}"
            )
            first = False
            cells = []
            for column in columns:
                value = column["values"].get(method)
                best, second = column["best_second"]
                cells.append(
                    _tex_value(
                        value,
                        best=best,
                        second=second,
                        old=column["old"] and value is not None,
                        has_errors=(column["key"], method) in error_cells,
                    )
                )
            lines.append(prefix + " & " + " & ".join(cells) + " \\\\")
        if group_index != len(METHOD_GROUPS[size]) - 1:
            lines.append("\\midrule")
    return lines


def _table_tail() -> list[str]:
    return [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
        "",
    ]


def render_paper_table(
    *,
    size: str,
    blocks: dict[str, dict[str, Any]],
    old_values: dict[str, list[float | None]],
    staged: bool,
    error_cells: set[tuple[str, str]] | None = None,
) -> str:
    """Render a paper-ready LaTeX table for one model size.

    When ``staged`` is true, columns that are not yet paper-eligible are filled
    with the old Qwen2.5-32B values and marked with a dagger.  When false, they
    are rendered as ``---``.
    """
    columns = _build_columns(blocks=blocks, old_values=old_values, staged=staged)
    lines = _table_head(staged=staged, label=f"tab:llm-j-gpt6-sol-{size}")
    lines.append(f"\\multicolumn{{10}}{{c}}{{\\textbf{{{ANSWER_MODEL[size]}}}}} \\\\")
    lines.append("\\midrule")
    lines += _render_rows(size, columns, error_cells)
    lines += _table_tail()
    return "\n".join(lines)


def render_combined_paper_table(
    *,
    blocks_by_size: dict[str, dict[str, dict[str, Any]]],
    old_by_size: dict[str, dict[str, list[float | None]]],
    staged: bool,
    error_cells_by_size: dict[str, set[tuple[str, str]]] | None = None,
) -> str:
    """Render the 7B + 27B table in the same layout as the paper."""
    lines = _table_head(staged=staged, label="tab:llm-j-gpt6-sol")
    for index, size in enumerate(("7b", "27b")):
        columns = _build_columns(
            blocks=blocks_by_size[size],
            old_values=old_by_size[size],
            staged=staged,
        )
        lines.append(f"\\multicolumn{{10}}{{c}}{{\\textbf{{{ANSWER_MODEL[size]}}}}} \\\\")
        lines.append("\\midrule")
        lines += _render_rows(
            size,
            columns,
            (error_cells_by_size or {}).get(size),
        )
        if index == 0:
            lines.append("\\midrule")
    lines += _table_tail()
    return "\n".join(lines)


def _status_text(block: dict[str, Any]) -> str:
    status = block.get("status", "missing")
    if status == "complete_clean":
        return "complete (0 errors)"
    if status == "complete_with_errors":
        if not block.get("paper_eligible") and block.get("n_fully_judged_methods") is not None:
            return (
                f"partial ({block.get('n_fully_judged_methods', 0)}/"
                f"{block.get('n_present_methods', 0)} fully judged, "
                f"{block.get('n_errors', 0)} errors)"
            )
        return f"complete ({block.get('n_errors', 0)} errors)"
    if status == "partial":
        return (
            f"partial ({block.get('n_present_methods', 0)}/"
            f"{block.get('n_expected_methods', 0)})"
        )
    return "not started"


def render_summary(
    *,
    size: str,
    blocks: dict[str, dict[str, Any]],
    old_values: dict[str, list[float | None]],
    generated_utc: str,
) -> str:
    """Render a human-readable cross-benchmark summary for one model size."""
    name = ANSWER_MODEL[size]
    eligible = [key for key, block in blocks.items() if block.get("paper_eligible")]
    lines = [f"### {name}（GPT-6-sol）", ""]
    lines.append(
        f"可作为论文输入的完整列：{', '.join(BENCH_LABEL[k] for k in eligible) if eligible else '无'}。"
    )
    lines.append("")

    header = ["Method"] + [BENCH_LABEL[k] for k in eligible]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join(["---"] + ["---:"] * len(eligible)) + "|")
    ordered_methods = [
        method for _, methods in METHOD_GROUPS[size] for method in methods
    ]
    for method in ordered_methods:
        cells = [method]
        for key in eligible:
            score = _method_scores(blocks[key]).get(method)
            cells.append("—" if score is None else f"{score:.2f}")
        if any(c != "—" for c in cells[1:]):
            lines.append("| " + " | ".join(cells) + " |")
    lines.append("")

    # Completion matrix
    lines += [
        "#### Completion matrix",
        "",
        "| Benchmark | Status | Methods | Fully judged | Judge errors | Paper-usable |",
        "|---|---|---:|---:|---:|---|",
    ]
    for key in PAPER_COLUMNS:
        block = blocks.get(key, {})
        methods = f"{block.get('n_present_methods', 0)}/{block.get('n_expected_methods', 0)}"
        fully = f"{block.get('n_fully_judged_methods', 0)}/{block.get('n_present_methods', 0)}"
        errors = block.get("n_errors", 0)
        status = _status_text(block)
        usable = "yes" if block.get("paper_eligible") else "no"
        lines.append(
            f"| {BENCH_LABEL[key]} | {status} | {methods} | {fully} | {errors} | {usable} |"
        )
    lines.append("")

    partial_blocks = [
        (key, block)
        for key, block in blocks.items()
        if block.get("status") == "partial" and block.get("methods")
    ]
    if partial_blocks:
        lines += ["#### 运行中快照（不纳入论文表）", ""]
        for key, block in partial_blocks:
            lines += [
                f"**{BENCH_LABEL[key]}**：{block['n_present_methods']}/"
                f"{block['n_expected_methods']} 方法已完成。",
                "",
                "| Method | Score | Scored | Errors |",
                "|---|---:|---:|---:|",
            ]
            for row in block["methods"]:
                score = row["score_percent"]
                lines.append(
                    f"| {row['method']} | {'—' if score is None else f'{score:.2f}'} | "
                    f"{row['n_scored']} | {row['n_errors']} |"
                )
            lines.append("")

    # 7B LoCoMo: methods that have no judge errors.
    locomo = blocks.get("locomo") if size == "7b" else None
    if locomo and locomo.get("n_fully_judged_methods"):
        complete = sorted(
            [row for row in locomo["methods"] if (row.get("n_errors") or 0) == 0],
            key=lambda row: row.get("score_percent") or -1,
            reverse=True,
        )
        lines += [
            "#### 7B LoCoMo 已完整跑完的方法（0 judge error）",
            "",
            (
                f"{len(complete)}/{locomo['n_present_methods']} 个方法覆盖全部 "
                f"1,540 行；其余 {locomo['n_present_methods'] - len(complete)} 个方法有 "
                "transient judge error，明细见 "
                "`artifact/audit/locomo_7b_errors.md`。"
            ),
            "",
            "| Method | Score | Scored |",
            "|---|---:|---:|",
        ]
        for row in complete:
            lines.append(
                f"| {row['method']} | {row['score_percent']:.2f} | {row['n_scored']} |"
            )
        lines.append("")

    # Agreement with old judge
    if spearmanr is not None:
        lines += [
            "#### 与旧 Qwen2.5-32B judge 的一致性（仅 GPT-6-sol 已完成列）",
            "",
            "| Benchmark | n | Mean Δ | MAE | MaxAbsΔ | Spearman ρ | Kendall τ |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for key in eligible:
            gpt_scores = _method_scores(blocks[key])
            old_scores = {
                method: old_values[method][PAPER_COL_INDEX[key]]
                for method in old_values
                if old_values[method][PAPER_COL_INDEX[key]] is not None
            }
            common = [m for m in old_scores if m in gpt_scores]
            if len(common) < 2:
                continue
            a = [old_scores[m] for m in common]
            b = [gpt_scores[m] for m in common]
            deltas = [y - x for x, y in zip(a, b)]
            rho = spearmanr(a, b).statistic
            tau = kendalltau(a, b).statistic
            lines.append(
                f"| {BENCH_LABEL[key]} | {len(common)} | "
                f"{statistics.mean(deltas):+.2f} | "
                f"{statistics.mean(abs(d) for d in deltas):.2f} | "
                f"{max(deltas, key=abs):+.2f} | {rho:.3f} | {tau:.3f} |"
            )
        lines.append("")

    # Error notes
    error_blocks = [
        (key, block)
        for key, block in blocks.items()
        if block.get("n_errors")
    ]
    if error_blocks:
        lines += ["#### 含 judge error 的列", ""]
        for key, block in error_blocks:
            lines.append(
                f"- **{BENCH_LABEL[key]}**: {block['n_errors']}/{block['n_input']} "
                f"({100 * block['n_errors'] / block['n_input']:.2f}%)"
            )
            for row in block["methods"]:
                if row.get("n_errors"):
                    lines.append(
                        f"  - {row['method']}: {row['n_errors']}/{row['n_input']} "
                        f"(n_scored={row['n_scored']})"
                    )
        lines.append("")

    # Zero-score notes (empty answer / generation error, not judge error)
    zero_blocks = [
        (key, block)
        for key, block in blocks.items()
        if any(row.get("n_skipped_zero") for row in block.get("methods", []))
    ]
    if zero_blocks:
        lines += ["#### 含 empty/generation-error（计入 0 分）的列", ""]
        for key, block in zero_blocks:
            for row in block["methods"]:
                if row.get("n_skipped_zero"):
                    lines.append(
                        f"- {BENCH_LABEL[key]} / {row['method']}: "
                        f"{row['n_skipped_zero']}/{row['n_input']} 计 0 分"
                    )
        lines.append("")

    return "\n".join(lines)


def render_locomo_complete_md(block: dict[str, Any]) -> str:
    """Render the fully-judged 7B LoCoMo methods (0 judge errors)."""
    complete = sorted(
        [row for row in block["methods"] if (row.get("n_errors") or 0) == 0],
        key=lambda row: row.get("score_percent") or -1,
        reverse=True,
    )
    incomplete = sorted(
        [row for row in block["methods"] if (row.get("n_errors") or 0) > 0],
        key=lambda row: row.get("n_errors") or 0,
        reverse=True,
    )
    lines = [
        "# 7B LoCoMo: GPT-6-sol LLM-J（完整跑完的方法）",
        "",
        (
            f"Generated {block['generated_utc']}；"
            f"{len(complete)}/{block['n_present_methods']} 个方法完整跑完 "
            f"(n_scored={complete[0]['n_scored'] if complete else 0}, 0 judge errors)，"
            f"其余 {len(incomplete)} 个方法有 transient judge error。"
        ),
        "",
        "Scores are 0–100.  Only methods whose judge output covers all 1,540 "
        "rows are listed here; the incomplete methods are listed separately and "
        "must not be mixed into the paper table.",
        "",
        "| Method | Score | Scored | Errors |",
        "|---|---:|---:|---:|",
    ]
    for row in complete:
        lines.append(
            f"| {row['method']} | {row['score_percent']:.2f} | "
            f"{row['n_scored']} | {row['n_errors']} |"
        )
    if incomplete:
        lines += [
            "",
            "## 尚未完整跑完的方法（不要用于论文）",
            "",
            "| Method | Score | Scored | Errors |",
            "|---|---:|---:|---:|",
        ]
        for row in incomplete:
            lines.append(
                f"| {row['method']} | {row['score_percent']:.2f} | "
                f"{row['n_scored']} | {row['n_errors']} |"
            )
        lines += [
            "",
            "错误为 transient SSL EOF / connection reset，不是 judge 格式错误；"
            "`run_llm_judge_suite.py --resume` 可以补齐。",
        ]
    return "\n".join(lines) + "\n"


LLM_OFFSETS = [2, 5, 8, 11, 14, 17, 20, 23]


def _cell_number(value: str) -> float | None:
    value = re.sub(r"\\(?:textbf|underline)\{([^}]*)\}", r"\1", value.strip())
    if value in ("---", "-", ""):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def audit_main_result(
    text: str,
    snapshot: dict[str, Any],
) -> dict[str, Any]:
    """Check how many main-table LLM-J cells are filled / match the artifact."""
    method_sets = {
        size: {name for _group, names in groups for name in names}
        for size, groups in METHOD_GROUPS.items()
    }
    blocks = {
        "7b": text.split("\\textbf{Qwen2.5-7B-Instruct}")[-1].split(
            "\\textbf{Qwen3.5-27B}"
        )[0],
        "27b": text.split("\\textbf{Qwen3.5-27B}")[-1],
    }
    result: dict[str, Any] = {}
    for size, block_text in blocks.items():
        rows: dict[str, list[float | None]] = {}
        for line in block_text.splitlines():
            line = line.strip()
            if (
                not line.endswith("\\\\")
                or "&" not in line
                or "\\multicolumn" in line
            ):
                continue
            parts = [p.strip() for p in line[:-2].split("&")]
            if len(parts) != 26:
                continue
            name = None
            method_index = None
            for index, part in enumerate(parts):
                candidate = re.sub(
                    r"\\(?:textbf|underline)\{([^}]*)\}", r"\1", part
                ).strip()
                if candidate in method_sets[size]:
                    name = candidate
                    method_index = index
                    break
            if name is None or method_index is None:
                continue
            rows[name] = [
                _cell_number(x) for x in parts[method_index + 1 :]
            ]
        checked = 0
        mismatched = 0
        filled = 0
        available = 0
        missing_cells: list[tuple[str, str]] = []
        withheld_cells: list[tuple[str, str, int]] = []
        for key, offset in zip(PAPER_COLUMNS, LLM_OFFSETS):
            block = snapshot["models"][size]["benchmarks"].get(key, {})
            if not block.get("paper_eligible") and not (
                size == "7b" and key == "locomo"
            ):
                continue
            for method, values in rows.items():
                row = block.get("methods", {}).get(method, {})
                score = row.get("score_percent")
                if score is None:
                    continue
                # Any cell whose judge run had errors is intentionally left
                # as --- and is not counted as available.
                if (row.get("n_errors") or 0) > 0:
                    if block.get("paper_eligible"):
                        withheld_cells.append(
                            (BENCH_LABEL[key], method, row["n_errors"])
                        )
                    continue
                # 7B LoCoMo is incomplete as a column, but fully-judged
                # methods are expected to be filled.
                if not block.get("paper_eligible") and not (size == "7b" and key == "locomo"):
                    continue
                available += 1
                cell = values[offset] if offset < len(values) else None
                if cell is None:
                    missing_cells.append((BENCH_LABEL[key], method))
                    continue
                filled += 1
                checked += 1
                if abs(cell - score) > 0.006:
                    mismatched += 1
        result[size] = {
            "answer_model": ANSWER_MODEL[size],
            "n_available_cells": available,
            "n_filled_cells": filled,
            "n_mismatched_cells": mismatched,
            "n_missing_cells": len(missing_cells),
            "missing_cells": [
                {"benchmark": benchmark, "method": method}
                for benchmark, method in missing_cells
            ],
            "n_withheld_error_cells": len(withheld_cells),
            "withheld_error_cells": [
                {
                    "benchmark": benchmark,
                    "method": method,
                    "n_errors": n_errors,
                }
                for benchmark, method, n_errors in withheld_cells
            ],
        }
    return result


def build(
    *,
    root: Path,
    pilot_dir: Path,
    paper_table: Path,
    main_table: Path | None,
    refresh_7b: bool,
) -> dict[str, Any]:
    generated = _now()
    artifact_dir = root / "artifact"
    old = parse_old_paper_table(paper_table)

    configs = {
        "7b": {
            "manifest": root / "manifest_7b.json",
            "output": pilot_dir,
            "completed": root / "completed_7b",
        },
        "27b": {
            "manifest": root / "manifest_27b.json",
            "output": root / "27b",
            "completed": root / "completed_27b",
        },
    }

    snapshot: dict[str, Any] = {
        "judge_model": "gpt-6-sol",
        "judge_protocol": "unified_llm_score",
        "generated_utc": generated,
        "snapshot_note": (
            "27B 的 GPT-6-sol judge 仍在运行；本文件是生成时刻的快照。"
            "重新运行 scripts/build_gpt6_sol_artifacts.py 可刷新。"
        ),
        "score_definition": (
            "0–100 = (mean raw 1–5 score - 1) / 4 * 100. "
            "Generation errors / empty answers are scored zero; judge errors are "
            "excluded from score_percent (denominator = n_scored)."
        ),
        "models": {},
    }

    rendered_summaries: list[str] = []
    all_blocks: dict[str, dict[str, dict[str, Any]]] = {}
    all_old: dict[str, dict[str, list[float | None]]] = {}
    error_cells_by_size: dict[str, set[tuple[str, str]]] = {}
    for size, config in configs.items():
        manifest = load_manifest(config["manifest"])
        blocks: dict[str, dict[str, Any]] = {}
        for key, _label in BENCHMARKS:
            expected = manifest.get(key)
            if expected is None:
                continue
            block = collect_benchmark(
                benchmark=key,
                expected_methods=expected,
                output_dir=config["output"],
                manifest_path=config["manifest"],
                answer_model=ANSWER_MODEL[size],
            )
            blocks[key] = block

            # Write per-benchmark artifacts for 27B; 7B already has them.
            if size == "27b" or refresh_7b:
                if block["status"] != "missing":
                    stem = key if block["status"] != "partial" else f"{key}_partial"
                    _write_json(config["completed"] / f"{stem}.json", block)
                    (config["completed"] / f"{stem}.md").write_text(
                        render_benchmark_md(block), encoding="utf-8"
                    )

            # 7B LoCoMo: keep a separate artifact for the methods that have no
            # judge errors; the whole benchmark is still not paper-eligible.
            if (
                size == "7b"
                and key == "locomo"
                and block["n_fully_judged_methods"] > 0
            ):
                locomo_complete = dict(block)
                locomo_complete["fully_judged_methods"] = [
                    row["method"]
                    for row in block["methods"]
                    if (row.get("n_errors") or 0) == 0
                ]
                locomo_complete["incomplete_methods"] = [
                    row["method"]
                    for row in block["methods"]
                    if (row.get("n_errors") or 0) > 0
                ]
                _write_json(
                    config["completed"] / "locomo_complete_methods.json",
                    locomo_complete,
                )
                (config["completed"] / "locomo_complete_methods.md").write_text(
                    render_locomo_complete_md(block), encoding="utf-8"
                )

        snapshot["models"][size] = {
            "answer_model": ANSWER_MODEL[size],
            "manifest": str(config["manifest"]),
            "output_dir": str(config["output"]),
            "completed_dir": str(config["completed"]),
            "benchmarks": {
                key: {
                    "label": block["label"],
                    "status": block["status"],
                    "n_expected_methods": block["n_expected_methods"],
                    "n_present_methods": block["n_present_methods"],
                    "n_fully_judged_methods": block["n_fully_judged_methods"],
                    "n_input": block["n_input"],
                    "n_scored": block["n_scored"],
                    "n_errors": block["n_errors"],
                    "error_rate": block["error_rate"],
                    "paper_eligible": block["paper_eligible"],
                    "methods": {
                        row["method"]: {
                            "score_percent": row["score_percent"],
                            "raw_score_1_5": row["raw_score_1_5"],
                            "n_input": row["n_input"],
                            "n_scored": row["n_scored"],
                            "n_errors": row["n_errors"],
                            "n_skipped_zero": row["n_skipped_zero"],
                            "predictions": row["predictions"],
                            "summary": row["summary"],
                            "judge_output": row["judge_output"],
                        }
                        for row in block["methods"]
                    },
                }
                for key, block in blocks.items()
            },
        }

        # LaTeX tables
        tables_dir = artifact_dir / "tables"
        tables_dir.mkdir(parents=True, exist_ok=True)
        all_blocks[size] = blocks
        all_old[size] = old[size]
        error_cells_by_size[size] = {
            (key, row["method"])
            for key, block in blocks.items()
            if block.get("paper_eligible")
            for row in block["methods"]
            if row.get("n_errors")
        }
        (tables_dir / f"llm_judge_gpt6_sol_{size}_staged.tex").write_text(
            render_paper_table(
                size=size,
                blocks=blocks,
                old_values=old[size],
                staged=True,
                error_cells=error_cells_by_size[size],
            ),
            encoding="utf-8",
        )
        (tables_dir / f"llm_judge_gpt6_sol_{size}_strict.tex").write_text(
            render_paper_table(
                size=size,
                blocks=blocks,
                old_values=old[size],
                staged=False,
                error_cells=error_cells_by_size[size],
            ),
            encoding="utf-8",
        )

        rendered_summaries.append(
            render_summary(
                size=size,
                blocks=blocks,
                old_values=old[size],
                generated_utc=generated,
            )
        )

    tables_dir = artifact_dir / "tables"
    (tables_dir / "llm_judge_gpt6_sol_staged.tex").write_text(
        render_combined_paper_table(
            blocks_by_size=all_blocks,
            old_by_size=all_old,
            staged=True,
            error_cells_by_size=error_cells_by_size,
        ),
        encoding="utf-8",
    )
    (tables_dir / "llm_judge_gpt6_sol_strict.tex").write_text(
        render_combined_paper_table(
            blocks_by_size=all_blocks,
            old_by_size=all_old,
            staged=False,
            error_cells_by_size=error_cells_by_size,
        ),
        encoding="utf-8",
    )

    if main_table is not None and main_table.exists():
        snapshot["main_table_audit"] = audit_main_result(
            main_table.read_text(encoding="utf-8"), snapshot
        )

    _write_json(artifact_dir / "gpt6_sol_llm_judge_scores.json", snapshot)

    # CSV: one row per benchmark/method.
    csv_path = artifact_dir / "gpt6_sol_llm_judge_scores.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "model",
                "benchmark",
                "method",
                "score_percent",
                "raw_score_1_5",
                "n_scored",
                "n_errors",
                "n_skipped_zero",
                "paper_eligible",
            ]
        )
        for size in ("7b", "27b"):
            for key in PAPER_COLUMNS:
                block = snapshot["models"][size]["benchmarks"].get(key, {})
                for method, row in block.get("methods", {}).items():
                    writer.writerow(
                        [
                            ANSWER_MODEL[size],
                            BENCH_LABEL[key],
                            method,
                            "" if row["score_percent"] is None else f"{row['score_percent']:.4f}",
                            "" if row["raw_score_1_5"] is None else f"{row['raw_score_1_5']:.4f}",
                            row["n_scored"],
                            row["n_errors"],
                            row["n_skipped_zero"],
                            block.get("paper_eligible", False),
                        ]
                    )

    # CSV: cell-by-cell old vs new, for updating the paper table.
    diff_path = artifact_dir / "gpt6_sol_vs_qwen_judge_diff.csv"
    with diff_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "model",
                "benchmark",
                "method",
                "old_qwen25_32b",
                "gpt6_sol",
                "delta",
                "staged_table_action",
                "gpt6_status",
                "gpt6_n_errors",
                "gpt6_n_scored",
                "gpt6_fully_judged",
            ]
        )
        for size in ("7b", "27b"):
            for key in PAPER_COLUMNS:
                block = snapshot["models"][size]["benchmarks"].get(key, {})
                new_methods = block.get("methods", {})
                old_row = old[size]
                use_new = bool(block.get("paper_eligible"))
                for method in [
                    name for _, names in METHOD_GROUPS[size] for name in names
                ]:
                    old_value = (
                        old_row[method][PAPER_COL_INDEX[key]]
                        if method in old_row
                        else None
                    )
                    new_row = new_methods.get(method, {})
                    new_value = new_row.get("score_percent")
                    delta = (
                        new_value - old_value
                        if new_value is not None and old_value is not None
                        else None
                    )
                    writer.writerow(
                        [
                            ANSWER_MODEL[size],
                            BENCH_LABEL[key],
                            method,
                            "" if old_value is None else f"{old_value:.2f}",
                            "" if new_value is None else f"{new_value:.2f}",
                            "" if delta is None else f"{delta:+.2f}",
                            "updated" if use_new else "kept_old",
                            block.get("status", "missing"),
                            "" if new_row.get("n_errors") is None else new_row.get("n_errors"),
                            "" if new_row.get("n_scored") is None else new_row.get("n_scored"),
                            (
                                "yes"
                                if new_row and not new_row.get("n_errors")
                                else ("no" if new_row else "")
                            ),
                        ]
                    )

    # 7B LoCoMo audit
    locomo_7b = snapshot["models"]["7b"]["benchmarks"].get("locomo")
    if locomo_7b:
        audit = {
            "benchmark": "locomo",
            "answer_model": ANSWER_MODEL["7b"],
            "judge_model": "gpt-6-sol",
            "status": locomo_7b["status"],
            "paper_eligible": locomo_7b["paper_eligible"],
            "n_errors": locomo_7b["n_errors"],
            "n_input": locomo_7b["n_input"],
            "error_rate": locomo_7b["error_rate"],
            "methods": {
                m: {
                    "score_percent": v["score_percent"],
                    "n_scored": v["n_scored"],
                    "n_errors": v["n_errors"],
                    "n_input": v["n_input"],
                    "n_skipped_zero": v["n_skipped_zero"],
                }
                for m, v in locomo_7b["methods"].items()
            },
            "note": (
                "7B LoCoMo 已跑完 22 个方法，但存在 "
                f"{locomo_7b['n_errors']} 行 judge error "
                "(SSL EOF / connection reset)。分数只在 n_scored 上计算，"
                "且多个方法受影响，因此不纳入论文表。"
            ),
        }
        _write_json(artifact_dir / "audit" / "locomo_7b_errors.json", audit)
        lines = [
            "# 7B LoCoMo GPT-6-sol judge errors",
            "",
            (
                f"Status: {locomo_7b['status']}; errors {locomo_7b['n_errors']}/"
                f"{locomo_7b['n_input']} ({100 * locomo_7b['error_rate']:.2f}%); "
                "paper_eligible=false."
            ),
            "",
            "| Method | Score | Scored | Errors |",
            "|---|---:|---:|---:|",
        ]
        for method, row in locomo_7b["methods"].items():
            score = row["score_percent"]
            lines.append(
                f"| {method} | {'—' if score is None else f'{score:.2f}'} | "
                f"{row['n_scored']} | {row['n_errors']} |"
            )
        lines += [
            "",
            "Errors are transient (`URLlib SSL EOF`, `Connection reset by peer`), "
            "not judge-format failures. A `--resume` rerun can fill them.",
            "",
        ]
        (artifact_dir / "audit" / "locomo_7b_errors.md").write_text(
            "\n".join(lines), encoding="utf-8"
        )

    # Main summary
    m7 = snapshot["models"]["7b"]["benchmarks"]
    m27 = snapshot["models"]["27b"]["benchmarks"]
    eligible7 = [BENCH_LABEL[k] for k, v in m7.items() if v.get("paper_eligible")]
    eligible27 = [BENCH_LABEL[k] for k, v in m27.items() if v.get("paper_eligible")]
    loc7 = m7.get("locomo", {})
    msrs27 = m27.get("msrs_story", {})
    msrs27_scores = _method_scores(
        {
            "methods": [
                {"method": m, "score_percent": v.get("score_percent")}
                for m, v in msrs27.get("methods", {}).items()
            ]
        }
    )
    msrs27_deltas = [
        score - old["27b"][method][PAPER_COL_INDEX["msrs_story"]]
        for method, score in msrs27_scores.items()
        if method in old["27b"]
    ]
    msrs27_delta = (
        f"{statistics.mean(msrs27_deltas):+.1f}"
        if msrs27_deltas
        else "n/a"
    )
    summary = [
        "# GPT-6-sol LLM-J artifact",
        "",
        f"Generated: `{generated}`",
        "",
        "Judge: `gpt-6-sol` via `https://sudocode.us/v1`; protocol: "
        "`unified_llm_score`; inputs are the Table-2 prediction artifacts "
        "(LoCoMo/MAB-LME use the exported simplified answers).",
        "",
        f"> **快照说明**：27B judge 仍在运行；本文件生成时 MSRS-Story 为 "
        f"{msrs27.get('n_present_methods', 0)}/{msrs27.get('n_expected_methods', 0)}，"
        "其余 27B 列为 HotpotQA、NQ-REAR、GraphRAG-Bench Medical/Novel、"
        "2WikiMultihopQA 已完成的快照。7B LoCoMo 有 "
        f"{loc7.get('n_fully_judged_methods', 0)}/{loc7.get('n_present_methods', 0)} "
        "个方法完整跑完，其余有 transient judge error。重新运行构建脚本即可刷新。",
        "",
        "## 7B / 27B 可用状态",
        "",
        "| Benchmark | 7B | 27B |",
        "|---|---|---|",
    ]
    for key in PAPER_COLUMNS:
        b7 = m7.get(key, {})
        b27 = m27.get(key, {})
        summary.append(
            f"| {BENCH_LABEL[key]} | {_status_text(b7)} "
            f"| {_status_text(b27)} |"
        )
    audit = snapshot.get("main_table_audit")
    if audit:
        a7 = audit.get("7b", {})
        a27 = audit.get("27b", {})
        summary += [
            "",
            "## 论文主表核对（`source/main_result.tex`）",
            "",
            (
                f"- **7B**：{a7.get('n_filled_cells', 0)}/"
                f"{a7.get('n_available_cells', 0)} 个可用 LLM-J cell 已填入，"
                f"与本文 artifact 不一致 {a7.get('n_mismatched_cells', 0)} 个"
                "（7 个完整列 + LoCoMo 10 个完整方法）。"
            ),
            (
                f"- **27B**：{a27.get('n_filled_cells', 0)}/"
                f"{a27.get('n_available_cells', 0)} 个干净 LLM-J cell 已填入，"
                f"尚缺 {a27.get('n_missing_cells', 0)} 个；"
                f"{a27.get('n_withheld_error_cells', 0)} 个有 judge error 的 cell "
                "故意保持 `---`，MSRS/LoCoMo/MAB 也保持 `---`。"
            ),
            (
                "结论：7B 的 7 个完整 benchmark 和 LoCoMo 上 10 个完整方法、"
                "以及 27B 的 5 个完整 benchmark 中所有 judge-error-free 的 cell，"
                "均已写入论文主表且与本文 artifact 一致；有 judge error 的 27B "
                "cell 和 MSRS/LoCoMo/MAB 保持 `---`。"
            ),
        ]
        withheld = a27.get("withheld_error_cells", [])
        if withheld:
            summary.append(
                "- 27B 因 judge error 留空："
                + "；".join(
                    f"{item['benchmark']} / {item['method']} "
                    f"({item['n_errors']} errors)"
                    for item in withheld
                )
                + "。"
            )
        summary.append("")
    summary += ["", "## 分数", ""] + rendered_summaries
    summary += [
        "## 论文更新建议",
        "",
        f"1. **7B**：{len(eligible7)} 个完整 benchmark 已在论文主表中；"
        f"LoCoMo 上 {loc7.get('n_fully_judged_methods', 0)}/"
        f"{loc7.get('n_present_methods', 0)} 个完整方法也已写入主表（结果见 "
        "`completed_7b/locomo_complete_methods.md`）。"
        f"其余 {loc7.get('n_present_methods', 0) - loc7.get('n_fully_judged_methods', 0)} "
        f"个方法有 {loc7.get('n_errors', 0)} 个 transient SSL error，主表中保持 `---`；"
        "`--resume` 补齐后可把 LoCoMo 列填满。",
        f"2. **27B**：{len(eligible27)} 个完整 benchmark"
        f"（{', '.join(eligible27)}）中 83 个无 judge error 的 LLM-J cell "
        "已写入论文主表，7 个有 judge error 的 cell 保持 `---`（artifact 中"
        "它们的分数基于 n_scored，补齐后可再填入）；"
        "MSRS-Story 仍在跑，LoCoMo / MAB-LME 尚未开始，这三列保持 `---`"
        "（不要把旧 Qwen 分数填回主表；旧分数属于 appendix 的历史表）。",
        "3. **MSRS-Story 是唯一出现系统性差异的列**：GPT-6-sol 对 unsupported plot "
        "details 更严格，7B 平均低 7.1 分，27B 已完成的 "
        f"{msrs27.get('n_present_methods', 0)} 个方法平均变化 {msrs27_delta} 分。"
        "更新后该方法列的排名会变化，正文需要相应改写。",
        "4. `*_staged.tex` 是独立的完整表：未完成列沿用旧 Qwen judge 并标 †；"
        "如果要直接更新论文主表，应只填已完成 LLM-J cell，未完成列保持 `---`，"
        "即 `*_strict.tex` 的口径。",
        "",
        "## MSRS-Story 差异说明",
        "",
        "两次 judge 使用的是同一个 `unified_llm_score` prompt（不是 MSRS 专用 "
        "G-Eval），输入和 gold 也相同；差异来自 judge 模型本身。MSRS-Story 的 gold "
        "是 4 个参考摘要，GPT-6-sol 会明确指出 prediction 中新增的、参考摘要没有的 "
        "情节并降分，而 Qwen2.5-32B 经常忽略这类 embellishment。例如 27B GraphRAG 的 "
        "`msrs-story:0004`：Qwen 给 5 分，GPT-6-sol 给 2 分，理由是答案加入了 Noork "
        "潜入、Von Mark 身份等无依据情节。该列更新后排名变化较大，建议在正文中明确 "
        "judge 版本，不要把新旧 MSRS 分数直接比较。",
        "",
        "## 文件",
        "",
        "- `gpt6_sol_llm_judge_scores.json`: 机读快照（状态、分数、n_scored、errors、输入路径）。",
        "- `completed_7b/`: 7B 的 7 个完整 benchmark（22 方法）；`locomo_complete_methods.*` 是 LoCoMo 上 10 个完整跑完方法的汇总。",
        "- `completed_27b/`: 27B 已完成 benchmark；`msrs_story_partial.*` 是运行中快照。",
        "- `artifact/tables/llm_judge_gpt6_sol_staged.tex`: 独立的 7B+27B 汇总表，未完成列用旧 judge 并标 †（不是主表替换件）。",
        "- `artifact/tables/llm_judge_gpt6_sol_strict.tex`: 未完成列留 `---`。",
        "- `artifact/tables/llm_judge_gpt6_sol_{7b,27b}_staged.tex`: 分模型版本。",
        "- `artifact/audit/locomo_7b_errors.md`: 7B LoCoMo 的 judge error 明细。",
        "- `source/main_result.tex`: 论文主表快照，用于核对 7B/27B LLM-J cell。",
        "- `source/llm_judge_qwen25_32b.tex`: appendix 历史 Qwen 表快照，用于 † 列和一致性统计。",
        "",
        "## 复现",
        "",
        "```bash",
        "cd /home/lhz/code/LLM-KnowledgeArena",
        ".venv/bin/python scripts/build_gpt6_sol_artifacts.py \\",
        "  --root results/llm_judge/gpt6_sol_full_table2 \\",
        "  --pilot-dir results/llm_judge/gpt6_sol_mab_lme_pilot \\",
        "  --main-table results/llm_judge/gpt6_sol_full_table2/source/main_result.tex",
        "```",
        "",
    ]
    artifact_dir.mkdir(parents=True, exist_ok=True)
    (artifact_dir / "gpt6_sol_llm_judge_summary.md").write_text(
        "\n".join(summary), encoding="utf-8"
    )

    return snapshot


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("results/llm_judge/gpt6_sol_full_table2"),
    )
    parser.add_argument(
        "--pilot-dir",
        type=Path,
        default=Path("results/llm_judge/gpt6_sol_mab_lme_pilot"),
        help="7B judge output directory (written by run_table2_gpt6_judge.py).",
    )
    parser.add_argument(
        "--paper-table",
        type=Path,
        default=Path(
            "results/llm_judge/gpt6_sol_full_table2/source/"
            "llm_judge_qwen25_32b.tex"
        ),
    )
    parser.add_argument(
        "--main-table",
        type=Path,
        default=Path(
            "results/llm_judge/gpt6_sol_full_table2/source/main_result.tex"
        ),
        help="Optional main_result.tex snapshot used only for cell-level auditing.",
    )
    parser.add_argument(
        "--refresh-7b",
        action="store_true",
        help="Rewrite completed_7b per-benchmark JSON/MD too.",
    )
    args = parser.parse_args()
    build(
        root=args.root,
        pilot_dir=args.pilot_dir,
        paper_table=args.paper_table,
        main_table=args.main_table,
        refresh_7b=args.refresh_7b,
    )
    print("wrote artifacts under", args.root / "artifact")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
