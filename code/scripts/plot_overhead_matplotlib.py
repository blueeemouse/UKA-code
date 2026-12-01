#!/usr/bin/env python3
"""Create paper-ready PDF/PNG overhead bar charts from MEMORY_SUMMARY.md.

The chart has one log-scale panel for total answer-stage input tokens and one
linear panel for answer-stage average latency in milliseconds.  The parser
keeps every method row in the selected result tables, including rows whose
input-token total is unavailable (shown as N/A rather than silently dropped).
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
from collections import OrderedDict
from pathlib import Path

# The default home config directory is read-only in the shared environment.
# Keep matplotlib's font/cache files in a disposable writable location so the
# script is quiet and reusable across projects.
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Patch


COLORS = {
    "RAG": "#4C78A8",
    "Agentic": "#F58518",
    "Memory": "#54A24B",
}


def family(method: str) -> str:
    if method in {"IRCoT", "RAT", "ReAct"}:
        return "Agentic"
    if method in {"Naive RAG", "Rerank RAG", "SubQuery RAG", "Adaptive RAG", "GraphRAG (MS)", "RAPTOR"}:
        return "RAG"
    return "Memory"


def split_row(line: str) -> list[str]:
    return [part.strip() for part in line.strip().strip("|").split("|")]


def number(value: str) -> float | None:
    if not value or value.strip() in {"—", "-", "N/A"}:
        return None
    match = re.search(r"[0-9][0-9,]*(?:\.[0-9]+)?", value)
    return float(match.group(0).replace(",", "")) if match else None


def metric_value(value: str) -> float | None:
    parsed = number(value)
    if parsed is None:
        return None
    return parsed / 100.0 if "%" in value else parsed


def clean_heading(text: str) -> str:
    return re.sub(r"（.*?）|\(.*?\)", "", text).strip()


def model_from_heading(text: str, default: str = "7B") -> str:
    match = re.search(r"\b(7B|14B|70B)\b", text)
    return match.group(1) if match else default


def parse_summary(path: Path, include_70b: bool = True) -> list[dict[str, object]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    section = ""
    heading = ""
    rows: list[dict[str, object]] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith("### "):
            section = clean_heading(line[4:])
            heading = ""
        elif line.startswith("#### "):
            heading = clean_heading(line[5:])
        if not line.startswith("| Method |"):
            index += 1
            continue

        header = split_row(line)
        lower = [item.lower() for item in header]
        cost_key = next((key for key in ("prompt tokens", "prompt tok total") if key in lower), None)
        latency_key = next((key for key in ("avg latency", "latency") if key in lower), None)
        em_key = next((key for key in ("em", "simplified em") if key in lower), None)
        f1_key = next((key for key in ("f1", "simplified f1") if key in lower), None)
        if cost_key is None or latency_key is None:
            index += 1
            continue
        cost_col = lower.index(cost_key)
        latency_col = lower.index(latency_key)
        dataset_col = lower.index("dataset") if "dataset" in lower else None
        is_70b = section.startswith("70B simplified")
        if is_70b and not include_70b:
            index += 1
            continue
        index += 2
        while index < len(lines) and lines[index].startswith("|"):
            values = split_row(lines[index])
            if len(values) <= max(cost_col, latency_col):
                index += 1
                continue
            method = values[0]
            cost = number(values[cost_col])
            latency = number(values[latency_col])
            if latency is None:
                index += 1
                continue
            if dataset_col is not None:
                dataset = values[dataset_col]
                if "+" in dataset:
                    benchmark = "GraphRAG-Bench Combined"
                else:
                    benchmark = dataset.replace("GraphRAG-Bench ", "GraphRAG-")
                model = "7B"
            elif section == "QA":
                benchmark = heading
                model = "7B"
            elif section.startswith("MultiHop"):
                benchmark = "MultiHop-RAG"
                model = "7B"
            elif section.startswith("LOCOMO") or section.startswith("MAB LME"):
                benchmark = "LOCOMO" if section.startswith("LOCOMO") else "MAB-LME"
                model = model_from_heading(heading or section)
            elif is_70b and heading.startswith("LOCOMO"):
                benchmark, model = "LOCOMO", "70B"
            elif is_70b and heading.startswith("MAB-LME"):
                benchmark, model = "MAB-LME", "70B"
            else:
                index += 1
                continue
            rows.append({
                "benchmark": benchmark,
                "model": model,
                "method": method,
                "input_tokens_total": int(cost) if cost is not None else None,
                "avg_latency_ms": latency,
                "em": metric_value(values[lower.index(em_key)]) if em_key else None,
                "f1": metric_value(values[lower.index(f1_key)]) if f1_key else None,
                "source_heading": heading or section,
            })
            index += 1
    return rows


def safe_name(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def token_label(value: float | None) -> str:
    return "N/A" if value is None else f"{int(value):,}"


def draw_panel(ax, rows: list[dict[str, object]], metric: str) -> None:
    methods = [str(row["method"]) for row in rows]
    values = [row[metric] for row in rows]
    colors = [COLORS[family(method)] for method in methods]
    x = list(range(len(methods)))
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=55, ha="right", rotation_mode="anchor", fontsize=8)
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    if metric == "input_tokens_total":
        numeric = [float(value) for value in values if value is not None and value > 0]
        low = 10 ** int(math.floor(math.log10(min(numeric))))
        high = 10 ** int(math.ceil(math.log10(max(numeric))))
        ax.set_yscale("log")
        ax.set_ylim(low, high * 1.25)
        ax.set_ylabel("Total input tokens (answer stage)")
        bars = []
        for position, (value, color) in enumerate(zip(values, colors)):
            if value is None:
                continue
            bars.extend(ax.bar(position, value, color=color, edgecolor="#333333", linewidth=0.45, zorder=3))
        for position, value in enumerate(values):
            if value is None:
                ax.text(position, low * 1.12, "N/A", ha="center", va="bottom", fontsize=8, color="#666666", rotation=90)
            else:
                ax.text(position, float(value) * 1.12, token_label(value), ha="center", va="bottom", fontsize=7, rotation=90)
        ax.set_title("Total input tokens (log scale)", fontsize=12, pad=10)
    else:
        numeric = [float(value) for value in values if value is not None]
        upper = max(100, math.ceil(max(numeric) / 500) * 500)
        ax.set_ylim(0, upper * 1.14)
        ax.set_ylabel("Average answer latency (ms)")
        ax.bar(x, values, color=colors, edgecolor="#333333", linewidth=0.45, zorder=3)
        for position, value in enumerate(values):
            ax.text(position, float(value) + upper * 0.015, f"{float(value):,.0f}", ha="center", va="bottom", fontsize=7, rotation=90)
        ax.set_title("Average answer latency (ms)", fontsize=12, pad=10)


def draw_figure(rows: list[dict[str, object]], benchmark: str, model: str):
    figure, axes = plt.subplots(1, 2, figsize=(18, 7.2), constrained_layout=False)
    figure.subplots_adjust(left=0.055, right=0.985, top=0.84, bottom=0.28, wspace=0.20)
    figure.suptitle(f"{benchmark} — answer-stage overhead ({model})", fontsize=16, fontweight="bold", y=0.965)
    figure.text(0.5, 0.932, "Cost is total input tokens; latency is answer-stage average latency", ha="center", fontsize=10, color="#555555")
    draw_panel(axes[0], rows, "input_tokens_total")
    draw_panel(axes[1], rows, "avg_latency_ms")
    handles = [Patch(facecolor=color, edgecolor="#333333", label=label) for label, color in COLORS.items()]
    figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.895), ncol=3, frameon=False)
    figure.text(0.5, 0.025, "Only answer-stage input tokens are counted; ingestion/extraction tokens are not included in the source tables.", ha="center", fontsize=8.5, color="#555555")
    return figure


def write_csv(rows: list[dict[str, object]], path: Path) -> None:
    fields = ["benchmark", "model", "method", "em", "f1", "input_tokens_total", "avg_latency_ms", "source_heading"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row[field] for field in fields} for row in rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=Path("/raid5/zhiyangli/LLM-KnowledgeArena-Results/MEMORY_SUMMARY.md"))
    parser.add_argument("--output-dir", type=Path, default=Path("/raid5/zhiyangli/LLM-KnowledgeArena-Results/figures/for_paper/overhead_matplotlib"))
    parser.add_argument("--exclude-70b", action="store_true", help="Only plot the current 7B/14B main tables")
    args = parser.parse_args()

    rows = parse_summary(args.summary, include_70b=not args.exclude_70b)
    if not rows:
        raise SystemExit("No result-table rows with latency and input-token columns found")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(rows, args.output_dir / "answer_stage_overhead_data.csv")

    grouped: OrderedDict[tuple[str, str], list[dict[str, object]]] = OrderedDict()
    for row in rows:
        grouped.setdefault((str(row["benchmark"]), str(row["model"])), []).append(row)

    figures = []
    for (benchmark, model), group in grouped.items():
        figure = draw_figure(group, benchmark, model)
        stem = f"{safe_name(benchmark)}_{safe_name(model)}_overhead"
        figure.savefig(args.output_dir / f"{stem}.pdf", bbox_inches="tight")
        figure.savefig(args.output_dir / f"{stem}.png", dpi=240, bbox_inches="tight")
        figures.append(figure)

    with PdfPages(args.output_dir / "answer_stage_overhead_all.pdf") as pdf:
        for figure in figures:
            pdf.savefig(figure, bbox_inches="tight")
    for figure in figures:
        plt.close(figure)

    (args.output_dir / "README.md").write_text(
        "# Matplotlib answer-stage overhead figures\n\n"
        "Each page/figure contains two panels: total answer-stage input tokens on a base-10 logarithmic y-axis, and average answer latency in milliseconds on a linear y-axis.\n\n"
        "All method rows present in the parsed result tables are retained. Rows with unavailable input-token totals are shown as `N/A` and are not silently removed. The default output includes the current 7B/14B main tables and the separately reported 70B simplified tables. Use `--exclude-70b` for only the current main tables.\n\n"
        "Completion tokens, total wall-clock time, and ingestion/extraction tokens are excluded.\n\n"
        "`answer_stage_overhead_all.pdf` is the multi-page paper-ready PDF; matching single-page PDFs and PNG previews are also provided.\n",
        encoding="utf-8",
    )
    print(f"parsed {len(rows)} rows across {len(grouped)} panels")
    print(f"wrote PDF, PNG, CSV, and README to {args.output_dir}")


if __name__ == "__main__":
    main()
