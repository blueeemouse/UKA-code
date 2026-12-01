#!/usr/bin/env python3
"""Make compact 7B paper figures for cost, latency, and EM/F1."""

from __future__ import annotations

import argparse
import os
from collections import OrderedDict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

from plot_overhead_matplotlib import COLORS, family, parse_summary, safe_name, write_csv


def draw_panel(ax, rows, metric):
    methods = [str(row["method"]) for row in rows]
    x = list(range(len(methods)))
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=55, ha="right", rotation_mode="anchor", fontsize=8)
    ax.set_xlabel("Method", labelpad=8)
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    if metric == "input_tokens_total":
        import math

        values = [row[metric] for row in rows]
        numeric = [float(value) for value in values if value is not None and value > 0]
        low = 10 ** int(math.floor(math.log10(min(numeric))))
        high = 10 ** int(math.ceil(math.log10(max(numeric))))
        ax.set_yscale("log")
        ax.set_ylim(low, high * 1.25)
        ax.set_ylabel("Input tokens (total; log scale)")
        for position, (value, method) in enumerate(zip(values, methods)):
            if value is None:
                ax.text(position, low * 1.12, "N/A", ha="center", va="bottom", fontsize=8, color="#666666", rotation=90)
                continue
            ax.bar(position, value, color=COLORS[family(method)], edgecolor="#333333", linewidth=0.45, zorder=3)
            ax.text(position, float(value) * 1.12, f"{int(value):,}", ha="center", va="bottom", fontsize=7, rotation=90)
    elif metric == "avg_latency_ms":
        import math

        values = [float(row[metric]) for row in rows]
        upper = max(100, math.ceil(max(values) / 500) * 500)
        ax.set_ylim(0, upper * 1.14)
        ax.set_ylabel("Answer latency (ms)")
        ax.bar(x, values, color=[COLORS[family(method)] for method in methods], edgecolor="#333333", linewidth=0.45, zorder=3)
        for position, value in enumerate(values):
            ax.text(position, value + upper * 0.015, f"{value:,.0f}", ha="center", va="bottom", fontsize=7, rotation=90)
    else:
        em = [row["em"] for row in rows]
        f1 = [row["f1"] for row in rows]
        width = 0.36
        ax.bar([position - width / 2 for position in x], em, width, color="#B7CDE3", edgecolor="#333333", linewidth=0.45, label="EM", zorder=3)
        ax.bar([position + width / 2 for position in x], f1, width, color="#235789", edgecolor="#333333", linewidth=0.45, label="F1", zorder=3)
        ax.set_ylim(0, 1.0)
        ax.set_ylabel("Performance")
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.legend(loc="upper left", frameon=False, fontsize=9)


def draw_figure(rows, benchmark):
    figure, axes = plt.subplots(1, 3, figsize=(19, 6.7))
    figure.subplots_adjust(left=0.045, right=0.99, top=0.88, bottom=0.31, wspace=0.25)
    draw_panel(axes[0], rows, "input_tokens_total")
    draw_panel(axes[1], rows, "avg_latency_ms")
    draw_panel(axes[2], rows, "performance")
    handles = [Patch(facecolor=color, edgecolor="#333333", label=label) for label, color in COLORS.items()]
    figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=3, frameon=False, fontsize=9)
    figure.text(0.5, 0.02, "Answer-stage input tokens only; ingestion/extraction tokens are not included.", ha="center", fontsize=8, color="#666666")
    return figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=Path("/raid5/zhiyangli/LLM-KnowledgeArena-Results/MEMORY_SUMMARY.md"))
    parser.add_argument("--output-dir", type=Path, default=Path("/raid5/zhiyangli/LLM-KnowledgeArena-Results/figures/for_paper/overhead_matplotlib_7b"))
    args = parser.parse_args()

    rows = [row for row in parse_summary(args.summary, include_70b=False) if row["model"] == "7B"]
    if not rows:
        raise SystemExit("No 7B rows found")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(rows, args.output_dir / "answer_stage_overhead_performance_7b_data.csv")
    grouped: OrderedDict[str, list] = OrderedDict()
    for row in rows:
        grouped.setdefault(str(row["benchmark"]), []).append(row)

    figures = []
    for benchmark, group in grouped.items():
        figure = draw_figure(group, benchmark)
        stem = f"{safe_name(benchmark)}_7b_overhead_performance"
        figure.savefig(args.output_dir / f"{stem}.pdf", bbox_inches="tight")
        figure.savefig(args.output_dir / f"{stem}.png", dpi=240, bbox_inches="tight")
        figures.append(figure)
    with PdfPages(args.output_dir / "answer_stage_overhead_performance_7b_all.pdf") as pdf:
        for figure in figures:
            pdf.savefig(figure, bbox_inches="tight")
    for figure in figures:
        plt.close(figure)
    (args.output_dir / "README.md").write_text(
        "# Compact 7B overhead/performance figures\n\n"
        "The figures contain only axis labels and legends: total answer-stage input tokens (log scale), answer-stage latency in milliseconds, and EM/F1 performance. All methods in the 7B current main tables are retained, including RAG methods.\n",
        encoding="utf-8",
    )
    print(f"parsed {len(rows)} rows across {len(grouped)} 7B panels")
    print(f"wrote PDF, PNG, CSV, and README to {args.output_dir}")


if __name__ == "__main__":
    main()
