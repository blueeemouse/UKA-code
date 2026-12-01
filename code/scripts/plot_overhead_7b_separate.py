#!/usr/bin/env python3
"""Plot compact, separate 7B input-token and latency figures.

RAG QA rows come from the results directory's SUMMARY.md. Memory and
memory-benchmark rows come from MEMORY_SUMMARY.md. Both files are read only.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
from collections import OrderedDict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Patch


plt.rcParams.update({
    "font.size": 20,
    "axes.labelsize": 24,
    "xtick.labelsize": 22,
    "ytick.labelsize": 21,
    "legend.fontsize": 20,
})


FAMILY_COLORS = {
    "Classic RAG": "#4C78A8",
    "Advanced RAG": "#72B7B2",
    "Agentic RAG": "#F58518",
    "Memory RAG": "#54A24B",
}
EXCLUDED_METHODS = {"GraphMemorySubQuery", "RerankIRCoT"}
LATENCY_CUTOFF_MS = 2000
METHOD_ORDER = [
    "Naive RAG",
    "Rerank RAG",
    "SubQuery RAG",
    "Adaptive-RAG",
    "RAPTOR",
    "GraphRAG",
    "ReAct",
    "IRCoT",
    "RAT",
    "Zep",
    "A-Mem",
    "MemGPT",
    "Mem0",
    "Mem0_g",
    "MemoChat",
    "MemoryBank",
    "MemoryOS",
    "Letta",
]


def method_family(method: str) -> str:
    if method == "Naive RAG":
        return "Classic RAG"
    if method in {"Rerank RAG", "SubQuery RAG", "Adaptive-RAG", "GraphRAG", "GraphRAG Hybrid", "RAPTOR"}:
        return "Advanced RAG"
    if method in {"IRCoT", "RAT", "ReAct", "RerankIRCoT"}:
        return "Agentic RAG"
    return "Memory RAG"


def split_row(line: str) -> list[str]:
    return [part.strip() for part in line.strip().strip("|").split("|")]


def number(value: str) -> float | None:
    if not value or value.strip() in {"—", "-", "N/A"}:
        return None
    match = re.search(r"[0-9][0-9,]*(?:\.[0-9]+)?", value)
    return float(match.group(0).replace(",", "")) if match else None


def metric(value: str) -> float | None:
    parsed = number(value)
    return parsed / 100.0 if parsed is not None and "%" in value else parsed


def canonical_method(method: str) -> str:
    method = method.strip().strip("*").strip()
    return {
        "Adaptive RAG": "Adaptive-RAG",
        "Adaptive-RAG": "Adaptive-RAG",
        "IRCOT": "IRCoT",
        "IRCoT": "IRCoT",
        "GraphRAG (MS)": "GraphRAG",
        "GraphRAG Hybrid": "GraphRAG",
        "mem0": "Mem0",
        "mem0_g": "Mem0_g",
        "Mem0": "Mem0",
        "Mem0-G": "Mem0_g",
        "A-MEM": "A-Mem",
        "A-Mem": "A-Mem",
        "memgpt_letta": "MemGPT",
        "MemGPT": "MemGPT",
        "memorybank": "MemoryBank",
        "zep": "Zep",
    }.get(method, method)


def canonical_benchmark(dataset: str) -> str:
    return {
        "GraphRAG-Bench Medical": "GraphRAG-Medical",
        "GraphRAG-Bench Novel": "GraphRAG-Novel",
        "GraphRAG-Bench Medical + Novel": "GraphRAG-Combined",
        "MultiHopRAG": "MultiHop-RAG",
    }.get(dataset, dataset)


def parse_rag_summary(path: Path) -> list[dict[str, object]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    rows: list[dict[str, object]] = []
    in_7b_table = False
    current_model = None
    benchmark_hint = None
    allowed = {
        "HotpotQA", "TriviaQA", "GraphRAG-Bench Medical", "GraphRAG-Bench Novel",
        "FRAMES localwiki", "2WikiMultihopQA-dev", "MultiHopRAG",
    }
    for index, line in enumerate(lines):
        if line.startswith("### 2.1 ") or (line.startswith("## ") and ("7B" in line or "MultiHopRAG" in line)):
            current_model = "7B"
            benchmark_hint = "MultiHop-RAG" if "MultiHopRAG" in line else None
        elif line.startswith("### 2.2 ") or (line.startswith("## ") and "14B" in line):
            current_model = "14B"
            benchmark_hint = None
        if line.startswith("| Method |") and "Prompt Tokens" in line and "Avg Latency" in line:
            header = split_row(line)
            lower = [item.lower() for item in header]
            cost_col = lower.index("prompt tokens")
            latency_col = lower.index("avg latency")
            em_col, f1_col = lower.index("em"), lower.index("f1")
            n_col = lower.index("n") if "n" in lower else None
            dataset_col = lower.index("dataset") if "dataset" in lower else None
            in_7b_table = current_model == "7B"
            continue
        if not in_7b_table:
            continue
        if not line.startswith("|"):
            in_7b_table = False
            continue
        values = split_row(line)
        if len(values) <= max(cost_col, latency_col, f1_col):
            continue
        cost, latency = number(values[cost_col]), number(values[latency_col])
        if latency is None:
            continue
        dataset = values[dataset_col] if dataset_col is not None else benchmark_hint
        if dataset is None:
            continue
        rows.append({
            "benchmark": canonical_benchmark(dataset),
            "model": "7B",
            "method": canonical_method(values[0]),
            "sample_count": int(number(values[n_col])) if n_col is not None and number(values[n_col]) is not None else 1,
            "em": metric(values[em_col]),
            "f1": metric(values[f1_col]),
            "input_tokens_total": int(cost) if cost is not None else None,
            "avg_latency_ms": latency,
            "source": "SUMMARY.md",
        })
    deduped: OrderedDict[tuple[str, str], dict[str, object]] = OrderedDict()
    for row in rows:
        if row["benchmark"] in {canonical_benchmark(item) for item in allowed}:
            deduped.setdefault((str(row["benchmark"]), str(row["method"])), row)
    return list(deduped.values())


def parse_memory_summary(path: Path) -> list[dict[str, object]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    rows: list[dict[str, object]] = []
    section = ""
    heading = ""
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith("### "):
            section = re.sub(r"（.*?）|\(.*?\)", "", line[4:]).strip()
            heading = ""
        elif line.startswith("#### "):
            heading = re.sub(r"（.*?）|\(.*?\)", "", line[5:]).strip()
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
        cost_col, latency_col = lower.index(cost_key), lower.index(latency_key)
        n_col = lower.index("n") if "n" in lower else None
        dataset_col = lower.index("dataset") if "dataset" in lower else None
        is_70b = section.startswith("70B simplified")
        index += 2
        while index < len(lines) and lines[index].startswith("|"):
            values = split_row(lines[index])
            if len(values) <= max(cost_col, latency_col):
                index += 1
                continue
            cost, latency = number(values[cost_col]), number(values[latency_col])
            if latency is None:
                index += 1
                continue
            if dataset_col is not None:
                benchmark = canonical_benchmark(values[dataset_col])
                model = "7B"
            elif section == "QA":
                benchmark, model = heading, "7B"
            elif section.startswith("MultiHop"):
                benchmark, model = "MultiHop-RAG", "7B"
            elif section.startswith("LOCOMO"):
                benchmark, model = "LOCOMO", "7B" if heading != "14B" else "14B"
            elif section.startswith("MAB LME"):
                benchmark, model = "MAB-LME", "7B" if heading != "14B" else "14B"
            else:
                index += 1
                continue
            if is_70b or model != "7B":
                index += 1
                continue
            rows.append({
                "benchmark": benchmark,
                "model": model,
                "method": canonical_method(values[0]),
                "sample_count": int(number(values[n_col])) if n_col is not None and number(values[n_col]) is not None else 1,
                "em": metric(values[lower.index(em_key)]) if em_key else None,
                "f1": metric(values[lower.index(f1_key)]) if f1_key else None,
                "input_tokens_total": int(cost) if cost is not None else None,
                "avg_latency_ms": latency,
                "source": "MEMORY_SUMMARY.md",
            })
            index += 1
    return rows


def safe_name(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def plot_metric(ax, rows: list[dict[str, object]], metric_name: str) -> None:
    methods = [str(row["method"]) for row in rows]
    x = list(range(len(rows)))
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=55, ha="right", rotation_mode="anchor", fontsize=22)
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    colors = [FAMILY_COLORS[method_family(method)] for method in methods]

    if metric_name == "input_tokens_total":
        values = [row[metric_name] for row in rows]
        numeric = [float(value) for value in values if value is not None and value > 0]
        low = 10 ** int(math.floor(math.log10(min(numeric))))
        high = 10 ** int(math.ceil(math.log10(max(numeric))))
        ax.set_yscale("log")
        ax.set_ylim(low, high * 1.25)
        ax.set_ylabel("Input tokens (total)")
        for position, (value, color) in enumerate(zip(values, colors)):
            if value is None:
                continue
            ax.bar(position, value, color=color, edgecolor="#333", linewidth=0.45, zorder=3)
    else:
        values = [float(row[metric_name]) for row in rows]
        upper = LATENCY_CUTOFF_MS * 1.18
        ax.set_ylim(0, upper)
        ax.set_ylabel("Latency (ms)")
        clipped_values = [min(value, LATENCY_CUTOFF_MS) for value in values]
        ax.bar(x, clipped_values, color=colors, edgecolor="#333", linewidth=0.45, zorder=3)
        for position, value in enumerate(values):
            if value <= LATENCY_CUTOFF_MS:
                continue
            # Two short diagonal strokes make the truncation explicit at the bar top.
            for offset in (-0.055, 0.055):
                x_coords = [position + offset - 0.04, position + offset + 0.04]
                y_coords = [LATENCY_CUTOFF_MS * 0.985, LATENCY_CUTOFF_MS * 1.015]
                ax.plot(x_coords, y_coords, color="white", linewidth=3.0, zorder=5, solid_capstyle="round")
                ax.plot(x_coords, y_coords, color="#222222", linewidth=1.35, zorder=6, solid_capstyle="round")
            label = f"{value:,.1f}" if not value.is_integer() else f"{value:,.0f}"
            ax.annotate(
                label,
                xy=(position, LATENCY_CUTOFF_MS),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=16,
                fontweight="bold",
                color="#222222",
                clip_on=False,
                zorder=7,
            )


def sort_methods(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    order = {method: position for position, method in enumerate(METHOD_ORDER)}
    return sorted(rows, key=lambda row: (order.get(str(row["method"]), len(order)), str(row["method"])))


def draw_figure(rows: list[dict[str, object]], metric_name: str):
    figure, axis = plt.subplots(figsize=(18, 6.5))
    figure.subplots_adjust(left=0.08, right=0.99, top=0.86, bottom=0.39)
    plot_metric(axis, rows, metric_name)
    handles = [Patch(facecolor=color, edgecolor="#333", label=label) for label, color in FAMILY_COLORS.items()]
    figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=4, frameon=False, fontsize=20)
    return figure


def merge_graphrag_bench(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """Merge Medical and Novel with the same sample-count weighting as the summaries."""
    subsets = {"GraphRAG-Medical", "GraphRAG-Novel"}
    subset_rows = [row for row in rows if row["benchmark"] in subsets]
    if not subset_rows:
        return rows

    by_method: OrderedDict[str, list[dict[str, object]]] = OrderedDict()
    for row in subset_rows:
        by_method.setdefault(str(row["method"]), []).append(row)

    combined: list[dict[str, object]] = []
    for method, method_rows in by_method.items():
        weights = [float(row.get("sample_count") or 1) for row in method_rows]
        total_weight = sum(weights)
        merged = dict(method_rows[0])
        merged["benchmark"] = "GraphRAG-Bench"
        merged["sample_count"] = int(total_weight)
        for key in ("em", "f1", "avg_latency_ms"):
            values = [row[key] for row in method_rows]
            if all(value is not None for value in values):
                merged[key] = sum(weight * float(value) for weight, value in zip(weights, values)) / total_weight
            else:
                merged[key] = None
        token_values = [row["input_tokens_total"] for row in method_rows]
        merged["input_tokens_total"] = (
            sum(int(value) for value in token_values if value is not None)
            if any(value is not None for value in token_values)
            else None
        )
        merged["source"] = "SUMMARY.md + MEMORY_SUMMARY.md"
        combined.append(merged)

    output: list[dict[str, object]] = []
    inserted = False
    for row in rows:
        benchmark = str(row["benchmark"])
        if benchmark in subsets:
            if not inserted:
                output.extend(combined)
                inserted = True
            continue
        output.append(row)
    return output


def draw_contact_sheet(grouped: OrderedDict[str, list[dict[str, object]]], metric_name: str):
    """Create a single-page overview PNG with one panel per benchmark."""
    benchmarks = list(grouped.items())
    columns = 3
    rows_count = math.ceil(len(benchmarks) / columns)
    figure, axes = plt.subplots(
        rows_count,
        columns,
        figsize=(24, rows_count * 6.2),
        squeeze=False,
    )
    figure.subplots_adjust(left=0.08, right=0.99, top=0.91, bottom=0.14, wspace=0.22, hspace=0.55)
    for position, (benchmark, rows) in enumerate(benchmarks):
        axis = axes[position // columns][position % columns]
        plot_metric(axis, rows, metric_name)
        if position % columns:
            axis.set_ylabel("")
    for position in range(len(benchmarks), rows_count * columns):
        axes[position // columns][position % columns].set_visible(False)
    handles = [Patch(facecolor=color, edgecolor="#333", label=label) for label, color in FAMILY_COLORS.items()]
    figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.975), ncol=4, frameon=False, fontsize=21)
    figure.supylabel(
        "Input tokens (total)" if metric_name == "input_tokens_total" else "Latency (ms)",
        fontsize=22,
        x=0.012,
    )
    return figure


def write_csv(rows: list[dict[str, object]], path: Path) -> None:
    fields = ["benchmark", "model", "method", "em", "f1", "input_tokens_total", "avg_latency_ms", "source"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row.get(field) for field in fields} for row in rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rag-summary", type=Path, default=Path("/raid5/zhiyangli/LLM-KnowledgeArena-Results/SUMMARY.md"))
    parser.add_argument("--memory-summary", type=Path, default=Path("/raid5/zhiyangli/LLM-KnowledgeArena-Results/MEMORY_SUMMARY.md"))
    parser.add_argument("--output-dir", type=Path, default=Path("/raid5/zhiyangli/LLM-KnowledgeArena-Results/figures/for_paper/overhead_7b_separate"))
    args = parser.parse_args()

    rows = parse_rag_summary(args.rag_summary) + [
        row for row in parse_memory_summary(args.memory_summary)
        if row["model"] == "7B" and row["benchmark"] != "GraphRAG-Combined"
    ]
    deduped: OrderedDict[tuple[str, str], dict[str, object]] = OrderedDict()
    for row in rows:
        deduped.setdefault((str(row["benchmark"]), str(row["method"])), row)
    rows = list(deduped.values())
    rows = [
        row for row in rows
        if row["method"] not in EXCLUDED_METHODS and row["benchmark"] != "Bamboogle"
    ]
    rows = merge_graphrag_bench(rows)
    grouped: OrderedDict[str, list[dict[str, object]]] = OrderedDict()
    for row in rows:
        grouped.setdefault(str(row["benchmark"]), []).append(row)
    for benchmark in grouped:
        grouped[benchmark] = sort_methods(grouped[benchmark])
    if not rows:
        raise SystemExit("No 7B rows found")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ordered_rows = [row for group in grouped.values() for row in group]
    write_csv(ordered_rows, args.output_dir / "answer_stage_overhead_7b_data.csv")

    for metric_name, directory_name in (("input_tokens_total", "input_tokens"), ("avg_latency_ms", "latency")):
        directory = args.output_dir / directory_name
        directory.mkdir(exist_ok=True)
        figures = []
        for benchmark, group in grouped.items():
            figure = draw_figure(group, metric_name)
            stem = f"{safe_name(benchmark)}_7b_{directory_name}"
            figure.savefig(directory / f"{stem}.pdf")
            figure.savefig(directory / f"{stem}.png", dpi=240)
            figures.append(figure)
        with PdfPages(directory / f"answer_stage_{directory_name}_7b_all.pdf") as pdf:
            for figure in figures:
                pdf.savefig(figure)
        contact_sheet = draw_contact_sheet(grouped, metric_name)
        contact_sheet.savefig(
            directory / f"answer_stage_{directory_name}_7b_all.png",
            dpi=180,
        )
        plt.close(contact_sheet)
        for figure in figures:
            plt.close(figure)

    (args.output_dir / "README.md").write_text(
        "# 7B overhead figures\n\n"
        "The `input_tokens/` and `latency/` directories contain separate figures. Input-token figures have no value labels; latency figures clip values above 2,000 ms with a break marker and show the true value above the clipped bar. Colors follow the four-way taxonomy Classic RAG / Advanced RAG / Agentic RAG / Memory RAG. Data combines the complete 7B RAG tables in `SUMMARY.md` with the 7B memory tables in `MEMORY_SUMMARY.md`; both source files are read only. GraphRAG-Bench Medical and Novel are merged using sample-count-weighted metrics; input tokens are summed across the two subsets. GraphMemorySubQuery, RerankIRCoT, and Bamboogle are excluded. Each `*_all.pdf` is a multi-page PDF with one benchmark per page; each `*_all.png` is a single-page contact-sheet preview.\n",
        encoding="utf-8",
    )
    print(f"parsed {len(rows)} rows across {len(grouped)} 7B panels")
    print(f"wrote separate input-token and latency figures to {args.output_dir}")


if __name__ == "__main__":
    main()
