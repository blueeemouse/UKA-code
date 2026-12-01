#!/usr/bin/env python3
"""Plot updated 7B overhead figures from SUMMARY.md and MEMORY_SUMMARY.md.

The source summaries are read only. Figures are written to the requested output
directory, with prompt-token and answer-stage latency plots kept separate.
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
LATENCY_CUTOFF_MS = 2000
EXCLUDED_METHODS = {
    "GraphMemorySubQuery",
    "RerankIRCoT",
    "RAPTOR (reference tree)",
}

TARGET_BENCHMARKS = {
    "LOCOMO",
    "NQ-REAR",
    "HotpotQA",
    "2WikiMultihopQA-dev",
    "GraphRAG-Bench Medical",
    "GraphRAG-Bench Novel",
    "MSRS-Story",
    "MAB-LME",
}

# This is the fixed order used in the paper tables. Methods not in the table
# (currently Letta) are placed after the listed methods.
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


def split_row(line: str) -> list[str]:
    return [part.strip() for part in line.strip().strip("|").split("|")]


def number(value: str) -> float | None:
    if not value or value.strip() in {"—", "-", "N/A"}:
        return None
    match = re.search(r"[0-9][0-9,]*(?:\.[0-9]+)?", value)
    return float(match.group(0).replace(",", "")) if match else None


def canonical_method(method: str) -> str:
    method = method.strip().strip("*").strip()
    return {
        "naive_rag": "Naive RAG",
        "rerank_rag": "Rerank RAG",
        "subquery_rag": "SubQuery RAG",
        "adaptive_rag": "Adaptive-RAG",
        "react": "ReAct",
        "ircot": "IRCoT",
        "rat": "RAT",
        "raptor": "RAPTOR",
        "graphrag": "GraphRAG",
        "Rerank RAG GPU7": "Rerank RAG",
        "Adaptive RAG": "Adaptive-RAG",
        "Adaptive-RAG": "Adaptive-RAG",
        "IRCOT": "IRCoT",
        "IRCoT": "IRCoT",
        "GraphRAG (MS)": "GraphRAG",
        "GraphRAG Hybrid": "GraphRAG",
        "GraphRAG Local": "GraphRAG",
        "mem0": "Mem0",
        "Mem0": "Mem0",
        "mem0_g": "Mem0_g",
        "Mem0-G": "Mem0_g",
        "A-MEM": "A-Mem",
        "A-Mem": "A-Mem",
        "memgpt_letta": "MemGPT",
        "MemGPT": "MemGPT",
        "memorybank": "MemoryBank",
        "zep": "Zep",
    }.get(method, method)


def method_family(method: str) -> str:
    if method == "Naive RAG":
        return "Classic RAG"
    if method in {"Rerank RAG", "SubQuery RAG", "Adaptive-RAG", "RAPTOR", "GraphRAG"}:
        return "Advanced RAG"
    if method in {"ReAct", "IRCoT", "RAT"}:
        return "Agentic RAG"
    return "Memory RAG"


def find_heading(lines: list[str], predicate) -> int:
    for index, line in enumerate(lines):
        if predicate(line):
            return index
    raise ValueError("Target section heading not found")


def first_table(lines: list[str], start: int) -> tuple[list[str], list[list[str]]]:
    header_index = None
    for index in range(start, len(lines)):
        if lines[index].startswith("| Method |"):
            header_index = index
            break
    if header_index is None:
        raise ValueError(f"No result table found after line {start + 1}")

    header = split_row(lines[header_index])
    values: list[list[str]] = []
    index = header_index + 1
    while index < len(lines) and lines[index].startswith("|"):
        row = split_row(lines[index])
        if len(row) == len(header) and not all(set(cell) <= {"-", ":", " "} for cell in row):
            values.append(row)
        index += 1
    return header, values


def parse_table(lines: list[str], start: int, default_benchmark: str) -> list[dict[str, object]]:
    header, table_rows = first_table(lines, start)
    lower = [item.lower() for item in header]
    token_key = next((key for key in ("prompt tokens", "prompt tok total") if key in lower), None)
    latency_key = next((key for key in ("avg latency", "latency") if key in lower), None)
    if token_key is None or latency_key is None:
        raise ValueError(f"Missing overhead columns after line {start + 1}")
    token_col, latency_col = lower.index(token_key), lower.index(latency_key)
    dataset_col = lower.index("dataset") if "dataset" in lower else None
    n_col = lower.index("n") if "n" in lower else None

    parsed: list[dict[str, object]] = []
    for values in table_rows:
        latency = number(values[latency_col])
        if latency is None:
            continue
        benchmark = default_benchmark
        if dataset_col is not None:
            benchmark = values[dataset_col]
        parsed.append({
            "benchmark": benchmark,
            "model": "7B",
            "method": canonical_method(values[0]),
            "sample_count": int(number(values[n_col])) if n_col is not None and number(values[n_col]) is not None else 1,
            "input_tokens_total": int(number(values[token_col])) if number(values[token_col]) is not None else None,
            "avg_latency_ms": latency,
            "source": "MEMORY_SUMMARY.md",
        })
    return parsed


def parse_summary(path: Path) -> list[dict[str, object]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    rows: list[dict[str, object]] = []

    locomo = find_heading(lines, lambda line: line.startswith("### LOCOMO（1540 题，category 5 excluded）"))
    locomo_7b = find_heading(lines[locomo + 1:], lambda line: line.startswith("#### 7B")) + locomo + 1
    rows.extend(parse_table(lines, locomo_7b, "LOCOMO"))

    nq_rear = find_heading(lines, lambda line: line.startswith("#### NQ-REAR（7B，共享 corpus，1,000 题）"))
    rows.extend(parse_table(lines, nq_rear, "NQ-REAR"))

    hotpot = find_heading(lines, lambda line: line.startswith("#### HotpotQA（7B）"))
    rows.extend(parse_table(lines, hotpot, "HotpotQA"))

    twowiki = find_heading(lines, lambda line: line.startswith("#### 2WikiMultihopQA-dev（7B）"))
    rows.extend(parse_table(lines, twowiki, "2WikiMultihopQA-dev"))

    graphrag = find_heading(lines, lambda line: line.startswith("#### GraphRAG-Bench（Qwen2.5-7B"))
    for row in parse_table(lines, graphrag, "GraphRAG-Bench"):
        raw_benchmark = str(row["benchmark"])
        if raw_benchmark.endswith("Medical"):
            row["benchmark"] = "GraphRAG-Bench Medical"
        elif raw_benchmark.endswith("Novel"):
            row["benchmark"] = "GraphRAG-Bench Novel"
        rows.append(row)

    msrs = find_heading(lines, lambda line: line.startswith("#### MSRS-Story（Qwen2.5-7B"))
    rows.extend(parse_table(lines, msrs, "MSRS-Story"))

    mab_section = find_heading(lines, lambda line: line.startswith("### MAB LME（"))
    mab_7b = find_heading(lines[mab_section:], lambda line: line.startswith("#### 7B")) + mab_section
    rows.extend(parse_table(lines, mab_7b, "MAB-LME"))

    filtered = [row for row in rows if row["method"] not in EXCLUDED_METHODS]
    deduped: OrderedDict[tuple[str, str], dict[str, object]] = OrderedDict()
    for row in filtered:
        deduped.setdefault((str(row["benchmark"]), str(row["method"])), row)
    return list(deduped.values())


def canonical_benchmark(benchmark: str) -> str | None:
    benchmark = benchmark.strip()
    aliases = {
        "HotpotQA": "HotpotQA",
        "2WikiMultihopQA-dev": "2WikiMultihopQA-dev",
        "GraphRAG-Bench Medical": "GraphRAG-Bench Medical",
        "GraphRAG-Bench Novel": "GraphRAG-Bench Novel",
    }
    return aliases.get(benchmark)


def canonical_results_benchmark(benchmark: str) -> str | None:
    return {
        "hotpotqa": "HotpotQA",
        "2wikimultihopqa": "2WikiMultihopQA-dev",
        "graphrag-bench-medical": "GraphRAG-Bench Medical",
        "graphrag-bench-novel": "GraphRAG-Bench Novel",
        "msrs-story": "MSRS-Story",
        "nq-rear": "NQ-REAR",
    }.get(benchmark.strip().lower())


def token_pair_input(value: str) -> int | None:
    """Extract the input-token total from RESULTS.md's input/output pair."""
    input_part = value.split("/", 1)[0]
    parsed = number(input_part)
    return int(parsed) if parsed is not None else None


def parse_results(path: Path) -> list[dict[str, object]]:
    """Read answer-stage RAG costs from the 7B run RESULTS.md table.

    RESULTS.md reports total inference seconds, so latency is normalized by the
    number of target questions to match the per-question Avg Latency figures in
    the other summaries.
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    header_index = next(
        (index for index, line in enumerate(lines) if line.startswith("|数据集|方法|状态|")),
        None,
    )
    if header_index is None:
        raise ValueError("No 7B results table found in RESULTS.md")

    header = split_row(lines[header_index])
    lower = [item.lower() for item in header]
    dataset_col = lower.index("数据集")
    method_col = lower.index("方法")
    count_col = lower.index("有效/已写/目标")
    latency_col = lower.index("推理秒")
    token_col = lower.index("推理输入/输出 token")

    rows: list[dict[str, object]] = []
    for line in lines[header_index + 1:]:
        if not line.startswith("|"):
            break
        values = split_row(line)
        if len(values) != len(header) or values[0].startswith("---"):
            continue
        benchmark = canonical_results_benchmark(values[dataset_col])
        if benchmark is None:
            continue
        count_match = re.search(r"[0-9][0-9,]*", values[count_col])
        sample_count = int(count_match.group(0).replace(",", "")) if count_match else None
        total_latency_sec = number(values[latency_col])
        input_tokens = token_pair_input(values[token_col])
        if sample_count is None or sample_count <= 0 or total_latency_sec is None or input_tokens is None:
            continue
        rows.append({
            "benchmark": benchmark,
            "model": "7B",
            "method": canonical_method(values[method_col]),
            "sample_count": sample_count,
            "input_tokens_total": input_tokens,
            "avg_latency_ms": total_latency_sec * 1000 / sample_count,
            "source": "RESULTS.md",
        })

    filtered = [row for row in rows if row["method"] not in EXCLUDED_METHODS]
    deduped: OrderedDict[tuple[str, str], dict[str, object]] = OrderedDict()
    for row in filtered:
        deduped.setdefault((str(row["benchmark"]), str(row["method"])), row)
    return list(deduped.values())


def parse_rerank_gpu7_update(path: Path) -> list[dict[str, object]]:
    """Read the newest GPU7 Rerank RAG answer-stage table in SUMMARY.md."""
    lines = path.read_text(encoding="utf-8").splitlines()
    start = find_heading(lines, lambda line: line.startswith("## 2026-09-16 Rerank RAG"))
    header_index = next(
        (index for index in range(start, len(lines)) if lines[index].startswith("|Method|Dataset|")),
        None,
    )
    if header_index is None:
        raise ValueError("No GPU7 Rerank RAG table found in SUMMARY.md")

    header = split_row(lines[header_index])
    lower = [item.lower() for item in header]
    method_col = lower.index("method")
    dataset_col = lower.index("dataset")
    count_col = lower.index("n")
    latency_col = lower.index("avg latency ms")
    token_col = lower.index("prompt tokens")
    rows: list[dict[str, object]] = []
    for line in lines[header_index + 1:]:
        if not line.startswith("|"):
            break
        values = split_row(line)
        if len(values) != len(header) or values[0].startswith("---"):
            continue
        benchmark = canonical_results_benchmark(values[dataset_col])
        latency = number(values[latency_col])
        tokens = number(values[token_col])
        sample_count = number(values[count_col])
        if benchmark is None or latency is None or tokens is None or sample_count is None or sample_count <= 0:
            continue
        rows.append({
            "benchmark": benchmark,
            "model": "7B",
            "method": canonical_method(values[method_col]),
            "sample_count": int(sample_count),
            "input_tokens_total": int(tokens),
            "avg_latency_ms": latency,
            "source": "SUMMARY.md (Rerank GPU7)",
        })
    return rows


def parse_rag_summary(path: Path) -> list[dict[str, object]]:
    """Read only the main Qwen2.5-7B RAG table from SUMMARY.md."""
    lines = path.read_text(encoding="utf-8").splitlines()
    start = find_heading(lines, lambda line: line.startswith("### 2.1 Qwen2.5-7B-Instruct"))
    end = find_heading(lines[start + 1:], lambda line: line.startswith("### 2.2 ")) + start + 1

    header_index = None
    for index in range(start, end):
        if lines[index].startswith("| Method |"):
            header_index = index
            break
    if header_index is None:
        raise ValueError("No 7B RAG result table found in SUMMARY.md")

    header = split_row(lines[header_index])
    lower = [item.lower() for item in header]
    dataset_col = lower.index("dataset")
    latency_col = lower.index("avg latency")
    token_col = lower.index("prompt tokens")

    rows: list[dict[str, object]] = []
    for line in lines[header_index + 1:end]:
        if not line.startswith("|"):
            continue
        values = split_row(line)
        if len(values) != len(header) or values[0].lower() == "---":
            continue
        benchmark = canonical_benchmark(values[dataset_col])
        if benchmark is None:
            continue
        latency = number(values[latency_col])
        if latency is None:
            continue
        rows.append({
            "benchmark": benchmark,
            "model": "7B",
            "method": canonical_method(values[0]),
            "sample_count": 1,
            "input_tokens_total": int(number(values[token_col])) if number(values[token_col]) is not None else None,
            "avg_latency_ms": latency,
            "source": "SUMMARY.md",
        })

    filtered = [row for row in rows if row["method"] not in EXCLUDED_METHODS]
    deduped: OrderedDict[tuple[str, str], dict[str, object]] = OrderedDict()
    for row in filtered:
        deduped.setdefault((str(row["benchmark"]), str(row["method"])), row)
    return list(deduped.values())


def parse_msrs_costs(path: Path) -> list[dict[str, object]]:
    """Read the 7B MSRS-Story answer-stage RAG costs table."""
    lines = path.read_text(encoding="utf-8").splitlines()
    header_index = next(
        (index for index, line in enumerate(lines) if line.startswith("|方法|")),
        None,
    )
    if header_index is None:
        raise ValueError("No MSRS-Story cost table found")

    header = split_row(lines[header_index])
    lower = [item.lower() for item in header]
    method_col = lower.index("方法")
    latency_col = lower.index("平均回答阶段延迟 (ms/题)".lower())
    token_col = lower.index("总 prompt tokens")

    rows: list[dict[str, object]] = []
    for line in lines[header_index + 1:]:
        if not line.startswith("|"):
            break
        values = split_row(line)
        if len(values) != len(header) or values[0].startswith("---"):
            continue
        latency = number(values[latency_col])
        tokens = number(values[token_col])
        if latency is None:
            continue
        rows.append({
            "benchmark": "MSRS-Story",
            "model": "7B",
            "method": canonical_method(values[method_col]),
            "sample_count": 260,
            "input_tokens_total": int(tokens) if tokens is not None else None,
            "avg_latency_ms": latency,
            "source": "MSRS_STORY_INFERENCE_COSTS.md",
        })

    filtered = [row for row in rows if row["method"] not in EXCLUDED_METHODS]
    deduped: OrderedDict[str, dict[str, object]] = OrderedDict()
    for row in filtered:
        deduped.setdefault(str(row["method"]), row)
    return list(deduped.values())


def sort_methods(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    order = {method: index for index, method in enumerate(METHOD_ORDER)}
    return sorted(rows, key=lambda row: (order.get(str(row["method"]), len(order)), str(row["method"])))


def plot_metric(axis, rows: list[dict[str, object]], metric_name: str) -> None:
    methods = [str(row["method"]) for row in rows]
    positions = list(range(len(rows)))
    axis.set_xticks(positions)
    axis.set_xticklabels(methods, rotation=55, ha="right", rotation_mode="anchor", fontsize=22)
    axis.grid(axis="y", color="#D9D9D9", linewidth=0.7)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    colors = [FAMILY_COLORS[method_family(method)] for method in methods]

    if metric_name == "input_tokens_total":
        values = [row[metric_name] for row in rows]
        numeric = [float(value) for value in values if value is not None and value > 0]
        low = 10 ** int(math.floor(math.log10(min(numeric))))
        high = 10 ** int(math.ceil(math.log10(max(numeric))))
        axis.set_yscale("log")
        axis.set_ylim(low, high * 1.25)
        axis.set_ylabel("Prompt tokens (total)")
        for position, (value, color) in enumerate(zip(values, colors)):
            if value is None:
                axis.text(position, low * 1.12, "N/A", ha="center", va="bottom", fontsize=14, color="#555555")
                continue
            axis.bar(position, value, color=color, edgecolor="#333", linewidth=0.45, zorder=3)
    else:
        values = [float(row[metric_name]) for row in rows]
        axis.set_ylim(0, LATENCY_CUTOFF_MS * 1.18)
        axis.set_ylabel("Latency (ms)")
        clipped = [min(value, LATENCY_CUTOFF_MS) for value in values]
        axis.bar(positions, clipped, color=colors, edgecolor="#333", linewidth=0.45, zorder=3)
        for position, value in enumerate(values):
            if value <= LATENCY_CUTOFF_MS:
                continue
            for offset in (-0.055, 0.055):
                x_coords = [position + offset - 0.04, position + offset + 0.04]
                y_coords = [LATENCY_CUTOFF_MS * 0.985, LATENCY_CUTOFF_MS * 1.015]
                axis.plot(x_coords, y_coords, color="white", linewidth=3.0, zorder=5, solid_capstyle="round")
                axis.plot(x_coords, y_coords, color="#222222", linewidth=1.35, zorder=6, solid_capstyle="round")
            label = f"{value:,.1f}" if not value.is_integer() else f"{value:,.0f}"
            axis.annotate(
                label,
                xy=(position, LATENCY_CUTOFF_MS),
                xytext=(0, 7 + 20 * (position % 2)),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=14,
                fontweight="bold",
                color="#222222",
                clip_on=False,
                zorder=7,
            )


def legend_handles():
    return [Patch(facecolor=color, edgecolor="#333", label=label) for label, color in FAMILY_COLORS.items()]


def draw_figure(rows: list[dict[str, object]], metric_name: str):
    figure, axis = plt.subplots(figsize=(18, 6.5))
    figure.subplots_adjust(left=0.08, right=0.99, top=0.86, bottom=0.39)
    plot_metric(axis, rows, metric_name)
    figure.legend(handles=legend_handles(), loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=4, frameon=False, fontsize=20)
    return figure


def draw_contact_sheet(grouped: OrderedDict[str, list[dict[str, object]]], metric_name: str):
    benchmarks = list(grouped.items())
    columns = 2
    row_count = math.ceil(len(benchmarks) / columns)
    figure, axes = plt.subplots(row_count, columns, figsize=(24, row_count * 6.2), squeeze=False)
    figure.subplots_adjust(left=0.08, right=0.99, top=0.91, bottom=0.14, wspace=0.22, hspace=0.55)
    for position, (_, rows) in enumerate(benchmarks):
        axis = axes[position // columns][position % columns]
        plot_metric(axis, rows, metric_name)
        if position % columns:
            axis.set_ylabel("")
    for position in range(len(benchmarks), row_count * columns):
        axes[position // columns][position % columns].set_visible(False)
    figure.legend(handles=legend_handles(), loc="upper center", bbox_to_anchor=(0.5, 0.975), ncol=4, frameon=False, fontsize=21)
    figure.supylabel("Prompt tokens (total)" if metric_name == "input_tokens_total" else "Latency (ms)", fontsize=22, x=0.018)
    return figure


def write_csv(rows: list[dict[str, object]], path: Path) -> None:
    fields = ["benchmark", "model", "method", "sample_count", "input_tokens_total", "avg_latency_ms", "source"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row.get(field) for field in fields} for row in rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rag-summary", type=Path, default=Path("/raid5/zhiyangli/LLM-KnowledgeArena-Results/SUMMARY.md"))
    parser.add_argument("--run-results", type=Path, default=Path("/raid5/zhiyangli/LLM-KnowledgeArena/runs/shared7b_20260912/RESULTS.md"))
    parser.add_argument("--memory-summary", type=Path, default=Path("/raid5/zhiyangli/LLM-KnowledgeArena-Results/MEMORY_SUMMARY.md"))
    parser.add_argument("--msrs-costs", type=Path, default=Path("/raid5/zhiyangli/LLM-KnowledgeArena/runs/shared7b_20260912/MSRS_STORY_INFERENCE_COSTS.md"))
    parser.add_argument("--output-dir", type=Path, default=Path("/raid5/zhiyangli/LLM-KnowledgeArena-Results/figures/for_paper/overhead_7b_updated_combined"))
    args = parser.parse_args()

    rag_rows = parse_rag_summary(args.rag_summary)
    rerank_rows = parse_rerank_gpu7_update(args.rag_summary)
    run_results_rows = parse_results(args.run_results)
    memory_rows = parse_summary(args.memory_summary)
    msrs_rows = parse_msrs_costs(args.msrs_costs)
    combined: OrderedDict[tuple[str, str], dict[str, object]] = OrderedDict()
    # Prefer the latest run RESULTS.md whenever it has complete answer-stage
    # costs; retain older summary rows only for reused methods whose costs are
    # explicitly unavailable in RESULTS.md.
    for row in [*rerank_rows, *run_results_rows, *rag_rows, *memory_rows, *msrs_rows]:
        key = (str(row["benchmark"]), str(row["method"]))
        combined.setdefault(key, row)
    rows = list(combined.values())
    rows = [row for row in rows if str(row["benchmark"]) in TARGET_BENCHMARKS]
    grouped: OrderedDict[str, list[dict[str, object]]] = OrderedDict()
    for row in rows:
        grouped.setdefault(str(row["benchmark"]), []).append(row)
    for benchmark in grouped:
        grouped[benchmark] = sort_methods(grouped[benchmark])
    if not rows:
        raise SystemExit("No target 7B rows found")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ordered_rows = [row for group in grouped.values() for row in group]
    write_csv(ordered_rows, args.output_dir / "answer_stage_overhead_7b_data.csv")

    for metric_name, directory_name in (("input_tokens_total", "input_tokens"), ("avg_latency_ms", "latency")):
        directory = args.output_dir / directory_name
        directory.mkdir(exist_ok=True)
        figures = []
        for benchmark, group in grouped.items():
            figure = draw_figure(group, metric_name)
            stem = f"{re.sub(r'[^a-z0-9]+', '_', benchmark.lower()).strip('_')}_7b_{directory_name}"
            figure.savefig(directory / f"{stem}.pdf")
            figure.savefig(directory / f"{stem}.png", dpi=240)
            figures.append(figure)
        with PdfPages(directory / f"answer_stage_{directory_name}_7b_all.pdf") as pdf:
            for figure in figures:
                pdf.savefig(figure)
        contact_sheet = draw_contact_sheet(grouped, metric_name)
        contact_sheet.savefig(directory / f"answer_stage_{directory_name}_7b_all.png", dpi=180)
        plt.close(contact_sheet)
        for figure in figures:
            plt.close(figure)

    (args.output_dir / "README.md").write_text(
        "# Updated 7B overhead figures from SUMMARY.md and MEMORY_SUMMARY.md\n\n"
        "Included: LOCOMO, NQ-REAR, HotpotQA, 2WikiMultihopQA-dev, GraphRAG-Bench Medical, GraphRAG-Bench Novel, MSRS-Story, and MAB-LME. The newest 2026-09-16 GPU7 Rerank RAG costs are read from SUMMARY.md; other complete RAG answer-stage costs are read from RESULTS.md; older SUMMARY.md rows are retained only where RESULTS.md marks the result as reused and omits costs. Memory RAG rows are read from MEMORY_SUMMARY.md; MSRS-Story fallback RAG costs come from MSRS_STORY_INFERENCE_COSTS.md. Prompt tokens are plotted on a log scale; latency is shown in milliseconds with values above 2,000 ms clipped and annotated. GraphRAG Hybrid, GraphRAG Local, and GraphRAG (MS) are normalized to GraphRAG, Mem0-G to Mem0_g, and memgpt_letta to MemGPT.\n",
        encoding="utf-8",
    )
    print(f"parsed {len(rerank_rows)} newest Rerank rows, {len(run_results_rows)} RESULTS RAG rows, {len(rag_rows)} legacy SUMMARY RAG rows, {len(memory_rows)} memory rows, and {len(msrs_rows)} MSRS cost rows; combined {len(rows)} rows across {len(grouped)} 7B panels")
    for benchmark, group in grouped.items():
        missing_tokens = [str(row["method"]) for row in group if row["input_tokens_total"] is None]
        print(f"{benchmark}: {len(group)} methods; missing prompt tokens: {missing_tokens or 'none'}")
    print(f"wrote figures to {args.output_dir}")


if __name__ == "__main__":
    main()
