#!/usr/bin/env python3
"""Plot answer-stage input-token cost and latency from MEMORY_SUMMARY.md.

The source of truth is the current-main-table portion of MEMORY_SUMMARY.md.
For every selected table, the script emits a two-panel SVG:

* total answer-stage input tokens, with a base-10 logarithmic y-axis;
* answer-stage average latency in milliseconds, with a linear y-axis.

The chart intentionally does not use total wall-clock time or completion
tokens.  Ingestion/extraction tokens are not available in the source tables
and are therefore not silently included.
"""

from __future__ import annotations

import argparse
import csv
import html
import math
import re
from pathlib import Path


METHOD_ORDER = [
    "Naive RAG", "Rerank RAG", "SubQuery RAG", "Adaptive RAG",
    "GraphRAG (MS)", "RAPTOR", "IRCoT", "RAT", "ReAct",
    "mem0", "mem0_g", "memgpt_letta", "memorybank", "zep", "A-MEM",
    "MemoryOS", "MemoChat", "Letta", "MemoryBank", "Zep", "Mem0-G",
]

FAMILY = {
    "Naive RAG": ("RAG", "#4C78A8"), "Rerank RAG": ("RAG", "#4C78A8"),
    "SubQuery RAG": ("RAG", "#4C78A8"), "Adaptive RAG": ("RAG", "#4C78A8"),
    "GraphRAG (MS)": ("RAG", "#4C78A8"), "RAPTOR": ("RAG", "#4C78A8"),
    "IRCoT": ("Agentic", "#F58518"), "RAT": ("Agentic", "#F58518"),
    "ReAct": ("Agentic", "#F58518"),
    "mem0": ("Memory", "#54A24B"), "mem0_g": ("Memory", "#54A24B"),
    "memgpt_letta": ("Memory", "#54A24B"), "memorybank": ("Memory", "#54A24B"),
    "zep": ("Memory", "#54A24B"), "A-MEM": ("Memory", "#54A24B"),
    "MemoryOS": ("Memory", "#54A24B"), "MemoChat": ("Memory", "#54A24B"),
    "Letta": ("Memory", "#54A24B"), "MemoryBank": ("Memory", "#54A24B"),
    "Zep": ("Memory", "#54A24B"), "Mem0-G": ("Memory", "#54A24B"),
}


def split_row(line: str) -> list[str]:
    return [part.strip() for part in line.strip().strip("|").split("|")]


def number(value: str) -> float:
    return float(re.sub(r"[^0-9.eE+-]", "", value.replace(",", "")))


def title_text(text: str) -> str:
    return re.sub(r"（.*?）|\(.*?\)", "", text).strip()


def model_from_heading(text: str) -> str:
    match = re.search(r"\b(7B|14B|70B)\b", text)
    return match.group(1) if match else "7B"


def normalize_method(method: str) -> str:
    # Keep names as shown in the source table, except for a stable display
    # spelling used by the QA and memory tables together.
    return method.strip()


def parse_summary(path: Path) -> list[dict[str, object]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    section = ""
    heading = ""
    rows: list[dict[str, object]] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith("### "):
            section = title_text(line[4:])
            heading = ""
        elif line.startswith("#### "):
            heading = title_text(line[5:])
        if not line.startswith("| Method |"):
            index += 1
            continue

        header = split_row(line)
        header_l = [item.lower() for item in header]
        cost_key = next((key for key in ("prompt tokens", "prompt tok total") if key in header_l), None)
        latency_key = next((key for key in ("avg latency", "latency") if key in header_l), None)
        if cost_key is None or latency_key is None:
            index += 1
            continue
        cost_col = header_l.index(cost_key)
        latency_col = header_l.index(latency_key)
        dataset_col = header_l.index("dataset") if "dataset" in header_l else None
        index += 2  # separator row
        while index < len(lines) and lines[index].startswith("|"):
            values = split_row(lines[index])
            if len(values) <= max(cost_col, latency_col):
                index += 1
                continue
            try:
                method = normalize_method(values[0])
                input_tokens = int(number(values[cost_col]))
                latency_ms = number(values[latency_col])
            except (ValueError, IndexError):
                index += 1
                continue
            if dataset_col is not None:
                dataset = values[dataset_col]
                if "+" in dataset:
                    benchmark = "GraphRAG-Bench Combined"
                else:
                    benchmark = dataset.replace("GraphRAG-Bench ", "GraphRAG-")
            elif section == "QA":
                benchmark = heading
            elif section.startswith("GraphRAG"):
                benchmark = heading
            elif section.startswith("MultiHop"):
                benchmark = "MultiHop-RAG"
            elif section.startswith("LOCOMO"):
                benchmark = "LOCOMO"
            elif section.startswith("MAB LME"):
                benchmark = "MAB-LME"
            else:
                index += 1
                continue
            # The current main tables include only the requested model sizes.
            model = model_from_heading(heading if heading else section)
            if benchmark.startswith("GraphRAG-"):
                model = "7B"
            rows.append({
                "benchmark": benchmark,
                "model": model,
                "method": method,
                "input_tokens_total": input_tokens,
                "avg_latency_ms": latency_ms,
                "source_heading": heading or section,
            })
            index += 1
    return rows


def xml_text(x: float, y: float, value: object, size: int = 12,
             anchor: str = "start", weight: str = "normal", fill: str = "#222",
             transform: str | None = None) -> str:
    transform_attr = f' transform="{transform}"' if transform else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="DejaVu Sans, Arial, sans-serif" '
            f'font-size="{size}px" text-anchor="{anchor}" font-weight="{weight}" '
            f'fill="{fill}"{transform_attr}>{html.escape(str(value))}</text>')


def fmt_tokens(value: int) -> str:
    return f"{value:,}"


def fmt_latency(value: float) -> str:
    return f"{value:,.0f}"


def log_ticks(low: float, high: float) -> list[float]:
    first = int(math.floor(math.log10(low)))
    last = int(math.ceil(math.log10(high)))
    return [10 ** exponent for exponent in range(first, last + 1)]


def chart_svg(rows: list[dict[str, object]], path: Path) -> None:
    width, height = 1880, 920
    left, right = 98, 36
    panel_top, panel_bottom = 118, 650
    panel_gap = 72
    panel_width = (width - left - right - panel_gap) / 2
    plot_left = left + 72
    plot_right = left + panel_width - 20
    plot_top, plot_bottom = panel_top + 38, panel_bottom
    n = len(rows)
    step = (plot_right - plot_left) / max(n, 1)
    bar_width = min(34, step * 0.64)

    benchmark = str(rows[0]["benchmark"])
    model = str(rows[0]["model"])
    methods = [str(row["method"]) for row in rows]
    costs = [float(row["input_tokens_total"]) for row in rows]
    latencies = [float(row["avg_latency_ms"]) for row in rows]

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f'<title>{html.escape(benchmark)} {html.escape(model)} answer-stage overhead</title>',
        '<rect width="100%" height="100%" fill="white"/>',
        xml_text(width / 2, 38, f"{benchmark} — answer-stage overhead ({model})", 26, "middle", "bold"),
        xml_text(width / 2, 66, "Cost = total input tokens; latency = answer-stage average latency", 14, "middle", fill="#555"),
    ]

    # Log-token panel.
    x0 = left
    parts += [xml_text(x0 + panel_width / 2, panel_top, "Total input tokens (log scale)", 18, "middle", "bold")]
    low = 10 ** int(math.floor(math.log10(min(costs))))
    high = 10 ** int(math.ceil(math.log10(max(costs))))
    for tick in log_ticks(low, high):
        fraction = (math.log10(tick) - math.log10(low)) / (math.log10(high) - math.log10(low) or 1)
        y = plot_bottom - fraction * (plot_bottom - plot_top)
        label = f"10^{superscript(tick)}"
        parts += [f'<line x1="{plot_left:.1f}" y1="{y:.1f}" x2="{plot_right:.1f}" y2="{y:.1f}" stroke="#D9D9D9"/>',
                  xml_text(plot_left - 12, y + 5, label, 12, "end", fill="#555")]
    y_mid = (plot_top + plot_bottom) / 2
    parts += [f'<line x1="{plot_left}" y1="{plot_top}" x2="{plot_left}" y2="{plot_bottom}" stroke="#555"/>',
              f'<line x1="{plot_left}" y1="{plot_bottom}" x2="{plot_right}" y2="{plot_bottom}" stroke="#555"/>',
              xml_text(25, y_mid, "Input tokens", 15, "middle", transform=f"rotate(-90 25 {y_mid:.1f})")]
    for index, row in enumerate(rows):
        x = plot_left + (index + 0.5) * step
        value = float(row["input_tokens_total"])
        fraction = (math.log10(value) - math.log10(low)) / (math.log10(high) - math.log10(low) or 1)
        y = plot_bottom - fraction * (plot_bottom - plot_top)
        color = FAMILY.get(str(row["method"]), ("Other", "#999999"))[1]
        parts.append(f'<rect x="{x - bar_width/2:.1f}" y="{y:.1f}" width="{bar_width:.1f}" height="{plot_bottom-y:.1f}" fill="{color}" stroke="#333" stroke-width="0.7"><title>{html.escape(str(row["method"]))}: {fmt_tokens(int(value))} input tokens</title></rect>')
        parts.append(xml_text(x, y - 7, fmt_tokens(int(value)), 10, "middle", fill="#333"))

    # Latency panel.
    x0 = left + panel_width + panel_gap
    panel_left = x0 + 72
    panel_right = x0 + panel_width - 20
    parts.append(xml_text(x0 + panel_width / 2, panel_top, "Average answer latency (ms)", 18, "middle", "bold"))
    latency_high = max(100, math.ceil(max(latencies) / 500) * 500)
    tick_step = 500 if latency_high <= 5000 else 1000
    for tick in range(0, int(latency_high) + 1, tick_step):
        y = plot_bottom - tick / latency_high * (plot_bottom - plot_top)
        parts += [f'<line x1="{panel_left:.1f}" y1="{y:.1f}" x2="{panel_right:.1f}" y2="{y:.1f}" stroke="#D9D9D9"/>',
                  xml_text(panel_left - 12, y + 5, f"{tick:,}", 12, "end", fill="#555")]
    parts += [f'<line x1="{panel_left}" y1="{plot_top}" x2="{panel_left}" y2="{plot_bottom}" stroke="#555"/>',
              f'<line x1="{panel_left}" y1="{plot_bottom}" x2="{panel_right}" y2="{plot_bottom}" stroke="#555"/>',
              xml_text(x0 + 25, y_mid, "Latency (ms)", 15, "middle", transform=f"rotate(-90 {x0+25} {y_mid:.1f})")]
    for index, row in enumerate(rows):
        x = panel_left + (index + 0.5) * step
        value = float(row["avg_latency_ms"])
        y = plot_bottom - value / latency_high * (plot_bottom - plot_top)
        color = FAMILY.get(str(row["method"]), ("Other", "#999999"))[1]
        parts.append(f'<rect x="{x - bar_width/2:.1f}" y="{y:.1f}" width="{bar_width:.1f}" height="{plot_bottom-y:.1f}" fill="{color}" stroke="#333" stroke-width="0.7"><title>{html.escape(str(row["method"]))}: {fmt_latency(value)} ms average answer latency</title></rect>')
        parts.append(xml_text(x, y - 7, fmt_latency(value), 10, "middle", fill="#333"))

    # Shared method labels, repeated under each panel so either panel can be
    # cropped into a paper figure without losing the mapping.
    for panel_x in (plot_left, panel_left):
        for index, method in enumerate(methods):
            x = panel_x + (index + 0.5) * step
            parts.append(xml_text(x, plot_bottom + 18, method, 10, "end", transform=f"rotate(-55 {x:.1f} {plot_bottom+18})"))
        parts.append(xml_text((panel_x + (panel_x + n * step)) / 2, plot_bottom + 92, "Method", 13, "middle"))

    legend_y = 820
    parts.append(xml_text(width / 2, legend_y, "Method family", 13, "middle", "bold"))
    legend = [("RAG", "#4C78A8"), ("Agentic", "#F58518"), ("Memory", "#54A24B")]
    start = width / 2 - 190
    for index, (label, color) in enumerate(legend):
        x = start + index * 150
        parts += [f'<rect x="{x:.1f}" y="{legend_y+12}" width="16" height="16" fill="{color}" stroke="#333"/>',
                  xml_text(x + 24, legend_y + 25, label, 12)]
    parts += [xml_text(width / 2, 885, "Only answer-stage input tokens are counted; ingestion/extraction tokens are not included in the source tables.", 12, "middle", fill="#555"), "</svg>"]
    path.write_text("\n".join(parts), encoding="utf-8")


def superscript(tick: float) -> str:
    exponent = int(round(math.log10(tick)))
    return str(exponent)


def safe_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def write_csv(rows: list[dict[str, object]], path: Path) -> None:
    fields = ["benchmark", "model", "method", "input_tokens_total", "avg_latency_ms", "source_heading"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row[field] for field in fields} for row in rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=Path("/raid5/zhiyangli/LLM-KnowledgeArena-Results/MEMORY_SUMMARY.md"))
    parser.add_argument("--output-dir", type=Path, default=Path("/raid5/zhiyangli/LLM-KnowledgeArena-Results/figures/for_paper/overhead"))
    args = parser.parse_args()
    rows = parse_summary(args.summary)
    if not rows:
        raise SystemExit("No current-main-table rows found")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(rows, args.output_dir / "answer_stage_overhead_data.csv")
    grouped: dict[tuple[str, str], list[dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault((str(row["benchmark"]), str(row["model"])), []).append(row)
    for (benchmark, model), group in grouped.items():
        # Preserve source-table order; it is the order used in the paper's
        # result table and avoids silently ranking methods by overhead.
        chart_svg(group, args.output_dir / f"{safe_name(benchmark)}_{safe_name(model)}_overhead.svg")
    readme = args.output_dir / "README.md"
    readme.write_text(
        "# Answer-stage overhead figures\n\n"
        "Each SVG has two bar panels: total input tokens on a base-10 logarithmic y-axis, and average answer latency in milliseconds on a linear y-axis.\n\n"
        "The token measure is the total input/prompt tokens in the source table. Completion tokens, total wall-clock time, and memory ingestion/extraction tokens are excluded. Latency is the answer-stage latency only.\n\n"
        "Source: `MEMORY_SUMMARY.md` current main tables. Data used by all figures: `answer_stage_overhead_data.csv`.\n",
        encoding="utf-8",
    )
    print(f"parsed {len(rows)} rows across {len(grouped)} benchmark/model panels")
    print(f"wrote figures and data to {args.output_dir}")


if __name__ == "__main__":
    main()
