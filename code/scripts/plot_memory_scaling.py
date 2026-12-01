#!/usr/bin/env python3
"""Build cross-model memory benchmark scaling tables and dependency-free SVGs."""

from __future__ import annotations

import argparse
import csv
import html
import math
import re
import statistics
from pathlib import Path


METHODS = [
    "Naive RAG", "Rerank RAG", "SubQuery RAG", "Adaptive RAG",
    "GraphRAG (MS)", "RAPTOR", "IRCoT", "RAT", "ReAct", "mem0",
    "mem0_g", "memgpt_letta", "memorybank", "zep", "A-MEM",
    "MemoryOS", "MemoChat",
]
MODELS = ["7B", "14B", "70B"]
MODEL_LABELS = {
    "7B": "Qwen2.5-7B", "14B": "Qwen2.5-14B", "70B": "Llama-3-70B"
}
METHOD_GROUPS = {
    "Classic / Advanced RAG": ["Naive RAG", "Rerank RAG", "SubQuery RAG", "Adaptive RAG", "GraphRAG (MS)", "RAPTOR"],
    "Agentic RAG": ["IRCoT", "RAT", "ReAct"],
    "Memory": ["mem0", "mem0_g", "memgpt_letta", "memorybank", "zep", "A-MEM", "MemoryOS", "MemoChat"],
}
COLORS = ["#1565c0", "#ef6c00", "#2e7d32", "#c62828", "#6a1b9a", "#00838f", "#5d4037", "#ad1457"]

# Exact current 70B sources. 7B/14B sources are read from the provenance table
# in MEMORY_SUMMARY.md, which is the authoritative current-result registry.
RID70 = {
    "locomo": {
        "Naive RAG": "naive_rag__locomo__meta-llama-3-70b-instruct__seed42__top10__20260730-1330",
        "Rerank RAG": "rerank_rag__locomo__meta-llama-3-70b-instruct__seed42__top10__20260803-0625",
        "SubQuery RAG": "subquery_rag__locomo__meta-llama-3-70b-instruct__seed42__top10__20260730-1601",
        "Adaptive RAG": "adaptive_rag__locomo__meta-llama-3-70b-instruct__seed42__top10__20260730-1544",
        "GraphRAG (MS)": "graphrag_ms__locomo__meta-llama-3-70b-instruct__seed42__20260801-0457",
        "RAPTOR": "raptor__locomo__meta-llama-3-70b-instruct__seed42__top10__20260801-0123",
        "IRCoT": "ircot__locomo__meta-llama-3-70b-instruct__seed42__top10__20260730-2327",
        "RAT": "rat__locomo__meta-llama-3-70b-instruct__seed42__top10__20260812-1747",
        "ReAct": "react__locomo__meta-llama-3-70b-instruct__seed42__steps6__20260730-2242",
        "mem0": "mem0__locomo__meta-llama-3-70b-instruct__seed42__top10__20260731-0118",
        "memgpt_letta": "memgpt_letta_wf__locomo__meta-llama-3-70b-instruct__seed42__top10__20260806-1021",
        "memorybank": "memorybank__locomo__meta-llama-3-70b-instruct__seed42__top10__20260731-0126",
        "zep": "zep__locomo__meta-llama-3-70b-instruct__seed42__top10__20260806-1146",
        "A-MEM": "amem__locomo__meta-llama-3-70b-instruct__seed42__top10__20260731-1327",
        "MemoryOS": "memoryos__locomo__meta-llama-3-70b-instruct__seed42__top10__20260731-0250",
        "MemoChat": "memochat__locomo__meta-llama-3-70b-instruct__seed42__top10__20260801-1711",
    },
    "mab_lme": {
        "Naive RAG": "naive_rag__mab_lme__meta-llama-3-70b-instruct__seed42__top10__20260801-1902",
        "Rerank RAG": "rerank_rag__mab_lme__meta-llama-3-70b-instruct__seed42__top10__20260801-1908",
        "SubQuery RAG": "subquery_rag__mab_lme__meta-llama-3-70b-instruct__seed42__top10__20260801-1933",
        "Adaptive RAG": "adaptive_rag__mab_lme__meta-llama-3-70b-instruct__seed42__top10__20260801-1944",
        "GraphRAG (MS)": "graphrag_ms__mab_lme__meta-llama-3-70b-instruct__seed42__20260802-1924",
        "RAPTOR": "raptor__mab_lme__meta-llama-3-70b-instruct__seed42__top10__20260801-2204",
        "IRCoT": "ircot__mab_lme__meta-llama-3-70b-instruct__seed42__top10__20260801-1950",
        "RAT": "rat__mab_lme__meta-llama-3-70b-instruct__seed42__top10__20260812-1615",
        "ReAct": "react__mab_lme__meta-llama-3-70b-instruct__seed42__steps6__20260801-2153",
        "mem0": "mem0__mab_lme__meta-llama-3-70b-instruct__seed42__top10__20260803-0651",
        "memgpt_letta": "memgpt_letta_wf__mab_lme__meta-llama-3-70b-instruct__seed42__top10__20260806-1128",
        "memorybank": "memorybank__mab_lme__meta-llama-3-70b-instruct__seed42__top10__20260804-2323",
        "zep": "zep__mab_lme__meta-llama-3-70b-instruct__seed42__top10__20260806-2337",
        "A-MEM": "amem__mab_lme__meta-llama-3-70b-instruct__seed42__top10__20260804-0742",
        "MemoryOS": "memoryos__mab_lme__meta-llama-3-70b-instruct__seed42__top10__20260805-0158",
        "MemoChat": "memochat__mab_lme__meta-llama-3-70b-instruct__seed42__top10__20260805-1536",
    },
}


def parse_row(line: str) -> list[str]:
    return [x.strip().replace("**", "") for x in line.strip().strip("|").split("|")]


def table_after(lines: list[str], start: int, end: int) -> list[list[str]]:
    rows = []
    in_table = False
    for line in lines[start:end]:
        if line.startswith("| Method |"):
            in_table = True
            continue
        if in_table and line.startswith("|---"):
            continue
        if in_table and line.startswith("|"):
            rows.append(parse_row(line))
        elif in_table and rows:
            break
    return rows


def heading(lines: list[str], text: str, start: int = 0) -> int:
    return next(i for i in range(start, len(lines)) if lines[i].startswith(text))


def number(value: str) -> float:
    return float(value.replace(",", "").removesuffix("s"))


def canonical(name: str) -> str:
    low = name.lower()
    aliases = {
        "zep": "zep", "memorybank": "memorybank", "a-mem": "A-MEM",
        "memgpt_letta (workflow)": "memgpt_letta",
    }
    return aliases.get(low, name)


def parse_summary(path: Path) -> tuple[list[dict], dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    loc = heading(lines, "### LOCOMO（1540")
    loc7 = heading(lines, "#### 7B", loc)
    loc14 = heading(lines, "#### 14B", loc7)
    mab = heading(lines, "### MAB LME", loc14)
    mab7 = heading(lines, "#### 7B", mab)
    mab14 = heading(lines, "#### 14B", mab7)
    provenance = heading(lines, "### 7B/14B 当前主表来源", mab14)
    raw70 = heading(lines, "### 70B simplified", provenance)
    loc70 = heading(lines, "#### LOCOMO", raw70)
    mab70 = heading(lines, "#### MAB-LME", loc70)
    after70 = heading(lines, "### LOCOMO Kuzu", mab70)

    specs = [
        ("locomo", "7B", table_after(lines, loc7, loc14)),
        ("locomo", "14B", table_after(lines, loc14, mab)),
        ("mab_lme", "7B", table_after(lines, mab7, mab14)),
        ("mab_lme", "14B", table_after(lines, mab14, provenance)),
        ("locomo", "70B", table_after(lines, loc70, mab70)),
        ("mab_lme", "70B", table_after(lines, mab70, after70)),
    ]
    values = []
    for bench, model, rows in specs:
        for r in rows:
            method = canonical(r[0])
            if method == "memgpt_letta (retrieval)":
                continue
            values.append({
                "benchmark": bench, "method": method, "model_size": model,
                "model_family": "Qwen2.5" if model != "70B" else "Llama-3",
                "em": number(r[1]), "f1": number(r[2]),
                "input_tokens": number(r[3]), "completion_tokens": number(r[4]),
                "latency_s": number(r[5]), "status": r[6],
            })

    rid_map = {}
    for r in table_after(lines, provenance, raw70):
        if len(r) != 5:
            continue
        method = canonical(r[0])
        for bench, model, cell in [
            ("locomo", "7B", r[1]), ("locomo", "14B", r[2]),
            ("mab_lme", "7B", r[3]), ("mab_lme", "14B", r[4]),
        ]:
            rid_map[(bench, method, model)] = cell.strip("`")
    for bench, methods in RID70.items():
        for method, rid in methods.items():
            rid_map[(bench, method, "70B")] = rid
    return values, rid_map


def rgb(color: str) -> tuple[int, int, int]:
    return tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))


def blend(a: str, b: str, t: float) -> str:
    aa, bb = rgb(a), rgb(b)
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(aa, bb))


def heat(value: float | None, lo: float, hi: float, log: bool = False) -> str:
    if value is None:
        return "#e5e7eb"
    if log:
        value, lo, hi = math.log10(value), math.log10(lo), math.log10(hi)
    t = max(0.0, min(1.0, (value - lo) / (hi - lo)))
    return blend("#eff6ff", "#1565c0", t)


def svg_text(x, y, text, size=14, anchor="start", weight="normal", fill="#111827"):
    return (f'<text x="{x}" y="{y}" font-family="DejaVu Sans,Arial,sans-serif" '
            f'font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" '
            f'fill="{fill}">{html.escape(str(text))}</text>')


def panel(data, bench, metric, title, x0, y0, *, fmt, lo, hi, log=False):
    cell_w, cell_h, label_w = 112, 31, 160
    lookup = {(d["method"], d["model_size"]): d for d in data if d["benchmark"] == bench}
    out = [svg_text(x0, y0, title, 18, weight="bold")]
    for j, model in enumerate(MODELS):
        out.append(svg_text(x0 + label_w + j * cell_w + cell_w / 2, y0 + 29,
                            MODEL_LABELS[model], 12, "middle", "bold"))
    for i, method in enumerate(METHODS):
        y = y0 + 43 + i * cell_h
        out.append(svg_text(x0 + label_w - 8, y + 21, method, 12, "end"))
        for j, model in enumerate(MODELS):
            d = lookup.get((method, model))
            limited = bool(d and bench == "mab_lme" and method == "zep" and model == "70B")
            value = None if d is None else d[metric]
            x = x0 + label_w + j * cell_w
            out.append(f'<rect x="{x}" y="{y}" width="{cell_w-2}" height="{cell_h-2}" rx="3" fill="{heat(value, lo, hi, log)}"/>')
            label = "—" if value is None else fmt(value) + ("†" if limited else "")
            out.append(svg_text(x + (cell_w-2)/2, y + 20, label, 12, "middle", "bold",
                                "#6b7280" if value is None else "#111827"))
    return out


def write_performance_svg(path: Path, data: list[dict]):
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1250" height="760" viewBox="0 0 1250 760">',
             '<rect width="100%" height="100%" fill="white"/>',
             svg_text(625, 35, "Model-size trend: simplified F1", 24, "middle", "bold"),
             svg_text(625, 59, "Qwen2.5 7B/14B vs Llama-3 70B — directional comparison, not a controlled scaling law", 13, "middle", fill="#4b5563")]
    parts += panel(data, "locomo", "f1", "LoCoMo (C1–C4)", 25, 92,
                   fmt=lambda x: f"{x:.3f}", lo=0.0, hi=0.45)
    parts += panel(data, "mab_lme", "f1", "MAB-LME", 635, 92,
                   fmt=lambda x: f"{x:.3f}", lo=0.0, hi=0.45)
    parts += [svg_text(625, 690, "Darker blue = higher F1. Gray = unavailable; † = Zep upstream implementation-limited.", 13, "middle", fill="#4b5563"),
              svg_text(625, 716, "All LoCoMo values and answer-stage costs use categories 1–4 only.", 13, "middle", fill="#4b5563"), "</svg>"]
    path.write_text("\n".join(parts), encoding="utf-8")


def write_cost_svg(path: Path, data: list[dict]):
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1250" height="1390" viewBox="0 0 1250 1390">',
             '<rect width="100%" height="100%" fill="white"/>',
             svg_text(625, 35, "Model-size trend: answer-stage cost", 24, "middle", "bold"),
             svg_text(625, 59, "Input tokens are workload-dependent; latency also reflects different serving stacks/hardware", 13, "middle", fill="#4b5563")]
    parts += panel(data, "locomo", "input_tokens", "LoCoMo input tokens / question (log color)", 25, 90,
                   fmt=lambda x: f"{x:,.0f}", lo=150, hi=32000, log=True)
    parts += panel(data, "mab_lme", "input_tokens", "MAB-LME input tokens / question (log color)", 635, 90,
                   fmt=lambda x: f"{x:,.0f}", lo=150, hi=32000, log=True)
    parts += panel(data, "locomo", "latency_s", "LoCoMo latency / question (log color)", 25, 690,
                   fmt=lambda x: f"{x:.2f}s", lo=0.1, hi=350, log=True)
    parts += panel(data, "mab_lme", "latency_s", "MAB-LME latency / question (log color)", 635, 690,
                   fmt=lambda x: f"{x:.2f}s", lo=0.1, hi=350, log=True)
    parts += [svg_text(625, 1310, "Darker blue = larger cost. Gray = unavailable; † = Zep upstream implementation-limited.", 13, "middle", fill="#4b5563"),
              svg_text(625, 1336, "Only answer-stage LLM tokens are counted; memory ingestion/extraction tokens are unavailable.", 13, "middle", fill="#4b5563"), "</svg>"]
    path.write_text("\n".join(parts), encoding="utf-8")


def line_panel(data, bench, methods, title, x0, y0):
    width, chart_top, chart_bottom = 560, y0 + 50, y0 + 280
    xs = {model: x0 + 100 + i * 170 for i, model in enumerate(MODELS)}
    lookup = {(d["method"], d["model_size"]): d for d in data if d["benchmark"] == bench}
    out = [svg_text(x0 + width / 2, y0 + 22, title, 17, "middle", "bold")]
    for tick in [0.0, 0.1, 0.2, 0.3, 0.4]:
        y = chart_bottom - tick / 0.45 * (chart_bottom - chart_top)
        out.append(f'<line x1="{x0+65}" y1="{y}" x2="{x0+505}" y2="{y}" stroke="#d1d5db" stroke-width="1"/>')
        out.append(svg_text(x0 + 55, y + 4, f"{tick:.1f}", 11, "end", fill="#6b7280"))
    for model in MODELS:
        out.append(svg_text(xs[model], chart_bottom + 23, MODEL_LABELS[model], 11, "middle", "bold"))
    for i, method in enumerate(methods):
        color = COLORS[i]
        points = []
        for model in MODELS:
            d = lookup.get((method, model))
            if d:
                y = chart_bottom - d["f1"] / 0.45 * (chart_bottom - chart_top)
                points.append((xs[model], y, model, d))
        if len(points) > 1:
            out.append('<polyline points="' + " ".join(f"{x},{y}" for x, y, _, _ in points) +
                       f'" fill="none" stroke="{color}" stroke-width="2.5" stroke-linejoin="round"/>')
        for x, y, model, _ in points:
            limited = bench == "mab_lme" and method == "zep" and model == "70B"
            out.append(f'<circle cx="{x}" cy="{y}" r="5" fill="white" stroke="{color}" stroke-width="3"/>')
            if limited:
                out.append(svg_text(x + 8, y - 7, "†", 14, weight="bold", fill=color))
        col, row = i % 2, i // 2
        lx, ly = x0 + 78 + col * 245, chart_bottom + 52 + row * 21
        out.append(f'<line x1="{lx}" y1="{ly-4}" x2="{lx+24}" y2="{ly-4}" stroke="{color}" stroke-width="3"/>')
        out.append(svg_text(lx + 31, ly, method, 11, fill="#374151"))
    return out


def write_lines_svg(path: Path, data: list[dict]):
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1800" height="940" viewBox="0 0 1800 940">',
             '<rect width="100%" height="100%" fill="white"/>',
             svg_text(900, 34, "Model-size trend: simplified F1 lines", 24, "middle", "bold"),
             svg_text(900, 58, "Qwen2.5 7B/14B vs Llama-3 70B — grouped to reduce line clutter", 13, "middle", fill="#4b5563")]
    groups = list(METHOD_GROUPS.items())
    for row, (bench, bench_title) in enumerate([("locomo", "LoCoMo C1–C4"), ("mab_lme", "MAB-LME")]):
        y0 = 80 + row * 410
        for col, (group, methods) in enumerate(groups):
            parts += line_panel(data, bench, methods, f"{bench_title} · {group}", 40 + col * 585, y0)
    parts += [svg_text(900, 902, "† Zep 70B MAB-LME is included, but limited by upstream Graphiti/Zep 8K-context implementation behavior.", 13, "middle", fill="#4b5563"),
              svg_text(900, 924, "Missing 70B mem0_g points mean not run; they are not zero scores.", 13, "middle", fill="#4b5563"), "</svg>"]
    path.write_text("\n".join(parts), encoding="utf-8")


def write_analysis_md(path: Path, data: list[dict]):
    lookup = {(d["benchmark"], d["method"], d["model_size"]): d for d in data}

    def usable(bench, method, model):
        d = lookup.get((bench, method, model))
        return d if d and d["valid_for_scaling"] else None

    def delta(bench, method, a, b):
        x, y = usable(bench, method, a), usable(bench, method, b)
        return None if not x or not y else y["f1"] - x["f1"]

    def fval(value):
        return "—" if value is None else f"{value:.3f}"

    out = [
        "# 7B / 14B / 70B 模型规模趋势（方向性分析）", "",
        "> 7B、14B 是 Qwen2.5-Instruct，70B 是 Llama-3-70B-Instruct。因模型家族、上下文窗口、",
        "> serving 硬件与部分方法内部行为均不完全一致，本页只能说明经验趋势，不能拟合严格 scaling law。", "",
        "LoCoMo 的性能与 answer-stage 开销均只统计 category 1--4。所有 F1 均为 simplified F1。", "",
    ]
    for bench, title in [("locomo", "LoCoMo（C1--C4）"), ("mab_lme", "MAB-LME")]:
        out += [f"## {title}：性能", "",
                "| Method | 7B F1 | 14B F1 | 70B F1 | Δ 7→14 | Δ 14→70 |",
                "|---|---:|---:|---:|---:|---:|"]
        for method in METHODS:
            ds = [usable(bench, method, m) for m in MODELS]
            out.append("| " + " | ".join([
                method, *(fval(d["f1"] if d else None) for d in ds),
                fval(delta(bench, method, "7B", "14B")),
                fval(delta(bench, method, "14B", "70B")),
            ]) + " |")
        out += ["", f"## {title}：开销", "",
                "| Method | 7B In tok / latency | 14B In tok / latency | 70B In tok / latency |",
                "|---|---:|---:|---:|"]
        for method in METHODS:
            cells = []
            for model in MODELS:
                d = usable(bench, method, model)
                cells.append("—" if not d else f'{d["input_tokens"]:,.0f} / {d["latency_s"]:.2f}s')
            out.append(f"| {method} | " + " | ".join(cells) + " |")
        out.append("")

    out += ["## 汇总观察", ""]
    for bench, title in [("locomo", "LoCoMo"), ("mab_lme", "MAB-LME")]:
        for a, b in [("7B", "14B"), ("14B", "70B")]:
            ds = [delta(bench, m, a, b) for m in METHODS]
            ds = [x for x in ds if x is not None]
            up = sum(x > 0.0005 for x in ds)
            down = sum(x < -0.0005 for x in ds)
            out.append(f"- {title} {a}→{b}：F1 中位变化 {statistics.median(ds):+.3f}；{up} 个方法上升，{down} 个下降（n={len(ds)}）。")
    out += ["",
            "- Qwen2.5 7B→14B 呈温和正趋势；70B 的方向明显更混合，模型家族差异大于单纯参数规模效应。",
            "- input tokens 的跨规模中位数基本不变，说明主要由检索/记忆上下文构造决定，而非参数量决定。",
            "- latency 不宜作为纯 scaling 指标：70B 使用不同服务与硬件，且 RAPTOR、A-MEM、MemoryOS、Zep 等方法包含显著的系统侧等待。",
            "- 70B mem0_g 尚未运行，因此留空；70B Zep MAB-LME 纳入图表和汇总，但以 † 标记其上游 Graphiti/Zep 8K-context 实现限制。", "",
            "## 文件", "",
            "- 明细与逐结果来源：`model_scaling_7b_14b_70b.csv`",
            "- 性能热力图：`model_scaling_performance.svg`",
            "- 分组性能折线图：`model_scaling_f1_lines.svg`",
            "- 开销热力图：`model_scaling_cost.svg`", ""]
    path.write_text("\n".join(out), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("/raid5/zhiyangli/LLM-KnowledgeArena-Results"))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    out = args.output_dir or args.results_dir / "reports"
    out.mkdir(parents=True, exist_ok=True)
    data, rid_map = parse_summary(args.results_dir / "MEMORY_SUMMARY.md")
    for d in data:
        rid = rid_map.get((d["benchmark"], d["method"], d["model_size"]), "")
        d["valid_for_scaling"] = True
        d["comparability_note"] = ("upstream_zep_graphiti_8k_implementation_limit"
                                     if d["benchmark"] == "mab_lme" and d["method"] == "zep" and d["model_size"] == "70B"
                                     else "")
        d["run_id"] = rid
        d["report_file"] = f"reports/{rid}.memory_eval.json" if rid else ""
        d["trace_file"] = f"traces/{rid}.jsonl" if rid else ""
    fields = ["benchmark", "method", "model_size", "model_family", "em", "f1", "input_tokens",
              "completion_tokens", "latency_s", "valid_for_scaling", "comparability_note", "status", "run_id", "report_file", "trace_file"]
    with (out / "model_scaling_7b_14b_70b.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(data)
    write_performance_svg(out / "model_scaling_performance.svg", data)
    write_cost_svg(out / "model_scaling_cost.svg", data)
    write_lines_svg(out / "model_scaling_f1_lines.svg", data)
    write_analysis_md(out / "model_scaling_analysis.md", data)
    print(f"wrote {len(data)} rows, 3 SVGs, and analysis Markdown to {out}")


if __name__ == "__main__":
    main()
