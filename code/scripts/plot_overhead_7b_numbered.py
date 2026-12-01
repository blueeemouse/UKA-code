#!/usr/bin/env python3
"""Plot the current 22-method, 8-benchmark 7B inference overhead tables.

The current paper tables in SUMMARY.md define the method set, order, families,
and answer-stage overhead. MEMORY_SUMMARY.md is read independently to audit the
eight Memory-system rows. Source summaries are never modified.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
from collections import OrderedDict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-numbered")

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Patch
from matplotlib.ticker import LogFormatterMathtext, LogLocator


CURRENT_BEGIN = "<!-- CURRENT_RAG_TABLES_BEGIN -->"
CURRENT_END = "<!-- CURRENT_RAG_TABLES_END -->"
LATENCY_CUTOFF_MS = 6000.0
EXCLUDED_METHODS = {"ReAct", "ETC"}
MEMGPT_AGENT_LOOP_BENCHMARKS = {
    "HotpotQA",
    "NQ-REAR",
    "GraphRAG-Bench Medical",
    "GraphRAG-Bench Novel",
    "2WikiMultihopQA",
}
MEMORYBANK_UPDATED_BENCHMARKS = {"LoCoMo", "MAB-LME"}
ARTIFACT_FILES = (
    "hotpotqa_2wiki_7b_artifacts.md",
    "nq_rear_7b_artifacts.md",
    "graphrag_bench_7b_artifacts.md",
    "msrs_story_7b_artifacts.md",
    "locomo_7b_artifacts.md",
    "mab_lme_7b_artifacts.md",
)

BENCHMARK_HEADINGS = OrderedDict([
    ("### HotpotQA", "HotpotQA"),
    ("### NQ", "NQ-REAR"),
    ("### GraphRAG-Bench Medical", "GraphRAG-Bench Medical"),
    ("### GraphRAG-Bench Novel", "GraphRAG-Bench Novel"),
    ("### 2WikiMultihopQA", "2WikiMultihopQA"),
    ("### MSRS-Story", "MSRS-Story"),
    ("### LoCoMo", "LoCoMo"),
    ("### LongMemEval（MAB-LME）", "MAB-LME"),
])

# Distinct, light method colors; family membership is communicated by the background.
METHOD_COLORS = [
    "#A6CEE3", "#FDBF6F", "#CAB2D6", "#FFFF99", "#FB9A99", "#B2DF8A", "#FFCC99",
    "#E6E6E6", "#B3CDE3", "#CCEBC5", "#DECBE4", "#FED9A6", "#FBB4AE", "#B3E2CD",
    "#FDCDAC", "#CBD5E8", "#F4CAE4", "#E6F5C9", "#FFF2AE", "#F1E2CC",
    "#D7C9E8", "#C7E9D4",
]
# Pale tints of the category-radar fill colors, in the same order. The RAG
# backgrounds use a 25% tint to keep the two RAG classes distinct; Memory
# backgrounds use a lighter tint. Blending radar fills over white preserves
# their hue while softening all four backgrounds.
FAMILY_BACKGROUNDS = {
    "Non-Agentic RAG": "#EDF5FB",
    "Agentic RAG": "#EBF7F5",
    "Non-Agentic Memory": "#FEFBF7",
    "Agentic Memory": "#FCF9FD",
}
FAMILY_BACKGROUND_ALPHA = {
    "Non-Agentic RAG": 1.0,
    "Agentic RAG": 1.0,
    "Non-Agentic Memory": 1.0,
    "Agentic Memory": 1.0,
}
FAMILY_ORDER = (
    "Non-Agentic RAG",
    "Agentic RAG",
    "Non-Agentic Memory",
    "Agentic Memory",
)
METHOD_FAMILIES = {
    "Naive RAG": "Non-Agentic RAG",
    "SubQuery RAG": "Non-Agentic RAG",
    "Rerank RAG": "Non-Agentic RAG",
    "GraphRAG": "Non-Agentic RAG",
    "RAPTOR": "Non-Agentic RAG",
    "InstructRAG-ICL": "Non-Agentic RAG",
    "RAT": "Non-Agentic RAG",
    "Adaptive-RAG": "Agentic RAG",
    "ReasonRAG": "Agentic RAG",
    "DRAG": "Agentic RAG",
    "Search-R1": "Agentic RAG",
    "StepSearch": "Agentic RAG",
    "MemoChat": "Non-Agentic Memory",
    "Zep": "Non-Agentic Memory",
    "MemoryBank": "Non-Agentic Memory",
    "MemoryOS": "Non-Agentic Memory",
    "Mem0": "Agentic Memory",
    "Mem0_g": "Agentic Memory",
    "MemGPT": "Agentic Memory",
    "A-Mem": "Agentic Memory",
    "MAGMA": "Agentic Memory",
    "Memory-R2": "Agentic Memory",
}
# Match the method order used by the 7B block in Table 2, not the order of
# rows in the historical overhead CSV.
METHOD_ORDER_BY_FAMILY = {
    "Non-Agentic RAG": (
        "Naive RAG", "SubQuery RAG", "Rerank RAG", "GraphRAG", "RAPTOR",
        "InstructRAG-ICL", "RAT",
    ),
    "Agentic RAG": (
        "Adaptive-RAG", "ReasonRAG", "DRAG", "Search-R1", "StepSearch",
    ),
    "Non-Agentic Memory": ("MemoChat", "Zep", "MemoryBank", "MemoryOS"),
    "Agentic Memory": ("Mem0", "Mem0_g", "MemGPT", "A-Mem", "MAGMA", "Memory-R2"),
}
FAMILY_GAP = 0.35

# Appendix table `prepare_token_overhead.tex`, values converted from millions
# of prepare-stage input tokens to counts. Mem0^g is intentionally omitted:
# its prepare-stage LLM token usage is not available.
PREPARE_INPUT_TOKENS_M = {
    "GraphRAG": {
        "HotpotQA": 25.16, "NQ-REAR": 32.71,
        "GraphRAG-Bench Medical": 4.47, "GraphRAG-Bench Novel": 21.41,
        "2WikiMultihopQA": 23.28, "MSRS-Story": 16.11,
        "LoCoMo": 7.59, "MAB-LME": 36.69,
    },
    "RAPTOR": {
        "HotpotQA": 1.40, "NQ-REAR": 1.70,
        "GraphRAG-Bench Medical": 0.32, "GraphRAG-Bench Novel": 1.78,
        "2WikiMultihopQA": 0.66, "MSRS-Story": 1.34,
        "LoCoMo": 0.45, "MAB-LME": 2.31,
    },
    "MemoChat": {
        "HotpotQA": 2.27, "NQ-REAR": 2.20,
        "GraphRAG-Bench Medical": 0.60, "GraphRAG-Bench Novel": 3.12,
        "2WikiMultihopQA": 2.10, "MSRS-Story": 2.84,
        "LoCoMo": 0.74, "MAB-LME": 3.88,
    },
    "Zep": {
        "HotpotQA": 124.87, "NQ-REAR": 173.68,
        "GraphRAG-Bench Medical": 18.93, "GraphRAG-Bench Novel": 89.73,
        "2WikiMultihopQA": 106.00, "MSRS-Story": 49.45,
        "LoCoMo": 49.39, "MAB-LME": 121.34,
    },
    "MemoryBank": {
        "HotpotQA": 2.27, "NQ-REAR": 2.15,
        "GraphRAG-Bench Medical": 0.32, "GraphRAG-Bench Novel": 1.64,
        "2WikiMultihopQA": 2.28, "MSRS-Story": 1.07,
        "LoCoMo": 0.43, "MAB-LME": 3.46,
    },
    "MemoryOS": {
        "HotpotQA": 6.51, "NQ-REAR": 7.28,
        "GraphRAG-Bench Medical": 0.97, "GraphRAG-Bench Novel": 5.09,
        "2WikiMultihopQA": 6.28, "MSRS-Story": 2.61,
        "LoCoMo": 5.01, "MAB-LME": 13.62,
    },
    "Mem0": {
        "HotpotQA": 87.94, "NQ-REAR": 90.34,
        "GraphRAG-Bench Medical": 6.57, "GraphRAG-Bench Novel": 31.81,
        "2WikiMultihopQA": 88.92, "MSRS-Story": 11.51,
        "LoCoMo": 52.99, "MAB-LME": 61.68,
    },
    "Mem0_g": {
        "HotpotQA": 44.19, "NQ-REAR": 56.81,
        "GraphRAG-Bench Medical": 7.16, "GraphRAG-Bench Novel": 26.28,
        "2WikiMultihopQA": 42.64, "MSRS-Story": 10.33,
        "LoCoMo": 25.63, "MAB-LME": 44.17,
    },
    "A-Mem": {
        "HotpotQA": 17.06, "NQ-REAR": 22.45,
        "GraphRAG-Bench Medical": 2.77, "GraphRAG-Bench Novel": 13.48,
        "2WikiMultihopQA": 16.19, "MSRS-Story": 7.92,
        "LoCoMo": 7.03, "MAB-LME": 19.71,
    },
    "MAGMA": {
        "HotpotQA": 11.79, "NQ-REAR": 11.81,
        "GraphRAG-Bench Medical": 1.14, "GraphRAG-Bench Novel": 5.80,
        "2WikiMultihopQA": 11.22, "MSRS-Story": 3.07,
        "LoCoMo": 4.59, "MAB-LME": 8.65,
    },
    "Memory-R2": {
        "HotpotQA": 46.52, "NQ-REAR": 48.11,
        "GraphRAG-Bench Medical": 4.25, "GraphRAG-Bench Novel": 19.84,
        "2WikiMultihopQA": 44.42, "MSRS-Story": 7.52,
        "LoCoMo": 34.75, "MAB-LME": 49.74,
    },
}

# Current 7B run metrics corresponding to the MAGMA and Memory-R2 entries in
# Table 2. These are registered in the benchmark artifact ledgers and are
# read-only sources; LoCoMo/MAB-LME use the current formal answer-agent runs.
ADDED_METHOD_METRICS = {
    "MAGMA": {
        "HotpotQA": "metrics/magma_docqa__hotpotqa__qwen25-7b-instruct__async-causal-20261027.json",
        "NQ-REAR": "metrics/magma_docqa__nq_rear__qwen25-7b-instruct__async-causal-20261028.json",
        "GraphRAG-Bench Medical": "metrics/magma_docqa__graphrag_bench_medical__qwen25-7b-instruct__async-causal-20261027.json",
        "GraphRAG-Bench Novel": "metrics/magma_docqa__graphrag_bench_novel__qwen25-7b-instruct__async-causal-20261030.json",
        "2WikiMultihopQA": "metrics/magma_docqa__twowikimultihopqa__qwen25-7b-instruct__async-causal-20261028.json",
        "MSRS-Story": "metrics/magma_docqa__msrs_story__qwen25-7b-instruct__async-causal-20261030.json",
        "LoCoMo": "metrics/magma__locomo__qwen25-7b-instruct__async-causal-20261030.json",
        "MAB-LME": "metrics/magma__mab_lme__qwen25-7b-instruct__async-causal-20261030.json",
    },
    "Memory-R2": {
        "HotpotQA": "metrics/memory_r2_docqa__hotpotqa__answer-agent__n1000__seed42__top5__formal_cachebuild_v1.json",
        "NQ-REAR": "metrics/memory_r2_docqa__nq-rear__answer-agent__n1000__seed42__top5__formal_cachebuild_v1.json",
        "GraphRAG-Bench Medical": "metrics/memory_r2_docqa__graphrag-medical__answer-agent__n1000__seed42__top5__formal_cachebuild_v1.json",
        "GraphRAG-Bench Novel": "metrics/memory_r2_docqa__graphrag-novel__answer-agent__n1000__seed42__top5__formal_cachebuild_v1.json",
        "2WikiMultihopQA": "metrics/memory_r2_docqa__twowikimultihopqa__answer-agent__n1000__seed42__top5__formal_cachebuild_v1.json",
        "MSRS-Story": "metrics/memory_r2_docqa__msrs-story__answer-agent__n1000__seed42__top5__formal_cachebuild_v1.json",
        "LoCoMo": "metrics/memory_r2__locomo__answer-agent__full__seed42__top10__formal_cachebuild_v1.json",
        "MAB-LME": "metrics/memory_r2__mab_lme__answer-agent__full__seed42__top10__formal_cachebuild_v1.json",
    },
}


def prepare_input_tokens(method: str, benchmark: str) -> int:
    return round(PREPARE_INPUT_TOKENS_M.get(method, {}).get(benchmark, 0.0) * 1_000_000)


def apply_token_components(rows: list[dict[str, object]], path: Path) -> None:
    """Replace input-only chart values with the audited input+output inventory."""
    with path.open(newline="", encoding="utf-8") as handle:
        components = list(csv.DictReader(handle))
    components_by_key = {
        (item["benchmark"], item["method"]): item for item in components
    }
    rows_by_key = {(str(row["benchmark"]), str(row["method"])): row for row in rows}
    if len(components_by_key) != 176 or components_by_key.keys() != rows_by_key.keys():
        raise ValueError(
            f"Token component inventory does not match chart rows: "
            f"{len(components_by_key)} source rows, {len(rows_by_key)} chart rows"
        )
    for key, row in rows_by_key.items():
        item = components_by_key[key]
        if int(item["method_number"]) != int(row["method_number"]):
            raise ValueError(f"Method numbering mismatch for {key}")
        online = int(item["online_total_tokens"])
        offline_known = item["offline_status"] == "recorded"
        offline = int(item["offline_total_tokens"]) if offline_known else 0
        row.update({
            "online_input_tokens": int(item["online_input_tokens"]),
            "online_output_tokens": int(item["online_output_tokens"]),
            "online_total_tokens": online,
            "offline_input_tokens": int(item["offline_input_tokens"]) if offline_known else "",
            "offline_output_tokens": int(item["offline_output_tokens"]) if offline_known else "",
            "offline_total_tokens": offline if offline_known else "",
            "offline_status": item["offline_status"],
            # For unreported preparation, the plotted bar shows only the
            # known online amount. Do not label that subtotal as a full total.
            "total_tokens": online + offline if offline_known else "",
            "chart_display_tokens": online + offline,
            "prepare_input_tokens": offline,
            "input_tokens_total": online,
            "avg_latency_ms": float(item["inference_latency_ms_per_question"]),
            "online_metric_source": item["online_metric_source"],
            "online_trace_source": item["online_trace_source"],
            "offline_source": item["offline_source"],
            "online_latency_source": item["online_latency_source"],
            "online_notes": item["online_notes"],
            "offline_notes": item["offline_notes"],
        })


def grouped_method_order(methods: list[str]) -> list[str]:
    """Order methods by Table 2 family and within-family sequence."""
    present = set(methods)
    return [
        method
        for family in FAMILY_ORDER
        for method in METHOD_ORDER_BY_FAMILY[family]
        if method in present
    ]


def method_x_positions(methods: list[str]) -> list[float]:
    positions: list[float] = []
    added_gap = 0.0
    for index, method in enumerate(methods):
        if index and METHOD_FAMILIES[method] != METHOD_FAMILIES[methods[index - 1]]:
            added_gap += FAMILY_GAP
        positions.append(index + added_gap)
    return positions


def split_row(line: str) -> list[str]:
    return [part.strip() for part in line.strip().strip("|").split("|")]


def number(value: str) -> float | None:
    if not value or value.strip() in {"—", "-", "N/A", "未记录"}:
        return None
    match = re.search(r"[0-9][0-9,]*(?:\.[0-9]+)?", value)
    return float(match.group(0).replace(",", "")) if match else None


def canonical_method(method: str) -> str:
    method = method.strip().strip("*").strip()
    return {
        "mem0": "Mem0",
        "mem0_g": "Mem0_g",
        "Mem0-G": "Mem0_g",
        "A-MEM": "A-Mem",
        "Adaptive RAG": "Adaptive-RAG",
        "memgpt_letta": "MemGPT",
        "Letta": "MemGPT",
        "MemGPT/Letta agent-loop": "MemGPT",
        "memorybank": "MemoryBank",
        "zep": "Zep",
    }.get(method, method)


def first_table(lines: list[str], start: int, end: int, header_prefix: str) -> tuple[list[str], list[list[str]]]:
    header_index = next(
        (index for index in range(start, end) if lines[index].startswith(header_prefix)),
        None,
    )
    if header_index is None:
        raise ValueError(f"No table beginning with {header_prefix!r} after line {start + 1}")
    header = split_row(lines[header_index])
    rows: list[list[str]] = []
    for line in lines[header_index + 1:end]:
        if not line.startswith("|"):
            break
        values = split_row(line)
        if len(values) == len(header) and not values[0].startswith("---"):
            rows.append(values)
    return header, rows


def parse_current_summary(path: Path) -> tuple[list[dict[str, object]], list[str], dict[str, str]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    begin = lines.index(CURRENT_BEGIN)
    end = lines.index(CURRENT_END)
    heading_positions: list[tuple[int, str]] = []
    for heading, benchmark in BENCHMARK_HEADINGS.items():
        position = next((index for index in range(begin, end) if lines[index] == heading), None)
        if position is None:
            raise ValueError(f"Missing current paper section: {heading}")
        heading_positions.append((position, benchmark))
    heading_positions.sort()

    all_rows: list[dict[str, object]] = []
    reference_order: list[str] | None = None
    method_families: dict[str, str] = {}
    for section_index, (start, benchmark) in enumerate(heading_positions):
        section_end = heading_positions[section_index + 1][0] if section_index + 1 < len(heading_positions) else end
        accuracy_header, accuracy_rows = first_table(lines, start, section_end, "|系统类别|方法|")
        accuracy_lower = [item.lower() for item in accuracy_header]
        family_col = accuracy_lower.index("系统类别")
        method_col = accuracy_lower.index("方法")
        section_order: list[str] = []
        for values in accuracy_rows:
            method = canonical_method(values[method_col])
            if method in EXCLUDED_METHODS:
                continue
            family = METHOD_FAMILIES[method]
            section_order.append(method)
            previous = method_families.setdefault(method, family)
            if previous != family:
                raise ValueError(f"Inconsistent family for {method}: {previous} vs {family}")
        if reference_order is None:
            reference_order = section_order
        elif section_order != reference_order:
            raise ValueError(f"Method order differs in {benchmark}")

        cost_start = next(
            (index for index in range(start, section_end) if lines[index] == "#### 开销"),
            None,
        )
        if cost_start is None:
            raise ValueError(f"Missing cost table in {benchmark}")
        cost_header, cost_rows = first_table(lines, cost_start, section_end, "|方法|构建/准备 s|")
        cost_lower = [item.lower() for item in cost_header]
        cost_method_col = cost_lower.index("方法")
        latency_col = cost_lower.index("推理 ms/题")
        token_col = cost_lower.index("推理输入/输出 token")
        parsed_methods: list[str] = []
        for values in cost_rows:
            method = canonical_method(values[cost_method_col])
            if method in EXCLUDED_METHODS:
                continue
            latency = number(values[latency_col])
            input_tokens = number(values[token_col].split("/", 1)[0])
            if latency is None or input_tokens is None:
                raise ValueError(f"Missing inference overhead for {benchmark}/{method}")
            parsed_methods.append(method)
            all_rows.append({
                "benchmark": benchmark,
                "model": "7B-based",
                "method": method,
                "method_number": section_order.index(method) + 1,
                "family": method_families[method],
                "input_tokens_total": int(input_tokens),
                "avg_latency_ms": latency,
                "source": "SUMMARY.md current paper table",
            })
        if parsed_methods != section_order:
            raise ValueError(f"Accuracy/cost method order differs in {benchmark}")

    assert reference_order is not None
    baseline_method_count = len(METHOD_COLORS) - len(ADDED_METHOD_METRICS)
    if len(reference_order) != baseline_method_count:
        raise ValueError(f"Expected {baseline_method_count} baseline methods, found {len(reference_order)}")
    return all_rows, reference_order, method_families


def find_heading(lines: list[str], prefix: str) -> int:
    position = next((index for index, line in enumerate(lines) if line.startswith(prefix)), None)
    if position is None:
        raise ValueError(f"Heading not found: {prefix}")
    return position


def parse_memory_audit(path: Path) -> dict[tuple[str, str], tuple[int, float]]:
    """Parse current Memory-system rows for an independent source audit."""
    lines = path.read_text(encoding="utf-8").splitlines()
    sections: list[tuple[str, int, str]] = []
    for benchmark, prefix in (
        ("NQ-REAR", "#### NQ-REAR（7B"),
        ("HotpotQA", "#### HotpotQA（7B）"),
        ("2WikiMultihopQA", "#### 2WikiMultihopQA-dev（7B）"),
        ("GraphRAG-Bench", "#### GraphRAG-Bench（Qwen2.5-7B"),
        ("MSRS-Story", "#### MSRS-Story（Qwen2.5-7B"),
    ):
        sections.append((benchmark, find_heading(lines, prefix), "qa"))
    locomo = find_heading(lines, "### LOCOMO（1540 题")
    sections.append(("LoCoMo", find_heading(lines[locomo + 1:], "#### 7B") + locomo + 1, "memory"))
    mab = find_heading(lines, "### MAB LME（")
    sections.append(("MAB-LME", find_heading(lines[mab + 1:], "#### 7B") + mab + 1, "memory"))

    memory_methods = {"Mem0", "Mem0_g", "MemoChat", "Zep", "MemoryBank", "MemoryOS", "MemGPT", "A-Mem"}
    audited: dict[tuple[str, str], tuple[int, float]] = {}
    for default_benchmark, start, _ in sections:
        header, values_rows = first_table(lines, start, len(lines), "| Method |")
        lower = [item.lower() for item in header]
        method_col = lower.index("method")
        dataset_col = lower.index("dataset") if "dataset" in lower else None
        token_name = "prompt tokens" if "prompt tokens" in lower else "prompt tok total"
        latency_name = "avg latency" if "avg latency" in lower else "latency"
        token_col = lower.index(token_name)
        latency_col = lower.index(latency_name)
        for values in values_rows:
            method = canonical_method(values[method_col])
            if method not in memory_methods:
                continue
            benchmark = default_benchmark
            if dataset_col is not None:
                raw_dataset = values[dataset_col]
                if raw_dataset.endswith("Medical"):
                    benchmark = "GraphRAG-Bench Medical"
                elif raw_dataset.endswith("Novel"):
                    benchmark = "GraphRAG-Bench Novel"
                else:
                    continue
            tokens = number(values[token_col])
            latency = number(values[latency_col])
            if tokens is not None and latency is not None:
                audited[(benchmark, method)] = (int(tokens), latency)
    return audited


def artifact_benchmark(artifact_name: str, heading: str, default: str | None) -> str | None:
    heading_lower = heading.lower()
    if "hotpotqa" in heading_lower:
        return "HotpotQA"
    if "2wiki" in heading_lower:
        return "2WikiMultihopQA"
    if "medical" in heading_lower:
        return "GraphRAG-Bench Medical"
    if "novel" in heading_lower:
        return "GraphRAG-Bench Novel"
    return default


def parse_latest_artifact_overrides(results_root: Path) -> dict[tuple[str, str], tuple[int, float, str]]:
    """Read the newest registered RAPTOR/RAT metrics referenced by artifact MDs."""
    defaults = {
        "nq_rear_7b_artifacts.md": "NQ-REAR",
        "msrs_story_7b_artifacts.md": "MSRS-Story",
        "locomo_7b_artifacts.md": "LoCoMo",
        "mab_lme_7b_artifacts.md": "MAB-LME",
    }
    overrides: dict[tuple[str, str], tuple[int, float, str]] = {}
    for artifact_name in ARTIFACT_FILES:
        path = results_root / artifact_name
        if not path.exists():
            raise FileNotFoundError(path)
        benchmark = defaults.get(artifact_name)
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("## "):
                benchmark = artifact_benchmark(artifact_name, line[3:], benchmark)
                continue
            if not line.startswith("|") or benchmark is None:
                continue
            values = split_row(line)
            if not values or values[0] not in {"RAPTOR", "RAT"}:
                continue
            method = values[0]
            if method == "RAT" and benchmark not in {"LoCoMo", "MAB-LME"}:
                continue
            metrics_match = re.search(r"\[metrics\]\(([^)]+)\)", line)
            if metrics_match is None:
                raise ValueError(f"Missing metrics link for {benchmark}/{method} in {path}")
            metrics_path = Path(metrics_match.group(1))
            if not metrics_path.is_absolute():
                metrics_path = results_root / metrics_path
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            tokens = metrics.get("prompt_tokens")
            latency = metrics.get("avg_latency_ms")
            if tokens is None or latency is None:
                raise ValueError(f"Missing prompt_tokens/avg_latency_ms in {metrics_path}")
            overrides[(benchmark, method)] = (
                int(tokens),
                float(latency),
                f"{artifact_name} -> {metrics_path.name}",
            )
    return overrides


def audit_memory_rows(rows: list[dict[str, object]], audited: dict[tuple[str, str], tuple[int, float]]) -> list[str]:
    mismatches: list[str] = []
    memory_rows = [row for row in rows if row["family"] == "Memory"]
    for row in memory_rows:
        key = (str(row["benchmark"]), str(row["method"]))
        other = audited.get(key)
        if other is None:
            mismatches.append(f"missing in MEMORY_SUMMARY.md: {key[0]}/{key[1]}")
            continue
        tokens, latency = other
        if tokens != row["input_tokens_total"] or abs(latency - float(row["avg_latency_ms"])) > 1.0:
            mismatches.append(
                f"{key[0]}/{key[1]}: SUMMARY=({row['input_tokens_total']}, {row['avg_latency_ms']}ms), "
                f"MEMORY_SUMMARY=({tokens}, {latency}ms)"
            )
    return mismatches


def apply_latest_memory_updates(
    rows: list[dict[str, object]],
    audited: dict[tuple[str, str], tuple[int, float]],
) -> None:
    """Apply the latest memory-summary overhead rows that supersede SUMMARY.md."""
    for row in rows:
        benchmark = str(row["benchmark"])
        method = str(row["method"])
        if method == "MemGPT" and benchmark in MEMGPT_AGENT_LOOP_BENCHMARKS:
            key = (benchmark, "MemGPT")
            source = "MEMORY_SUMMARY.md MemGPT/Letta agent-loop current row"
        elif method == "MemoryBank" and benchmark in MEMORYBANK_UPDATED_BENCHMARKS:
            key = (benchmark, "MemoryBank")
            source = "MEMORY_SUMMARY.md MemoryBank environment-aligned current row"
        else:
            continue
        # MEMORY_SUMMARY.md is primarily a Memory-benchmark ledger and may not
        # contain every QA agent-loop row. In that case SUMMARY.md remains the
        # source for this redraw, while audit_memory_rows records the gap.
        if key not in audited:
            continue
        tokens, latency = audited[key]
        row["input_tokens_total"] = tokens
        row["avg_latency_ms"] = latency
        row["source"] = source


def apply_artifact_overrides(
    rows: list[dict[str, object]],
    overrides: dict[tuple[str, str], tuple[int, float, str]],
) -> None:
    for row in rows:
        key = (str(row["benchmark"]), str(row["method"]))
        if key not in overrides:
            continue
        tokens, latency, source = overrides[key]
        row["input_tokens_total"] = tokens
        row["avg_latency_ms"] = latency
        row["source"] = source


def append_added_method_rows(rows: list[dict[str, object]], results_root: Path) -> list[str]:
    """Append MAGMA and Memory-R2 overhead from their registered current metrics."""
    existing = {(str(row["benchmark"]), str(row["method"])) for row in rows}
    sources: list[str] = []
    for method, benchmarks in ADDED_METHOD_METRICS.items():
        for benchmark, relative_path in benchmarks.items():
            key = (benchmark, method)
            if key in existing:
                current = next(
                    row for row in rows
                    if (str(row["benchmark"]), str(row["method"])) == key
                )
                sources.append(
                    f"{method}/{benchmark}: retained from baseline ({current.get('source', 'existing CSV')})"
                )
                continue
            metrics_path = results_root / relative_path
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            tokens = metrics.get("inference_prompt_tokens_total")
            latency = metrics.get("inference_latency_avg_ms")
            if tokens is None or latency is None:
                raise ValueError(f"Missing answer-stage input tokens/latency in {metrics_path}")
            rows.append({
                "benchmark": benchmark,
                "model": "7B-based",
                "method": method,
                "method_number": 0,
                "family": METHOD_FAMILIES[method],
                "input_tokens_total": int(tokens),
                "avg_latency_ms": float(latency),
                "source": relative_path,
            })
            existing.add(key)
            sources.append(f"{method}/{benchmark}: {relative_path}")
    return sources


def method_legend(methods: list[str], *, row_major: bool = False, ncol: int = 7) -> list[Patch]:
    display_names = {
        "InstructRAG-ICL": "InstructRAG",
        "Mem0_g": r"Mem0$^{g}$",
    }
    handles = [
        Patch(
            facecolor=METHOD_COLORS[index],
            edgecolor="#222222",
            linewidth=0.6,
            label=f"No.{index + 1}: {display_names.get(method, method)}",
        )
        for index, method in enumerate(methods)
    ]
    if not row_major:
        return handles
    # Matplotlib lays out legend handles column-major when ncol > 1. Reorder
    # them so that the visible rows read No.1--No.7, No.8--No.14, No.15--No.20.
    nrow = math.ceil(len(handles) / ncol)
    return [
        handles[row * ncol + column]
        for column in range(ncol)
        for row in range(nrow)
        if row * ncol + column < len(handles)
    ]


def format_latency(value: float) -> str:
    return f"{value:,.0f}" if value.is_integer() else f"{value:,.1f}"


def format_latency_compact(value: float) -> str:
    if value >= 1000:
        return f"{value / 1000:.1f}k"
    return format_latency(value)


def spread_label_positions(targets: list[float], minimum_gap: float, lower: float, upper: float) -> list[float]:
    """Spread ordered labels horizontally without changing their order."""
    if not targets:
        return []
    positions = list(targets)
    for index in range(1, len(positions)):
        positions[index] = max(positions[index], positions[index - 1] + minimum_gap)
    if positions[-1] > upper:
        shift = positions[-1] - upper
        positions = [position - shift for position in positions]
    for index in range(len(positions) - 2, -1, -1):
        positions[index] = min(positions[index], positions[index + 1] - minimum_gap)
    if positions[0] < lower:
        shift = lower - positions[0]
        positions = [position + shift for position in positions]
    return positions


def style_axis(
    axis,
    methods: list[str],
    families: dict[str, str],
    positions: list[float],
    compact: bool,
    background_top: float = 1.0,
) -> None:
    start = 0
    while start < len(methods):
        family = families[methods[start]]
        end = start + 1
        while end < len(methods) and families[methods[end]] == family:
            end += 1
        left_edge = (
            positions[start] - 0.5
            if start == 0
            else (positions[start - 1] + positions[start]) / 2
        )
        right_edge = (
            positions[end - 1] + 0.5
            if end == len(methods)
            else (positions[end - 1] + positions[end]) / 2
        )
        axis.axvspan(
            left_edge,
            right_edge,
            color=FAMILY_BACKGROUNDS[family],
            alpha=FAMILY_BACKGROUND_ALPHA[family],
            ymin=0,
            ymax=background_top,
            zorder=0,
        )
        start = end
    axis.set_xticks(positions)
    axis.set_xticklabels(
        [str(index + 1) for index in range(len(methods))],
        fontsize=28 if compact else 29,
        fontweight="normal",
    )
    axis.tick_params(axis="x", length=3, pad=3)
    axis.tick_params(axis="y", labelsize=34 if compact else 38)
    for tick in axis.get_yticklabels():
        tick.set_fontweight("bold")
    axis.grid(axis="y", color="#C8C8C8", linewidth=0.65, alpha=0.8)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)


def plot_metric(axis, rows: list[dict[str, object]], methods: list[str], families: dict[str, str], metric: str, compact: bool) -> None:
    positions = method_x_positions(methods)
    latency_ylim = 10400
    if metric == "avg_latency_ms":
        background_top = LATENCY_CUTOFF_MS / latency_ylim
    else:
        # Leave headroom above the 1e9 major tick so its large label is not
        # clipped at the panel edge; the background still ends at that tick.
        token_ymin, token_ymax, token_top_tick = 1e4, 2e9, 1e9
        background_top = (math.log10(token_top_tick) - math.log10(token_ymin)) / (
            math.log10(token_ymax) - math.log10(token_ymin)
        )
    style_axis(axis, methods, families, positions, compact, background_top)
    values = [float(row[metric]) for row in rows]
    colors = METHOD_COLORS[:len(methods)]
    if metric in {"input_tokens_total", "total_tokens", "chart_display_tokens"}:
        axis.set_yscale("log")
        axis.set_ylim(token_ymin, token_ymax)
        axis.yaxis.set_major_locator(LogLocator(base=10, numticks=6))
        axis.yaxis.set_major_formatter(LogFormatterMathtext(base=10))
        prepare_values = [int(row["prepare_input_tokens"]) for row in rows]
        online_values = [
            int(row.get("online_total_tokens", row["input_tokens_total"]))
            for row in rows
        ]
        axis.bar(
            positions,
            prepare_values,
            color=colors,
            edgecolor="#202020",
            linewidth=0.55,
            hatch="/",
            zorder=3,
        )
        axis.bar(
            positions,
            online_values,
            bottom=prepare_values,
            color=colors,
            edgecolor="#202020",
            linewidth=0.55,
            zorder=4,
        )
        axis.set_ylabel("Tokens", fontsize=34 if compact else 36)
        return

    clipped = [min(value, LATENCY_CUTOFF_MS) for value in values]
    # Keep the bars clipped at 6,000 ms, while reserving a clean annotation
    # band above them for the true values of clipped bars.
    axis.set_ylim(0, latency_ylim)
    axis.set_yticks([0, 2000, 4000, 6000])
    axis.tick_params(axis="y", labelsize=36 if compact else 38)
    axis.bar(positions, clipped, color=colors, edgecolor="#202020", linewidth=0.55, zorder=3)
    axis.set_ylabel("Latency (ms)", fontsize=34 if compact else 36)
    clipped_items = [
        (positions[index], value)
        for index, value in enumerate(values)
        if value > LATENCY_CUTOFF_MS
    ]
    label_font = 30 if compact else 32
    label_y_lanes = (6750, 7850, 8950)
    label_texts = []
    for position, value in clipped_items:
        label_texts.append(
            axis.text(
                position,
                label_y_lanes[0],
                format_latency_compact(value),
                ha="center",
                va="bottom",
                fontsize=label_font,
                fontweight="normal",
                fontstyle="italic",
                color="#202020",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 0.15},
                clip_on=True,
                zorder=7,
            )
        )

    # Pack labels into the fewest horizontal rows possible, using their actual
    # rendered widths so labels share a row whenever they do not collide.
    if label_texts:
        axis.figure.canvas.draw()
        renderer = axis.figure.canvas.get_renderer()
        lane_right_edges = [-math.inf] * len(label_y_lanes)
        label_lanes = []
        for label in label_texts:
            bbox = label.get_window_extent(renderer=renderer)
            lane = next(
                (index for index, right_edge in enumerate(lane_right_edges)
                 if bbox.x0 >= right_edge + 28),
                min(range(len(lane_right_edges)), key=lane_right_edges.__getitem__),
            )
            lane_right_edges[lane] = bbox.x1
            label_lanes.append(lane)

    for (position, _), label, lane in zip(clipped_items, label_texts, label_lanes if label_texts else []):
        label_y = label_y_lanes[lane]
        label.set_position((position, label_y))
        # A broad sawtooth break is easier to recognize than two short slashes.
        break_x = [
            position - 0.44,
            position - 0.22,
            position,
            position + 0.22,
            position + 0.44,
        ]
        break_y = [
            LATENCY_CUTOFF_MS - 130,
            LATENCY_CUTOFF_MS + 130,
            LATENCY_CUTOFF_MS - 130,
            LATENCY_CUTOFF_MS + 130,
            LATENCY_CUTOFF_MS - 130,
        ]
        axis.plot(break_x, break_y, color="white", linewidth=7.0, zorder=5, solid_capstyle="butt")
        axis.plot(break_x, break_y, color="#222222", linewidth=2.6, zorder=6, solid_capstyle="butt")
        axis.plot(
            [position, position],
            [LATENCY_CUTOFF_MS + 115, label_y - 80],
            color="#666666",
            linewidth=0.65,
            zorder=6,
        )


def grouped_rows(rows: list[dict[str, object]], methods: list[str]) -> OrderedDict[str, list[dict[str, object]]]:
    by_benchmark: OrderedDict[str, list[dict[str, object]]] = OrderedDict()
    order = {method: index for index, method in enumerate(methods)}
    for benchmark in BENCHMARK_HEADINGS.values():
        group = [row for row in rows if row["benchmark"] == benchmark]
        group.sort(key=lambda row: order[str(row["method"])])
        if [str(row["method"]) for row in group] != methods:
            raise ValueError(f"Incomplete method set for {benchmark}")
        by_benchmark[benchmark] = group
    return by_benchmark


def draw_all(grouped: OrderedDict[str, list[dict[str, object]]], methods: list[str], families: dict[str, str], metric: str):
    figure, axes = plt.subplots(4, 2, figsize=(16, 18), squeeze=False)
    figure.subplots_adjust(left=0.09, right=0.99, bottom=0.05, top=0.84, hspace=0.68, wspace=0.22)
    for index, (benchmark, rows) in enumerate(grouped.items()):
        axis = axes[index // 2][index % 2]
        plot_metric(axis, rows, methods, families, metric, compact=True)
        axis.set_xlabel(f"({chr(97 + index)}) {benchmark}", fontsize=22, fontweight="bold", labelpad=8)
        if index % 2:
            axis.set_ylabel("")
    return figure


def draw_paper_grid(
    grouped: OrderedDict[str, list[dict[str, object]]],
    methods: list[str],
    families: dict[str, str],
):
    """Draw the paper layout: two benchmarks per row, token/latency per bench."""
    benchmarks = list(grouped.items())
    figure, axes = plt.subplots(4, 4, figsize=(17, 17), squeeze=False)
    figure.subplots_adjust(left=0.075, right=0.99, bottom=0.055, top=0.985, hspace=0.55, wspace=0.23)
    for row in range(4):
        left_benchmark, left_rows = benchmarks[row * 2]
        right_benchmark, right_rows = benchmarks[row * 2 + 1]
        cells = (
            (axes[row][0], left_rows, "chart_display_tokens"),
            (axes[row][1], left_rows, "avg_latency_ms"),
            (axes[row][2], right_rows, "chart_display_tokens"),
            (axes[row][3], right_rows, "avg_latency_ms"),
        )
        for column, (axis, rows, metric) in enumerate(cells):
            plot_metric(axis, rows, methods, families, metric, compact=True)
            for tick in axis.get_xticklabels():
                tick.set_rotation(45)
                tick.set_horizontalalignment("center")
                tick.set_fontsize(12)
            axis.tick_params(axis="x", pad=1)
            # The benchmark identity is carried by the figure caption; keep
            # the panels clean and avoid repeating labels under every axis.
            axis.set_xlabel("")
            if column not in {0, 1}:
                axis.set_ylabel("")
    return figure


def draw_single(
    rows: list[dict[str, object]],
    methods: list[str],
    families: dict[str, str],
    metric: str,
    show_legend: bool = True,
):
    figure, axis = plt.subplots(figsize=(14, 7.5) if show_legend else (14, 5.5))
    if show_legend:
        figure.subplots_adjust(left=0.20, right=0.99, bottom=0.28, top=0.72)
    else:
        # Preserve approximately the same axes height as the legend-bearing
        # version while removing the large blank legend region.
        figure.subplots_adjust(left=0.14, right=0.99, bottom=0.30, top=0.93)
    plot_metric(axis, rows, methods, families, metric, compact=False)
    # Y-axis quantities are added once per row by the LaTeX layout rather than
    # repeated on every standalone panel.
    axis.set_ylabel("")
    for tick in axis.get_xticklabels():
        tick.set_rotation(45)
        tick.set_horizontalalignment("center")
    axis.tick_params(axis="x", pad=2)
    if show_legend:
        figure.legend(
            handles=method_legend(methods),
            loc="upper center",
            bbox_to_anchor=(0.5, 0.985),
            ncol=4,
            fontsize=14,
            frameon=True,
            fancybox=False,
            edgecolor="#B0B0B0",
            columnspacing=1.15,
            handlelength=1.25,
            handletextpad=0.5,
            borderpad=0.75,
        )
    return figure


def draw_standalone_legend(methods: list[str]):
    # Match the panel canvas width and its plotting margins.  The legend frame
    # therefore has the same left/right boundaries as the bar-chart axes when
    # both files are included at the same LaTeX width.
    figure = plt.figure(figsize=(14, 2.05))
    legend_axis = figure.add_axes([0.035, 0.10, 0.955, 0.80])
    legend_axis.set_axis_off()
    legend_handles = method_legend(methods)
    legend_handles.append(
        Patch(
            facecolor="#FFFFFF",
            edgecolor="#333333",
            linewidth=0.7,
            label="Online tokens",
        )
    )
    legend_handles.append(
        Patch(
            facecolor="#FFFFFF",
            edgecolor="#333333",
            linewidth=0.7,
            hatch="/////",
            label="Offline tokens",
        )
    )
    # Include both token-stage keys in the row-major permutation: 24 entries
    # become four rows of six, with method numbers in reading order.
    ncol = 6
    nrow = math.ceil(len(legend_handles) / ncol)
    legend_handles = [
        legend_handles[row * ncol + column]
        for column in range(ncol)
        for row in range(nrow)
        if row * ncol + column < len(legend_handles)
    ]
    legend_axis.legend(
        handles=legend_handles,
        loc="center",
        bbox_to_anchor=(0, 0, 1, 1),
        mode="expand",
        ncol=ncol,
        prop={"size": 13.0},
        frameon=True,
        fancybox=False,
        edgecolor="#B0B0B0",
        columnspacing=0.05,
        handlelength=0.62,
        handletextpad=0.10,
        labelspacing=0.16,
        borderpad=0.25,
    )
    return figure


def slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def write_csv(rows: list[dict[str, object]], path: Path) -> None:
    fields = [
        "benchmark", "model", "method_number", "method", "family",
        "online_input_tokens", "online_output_tokens", "online_total_tokens",
        "offline_input_tokens", "offline_output_tokens", "offline_total_tokens",
        "offline_status", "total_tokens", "chart_display_tokens", "avg_latency_ms",
        "online_metric_source", "online_trace_source", "online_latency_source",
        "offline_source", "online_notes", "offline_notes",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row.get(field, "") for field in fields} for row in rows)


def load_base_csv(path: Path) -> tuple[list[dict[str, object]], list[str], dict[str, str]]:
    rows: list[dict[str, object]] = []
    methods_by_number: dict[int, str] = {}
    families: dict[str, str] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            row = dict(raw)
            row["method_number"] = int(str(row["method_number"]))
            row["input_tokens_total"] = int(float(str(row["input_tokens_total"])))
            row["avg_latency_ms"] = float(str(row["avg_latency_ms"]))
            methods_by_number[row["method_number"]] = str(row["method"])
            method = str(row["method"])
            families[method] = METHOD_FAMILIES[method]
            row["family"] = families[method]
            rows.append(row)
    methods = [methods_by_number[index] for index in sorted(methods_by_number)]
    return rows, methods, families


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=Path("/raid5/zhiyangli/LLM-KnowledgeArena-Results/SUMMARY.md"))
    parser.add_argument("--memory-summary", type=Path, default=Path("/raid5/zhiyangli/LLM-KnowledgeArena-Results/MEMORY_SUMMARY.md"))
    parser.add_argument("--results-root", type=Path, default=Path("/raid5/zhiyangli/LLM-KnowledgeArena-Results"))
    parser.add_argument("--base-data", type=Path, default=None, help="Use an existing plotted CSV as the data baseline.")
    parser.add_argument("--token-components", type=Path, default=None, help="Use audited online/offline input+output totals and latency from a component inventory CSV.")
    parser.add_argument(
        "--no-artifact-overrides",
        action="store_true",
        help="Do not re-read artifact metrics; useful for style-only redraws from a previously audited CSV.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("/raid5/zhiyangli/LLM-KnowledgeArena-Results/figures/for_paper/overhead_7b_numbered_20260922"))
    args = parser.parse_args()

    artifact_overrides = (
        {} if args.no_artifact_overrides else parse_latest_artifact_overrides(args.results_root)
    )
    if args.base_data is not None:
        rows, methods, families = load_base_csv(args.base_data)
        audited = {}
    else:
        rows, methods, families = parse_current_summary(args.summary)
        audited = parse_memory_audit(args.memory_summary)
        apply_latest_memory_updates(rows, audited)
    added_method_sources = append_added_method_rows(rows, args.results_root)
    methods = list(dict.fromkeys([*methods, "MAGMA", "Memory-R2"]))
    families.update({method: METHOD_FAMILIES[method] for method in ("MAGMA", "Memory-R2")})
    apply_artifact_overrides(rows, artifact_overrides)
    if args.token_components is not None:
        apply_token_components(rows, args.token_components)
    methods = grouped_method_order(methods)
    method_numbers = {method: index + 1 for index, method in enumerate(methods)}
    for row in rows:
        row["method_number"] = method_numbers[str(row["method"])]
        if args.token_components is None:
            row["prepare_input_tokens"] = prepare_input_tokens(
                str(row["method"]), str(row["benchmark"])
            )
        if args.token_components is None:
            row["online_total_tokens"] = int(row["input_tokens_total"])
            row["offline_total_tokens"] = int(row["prepare_input_tokens"])
            row["offline_status"] = "legacy_input_only"
            row["total_tokens"] = int(row["input_tokens_total"]) + int(row["prepare_input_tokens"])
            row["chart_display_tokens"] = row["total_tokens"]
    grouped = grouped_rows(rows, methods)
    mismatches = audit_memory_rows(rows, audited) if args.base_data is None else []

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(rows, args.output_dir / "answer_stage_overhead_7b_numbered_data.csv")
    with (args.output_dir / "method_numbering.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["method_number", "method", "family"])
        writer.writerows((index + 1, method, families[method]) for index, method in enumerate(methods))

    paper_panels = args.output_dir / "paper_panels_no_legend"
    paper_panels.mkdir(exist_ok=True)
    legend_figure = draw_standalone_legend(methods)
    legend_figure.savefig(paper_panels / "shared_method_legend_7b.pdf")
    legend_figure.savefig(paper_panels / "shared_method_legend_7b.png", dpi=240)
    plt.close(legend_figure)

    for metric, directory_name in (("chart_display_tokens", "input_tokens"), ("avg_latency_ms", "latency")):
        panel_directory = paper_panels / directory_name
        panel_directory.mkdir(exist_ok=True)
        for benchmark, group in grouped.items():
            stem = f"{slug(benchmark)}_7b_{directory_name}_numbered"
            panel_figure = draw_single(group, methods, families, metric, show_legend=False)
            panel_figure.savefig(panel_directory / f"{stem}_no_legend.pdf")
            panel_figure.savefig(panel_directory / f"{stem}_no_legend.png", dpi=240)
            plt.close(panel_figure)

    readme = [
        "# Numbered 7B inference-overhead figures",
        "",
        f"The 22-method audited input+output token inventory is loaded from {args.token_components or 'the baseline input-only chart data'}. Where offline preparation usage is recorded, token bars stack its input+output tokens below online inference input+output tokens. Blank offline fields mean preparation tokens were not reported, not zero. The inventory also supplies mean inference latency; HotpotQA and 2Wiki MemGPT use current agent-loop data. Latencies above {LATENCY_CUTOFF_MS:,.0f} ms are clipped with break marks and their true values are annotated.",
        "",
        "Methods are grouped and numbered in Table 2 order: Non-Agentic RAG (#EDF5FB), Agentic RAG (#EBF7F5), Non-Agentic Memory (#FEFBF7), and Agentic Memory (#FCF9FD). The RAG backgrounds are 25%-tint and the LMEM backgrounds 8%-tint versions of the category-radar fill colors (#B7D5EE, #ADE0D5, #F4C899, #D7B9E7), respectively. A horizontal gap separates adjacent groups; each half of the gap inherits the neighboring group background, with no divider line or white seam. paper_panels_no_legend/ contains one standalone shared legend and the individual legend-free token/latency panels for LaTeX composition. The token and latency panels are intentionally kept separate so the paper layout can arrange two benchmarks per row. Standalone panels omit the y-axis title; LaTeX should add one shared title per row while retaining the numeric y-axis ticks.",
        "",
        "Added method metric sources:",
        *[f"- {source}" for source in added_method_sources],
        "",
        f"MEMORY_SUMMARY.md audit mismatches: {len(mismatches)}.",
    ]
    if mismatches:
        readme.extend(["", *[f"- {item}" for item in mismatches]])
    (args.output_dir / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")

    print(f"parsed {len(rows)} rows: {len(methods)} methods x {len(grouped)} benchmarks")
    print(f"artifact overrides: {len(artifact_overrides)} RAPTOR/RAT rows")
    family_counts = ", ".join(
        f"{family}={sum(families[m] == family for m in methods)}"
        for family in FAMILY_BACKGROUNDS
    )
    print(f"families: {family_counts}")
    print(f"MEMORY_SUMMARY audit: {len(mismatches)} mismatches")
    for mismatch in mismatches:
        print(f"  {mismatch}")
    print(f"wrote figures to {args.output_dir}")


if __name__ == "__main__":
    main()
