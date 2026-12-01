#!/usr/bin/env python3
"""Visualise overlapping (non-exclusive) mechanism features for static memories."""

from __future__ import annotations

import argparse
import csv
import html
from pathlib import Path


# These are presence features, not bins: a method may have any number of them.
# ``raw_evidence`` means that the answer context can contain retained dialogue /
# episode material, rather than that the method's store has an internal source-id.
FEATURES = [
    ("raw_evidence", "Raw evidence\nreturned", "Answer context can include retained dialogue/episode/page text."),
    ("atomic_units", "Atomic facts\n/ notes", "Retrieval unit is a fact, note, profile, or comparable atomic memory."),
    ("summaries", "Generated\nsummaries", "Answer context can include an LLM-generated summary."),
    ("grouping", "Topic/tree/\ntier grouping", "Memory construction explicitly aggregates content into topics, a tree, sessions, or tiers."),
    ("graph", "Explicit\ngraph", "Entity/relation graph is searched and its result can enter answer context."),
    ("temporal", "Temporal\nsemantics", "Time is an explicit retrieval/update semantic, not merely text metadata."),
    ("multi_resolution", "Multi-resolution\nanswer context", "Answer can combine evidence at materially different granularities."),
    ("rewriting", "Memory\nrewriting", "Ingest can merge, revise, or invalidate existing memory state."),
]

METHODS = {
    "RAPTOR": {"raw_evidence": False, "atomic_units": False, "summaries": True, "grouping": True, "graph": False, "temporal": False, "multi_resolution": True, "rewriting": False},
    "mem0": {"raw_evidence": False, "atomic_units": True, "summaries": False, "grouping": False, "graph": False, "temporal": False, "multi_resolution": False, "rewriting": True},
    "memorybank": {"raw_evidence": True, "atomic_units": False, "summaries": True, "grouping": True, "graph": False, "temporal": False, "multi_resolution": True, "rewriting": False},
    "A-MEM": {"raw_evidence": True, "atomic_units": True, "summaries": False, "grouping": False, "graph": False, "temporal": False, "multi_resolution": False, "rewriting": True},
    "MemoryOS": {"raw_evidence": True, "atomic_units": True, "summaries": True, "grouping": True, "graph": False, "temporal": True, "multi_resolution": True, "rewriting": True},
    "MemoChat": {"raw_evidence": True, "atomic_units": False, "summaries": True, "grouping": True, "graph": False, "temporal": False, "multi_resolution": True, "rewriting": False},
    "GraphRAG (MS)": {"raw_evidence": False, "atomic_units": False, "summaries": True, "grouping": True, "graph": True, "temporal": False, "multi_resolution": False, "rewriting": False},
    "mem0_g": {"raw_evidence": False, "atomic_units": True, "summaries": False, "grouping": False, "graph": True, "temporal": False, "multi_resolution": True, "rewriting": True},
    "zep": {"raw_evidence": True, "atomic_units": False, "summaries": True, "grouping": True, "graph": True, "temporal": True, "multi_resolution": True, "rewriting": True},
}

PANELS = [("locomo", "7B", "LoCoMo\n7B"), ("locomo", "14B", "LoCoMo\n14B"), ("mab_lme", "7B", "MAB-LME\n7B"), ("mab_lme", "14B", "MAB-LME\n14B")]


def label(x, y, s, size=12, anchor="start", weight="normal", color="#111827"):
    lines = s.split("\n")
    if len(lines) == 1:
        return f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="Arial, sans-serif" font-size="{size}" font-weight="{weight}" fill="{color}">{html.escape(s)}</text>'
    out = [f'<text x="{x}" y="{y-(len(lines)-1)*size*.55}" text-anchor="{anchor}" font-family="Arial, sans-serif" font-size="{size}" font-weight="{weight}" fill="{color}">']
    for i, line in enumerate(lines): out.append(f'<tspan x="{x}" dy="{0 if i == 0 else size*1.15}">{html.escape(line)}</tspan>')
    return "".join(out) + "</text>"


def load(path):
    by_method = {}
    for r in csv.DictReader(path.open(encoding="utf-8")):
        if r["method"] in METHODS and r["query_time_adaptivity"] == "Static":
            by_method.setdefault(r["method"], {})[(r["benchmark"], r["model_size"])] = r
    return by_method


def svg(path, rows, metric):
    methods = list(METHODS)
    vals = [float(rows[m][(b, s)][metric]) for m in methods for b, s, _ in PANELS]
    lo, hi = min(vals), max(vals)
    left, top, row_h, col_w = 215, 175, 55, 94
    perf_x = left + col_w * len(FEATURES) + 80
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1500" height="760" viewBox="0 0 1500 760">', '<rect width="100%" height="100%" fill="white"/>',
             label(750, 38, f"Static memory methods: overlapping mechanism features + {metric.upper()}", 23, "middle", "bold"),
             label(750, 65, "Feature cells are independent yes/no statements — they are deliberately allowed to overlap.", 12, "middle", color="#4b5563")]
    for j, (_, name, _) in enumerate(FEATURES):
        x = left + j * col_w + col_w / 2
        parts += [label(x, 128, name, 11, "middle", "bold"), f'<line x1="{left+j*col_w}" y1="{top-4}" x2="{left+j*col_w}" y2="{top+row_h*len(methods)}" stroke="#d1d5db"/>']
    parts.append(f'<line x1="{left+col_w*len(FEATURES)}" y1="{top-4}" x2="{left+col_w*len(FEATURES)}" y2="{top+row_h*len(methods)}" stroke="#9ca3af"/>')
    for j, (_, _, title) in enumerate(PANELS):
        x = perf_x + j * 104 + 42
        parts.append(label(x, 128, title, 11, "middle", "bold"))
    for i, method in enumerate(methods):
        y = top + i * row_h
        parts += [f'<rect x="{left}" y="{y}" width="{col_w*len(FEATURES)+505}" height="{row_h}" fill="{"#f8fafc" if i%2==0 else "#ffffff"}"/>', f'<line x1="{left}" y1="{y}" x2="{left+col_w*len(FEATURES)+505}" y2="{y}" stroke="#e5e7eb"/>', label(left-10, y+33, method, 13, "end", "bold")]
        for j, (key, _, desc) in enumerate(FEATURES):
            x = left + j * col_w + col_w/2
            yes = METHODS[method][key]
            fill, stroke = ("#2563eb", "#1d4ed8") if yes else ("#ffffff", "#d1d5db")
            parts.append(f'<rect x="{x-12}" y="{y+14}" width="24" height="24" rx="4" fill="{fill}" stroke="{stroke}"/>')
            if yes: parts.append(label(x, y+33, "✓", 18, "middle", "bold", "white"))
            parts.append(f'<title>{html.escape(method)} — {html.escape(desc)}: {"yes" if yes else "no"}</title>')
        for j, (bench, size, _) in enumerate(PANELS):
            r = rows[method][(bench, size)]; value = float(r[metric]); norm = (value-lo)/(hi-lo) if hi > lo else .5; rad = 5 + 15*norm; x=perf_x+j*104+42
            parts.append(f'<circle cx="{x}" cy="{y+27}" r="{rad:.1f}" fill="#e76f51" fill-opacity=".70" stroke="#9f1239" stroke-width="1.2"><title>{html.escape(method)} — {bench} {size}: {metric.upper()}={value:.3f}</title></circle>')
            parts.append(label(x, y+31, f"{value:.2f}", 9, "middle", "bold"))
    parts += [f'<line x1="{left}" y1="{top+row_h*len(methods)}" x2="{left+col_w*len(FEATURES)+505}" y2="{top+row_h*len(methods)}" stroke="#d1d5db"/>',
              label(750, 700, "Circle area is globally scaled within these 9 methods × 4 panels; it is comparable across the four score columns.", 12, "middle", color="#4b5563"),
              label(750, 728, "Hover a cell or circle for its definition / exact score. Feature coding is a method-level capability, not a claim that every query uses it.", 12, "middle", color="#4b5563"), '</svg>']
    path.write_text("\n".join(parts), encoding="utf-8")


def write_mapping(path):
    lines = ["# Static memory feature coding", "", "This is a multi-label capability matrix. Columns are deliberately non-exclusive; a method can have several features. A yes says the capability can enter the method's normal answer-time path, not that every query invokes it.", "", "## Feature definitions", "", "| Feature | Definition |", "|---|---|"]
    for _, name, desc in FEATURES: lines.append(f"| {name.replace(chr(10), ' ')} | {desc} |")
    lines += ["", "## Method mapping", "", "| Method | " + " | ".join(n.replace(chr(10), " ") for _, n, _ in FEATURES) + " |", "|---|" + "---|"*len(FEATURES)]
    for method, values in METHODS.items(): lines.append("| " + method + " | " + " | ".join("yes" if values[k] else "" for k, _, _ in FEATURES) + " |")
    lines += ["", "## Evidence for the distinctions", "", "- RAPTOR: tree construction with summary nodes and leaf nodes; multi-level representation.", "- Mem0 / mem0_g: LLM extraction and update of memory items; mem0_g additionally searches vector memory and graph relations.", "- MemoryBank: QA-pair, session-summary, and personality documents are jointly retrievable.", "- A-MEM: turn notes, link construction at ingest, and root-search plus linked-neighbor expansion.", "- MemoryOS: short/mid/long-term state, profile/knowledge/historical-page evidence, and explicit time decay.", "- MemoChat: topic-summary, topic-dialog, and recent-dialog blocks are combined in answer evidence.", "- Zep: temporal graph with edges, nodes, raw episodes, and community summaries in one answer context.", "", "The mapping is meant for analysis and is deliberately separated from performance values; revise a cell if an implementation detail is disputed."]
    path.write_text("\n".join(lines)+"\n", encoding="utf-8")


def main():
    p=argparse.ArgumentParser(); p.add_argument("--results-dir", type=Path, default=Path("/raid5/zhiyangli/LLM-KnowledgeArena-Results")); p.add_argument("--output-dir", type=Path); args=p.parse_args()
    out=args.output_dir or args.results_dir/"reports"; out.mkdir(parents=True, exist_ok=True)
    rows=load(args.results_dir/"reports/em_f1_mechanism_points.csv")
    missing=[m for m in METHODS if m not in rows]
    if missing: raise SystemExit(f"missing static-method rows: {missing}")
    svg(out/"static_memory_feature_matrix_f1.svg", rows, "f1")
    svg(out/"static_memory_feature_matrix_em.svg", rows, "em")
    write_mapping(out/"static_memory_feature_matrix_mapping.md")
    with (out/"static_memory_feature_matrix_features.csv").open("w", newline="", encoding="utf-8") as f:
        w=csv.DictWriter(f, ["method"]+[k for k,_,_ in FEATURES]); w.writeheader()
        for method, values in METHODS.items(): w.writerow({"method":method, **values})
    print(f"wrote static memory matrix SVGs, mapping, and CSV to {out}")


if __name__ == "__main__": main()
