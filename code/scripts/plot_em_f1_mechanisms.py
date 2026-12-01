#!/usr/bin/env python3
"""Re-color EM/F1 scatter plots by operational mechanism variables."""

from __future__ import annotations

import argparse
import csv
import html
import math
import statistics
from collections import defaultdict
from pathlib import Path

from plot_em_f1_scatter import LIMITS, METHOD_META, PANELS, axes, transform, text


MECHANISMS = {
    "query_time_adaptivity": {
        "title": "Query-time Adaptivity",
        "bins": ["Static", "Conditional", "Iterative", "Agentic"],
        "values": {
            "Naive RAG":"Static", "Rerank RAG":"Static", "GraphRAG (MS)":"Static", "RAPTOR":"Static",
            "mem0":"Static", "mem0_g":"Static", "memorybank":"Static", "zep":"Static", "A-MEM":"Static", "MemoryOS":"Static", "MemoChat":"Static",
            "Adaptive RAG":"Conditional", "SubQuery RAG":"Conditional",
            "IRCoT":"Iterative", "RAT":"Iterative", "ReAct":"Agentic", "memgpt_letta":"Agentic",
        },
        "rationale": "Static=一次固定检索；Conditional=按问题/复杂度路由或分解；Iterative=多轮检索/修订；Agentic=工具/记忆动作由 agent loop 动态决定。",
    },
    "evidence_feedback_closure": {
        "title": "Evidence Feedback Closure",
        "bins": ["Open-loop", "Rerank-only", "Evidence-conditioned", "Full loop"],
        "values": {
            "Naive RAG":"Open-loop", "SubQuery RAG":"Open-loop", "GraphRAG (MS)":"Open-loop", "RAPTOR":"Open-loop",
            "mem0":"Open-loop", "mem0_g":"Open-loop", "memorybank":"Open-loop", "zep":"Open-loop", "A-MEM":"Open-loop", "MemoryOS":"Open-loop", "MemoChat":"Open-loop",
            "Rerank RAG":"Rerank-only", "Adaptive RAG":"Evidence-conditioned", "IRCoT":"Evidence-conditioned",
            "RAT":"Full loop", "ReAct":"Full loop", "memgpt_letta":"Full loop",
        },
        "rationale": "Open-loop=前一轮证据不改变下一步；Rerank-only=只在候选内排序；Evidence-conditioned=证据生成后续 query；Full loop=动作/观察/推理反复闭环。",
    },
    "representation_transformation": {
        "title": "Evidence Representation (mutually exclusive)",
        "bins": ["Raw-preserving", "Synthesized", "Structured-relational"],
        "values": {
            "memgpt_letta":"Raw-preserving",
            "Naive RAG":"Raw-preserving", "Rerank RAG":"Raw-preserving", "SubQuery RAG":"Raw-preserving", "Adaptive RAG":"Raw-preserving", "IRCoT":"Raw-preserving", "RAT":"Raw-preserving", "ReAct":"Raw-preserving",
            "RAPTOR":"Synthesized", "mem0":"Synthesized", "memorybank":"Synthesized", "A-MEM":"Synthesized", "MemoryOS":"Synthesized", "MemoChat":"Synthesized",
            "GraphRAG (MS)":"Structured-relational", "mem0_g":"Structured-relational", "zep":"Structured-relational",
        },
        "rationale": "这里按回答阶段实际看到的证据形态互斥划分：Raw-preserving=原始 session/turn 文本；Synthesized=摘要/事实/note/tree summary；Structured-relational=实体、关系或时序图。Indexed 不再作为同层类别，因为它是存储/检索操作，任何三类都可能同时被 indexed。",
    },
    "intelligence_placement": {
        "title": "Intelligence Placement",
        "bins": ["Build-time heavy", "Query-time heavy", "Balanced"],
        "values": {
            "RAPTOR":"Build-time heavy", "mem0":"Build-time heavy", "mem0_g":"Build-time heavy", "memorybank":"Build-time heavy", "MemoryOS":"Build-time heavy", "MemoChat":"Build-time heavy", "zep":"Build-time heavy", "A-MEM":"Build-time heavy",
            "Rerank RAG":"Query-time heavy", "SubQuery RAG":"Query-time heavy", "Adaptive RAG":"Query-time heavy", "IRCoT":"Query-time heavy", "RAT":"Query-time heavy", "ReAct":"Query-time heavy",
            "Naive RAG":"Balanced", "GraphRAG (MS)":"Balanced", "memgpt_letta":"Balanced",
        },
        "rationale": "Build-time heavy=写入/抽取/摘要/建图承担主要加工；Query-time heavy=查询时分解、重排、推理或多步搜索承担主要加工；Balanced=两侧都没有绝对主导。",
    },
}
COLORS=["#1565c0","#ef6c00","#2e7d32","#c62828"]
SHAPES=["circle","square","triangle","diamond"]


def mech_marker(x,y,i,filled=True,size=7):
    color=COLORS[i%len(COLORS)]; shape=SHAPES[i%len(SHAPES)]; fill=color if filled else "white"; common=f'fill="{fill}" stroke="{color}" stroke-width="2"'
    if shape=="circle": return f'<circle cx="{x}" cy="{y}" r="{size}" {common}/>'
    if shape=="square": return f'<rect x="{x-size}" y="{y-size}" width="{2*size}" height="{2*size}" rx="2" {common}/>'
    if shape=="triangle": return f'<polygon points="{x},{y-size-1} {x-size-1},{y+size} {x+size+1},{y+size}" {common}/>'
    return f'<polygon points="{x},{y-size-2} {x-size-2},{y} {x},{y+size+2} {x+size+2},{y}" {common}/>'


def load_rows(path):
    rows=[]
    for r in csv.DictReader(path.open(encoding="utf-8")):
        if r["model_size"] not in {"7B","14B"} or r["method"] not in METHOD_META: continue
        rows.append({**r,"em":float(r["em"]),"f1":float(r["f1"]),"f1_minus_em":float(r["f1"])-float(r["em"]),"code":METHOD_META[r["method"]][0]})
    return rows


def legend(x,y,bins):
    out=[]
    for i,b in enumerate(bins):
        xx=x+i*130; out += [mech_marker(xx,y-4,i,size=5),text(xx+10,y,b,10,fill="#374151")]
    return out


def write_svg(path, rows, key, meta):
    lookup=defaultdict(list)
    for r in rows: lookup[(r["benchmark"],r["model_size"])].append(r)
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="1420" height="1120" viewBox="0 0 1420 1120">','<rect width="100%" height="100%" fill="white"/>',text(710,34,f"EM–F1 by {meta['title']}",24,"middle","bold"),text(710,58,meta["rationale"],12,"middle",fill="#4b5563")]
    for (bench,model,title),(px,py) in zip(PANELS,[(85,95),(750,95),(85,535),(750,535)]):
        parts.append(text(px+260,py-15,title,17,"middle","bold")); parts += axes(bench,px,py,520,310)
        for r in lookup[(bench,model)]:
            b=meta["values"][r["method"]]; i=meta["bins"].index(b); x,y=transform(bench,r["em"],r["f1"],px,py,520,310)
            parts += [mech_marker(x,y,i),text(x+9,y-8,r["code"],10,"start","bold",COLORS[i]),f'<title>{html.escape(r["method"])} [{html.escape(b)}]: EM={r["em"]:.3f}, F1={r["f1"]:.3f}</title>']
    parts += legend(440,925,meta["bins"])
    parts += [text(710,1000,"类别由方法机制定义，不是由 EM/F1 聚类算法自动推断。",12,"middle",fill="#4b5563"),text(710,1030,"下一步可把点按 context 形态、检索粒度、token 与 recall 重新着色。",12,"middle",fill="#4b5563"),"</svg>"]
    path.write_text("\n".join(parts),encoding="utf-8")


def write_analysis(path,rows):
    out=["# 机制变量重新着色：EM–F1 分析","","这是一版可审计的人工 taxonomy：分档基于当前方法说明、运行逻辑和 trace 形态；并非模型从性能坐标反推的类别。","", "## 分档定义"]
    for key,m in MECHANISMS.items():
        out += [f"### {m['title']}","",m["rationale"],"","| Bin | Methods |","|---|---|"]
        for b in m["bins"]:
            out.append(f"| {b} | {', '.join(k for k,v in m['values'].items() if v==b)} |")
    out += ["","## 各机制分档的 EM/F1 中心与离散度","","离散度是在每个 benchmark/model 面板内按坐标范围归一化后，到该分档中心的平均欧氏距离。","", "| Axis | Benchmark | Model | Bin | n | Mean EM | Mean F1 | Mean F1−EM | Dispersion |","|---|---|---:|---|---:|---:|---:|---:|---:|"]
    for key,m in MECHANISMS.items():
        for bench,model,title in PANELS:
            rs=[r for r in rows if r["benchmark"]==bench and r["model_size"]==model]
            xmin,xmax,ymin,ymax=LIMITS[bench]
            for b in m["bins"]:
                sub=[r for r in rs if m["values"][r["method"]]==b]
                ce,cf=statistics.mean(r["em"] for r in sub),statistics.mean(r["f1"] for r in sub)
                disp=statistics.mean(math.hypot((r["em"]-ce)/(xmax-xmin),(r["f1"]-cf)/(ymax-ymin)) for r in sub) if len(sub)>1 else 0
                out.append(f"| {m['title']} | {title.split(' · ')[0]} | {model} | {b} | {len(sub)} | {ce:.3f} | {cf:.3f} | {statistics.mean(r['f1_minus_em'] for r in sub):.3f} | {disp:.3f} |")
    out += ["","## 解释建议","","- LoCoMo 的点云比 MAB-LME 更容易拉开；LME 上不同机制分档中心更容易重叠，因此仅靠 EM/F1 很难识别架构差异。","- 旧版 representation 的 `Indexed` 与 `Synthesized` 不是同一层概念，确实可能重叠；本版已将 Indexed 移出互斥轴，改按回答阶段的最终证据形态分为 Raw-preserving / Synthesized / Structured-relational。","- Evidence feedback closure 与 intelligence placement 目前更适合作为解释性标签，而不是主结论：它们的分档依赖实现细节，且在 LoCoMo-7B 上组内离散度很大。","- 二维图把 query-time adaptivity × evidence representation 组成机制区域，并用点大小编码面板内性能；它比单轴均值更适合观察‘高性能点是否集中在某个区域’。","- `F1−EM` 是有用的第二解释轴：它可能对应证据部分命中、答案改写/长度和简化器敏感性，不应直接当作 retrieval quality。","","## 文件"]
    for key,m in MECHANISMS.items(): out.append(f"- `{key}.svg`：{m['title']} 重新着色散点图")
    out += ["- `em_f1_mechanism_2d_em.svg` / `em_f1_mechanism_2d_f1.svg`：adaptivity × evidence representation 二维区域图，点大小分别为 EM/F1"]
    out += ["- `em_f1_mechanism_points.csv`：每个点的四轴 taxonomy、分数与来源",""]
    path.write_text("\n".join(out),encoding="utf-8")


def write_2d_mechanism_svg(path, rows, metric):
    """Put methods into adaptivity × evidence-representation cells.

    The cell is categorical; marker area encodes the selected metric.  This
    keeps the mechanism assignment separate from the performance encoding.
    """
    xbins = MECHANISMS["query_time_adaptivity"]["bins"]
    ybins = MECHANISMS["representation_transformation"]["bins"]
    lookup = defaultdict(list)
    for r in rows:
        lookup[(r["benchmark"], r["model_size"])].append(r)
    W, H = 1420, 1120
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1420" height="1120" viewBox="0 0 1420 1120">',
             '<rect width="100%" height="100%" fill="white"/>',
             text(710, 34, f"{metric.upper()} by mechanism region", 24, "middle", "bold"),
             text(710, 58, "横轴：Query-time adaptivity；纵轴：最终证据 representation；点大小：该面板中的性能", 12, "middle", fill="#4b5563")]
    x0, y0, cw, ch = 130, 100, 520, 320
    for (bench, model, title), (px, py) in zip(PANELS, [(85, 95), (750, 95), (85, 535), (750, 535)]):
        parts.append(text(px + 260, py - 15, title, 17, "middle", "bold"))
        left, top, width, height = px + 70, py + 25, 430, 230
        parts.append(f'<rect x="{left}" y="{top}" width="{width}" height="{height}" fill="#fafafa" stroke="#9ca3af"/>')
        for i, xb in enumerate(xbins):
            x = left + width * (i + .5) / len(xbins)
            parts.append(f'<line x1="{x}" y1="{top}" x2="{x}" y2="{top+height}" stroke="#e5e7eb"/>')
            parts.append(text(x, top + height + 20, xb, 10, "middle", "bold"))
        for j, yb in enumerate(ybins):
            y = top + height * (j + .5) / len(ybins)
            parts.append(f'<line x1="{left}" y1="{y}" x2="{left+width}" y2="{y}" stroke="#e5e7eb"/>')
            parts.append(text(left - 8, y + 4, yb, 10, "end", "bold"))
        rs = lookup[(bench, model)]
        vals = [r[metric] for r in rs]
        lo, hi = min(vals), max(vals)
        for r in rs:
            xi = xbins.index(r["query_time_adaptivity"]); yi = ybins.index(r["representation_transformation"])
            x = left + width * (xi + .5) / len(xbins)
            y = top + height * (yi + .5) / len(ybins)
            # deterministic jitter prevents same-cell labels from hiding each other
            jitter = ((sum(ord(c) for c in r["method"]) % 17) - 8) * 1.8
            x += jitter; y += (((sum(ord(c) for c in r["method"]) // 17) % 13) - 6) * 1.5
            norm = (r[metric] - lo) / (hi - lo) if hi > lo else .5
            rad = 5 + 11 * norm
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{rad:.1f}" fill="#2563eb" fill-opacity=".60" stroke="#1e3a8a" stroke-width="1.2"><title>{html.escape(r["method"])}: {metric.upper()}={r[metric]:.3f}</title></circle>')
            parts.append(text(x + rad + 2, y - rad - 1, r["code"], 9, "start", "bold", "#1f2937"))
        parts.append(text(left + width/2, top + height + 43, "Query-time adaptivity", 11, "middle"))
        parts.append(text(left - 58, top + height/2, "Evidence representation", 11, "middle"))
    parts += [text(710, 1000, "同一区域内的点大小可直接比较；区域之间的空白也携带信息。", 12, "middle", fill="#4b5563"),
              text(710, 1030, "大小按各 panel 内 min–max 归一化，不用于跨 panel 比较绝对数值。", 12, "middle", fill="#4b5563"), "</svg>"]
    path.write_text("\n".join(parts), encoding="utf-8")


def main():
    p=argparse.ArgumentParser(); p.add_argument("--results-dir",type=Path,default=Path("/raid5/zhiyangli/LLM-KnowledgeArena-Results")); p.add_argument("--output-dir",type=Path); args=p.parse_args(); out=args.output_dir or args.results_dir/"reports"; out.mkdir(parents=True,exist_ok=True)
    rows=load_rows(args.results_dir/"reports/em_f1_points_7b_14b.csv")
    fields=["benchmark","model_size","method","code","em","f1","f1_minus_em","query_time_adaptivity","evidence_feedback_closure","representation_transformation","intelligence_placement","run_id","report_file","trace_file"]
    for r in rows:
        for k,m in MECHANISMS.items(): r[k]=m["values"][r["method"]]
    with (out/"em_f1_mechanism_points.csv").open("w",newline="",encoding="utf-8") as f: csv.DictWriter(f,fields).writeheader(); csv.DictWriter(f,fields).writerows({k:r[k] for k in fields} for r in rows)
    for key,m in MECHANISMS.items(): write_svg(out/f"em_f1_mechanism_{key}.svg",rows,key,m)
    write_2d_mechanism_svg(out/"em_f1_mechanism_2d_em.svg", rows, "em")
    write_2d_mechanism_svg(out/"em_f1_mechanism_2d_f1.svg", rows, "f1")
    write_analysis(out/"em_f1_mechanism_analysis.md",rows); print(f"wrote {len(rows)} points, 4 SVGs, CSV, and analysis Markdown to {out}")


if __name__=="__main__": main()
