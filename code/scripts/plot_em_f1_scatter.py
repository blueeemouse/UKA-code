#!/usr/bin/env python3
"""Create dependency-free EM/F1 scatter plots for 7B/14B memory benchmarks."""

from __future__ import annotations

import argparse
import csv
import html
import itertools
import math
import statistics
from collections import defaultdict
from pathlib import Path


METHOD_META = {
    "Naive RAG": ("NV", "Classic RAG"),
    "Rerank RAG": ("RR", "Advanced RAG"),
    "SubQuery RAG": ("SQ", "Advanced RAG"),
    "Adaptive RAG": ("AR", "Advanced RAG"),
    "GraphRAG (MS)": ("GR", "Advanced RAG"),
    "RAPTOR": ("RP", "Advanced RAG"),
    "IRCoT": ("IC", "Agentic RAG"),
    "RAT": ("RT", "Agentic RAG"),
    "ReAct": ("RA", "Agentic RAG"),
    "mem0": ("M0", "Memory"),
    "mem0_g": ("MG", "Memory"),
    "memgpt_letta": ("LT", "Memory"),
    "memorybank": ("MB", "Memory"),
    "zep": ("ZP", "Memory"),
    "A-MEM": ("AM", "Memory"),
    "MemoryOS": ("OS", "Memory"),
    "MemoChat": ("MC", "Memory"),
}
CATEGORY_STYLE = {
    "Classic RAG": ("#546e7a", "circle"),
    "Advanced RAG": ("#1565c0", "square"),
    "Agentic RAG": ("#ef6c00", "triangle"),
    "Memory": ("#2e7d32", "diamond"),
}
PANELS = [
    ("locomo", "7B", "LoCoMo C1–C4 · Qwen2.5-7B"),
    ("locomo", "14B", "LoCoMo C1–C4 · Qwen2.5-14B"),
    ("mab_lme", "7B", "MAB-LME · Qwen2.5-7B"),
    ("mab_lme", "14B", "MAB-LME · Qwen2.5-14B"),
]
LIMITS = {
    "locomo": (0.02, 0.18, 0.10, 0.38),
    "mab_lme": (0.00, 0.29, 0.00, 0.43),
}


def text(x, y, value, size=13, anchor="start", weight="normal", fill="#111827"):
    return (f'<text x="{x}" y="{y}" font-family="DejaVu Sans,Arial,sans-serif" '
            f'font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" '
            f'fill="{fill}">{html.escape(str(value))}</text>')


def marker(x, y, category, *, filled=True, size=7):
    color, shape = CATEGORY_STYLE[category]
    fill = color if filled else "white"
    common = f'fill="{fill}" stroke="{color}" stroke-width="2"'
    if shape == "circle":
        return f'<circle cx="{x}" cy="{y}" r="{size}" {common}/>'
    if shape == "square":
        return f'<rect x="{x-size}" y="{y-size}" width="{2*size}" height="{2*size}" rx="2" {common}/>'
    if shape == "triangle":
        pts = f"{x},{y-size-1} {x-size-1},{y+size} {x+size+1},{y+size}"
        return f'<polygon points="{pts}" {common}/>'
    pts = f"{x},{y-size-2} {x-size-2},{y} {x},{y+size+2} {x+size+2},{y}"
    return f'<polygon points="{pts}" {common}/>'


def load_rows(path: Path):
    rows = []
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["model_size"] not in {"7B", "14B"} or row["method"] not in METHOD_META:
                continue
            code, category = METHOD_META[row["method"]]
            rows.append({**row, "em": float(row["em"]), "f1": float(row["f1"]),
                         "code": code, "category": category, "f1_minus_em": float(row["f1"])-float(row["em"])})
    return rows


def transform(bench, em, f1, x, y, w, h):
    xmin, xmax, ymin, ymax = LIMITS[bench]
    return x + (em-xmin)/(xmax-xmin)*w, y+h-(f1-ymin)/(ymax-ymin)*h


def axes(bench, x, y, w, h):
    xmin, xmax, ymin, ymax = LIMITS[bench]
    parts = []
    xstep = 0.04 if bench == "locomo" else 0.05
    ystep = 0.05
    tick = math.ceil(xmin/xstep)*xstep
    while tick <= xmax + 1e-9:
        px, _ = transform(bench, tick, ymin, x, y, w, h)
        parts += [f'<line x1="{px}" y1="{y}" x2="{px}" y2="{y+h}" stroke="#e5e7eb"/>',
                  text(px, y+h+20, f"{tick:.2f}", 10, "middle", fill="#6b7280")]
        tick += xstep
    tick = math.ceil(ymin/ystep)*ystep
    while tick <= ymax + 1e-9:
        _, py = transform(bench, xmin, tick, x, y, w, h)
        parts += [f'<line x1="{x}" y1="{py}" x2="{x+w}" y2="{py}" stroke="#e5e7eb"/>',
                  text(x-8, py+4, f"{tick:.2f}", 10, "end", fill="#6b7280")]
        tick += ystep
    # F1=EM+0.10 and +0.20 iso-gap guides make output-style differences visible.
    for gap in (0.10, 0.20):
        candidates = []
        for ex in (xmin, xmax):
            fy = ex + gap
            if ymin <= fy <= ymax:
                candidates.append(transform(bench, ex, fy, x, y, w, h))
        for fy in (ymin, ymax):
            ex = fy-gap
            if xmin <= ex <= xmax:
                candidates.append(transform(bench, ex, fy, x, y, w, h))
        if len(candidates) >= 2:
            (x1,y1),(x2,y2)=candidates[:2]
            parts.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#9ca3af" stroke-dasharray="5 5"/>')
            parts.append(text(x2-4, y2-5, f"F1−EM={gap:.1f}", 9, "end", fill="#6b7280"))
    parts += [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="none" stroke="#374151"/>',
              text(x+w/2, y+h+43, "Exact match", 12, "middle", "bold"),
              text(x-43, y+h/2, "F1", 12, "middle", "bold")]
    return parts


def legend(x, y):
    parts=[]
    for i,(method,(code,category)) in enumerate(METHOD_META.items()):
        col,row=i%3,i//3
        xx,yy=x+col*185,y+row*22
        parts += [marker(xx,yy-4,category,size=5), text(xx+11,yy,f"{code} {method}",10,fill="#374151")]
    return parts


def write_scatter(path, rows):
    lookup={(r["benchmark"],r["model_size"]):[] for r in rows}
    for r in rows: lookup[(r["benchmark"],r["model_size"])].append(r)
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="1420" height="1120" viewBox="0 0 1420 1120">',
           '<rect width="100%" height="100%" fill="white"/>',
           text(710,34,"EM–F1 method landscape",24,"middle","bold"),
           text(710,58,"Color/shape = declared method family; dashed guides = F1−EM gap",13,"middle",fill="#4b5563")]
    positions=[(85,95),(750,95),(85,535),(750,535)]
    for (bench,model,title),(px,py) in zip(PANELS,positions):
        parts.append(text(px+260,py-15,title,17,"middle","bold"))
        parts += axes(bench,px,py,520,310)
        for r in lookup[(bench,model)]:
            x,y=transform(bench,r["em"],r["f1"],px,py,520,310)
            parts += [marker(x,y,r["category"]), text(x+9,y-8,r["code"],10,weight="bold",fill=CATEGORY_STYLE[r["category"]][0]),
                      f'<title>{html.escape(r["method"])}: EM={r["em"]:.3f}, F1={r["f1"]:.3f}</title>']
    parts += legend(395,925)
    parts += [text(710,1085,"LoCoMo axes are shared across its two panels; MAB-LME axes are shared across its two panels.",12,"middle",fill="#4b5563"),"</svg>"]
    path.write_text("\n".join(parts),encoding="utf-8")


def write_trajectories(path, rows):
    lookup={(r["benchmark"],r["method"],r["model_size"]):r for r in rows}
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="1420" height="700" viewBox="0 0 1420 700">',
           '<rect width="100%" height="100%" fill="white"/>',
           text(710,34,"EM–F1 trajectories: Qwen2.5 7B → 14B",24,"middle","bold"),
           text(710,58,"Hollow marker = 7B; filled marker = 14B",13,"middle",fill="#4b5563")]
    for bench,title,px in [("locomo","LoCoMo C1–C4",85),("mab_lme","MAB-LME",750)]:
        py=105
        parts.append(text(px+260,py-16,title,18,"middle","bold")); parts += axes(bench,px,py,520,330)
        for method,(code,category) in METHOD_META.items():
            a,b=lookup[(bench,method,"7B")],lookup[(bench,method,"14B")]
            x1,y1=transform(bench,a["em"],a["f1"],px,py,520,330); x2,y2=transform(bench,b["em"],b["f1"],px,py,520,330)
            color=CATEGORY_STYLE[category][0]
            parts += [f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="2" opacity="0.75"/>',
                      marker(x1,y1,category,filled=False,size=6),marker(x2,y2,category,filled=True,size=6),
                      text(x2+8,y2-7,code,10,weight="bold",fill=color)]
    parts += legend(395,505)
    parts += [text(710,665,"Direction combines answer-model scaling with any model-dependent memory construction/retrieval changes.",12,"middle",fill="#4b5563"),"</svg>"]
    path.write_text("\n".join(parts),encoding="utf-8")


def pearson(xs,ys):
    mx,my=statistics.mean(xs),statistics.mean(ys)
    num=sum((x-mx)*(y-my) for x,y in zip(xs,ys)); den=math.sqrt(sum((x-mx)**2 for x in xs)*sum((y-my)**2 for y in ys))
    return num/den


def write_analysis(path, rows):
    panels={(b,m):[r for r in rows if r["benchmark"]==b and r["model_size"]==m] for b,m,_ in PANELS}
    out=["# EM–F1 散点与聚类初步分析","",
         "> 本分析只使用 Qwen2.5 7B/14B；LoCoMo 只含 C1--C4。类别颜色来自预先声明的方法范式，不是由散点坐标反推。","",
         "## 面板统计","","| Benchmark | Model | Pearson r(EM,F1) |","|---|---:|---:|"]
    for b,m,title in PANELS:
        rs=panels[(b,m)]; out.append(f"| {title.split(' · ')[0]} | {m} | {pearson([r['em'] for r in rs],[r['f1'] for r in rs]):.3f} |")
    out += ["","## 类别中心与离散度","",
            "离散度是在每个面板坐标范围归一化后，到类别中心的平均欧氏距离；越小表示该类别越紧密。","",
            "统计时将 Classic/Advanced 合并为 RAG，以避免 Classic RAG 只有一个样本。","",
            "| Benchmark | Model | Category | n | Mean EM | Mean F1 | Mean F1−EM | Dispersion |","|---|---:|---|---:|---:|---:|---:|---:|"]
    for b,m,title in PANELS:
        xmin,xmax,ymin,ymax=LIMITS[b]
        groups = {
            "RAG": [r for r in panels[(b,m)] if r["category"] in {"Classic RAG", "Advanced RAG"}],
            "Agentic RAG": [r for r in panels[(b,m)] if r["category"] == "Agentic RAG"],
            "Memory": [r for r in panels[(b,m)] if r["category"] == "Memory"],
        }
        for cat,rs in groups.items():
            ce,cf=statistics.mean(r["em"] for r in rs),statistics.mean(r["f1"] for r in rs)
            disp=statistics.mean(math.hypot((r["em"]-ce)/(xmax-xmin),(r["f1"]-cf)/(ymax-ymin)) for r in rs) if len(rs)>1 else 0
            out.append(f"| {title.split(' · ')[0]} | {m} | {cat} | {len(rs)} | {ce:.3f} | {cf:.3f} | {statistics.mean(r['f1_minus_em'] for r in rs):.3f} | {disp:.3f} |")
    # Average normalized distance across all four panels identifies stable neighbors.
    pair_stats=[]
    for a,b in itertools.combinations(METHOD_META,2):
        ds=[]
        for bench,model,_ in PANELS:
            aa=next(r for r in panels[(bench,model)] if r["method"]==a); bb=next(r for r in panels[(bench,model)] if r["method"]==b)
            xmin,xmax,ymin,ymax=LIMITS[bench]
            ds.append(math.hypot((aa["em"]-bb["em"])/(xmax-xmin),(aa["f1"]-bb["f1"])/(ymax-ymin)))
        pair_stats.append((statistics.mean(ds),a,b))
    out += ["","## 四个面板中最稳定的近邻方法对","",
            "| Pair | Mean normalized distance | Same declared category? |","|---|---:|---|"]
    for dist,a,b in sorted(pair_stats)[:12]:
        out.append(f"| {a} ↔ {b} | {dist:.3f} | {'yes' if METHOD_META[a][1]==METHOD_META[b][1] else 'no'} |")
    out += ["","## 解读边界","",
            "- EM 与 F1 若高度相关，主要轴往往是整体性能高低；肉眼看到的簇不一定代表架构机制相同。",
            "- `F1−EM` 方向反映部分匹配多、精确命中少的程度，也可能受答案长度、简化器和输出风格影响。",
            "- Memory 类内部实现差异很大；若其离散度高于 RAG，不应强行解释为单一 memory 簇。",
            "- 真正寻找“根本原因”时，下一步应把点的颜色换成可测机制变量，例如检索单位粒度、是否摘要、是否保留原文、answer context token 数。","",
            "## 文件","","- `em_f1_scatter_7b_14b.svg`：四面板散点图","- `em_f1_trajectories_7b_to_14b.svg`：7B→14B 轨迹图","- `em_f1_points_7b_14b.csv`：绘图数据与来源","" ]
    path.write_text("\n".join(out),encoding="utf-8")


def main():
    p=argparse.ArgumentParser(); p.add_argument("--results-dir",type=Path,default=Path("/raid5/zhiyangli/LLM-KnowledgeArena-Results")); p.add_argument("--output-dir",type=Path); args=p.parse_args()
    out=args.output_dir or args.results_dir/"reports"; out.mkdir(parents=True,exist_ok=True)
    rows=load_rows(args.results_dir/"reports/model_scaling_7b_14b_70b.csv")
    fields=["benchmark","model_size","method","code","category","em","f1","f1_minus_em","run_id","report_file","trace_file"]
    with (out/"em_f1_points_7b_14b.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fields); w.writeheader(); w.writerows({k:r[k] for k in fields} for r in rows)
    write_scatter(out/"em_f1_scatter_7b_14b.svg",rows); write_trajectories(out/"em_f1_trajectories_7b_to_14b.svg",rows); write_analysis(out/"em_f1_cluster_analysis.md",rows)
    print(f"wrote {len(rows)} points, 2 SVGs, CSV, and analysis Markdown to {out}")


if __name__ == "__main__": main()
