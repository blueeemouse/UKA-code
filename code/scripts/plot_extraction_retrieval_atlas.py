#!/usr/bin/env python3
"""Map memory/RAG pipelines by primary extraction product and retriever."""

from __future__ import annotations

import argparse
import csv
import html
from collections import defaultdict
from pathlib import Path

from plot_em_f1_scatter import METHOD_META, PANELS


# A single ``primary`` label is chosen only for positioning.  Hybrid is an
# explicit label, so a multi-path method is not silently coerced into vector or
# graph.  The detailed notes name the additional paths.
EXTRACTION = [
    "Raw turns/chunks", "Enriched turn notes", "Atomic fact memories",
    "Session/topic bundles", "Hierarchical summaries", "Graph representations",
    "Hybrid evidence bundles",
]
RETRIEVAL = [
    "Dense vector", "Vector + rerank", "Dense + link expansion", "Tree retrieval",
    "LLM topic selector", "Graph search", "Vector + graph", "Hybrid multi-store",
]
PIPELINES = {
    "Naive RAG": ("Raw turns/chunks", "Dense vector", "single dense top-k over raw chunks"),
    "Rerank RAG": ("Raw turns/chunks", "Vector + rerank", "dense candidates followed by cross-encoder reranking"),
    "SubQuery RAG": ("Raw turns/chunks", "Dense vector", "subqueries each issue dense retrieval; union is answer context"),
    "Adaptive RAG": ("Raw turns/chunks", "Dense vector", "conditional decomposition/extraction around dense retrieval"),
    "IRCoT": ("Raw turns/chunks", "Dense vector", "retrieve–reason interleaving over raw chunks"),
    "RAT": ("Raw turns/chunks", "Dense vector", "iterative dense retrieval and revision over raw chunks"),
    "ReAct": ("Raw turns/chunks", "Dense vector", "agent loop calls dense retriever over raw chunks"),
    "memgpt_letta": ("Raw turns/chunks", "Dense vector", "archival memory search over retained conversation text"),
    "A-MEM": ("Enriched turn notes", "Dense + link expansion", "dense root-note search, then linked-neighbor expansion"),
    "mem0": ("Atomic fact memories", "Dense vector", "LLM-extracted memory items indexed and searched densely"),
    "memorybank": ("Session/topic bundles", "Dense vector", "retrieves QA-pair, session-summary, and personality documents"),
    "MemoChat": ("Session/topic bundles", "LLM topic selector", "LLM chooses topic memories; evidence includes summary/dialog blocks"),
    "RAPTOR": ("Hierarchical summaries", "Tree retrieval", "tree of leaf texts and summaries"),
    "GraphRAG (MS)": ("Graph representations", "Graph search", "entity/community graph representation and structural search"),
    "mem0_g": ("Hybrid evidence bundles", "Vector + graph", "vector memory results plus graph relations"),
    "zep": ("Hybrid evidence bundles", "Vector + graph", "graph search returns edges, nodes, episodes, and communities"),
    "MemoryOS": ("Hybrid evidence bundles", "Hybrid multi-store", "profile/knowledge/historical-page evidence with multi-store scoring"),
}
COLORS = {"Classic RAG":"#64748b", "Advanced RAG":"#2563eb", "Agentic RAG":"#d97706", "Memory":"#15803d"}


def text(x, y, value, size=12, anchor="start", weight="normal", fill="#111827"):
    return f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" fill="{fill}">{html.escape(str(value))}</text>'


def multi_text(x, y, value, size=10, anchor="middle", weight="normal", fill="#111827"):
    lines=value.split("\n")
    out=[f'<text x="{x}" y="{y-(len(lines)-1)*size*.55}" font-family="Arial, sans-serif" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" fill="{fill}">']
    for i,line in enumerate(lines): out.append(f'<tspan x="{x}" dy="{0 if i==0 else size*1.15}">{html.escape(line)}</tspan>')
    return "".join(out)+"</text>"

def load(path):
    rows=[]
    for r in csv.DictReader(path.open(encoding="utf-8")):
        if r["method"] not in PIPELINES or r["model_size"] not in {"7B","14B"}: continue
        code, family = METHOD_META[r["method"]]
        rows.append({**r, "f1":float(r["f1"]), "code":code, "family":family})
    return rows


def write_svg(path, rows):
    grouped=defaultdict(list)
    for r in rows: grouped[(r["benchmark"],r["model_size"])].append(r)
    lo,hi=min(r["f1"] for r in rows),max(r["f1"] for r in rows)
    W,H=1610,1250; parts=['<svg xmlns="http://www.w3.org/2000/svg" width="1610" height="1250" viewBox="0 0 1610 1250">','<rect width="100%" height="100%" fill="white"/>',text(W/2,34,"Extraction × retrieval pipeline atlas (bubble = F1)",24,"middle","bold"),text(W/2,58,"Coordinates encode the declared primary answer-time path; Hybrid is a first-class category rather than a hidden overlap.",12,"middle",fill="#4b5563")]
    for (bench,model,title),(px,py) in zip(PANELS,[(80,100),(845,100),(80,610),(845,610)]):
        left,top,w,h=px+135,py+30,540,340
        parts += [text(px+390,py-8,title,16,"middle","bold"),f'<rect x="{left}" y="{top}" width="{w}" height="{h}" fill="#fcfcfd" stroke="#64748b"/>']
        for i,xlabel in enumerate(RETRIEVAL):
            x=left+w*(i+.5)/len(RETRIEVAL)
            parts += [f'<line x1="{x}" y1="{top}" x2="{x}" y2="{top+h}" stroke="#e5e7eb"/>',multi_text(x,top+h+22,xlabel.replace(" ","\n"),8,"middle","bold",fill="#374151")]
        for j,ylabel in enumerate(EXTRACTION):
            y=top+h*(j+.5)/len(EXTRACTION)
            parts += [f'<line x1="{left}" y1="{y}" x2="{left+w}" y2="{y}" stroke="#e5e7eb"/>',text(left-7,y+3,ylabel,8,"end","bold",fill="#374151")]
        # deterministic offsets distribute methods sharing a cell.
        cells=defaultdict(list)
        for r in grouped[(bench,model)]:
            ext,ret,_=PIPELINES[r["method"]]; cells[(ext,ret)].append(r)
        for (ext,ret), rs in cells.items():
            xi,yi=RETRIEVAL.index(ret),EXTRACTION.index(ext)
            for n,r in enumerate(sorted(rs,key=lambda z:z["method"])):
                x=left+w*(xi+.5)/len(RETRIEVAL)+((n%3)-1)*17
                y=top+h*(yi+.5)/len(EXTRACTION)+((n//3)-.5)*18
                rad=5+12*(r["f1"]-lo)/(hi-lo) if hi>lo else 10
                color=COLORS[r["family"]]
                parts += [f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{rad:.1f}" fill="{color}" fill-opacity=".68" stroke="{color}" stroke-width="1.3"><title>{html.escape(r["method"])} | extraction: {html.escape(ext)} | retrieval: {html.escape(ret)} | F1={r["f1"]:.3f} | {html.escape(PIPELINES[r["method"]][2])}</title></circle>',text(x,y+3,r["code"],8,"middle","bold","white")]
        parts += [text(left+w/2,top+h+55,"Primary retrieval / candidate selector",10,"middle","bold"),f'<text x="{- (top+h/2)}" y="{left-112}" transform="rotate(-90)" font-family="Arial, sans-serif" font-size="10" text-anchor="middle" font-weight="bold" fill="#111827">Primary extraction product</text>']
    ly=1040
    parts += [text(75,ly,"Color = method family",11,"start","bold")]
    for i,(family,color) in enumerate(COLORS.items()):
        x=220+i*175; parts += [f'<circle cx="{x}" cy="{ly-4}" r="6" fill="{color}"/>',text(x+11,ly,family,10,fill="#374151")]
    parts += [text(W/2,1090,"F1 bubble area uses one global scale across all four panels; compare bubble size between panels directly.",12,"middle",fill="#4b5563"),text(W/2,1120,"This chart is descriptive, not causal: a sparse cell means the pipeline taxonomy has not supplied a matched comparison.",12,"middle",fill="#4b5563"),text(W/2,1150,"The next empirical check is evidence coverage / ranking / truncation from traces, especially for A-MEM, MemoryBank, and Zep.",12,"middle",fill="#4b5563"),'</svg>']
    path.write_text("\n".join(parts),encoding="utf-8")


def write_mapping(path):
    lines=["# Extraction × retrieval pipeline coding","","Each method receives one positioning label for its **primary answer-time path**. `Hybrid` is explicit. The final column records the implementation detail that is intentionally not represented by the two coordinates.","","| Method | Primary extraction product | Primary retrieval / selector | Notes |","|---|---|---|---|"]
    for method,(ext,ret,note) in PIPELINES.items(): lines.append(f"| {method} | {ext} | {ret} | {note} |")
    lines += ["","## Interpretation boundary","","This atlas tests a coarse pipeline hypothesis. It does not assert that all methods in a cell behave equally, nor that a method always uses its primary path on every question. The appropriate follow-up is trace-derived evidence statistics: source coverage, raw/synthesized/graph block share in the final prompt, rank position of gold evidence, and truncation rate.",""]
    path.write_text("\n".join(lines),encoding="utf-8")


def main():
    p=argparse.ArgumentParser(); p.add_argument("--results-dir",type=Path,default=Path("/raid5/zhiyangli/LLM-KnowledgeArena-Results")); p.add_argument("--output-dir",type=Path); args=p.parse_args()
    out=args.output_dir or args.results_dir/"reports"; out.mkdir(parents=True,exist_ok=True)
    rows=load(args.results_dir/"reports/em_f1_points_7b_14b.csv")
    write_svg(out/"extraction_retrieval_pipeline_atlas_f1.svg",rows)
    write_mapping(out/"extraction_retrieval_pipeline_mapping.md")
    with (out/"extraction_retrieval_pipeline_mapping.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,["method","primary_extraction_product","primary_retrieval_selector","notes"]); w.writeheader()
        for method,(ext,ret,note) in PIPELINES.items(): w.writerow({"method":method,"primary_extraction_product":ext,"primary_retrieval_selector":ret,"notes":note})
    print(f"wrote pipeline atlas for {len(rows)} result points to {out}")


if __name__=="__main__": main()
