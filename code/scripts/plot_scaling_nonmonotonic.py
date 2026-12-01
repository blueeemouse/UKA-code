#!/usr/bin/env python3
"""Figures/tables for non-monotonic model-size scaling."""

from __future__ import annotations

import argparse
import csv
import html
from pathlib import Path

METHODS = [
    "Naive RAG", "Rerank RAG", "SubQuery RAG", "Adaptive RAG", "GraphRAG (MS)", "RAPTOR",
    "IRCoT", "RAT", "ReAct", "mem0", "mem0_g", "memgpt_letta", "memorybank", "zep", "A-MEM", "MemoryOS", "MemoChat",
]
MODELS = ["7B", "14B", "70B"]
HIGHLIGHT = {"Rerank RAG":"#1565c0", "IRCoT":"#ef6c00", "memorybank":"#2e7d32", "A-MEM":"#7b1fa2", "mem0":"#c62828", "ReAct":"#00838f"}
ABBR = {"Naive RAG":"Naive", "Rerank RAG":"Rerank", "SubQuery RAG":"SubQuery", "Adaptive RAG":"Adaptive", "GraphRAG (MS)":"GraphRAG", "RAPTOR":"RAPTOR", "IRCoT":"IRCoT", "RAT":"RAT", "ReAct":"ReAct", "mem0":"mem0", "mem0_g":"mem0_g", "memgpt_letta":"Letta", "memorybank":"MemoryBank", "zep":"Zep", "A-MEM":"A-MEM", "MemoryOS":"MemoryOS", "MemoChat":"MemoChat"}


def tx(x, y, s, size=12, anchor="start", weight="normal", fill="#111827"):
    return f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" fill="{fill}">{html.escape(str(s))}</text>'


def load(path):
    rows = {}
    for r in csv.DictReader(path.open(encoding="utf-8")):
        rows[(r["benchmark"], r["method"], r["model_size"])] = r
    return rows


def usable(rows, bench, method, model):
    r = rows.get((bench, method, model))
    if not r or r.get("valid_for_scaling") != "True": return None
    return r


def trajectory_svg(path, rows):
    W,H=1540,820; parts=['<svg xmlns="http://www.w3.org/2000/svg" width="1540" height="820" viewBox="0 0 1540 820">','<rect width="100%" height="100%" fill="white"/>',tx(W/2,34,"F1 scaling trajectories",24,"middle","bold"),tx(W/2,58,"Six selected representative methods",13,"middle","normal","#4b5563")]
    for bench,title,x0 in [("locomo","LoCoMo (C1–C4)",70),("mab_lme","MAB-LME",790)]:
        left,top,w,h=x0+65,105,570,430; bottom=top+h
        parts.append(tx(x0+w/2,88,title,18,"middle","bold"))
        for tick in [0,.1,.2,.3,.4]:
            y=bottom-tick/.45*h; parts += [f'<line x1="{left}" y1="{y}" x2="{left+w}" y2="{y}" stroke="#e5e7eb"/>',tx(left-9,y+4,f"{tick:.1f}",10,"end","normal","#6b7280")]
        xs={m:left+i*w/2 for i,m in enumerate(MODELS)}
        for i,m in enumerate(MODELS): parts += [tx(xs[m],bottom+23,m,12,"middle","bold"),f'<line x1="{xs[m]}" y1="{top}" x2="{xs[m]}" y2="{bottom}" stroke="#f1f5f9"/>']
        # Keep only the deliberately selected representative trajectories.
        for method in HIGHLIGHT:
            points=[]
            for model in MODELS:
                r=usable(rows,bench,method,model)
                if r: points.append((xs[model],bottom-float(r["f1"])/.45*h,float(r["f1"]),model))
            if len(points)>1:
                color=HIGHLIGHT.get(method,"#cbd5e1"); sw=3 if method in HIGHLIGHT else 1.2; opacity="1" if method in HIGHLIGHT else ".9"
                parts.append(f'<polyline points="{" ".join(f"{x},{y}" for x,y,_,_ in points)}" fill="none" stroke="{color}" stroke-width="{sw}" stroke-opacity="{opacity}" stroke-linejoin="round"/>')
            for x,y,val,model in points:
                color=HIGHLIGHT.get(method,"#cbd5e1"); rad=5 if method in HIGHLIGHT else 2.7
                parts.append(f'<circle cx="{x}" cy="{y}" r="{rad}" fill="{color}" stroke="white" stroke-width="1"><title>{html.escape(method)} {model}: F1={val:.3f}</title></circle>')
                if method in HIGHLIGHT: parts.append(tx(x+7,y-7,f"{val:.3f}",9,"start","bold",color))
        parts.append(tx(left+w/2,bottom+50,"Model size",11,"middle","bold"))
    ly=630; parts.append(tx(70,ly,"Highlighted:",11,"start","bold"))
    for i,(m,c) in enumerate(HIGHLIGHT.items()):
        x=155+(i%3)*190; y=ly+(i//3)*25; parts += [f'<line x1="{x}" y1="{y-4}" x2="{x+22}" y2="{y-4}" stroke="{c}" stroke-width="3"/>',tx(x+30,y,ABBR[m],11)]
    parts += ['</svg>']
    path.write_text("\n".join(parts),encoding="utf-8")


def color_delta(v):
    if v is None: return "#e5e7eb"
    # symmetric, saturating scale at ±0.18
    t=max(-1,min(1,v/.18))
    if t >= 0:
        a,b=(239,246,255),(30,102,190); u=t
    else:
        a,b=(254,242,242),(190,30,45); u=-t
    rgb=tuple(round(x+(y-x)*u) for x,y in zip(a,b)); return "#%02x%02x%02x"%rgb


def heatmap_svg(path, rows):
    cols=[("locomo","7B","LoCoMo 7→14"),("locomo","14B","LoCoMo 14→70"),("mab_lme","7B","MAB 7→14"),("mab_lme","14B","MAB 14→70")]
    left,top,labelw,cellw,cellh=225,100,170,190,34; W,H=1250,850
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="1250" height="850" viewBox="0 0 1250 850">','<rect width="100%" height="100%" fill="white"/>',tx(W/2,34,"ΔF1 across model sizes",24,"middle","bold"),tx(W/2,58,"Blue = improvement; red = degradation; gray = missing or excluded result",13,"middle","normal","#4b5563")]
    for j,(_,_,name) in enumerate(cols): parts.append(tx(left+labelw+j*cellw+cellw/2,top-19,name,12,"middle","bold"))
    for i,m in enumerate(METHODS):
        y=top+i*cellh; parts.append(tx(left+labelw-10,y+22,ABBR[m],12,"end","bold" if m in HIGHLIGHT else "normal"))
        for j,(b,a,name) in enumerate(cols):
            c,d=usable(rows,b,m,a),usable(rows,b,m,MODELS[MODELS.index(a)+1])
            val=None if not c or not d else float(d["f1"])-float(c["f1"])
            x=left+labelw+j*cellw; fill=color_delta(val); label="—" if val is None else f"{val:+.3f}"
            parts += [f'<rect x="{x}" y="{y}" width="{cellw-5}" height="{cellh-4}" rx="3" fill="{fill}" stroke="#ffffff"/>',tx(x+(cellw-5)/2,y+21,label,11,"middle","bold" if val is not None else "normal","#111827" if val is not None else "#6b7280")]
    parts += [tx(left+labelw+2*cellw,top+len(METHODS)*cellh+35,"ΔF1 = later model F1 − earlier model F1",11,"middle","bold"),tx(W/2,top+len(METHODS)*cellh+75,"LoCoMo: 16 comparable methods (mem0_g lacks 70B); MAB-LME: 16 (mem0_g missing; Zep 70B included).",12,"middle","normal","#4b5563"),'</svg>']
    path.write_text("\n".join(parts),encoding="utf-8")


def table_md(path, rows):
    def vals(b,m):
        return ["—" if not (r:=usable(rows,b,m,s)) else f'{float(r["f1"]):.3f}' for s in MODELS]
    def mono(b,m):
        a=[usable(rows,b,m,s) for s in MODELS]
        if not all(a): return "不可比"
        v=[float(x["f1"]) for x in a]; return "是" if v[0] <= v[1] <= v[2] else "否"
    out=["# Scaling tables", "", "## Monotonicity counts", "", "| Benchmark | Comparable methods | Monotonic 7B→14B→70B |", "|---|---:|---:|"]
    for b,name in [("locomo","LoCoMo"),("mab_lme","MAB-LME")]:
        comp=sum(all(usable(rows,b,m,s) for s in MODELS) for m in METHODS); mon=sum(mono(b,m)=="是" for m in METHODS)
        out.append(f"| {name} | {comp} | {mon} |")
    out += ["", "## Representative trajectories", "", "| Method | LoCoMo 7B→14B→70B | MAB-LME 7B→14B→70B |", "|---|---|---|"]
    for m in ["Rerank RAG","IRCoT","memorybank","A-MEM","mem0","ReAct","RAT"]:
        out.append(f"| {ABBR[m]} | {'→'.join(vals('locomo',m))} | {'→'.join(vals('mab_lme',m))} |")
    out += ["", "## Full ΔF1 table", "", "| Method | LoCoMo 7→14 | LoCoMo 14→70 | MAB 7→14 | MAB 14→70 |", "|---|---:|---:|---:|---:|"]
    for m in METHODS:
        cells=[]
        for b,a in [("locomo","7B"),("locomo","14B"),("mab_lme","7B"),("mab_lme","14B")]:
            nxt=MODELS[MODELS.index(a)+1]; x,y=usable(rows,b,m,a),usable(rows,b,m,nxt); cells.append("—" if not x or not y else f'{float(y["f1"])-float(x["f1"]):+.3f}')
        out.append("| " + ABBR[m] + " | " + " | ".join(cells) + " |")
    out += ["", "`—` means no comparable result; Zep 70B is included as the Llama-3-70B result under its documented implementation condition.", ""]
    path.write_text("\n".join(out),encoding="utf-8")


def main():
    p=argparse.ArgumentParser(); p.add_argument("--results-dir",type=Path,default=Path("/raid5/zhiyangli/LLM-KnowledgeArena-Results")); p.add_argument("--output-dir",type=Path); args=p.parse_args(); out=args.output_dir or args.results_dir/"reports"; out.mkdir(parents=True,exist_ok=True)
    rows=load(out/"model_scaling_7b_14b_70b.csv")
    trajectory_svg(out/"scaling_trajectory_small_multiples.svg",rows)
    trajectory_svg(out/"model_scaling_f1_lines.svg",rows)
    heatmap_svg(out/"scaling_delta_f1_heatmap.svg",rows); table_md(out/"scaling_tables.md",rows)
    print(f"wrote trajectory SVG, delta heatmap SVG, and Markdown tables to {out}")


if __name__=="__main__": main()
