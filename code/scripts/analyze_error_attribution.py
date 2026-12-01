#!/usr/bin/env python3
"""答错原因归因标注工具（LOCOMO, 命中 gold 但答错池）。

用法：
    .venv-mem0/bin/python scripts/analyze_error_attribution.py \
        --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/naive_rag__locomo__qwen2.5-7b-instruct__seed42__top10__20260613-1635.jsonl \
        --traces /raid5/zhiyangli/LLM-KnowledgeArena-Results/traces/naive_rag__locomo__qwen2.5-7b-instruct__seed42__top10__20260613-1635.jsonl \
        --n-per-category 10 --seed 42

分类标准（归因标签）：
    T  TimeAnchor  时间锚点缺失：gold turn 含相对时间词（yesterday/last week/next month），
                   但缺 session 时间戳，无法换算绝对日期。
    A  Anaphora    共指/指代缺失：gold turn 含未消解的代词（it/they/this），需前文才能解读。
    R  WrongSpan   检索命中 gold，但 answer 抓取了同一 doc 中错误/次要的片段。
    M  ModelCap    模型能力/推断泛化：信息在但模型没能利用（如 C3 人格推断、C2 换算失败但
                   时间戳实际在场）。
    P  Partial     部分正确但不全：pred 与 gold 语义部分重叠，简化 F1 判定为错。
    L  Lexical     词形不一致：语义对但表达不同（如 "twice" vs "2"），纯 lexical 误判。
    O  Other       其他。

输出：随机抽样"命中 gold 但答错"案例，逐条打印供人工标注；也支持 --dry-run 只输出统计。
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", str(text).lower()))


def lexical_f1(pred: Any, gold: Any) -> float:
    p, g = tokenize(pred), tokenize(gold)
    if not p or not g:
        return 0.0
    inter = len(p & g)
    if inter == 0:
        return 0.0
    pr, rc = inter / len(p), inter / len(g)
    return 2 * pr * rc / (pr + rc)


RELATIVE_TIME_RE = re.compile(
    r"\b(yesterday|last week|last month|last year|next week|next month|this month|"
    r"this week|last saturday|last friday|last sunday|two days ago|last weekend|"
    r"next year|last night|recently|a week ago)\b",
    re.IGNORECASE,
)
ANAPHORA_RE = re.compile(r"\b(it|they|that|this|he|she|them|those|these|one|there)\b", re.IGNORECASE)


def collect_hit_gold_wrong(
    pred_f: Path, trace_f: Path, category_exclude: str = "5"
) -> list[dict[str, Any]]:
    preds = [json.loads(line) for line in open(pred_f)]
    traces: dict[str, dict] = {}
    for line in open(trace_f):
        d = json.loads(line)
        traces[d["sample_id"] + "|" + d["qid"]] = d

    cases = []
    for p in preds:
        if str(p.get("category")) == category_exclude:
            continue
        key = p["sample_id"] + "|" + p["qid"]
        tr = traces.get(key)
        if not tr:
            continue
        golds = [str(g) for g in p.get("gold_answers") or []]
        if max((lexical_f1(p.get("prediction"), g) for g in golds), default=0) >= 0.5:
            continue
        goldids = set(p.get("supporting_doc_ids") or [])
        ret = tr.get("retrieved_docs") or []
        # Memory 方法: doc_id 是 memory uuid, 需用 metadata.source_ids 反查原始 turn;
        # RAG 方法: doc_id 就是 turn_id, 直接匹配。
        covered: set[str] = set()
        for doc in ret:
            doc_id = str(doc.get("doc_id") or "")
            if doc_id in goldids:
                covered.add(doc_id)
            for sid in doc.get("metadata", {}).get("source_ids") or []:
                if str(sid) in goldids:
                    covered.add(str(sid))
        if not (goldids & covered):
            continue
        gold_docs = []
        for doc in ret:
            doc_id = str(doc.get("doc_id") or "")
            sid_hit = any(str(s) in goldids for s in doc.get("metadata", {}).get("source_ids") or [])
            if doc_id in goldids or sid_hit:
                gold_docs.append(doc.get("text", ""))
        joined = " ".join(gold_docs).lower()
        has_rel = bool(RELATIVE_TIME_RE.search(joined))
        has_anaph = bool(ANAPHORA_RE.search(joined))
        cases.append(
            dict(
                sid=p["sample_id"], qid=p["qid"], cat=str(p.get("category")),
                question=p["question"], gold=golds, pred=p.get("prediction"),
                gold_docs=gold_docs,
                hint_rel_time=has_rel, hint_anaphora=has_anaph,
            )
        )
    return cases


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--traces", required=True)
    ap.add_argument("--n-per-category", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true", help="只输出统计，不打印样本")
    args = ap.parse_args()

    random.seed(args.seed)
    cases = collect_hit_gold_wrong(Path(args.predictions), Path(args.traces))

    bycat: dict[str, list] = defaultdict(list)
    for c in cases:
        bycat[c["cat"]].append(c)

    print(f"命中 gold 但答错池: 共 {len(cases)} 例")
    for cat in sorted(bycat):
        sub = bycat[cat]
        n_rel = sum(1 for c in sub if c["hint_rel_time"])
        n_ana = sum(1 for c in sub if c["hint_anaphora"])
        print(f"  C{cat}: {len(sub)} 例 | 含相对时间词: {n_rel} ({n_rel/len(sub)*100:.0f}%)"
              f" | 含指代词: {n_ana} ({n_ana/len(sub)*100:.0f}%)")

    if args.dry_run:
        return 0

    print("\n" + "=" * 100)
    print("人工归因标注样本（T=时间锚点缺失 / A=共指缺失 / R=抓错片段 / M=模型能力 / "
          "P=部分正确 / L=词形 / O=其他）")
    print("=" * 100)
    idx = 0
    for cat in sorted(bycat):
        sample = random.sample(bycat[cat], min(args.n_per_category, len(bycat[cat])))
        for c in sample:
            print(f"\n[{idx}] {c['sid']} {c['qid']}  cat=C{c['cat']}"
                  f"  [相对时间:{'Y' if c['hint_rel_time'] else 'N'} 指代:{'Y' if c['hint_anaphora'] else 'N'}]")
            print(f"  Q: {c['question']}")
            print(f"  gold: {c['gold']}  |  pred: {str(c['pred'])[:80]}")
            for gd in c["gold_docs"][:2]:
                print(f"  gold_doc: \"{gd[:130]}\"")
            idx += 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
