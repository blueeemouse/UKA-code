"""Compare CPU/GPU embedding retrieval on several benchmark loaders.

This intentionally measures only the dense embedding/retrieval stage.  It does
not call the answer LLM or the BGE reranker, so a CPU/GPU comparison is not
confounded by server load or generation variance.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
import sys

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ragbench.data.loaders.frames import load_frames
from ragbench.data.loaders.hotpotqa import load_hotpotqa
from ragbench.data.loaders.locomo import load_locomo
from ragbench.data.loaders.memoryagentbench_longmemeval_s import (
    load_memoryagentbench_longmemeval_s,
)
from ragbench.retrievers.dense import DenseRetriever


MODEL = "/raid5/zhiyangli/model/all-MiniLM-L6-v2"
DATASETS = {
    "locomo": "/raid5/zhiyangli/benchmark/locomo/data/locomo10.json",
    "mab_lme": "/raid5/zhiyangli/benchmark/MemoryAgentBench/data/longmemeval_s.jsonl",
    "hotpotqa": "/raid5/zhiyangli/benchmark/HotpotQA/distractor/validation-00000-of-00001.parquet",
    "frames": "/raid5/zhiyangli/benchmark/frames-benchmark",
}
FRAMES_ARTICLE_CACHE = "/raid5/zhiyangli/benchmark/frames-benchmark/wiki_articles.local_qa_parquet.jsonl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", choices=sorted(DATASETS))
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--n-samples", type=int, default=None)
    parser.add_argument("--max-queries", type=int, default=None)
    parser.add_argument("--device", required=True, help="cpu or cuda:0")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def load_samples(bench: str, path: str, n_samples: int | None):
    if bench == "locomo":
        return load_locomo(path, n_samples=n_samples)
    if bench == "mab_lme":
        return load_memoryagentbench_longmemeval_s(path, n_samples=n_samples)
    if bench == "frames":
        return load_frames(
            path,
            split="test",
            n_samples=n_samples,
            article_cache=FRAMES_ARTICLE_CACHE,
            skip_missing_articles=True,
        )
    return load_hotpotqa(path, n_samples=n_samples)


def sync(device: str) -> None:
    if device.startswith("cuda"):
        import torch

        torch.cuda.synchronize()


def main() -> int:
    args = parse_args()
    path = args.data_path or DATASETS[args.bench]
    samples = load_samples(args.bench, path, args.n_samples)

    t0 = time.perf_counter()
    retriever = DenseRetriever(
        args.model,
        device=args.device,
        batch_size=args.batch_size,
        normalize=True,
    )
    sync(args.device)
    model_load_s = time.perf_counter() - t0

    # Remove one-time tokenizer/kernel initialization from the measured query path.
    retriever.encode(["embedding benchmark warmup"])
    sync(args.device)

    total_docs = 0
    total_queries = 0
    total_index_s = 0.0
    total_query_s = 0.0
    support_questions = 0
    support_hit_questions = 0
    support_hit_fraction = 0.0
    records: list[dict[str, Any]] = []

    for sample in samples:
        docs = list(sample.context_docs)
        total_docs += len(docs)
        t_index = time.perf_counter()
        retriever.index_documents(docs)
        sync(args.device)
        total_index_s += time.perf_counter() - t_index

        if args.bench in {"hotpotqa", "frames"}:
            queries = [
                {
                    "qid": sample.qid,
                    "question": sample.question,
                    "supporting_doc_ids": list(sample.supporting_doc_ids),
                }
            ]
        else:
            queries = [
                {
                    "qid": str(qa.get("qid", "")),
                    "question": str(qa.get("question", "")),
                    "supporting_doc_ids": list(qa.get("supporting_doc_ids") or []),
                }
                for qa in sample.qa_items
            ]

        for item in queries:
            if args.max_queries is not None and total_queries >= args.max_queries:
                break
            if not item["question"]:
                continue
            t_query = time.perf_counter()
            results = retriever.search(item["question"], top_k=args.top_k)
            sync(args.device)
            total_query_s += time.perf_counter() - t_query
            total_queries += 1

            top_ids = [str(doc.doc_id) for doc in results]
            gold = {str(doc_id) for doc_id in item["supporting_doc_ids"]}
            if gold:
                support_questions += 1
                hits = len(gold.intersection(top_ids))
                support_hit_questions += int(hits > 0)
                support_hit_fraction += hits / len(gold)
            records.append(
                {
                    "qid": item["qid"],
                    "top_ids": top_ids,
                    "top_scores": [float(doc.score) for doc in results],
                }
            )
        if args.max_queries is not None and total_queries >= args.max_queries:
            break

    result: dict[str, Any] = {
        "bench": args.bench,
        "data_path": path,
        "model": args.model,
        "device": args.device,
        "n_samples": len(samples),
        "batch_size": args.batch_size,
        "top_k": args.top_k,
        "model_load_s": model_load_s,
        "total_docs": total_docs,
        "total_queries": total_queries,
        "index_s": total_index_s,
        "query_s": total_query_s,
        "docs_per_s": total_docs / total_index_s if total_index_s else None,
        "queries_per_s": total_queries / total_query_s if total_query_s else None,
        "index_ms_per_sample": 1000.0 * total_index_s / len(samples) if samples else None,
        "query_ms_per_query": 1000.0 * total_query_s / total_queries if total_queries else None,
        "index_ms_amortized_per_query": 1000.0 * total_index_s / total_queries
        if total_queries
        else None,
        "embedding_stage_ms_amortized_per_query": 1000.0 * (total_index_s + total_query_s)
        / total_queries
        if total_queries
        else None,
        "support_questions": support_questions,
        "support_hit_rate": support_hit_questions / support_questions
        if support_questions
        else None,
        "support_recall_fraction": support_hit_fraction / support_questions
        if support_questions
        else None,
        "records": records,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "records"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
