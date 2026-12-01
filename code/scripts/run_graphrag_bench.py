"""Run existing RAG methods on GraphRAG-Bench medical/novel subsets."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from pathlib import Path
from types import MethodType
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ragbench.core.types import Sample
from ragbench.data.loaders.bamboogle import (
    DEFAULT_PARQUET as DEFAULT_BAMBOOGLE_PARQUET,
    load_bamboogle,
)
from ragbench.data.loaders.graphrag_bench import (
    DEFAULT_ROOT as DEFAULT_GRAPHRAG_BENCH_ROOT,
    load_graphrag_bench,
    load_graphrag_bench_corpus,
)
from ragbench.data.loaders.multihoprag import (
    DEFAULT_ROOT as DEFAULT_MULTIHOPRAG_ROOT,
    load_multihoprag,
    load_multihoprag_corpus,
)
from ragbench.data.loaders.two_wiki_multihop import (
    DEFAULT_ROOT as DEFAULT_2WIKI_ROOT,
    load_2wiki_multihop,
)
from ragbench.llm.local_vllm import LocalVLLMClient
from ragbench.methods.agentic.react import ReActConfig, ReActRAG
from ragbench.methods.classic.naive_rag import NaiveRAG, NaiveRAGConfig
from ragbench.methods.process.adaptive_rag import AdaptiveRAG, AdaptiveRAGConfig
from ragbench.methods.process.graph_memory_subquery import (
    GraphMemorySubQueryConfig,
    GraphMemorySubQueryRAG,
)
from ragbench.methods.process.ircot import IRCoTConfig, IRCoTRAG
from ragbench.retrievers.bm25 import BM25Retriever
from ragbench.llm.local_completion import LocalCompletionClient
from ragbench.methods.process.rat import RAT, RATConfig
from ragbench.methods.process.rerank_ircot import RerankIRCoT, RerankIRCoTConfig
from ragbench.methods.process.rerank_rag import RerankRAG, RerankRAGConfig
from ragbench.methods.process.subquery_rag import SubQueryRAG, SubQueryRAGConfig
from ragbench.pipelines.run_method import run_method
from ragbench.retrievers.dense import DenseRetriever
from ragbench.retrievers.reranker import CrossEncoderReranker


DEFAULTS = {
    "bamboogle_parquet": str(DEFAULT_BAMBOOGLE_PARQUET),
    "root": str(DEFAULT_GRAPHRAG_BENCH_ROOT),
    "multihoprag_root": str(DEFAULT_MULTIHOPRAG_ROOT),
    "two_wiki_root": str(DEFAULT_2WIKI_ROOT),
    "embed_model": "/raid5/zhiyangli/model/all-MiniLM-L6-v2",
    "rerank_model": "/raid5/zhiyangli/model/bge-reranker-v2-m3",
    "llm_base_url": "http://localhost:8001/v1",
    "llm_model": "/raid5/zhiyangli/model/Qwen2.5-7B-Instruct",
    "output_dir": "/raid5/zhiyangli/LLM-KnowledgeArena-Results",
    "n": -1,
    "top_k": 5,
    "retrieve_top_k": 10,
    "rerank_top_k": 5,
    "chunk_chars": 1800,
    "chunk_overlap_chars": 200,
    "max_tokens": 192,
}

METHOD_CHOICES = [
    "naive_rag",
    "rerank_rag",
    "subquery_rag",
    "adaptive_rag",
    "graph_memory_subquery",
    "ircot",
    "rerank_ircot",
    "rat",
    "react",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--subset",
        choices=[
            "medical",
            "novel",
            "bamboogle",
            "2wikimultihopqa",
            "2wiki",
            "two_wiki_multihopqa",
            "2wiki-multihopqa",
            "multihoprag",
        ],
        required=True,
    )
    p.add_argument("--method", choices=METHOD_CHOICES, required=True)
    p.add_argument("--bamboogle-parquet", default=DEFAULTS["bamboogle_parquet"])
    p.add_argument("--root", default=DEFAULTS["root"])
    p.add_argument("--multihoprag-root", default=DEFAULTS["multihoprag_root"])
    p.add_argument("--two-wiki-root", default=DEFAULTS["two_wiki_root"])
    p.add_argument("--split", default="dev", help="Dataset split for split-based benchmark loaders.")
    p.add_argument("--embed-model", default=DEFAULTS["embed_model"])
    p.add_argument("--rerank-model", default=DEFAULTS["rerank_model"])
    p.add_argument("--llm-base-url", default=DEFAULTS["llm_base_url"])
    p.add_argument("--llm-model", default=DEFAULTS["llm_model"])
    p.add_argument("--output-dir", default=DEFAULTS["output_dir"])
    p.add_argument("--top-k", type=int, default=DEFAULTS["top_k"])
    p.add_argument("--retrieve-top-k", type=int, default=DEFAULTS["retrieve_top_k"])
    p.add_argument("--rerank-top-k", type=int, default=DEFAULTS["rerank_top_k"])
    p.add_argument("--chunk-chars", type=int, default=DEFAULTS["chunk_chars"])
    p.add_argument("--chunk-overlap-chars", type=int, default=DEFAULTS["chunk_overlap_chars"])
    p.add_argument("--max-tokens", type=int, default=DEFAULTS["max_tokens"])
    p.add_argument("--multi-step-max-steps", type=int, default=2)
    p.add_argument("--ircot-max-steps", type=int, default=4)
    p.add_argument("--ircot-reference-max-steps", type=int, default=10)
    p.add_argument("--ircot-reference-top-k", type=int, default=6)
    p.add_argument("--ircot-prompt-dataset", choices=["hotpotqa", "2wikimultihopqa"])
    p.add_argument("--ircot-prompt-set", choices=["1", "2", "3"], default="1")
    p.add_argument("--rat-max-steps", type=int, default=4)
    p.add_argument("--react-max-steps", type=int, default=6)
    p.add_argument("--device", default=None, help="Embedding device, e.g. cuda or cpu.")
    p.add_argument("--rerank-device", default=None)
    p.add_argument(
        "--n",
        type=int,
        default=DEFAULTS["n"],
        help="Number of samples to run. Use -1 for the full subset.",
    )
    p.add_argument("--run-id", default=None)
    p.add_argument("--no-traces", action="store_true")
    p.add_argument("--no-judge", action="store_true", help="Disable LLM-as-a-judge scoring.")
    export_group = p.add_mutually_exclusive_group()
    export_group.add_argument(
        "--export-graphrag-json",
        dest="export_graphrag_json",
        action="store_true",
        help="Also export GraphRAG-Bench-compatible grouped JSON predictions.",
    )
    export_group.add_argument(
        "--no-export-graphrag-json",
        dest="export_graphrag_json",
        action="store_false",
    )
    p.set_defaults(export_graphrag_json=True)
    return p.parse_args()


def _is_2wiki(dataset: str) -> bool:
    return dataset.replace("_", "-") in {"2wikimultihopqa", "2wiki", "2wiki-multihopqa", "two-wiki-multihopqa"}


def _is_multihoprag(dataset: str) -> bool:
    return dataset.replace("_", "-") in {"multihoprag", "multihop-rag"}


def _dedupe_context_docs(samples: list[Sample]) -> list[Any]:
    corpus_docs: list[Any] = []
    seen: set[str] = set()
    for sample in samples:
        for doc in sample.context_docs:
            key = f"{doc.title or doc.doc_id}\n{doc.text}"
            if key in seen:
                continue
            seen.add(key)
            corpus_docs.append(doc)
    return corpus_docs


def _load_samples(args: argparse.Namespace) -> tuple[list[Sample], list[Any]]:
    n_samples = None if args.n < 0 else args.n
    if _is_2wiki(args.subset):
        samples = load_2wiki_multihop(
            args.two_wiki_root,
            split=args.split,
            n_samples=n_samples,
        )
        return samples, _dedupe_context_docs(samples)

    if args.subset == "bamboogle":
        samples = load_bamboogle(args.bamboogle_parquet, n_samples=n_samples)
        return samples, _dedupe_context_docs(samples)

    if _is_multihoprag(args.subset):
        samples = load_multihoprag(
            args.multihoprag_root,
            n_samples=n_samples,
            max_chars=args.chunk_chars,
            overlap_chars=args.chunk_overlap_chars,
        )
        corpus_docs = load_multihoprag_corpus(
            args.multihoprag_root,
            max_chars=args.chunk_chars,
            overlap_chars=args.chunk_overlap_chars,
        )
        return samples, corpus_docs

    samples = load_graphrag_bench(
        args.root,
        subset=args.subset,
        n_samples=n_samples,
        max_chars=args.chunk_chars,
        overlap_chars=args.chunk_overlap_chars,
    )
    corpus_docs = load_graphrag_bench_corpus(
        args.root,
        subset=args.subset,
        max_chars=args.chunk_chars,
        overlap_chars=args.chunk_overlap_chars,
    )
    return samples, corpus_docs


def _uses_shared_corpus(args: argparse.Namespace) -> bool:
    return not _is_2wiki(args.subset)


def _disable_reindexing(method: Any) -> None:
    def prepare_sample(self: Any, sample: Sample) -> None:
        return None

    method.prepare_sample = MethodType(prepare_sample, method)


def _build_method(args: argparse.Namespace, corpus_docs: list[Any]) -> Any:
    llm = LocalVLLMClient(model=args.llm_model, base_url=args.llm_base_url)

    if args.method == "react":
        return ReActRAG(
            llm=llm,
            config=ReActConfig(max_steps=args.react_max_steps),
        )

    print(f"[2/5] Loading embedding model: {args.embed_model}")
    retriever = DenseRetriever(args.embed_model, device=args.device)
    if _uses_shared_corpus(args):
        print(f"[3/5] Indexing shared corpus chunks once ({len(corpus_docs)} chunks)")
        retriever.index_documents(corpus_docs)
    else:
        print("[3/5] 2Wiki uses per-sample context indexes")

    if args.method == "naive_rag":
        method = NaiveRAG(
            retriever=retriever,
            llm=llm,
            config=NaiveRAGConfig(top_k=args.top_k, max_tokens=args.max_tokens),
        )
    elif args.method == "rerank_rag":
        print(f"[4/5] Loading rerank model: {args.rerank_model}")
        reranker = CrossEncoderReranker(args.rerank_model, device=args.rerank_device)
        method = RerankRAG(
            retriever=retriever,
            reranker=reranker,
            llm=llm,
            config=RerankRAGConfig(
                retrieve_top_k=args.retrieve_top_k,
                rerank_top_k=args.rerank_top_k,
                max_tokens=args.max_tokens,
            ),
        )
    elif args.method == "subquery_rag":
        method = SubQueryRAG(
            retriever=retriever,
            llm=llm,
            config=SubQueryRAGConfig(
                top_k=args.top_k,
                rerank_top_k=args.rerank_top_k,
                max_tokens=args.max_tokens,
            ),
        )
    elif args.method == "adaptive_rag":
        method = AdaptiveRAG(
            retriever=retriever,
            llm=llm,
            config=AdaptiveRAGConfig(
                top_k=args.top_k,
                max_tokens=args.max_tokens,
                multi_step_max_steps=args.multi_step_max_steps,
            ),
        )
    elif args.method == "graph_memory_subquery":
        method = GraphMemorySubQueryRAG(
            retriever=retriever,
            llm=llm,
            config=GraphMemorySubQueryConfig(
                top_k=args.top_k,
                graph_expand_k=2,
                max_context_docs=max(args.rerank_top_k * 2, args.top_k),
                max_tokens=args.max_tokens,
            ),
        )
        if _uses_shared_corpus(args):
            method.build_graph(corpus_docs)
    elif args.method == "ircot":
        if not args.ircot_prompt_dataset:
            raise ValueError("Specify --ircot-prompt-dataset to disclose author demonstration transfer for this dataset")
        method = IRCoTRAG(
            retriever=BM25Retriever(),
            llm=LocalCompletionClient(args.llm_model, args.llm_base_url),
            config=IRCoTConfig(
                top_k=args.ircot_reference_top_k,
                max_steps=args.ircot_reference_max_steps,
                max_answer_tokens=args.max_tokens,
                tokenizer_model=args.llm_model,
                prompt_dataset=args.ircot_prompt_dataset,
                prompt_set=args.ircot_prompt_set,
            ),
        )
    elif args.method == "rerank_ircot":
        print(f"[4/5] Loading rerank model: {args.rerank_model}")
        reranker = CrossEncoderReranker(args.rerank_model, device=args.rerank_device)
        method = RerankIRCoT(
            retriever=retriever,
            reranker=reranker,
            llm=llm,
            config=RerankIRCoTConfig(
                retrieve_top_k=args.retrieve_top_k,
                rerank_top_k=args.rerank_top_k,
                max_steps=args.ircot_max_steps,
                max_answer_tokens=args.max_tokens,
            ),
        )
    elif args.method == "rat":
        method = RAT(
            retriever=retriever,
            llm=llm,
            config=RATConfig(
                top_k=args.top_k,
                max_steps=args.rat_max_steps,
                final_tokens=args.max_tokens,
            ),
        )
    else:
        raise ValueError(f"Unsupported method: {args.method}")

    if _uses_shared_corpus(args):
        _disable_reindexing(method)
    return method


def _type_key(question_type: str | None) -> str:
    mapping = {
        "Fact Retrieval": "type1",
        "Complex Reasoning": "type2",
        "Contextual Summarize": "type3",
        "Creative Generation": "type4",
    }
    return mapping.get(question_type or "", "unknown")


def _export_graphrag_json(
    *,
    samples: list[Sample],
    predictions_path: Path,
    output_path: Path,
) -> None:
    pred_by_qid: dict[str, dict[str, Any]] = {}
    with predictions_path.open("r", encoding="utf-8") as fin:
        for line in fin:
            row = json.loads(line)
            pred_by_qid[row["qid"]] = row

    grouped: dict[str, list[dict[str, Any]]] = {
        "type1": [],
        "type2": [],
        "type3": [],
        "type4": [],
    }
    for sample in samples:
        pred = pred_by_qid.get(sample.qid, {})
        q_type = sample.metadata.get("type")
        key = _type_key(q_type)
        if key == "unknown":
            continue
        grouped[key].append(
            {
                "id": sample.qid,
                "question": sample.question,
                "source": sample.metadata.get("source"),
                "context": [doc.text for doc in sample.context_docs[:20]],
                "evidence": sample.metadata.get("evidence"),
                "question_type": q_type,
                "generated_answer": pred.get("prediction", ""),
                "gold_answer": sample.answers[0] if sample.answers else "",
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(grouped, ensure_ascii=False, indent=2), encoding="utf-8")


def _metric_tokens(text: str) -> list[str]:
    text = re.sub(r"[^\w\s]", " ", text.lower(), flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip().split()


def _lcs_len(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, start=1):
            if x == y:
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1]


def _long_form_scores(prediction: str, gold: str) -> dict[str, float]:
    pred_toks = _metric_tokens(prediction)
    gold_toks = _metric_tokens(gold)
    if not pred_toks or not gold_toks:
        return {
            "rouge_l": float(pred_toks == gold_toks),
            "token_precision": float(pred_toks == gold_toks),
            "token_recall": float(pred_toks == gold_toks),
            "pred_tokens": float(len(pred_toks)),
            "gold_tokens": float(len(gold_toks)),
        }

    lcs = _lcs_len(pred_toks, gold_toks)
    precision = lcs / len(pred_toks)
    recall = lcs / len(gold_toks)
    rouge_l = 0.0 if precision + recall == 0 else (2 * precision * recall) / (precision + recall)
    return {
        "rouge_l": rouge_l,
        "token_precision": precision,
        "token_recall": recall,
        "pred_tokens": float(len(pred_toks)),
        "gold_tokens": float(len(gold_toks)),
    }


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _add_long_form_metrics(
    *,
    metrics: dict[str, Any],
    predictions_path: Path,
    metric_path: Path,
) -> dict[str, Any]:
    buckets: dict[str, dict[str, list[float]]] = {
        "overall": {
            "rouge_l": [],
            "token_precision": [],
            "token_recall": [],
            "pred_tokens": [],
            "gold_tokens": [],
        }
    }

    with predictions_path.open("r", encoding="utf-8") as fin:
        for line in fin:
            row = json.loads(line)
            golds = row.get("gold_answers") or [""]
            scores = _long_form_scores(row.get("prediction", ""), str(golds[0]))
            q_type = row.get("type") or "unknown"
            if q_type not in buckets:
                buckets[q_type] = {k: [] for k in buckets["overall"]}
            for key, value in scores.items():
                buckets["overall"][key].append(value)
                buckets[q_type][key].append(value)

    long_form = {
        bucket: {key: _mean(values) for key, values in bucket_scores.items()}
        for bucket, bucket_scores in buckets.items()
    }
    metrics["long_form"] = long_form["overall"]
    metrics["long_form_by_type"] = {
        bucket: values for bucket, values in long_form.items() if bucket != "overall"
    }
    metric_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> int:
    args = parse_args()
    print(
        f"[1/5] Loading benchmark subset={args.subset} "
        f"method={args.method} n={args.n}"
    )
    samples, corpus_docs = _load_samples(args)
    print(f"      loaded {len(samples)} samples and {len(corpus_docs)} corpus chunks")

    method = _build_method(args, corpus_docs)
    if args.method == "react":
        print(f"[2/5] Connecting LLM at {args.llm_base_url} (model={args.llm_model})")
        print("[3/5] ReAct uses local lexical evidence search; no embedding index")

    n_label = len(samples)
    run_id = args.run_id or (
        f"{args.method}__{args.subset}__qwen25-7b-instruct__"
        f"n{n_label}__top{args.top_k}__{dt.datetime.now().strftime('%Y%m%d-%H%M')}"
    )
    print(f"[5/5] Running pipeline -> run_id={run_id}")

    metrics = run_method(
        method,
        samples,
        output_dir=args.output_dir,
        run_id=run_id,
        save_traces=not args.no_traces,
        judge_llm=None if args.no_judge else getattr(method, "llm", None),
    )

    output_dir = Path(args.output_dir)
    pred_path = output_dir / "predictions" / f"{run_id}.jsonl"
    metric_path = output_dir / "metrics" / f"{run_id}.json"
    if args.subset in {"medical", "novel"}:
        metrics = _add_long_form_metrics(
            metrics=metrics,
            predictions_path=pred_path,
            metric_path=metric_path,
        )
    if args.export_graphrag_json and args.subset in {"medical", "novel"}:
        export_path = output_dir / "graphrag_bench" / f"{run_id}.json"
        _export_graphrag_json(
            samples=samples,
            predictions_path=pred_path,
            output_path=export_path,
        )
        print(f"GraphRAG-Bench JSON: {export_path}")

    print("\n=== Metrics ===")
    print(json.dumps(metrics, indent=2))
    print(f"\nPredictions: {pred_path}")
    print(f"Metrics:     {metric_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
