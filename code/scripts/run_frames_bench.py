"""Run local-evidence RAG methods on the FRAMES benchmark TSV."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ragbench.data.loaders.frames import DEFAULT_ROOT, load_frames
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

DEFAULTS = {
    "root": str(DEFAULT_ROOT),
    "embed_model": "/raid5/zhiyangli/model/all-MiniLM-L6-v2",
    "rerank_model": "/raid5/zhiyangli/model/bge-reranker-v2-m3",
    "llm_base_url": "http://127.0.0.1:8004/v1",
    "llm_model": "/raid5/zhiyangli/model/Qwen2.5-7B-Instruct",
    "output_dir": "/raid5/zhiyangli/LLM-KnowledgeArena-Results",
    "article_cache": str(DEFAULT_ROOT / "wiki_articles.jsonl"),
    "n": -1,
    "top_k": 5,
    "retrieve_top_k": 10,
    "rerank_top_k": 5,
    "max_tokens": 96,
}

FRAMES_SYSTEM = (
    "You are a precise FRAMES benchmark question-answering assistant. Answer "
    "using the provided Wikipedia article evidence. Return only the final short "
    "answer span, with no explanation."
)

FRAMES_PROMPT = """Evidence:
{context}

Question: {question}
Answer:"""


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", choices=METHOD_CHOICES, required=True)
    p.add_argument("--root", default=DEFAULTS["root"])
    p.add_argument("--split", default="test")
    p.add_argument("--n", type=int, default=DEFAULTS["n"])
    p.add_argument("--embed-model", default=DEFAULTS["embed_model"])
    p.add_argument("--rerank-model", default=DEFAULTS["rerank_model"])
    p.add_argument("--llm-base-url", default=DEFAULTS["llm_base_url"])
    p.add_argument("--llm-model", default=DEFAULTS["llm_model"])
    p.add_argument("--output-dir", default=DEFAULTS["output_dir"])
    p.add_argument("--frames-article-cache", default=DEFAULTS["article_cache"])
    p.add_argument("--skip-missing-articles", action="store_true")
    p.add_argument("--top-k", type=int, default=DEFAULTS["top_k"])
    p.add_argument("--retrieve-top-k", type=int, default=DEFAULTS["retrieve_top_k"])
    p.add_argument("--rerank-top-k", type=int, default=DEFAULTS["rerank_top_k"])
    p.add_argument("--max-tokens", type=int, default=DEFAULTS["max_tokens"])
    p.add_argument("--multi-step-max-steps", type=int, default=2)
    p.add_argument("--ircot-max-steps", type=int, default=4)
    p.add_argument("--ircot-reference-max-steps", type=int, default=10)
    p.add_argument("--ircot-reference-top-k", type=int, default=6)
    p.add_argument("--ircot-prompt-dataset", choices=["hotpotqa", "2wikimultihopqa"])
    p.add_argument("--ircot-prompt-set", choices=["1", "2", "3"], default="1")
    p.add_argument("--rat-max-steps", type=int, default=4)
    p.add_argument("--react-max-steps", type=int, default=6)
    p.add_argument("--device", default=None)
    p.add_argument("--rerank-device", default=None)
    p.add_argument("--run-id", default=None)
    p.add_argument("--no-traces", action="store_true")
    return p.parse_args()


def _needs_retriever(method: str) -> bool:
    return method != "react"


def _build_method(args: argparse.Namespace) -> Any:
    llm = LocalVLLMClient(model=args.llm_model, base_url=args.llm_base_url, timeout=180.0)

    if args.method == "react":
        return ReActRAG(
            llm=llm,
            config=ReActConfig(max_steps=args.react_max_steps, max_tokens_per_step=args.max_tokens),
        )

    print(f"[2/4] Loading embedding model: {args.embed_model}")
    retriever = DenseRetriever(args.embed_model, device=args.device)

    if args.method == "naive_rag":
        return NaiveRAG(
            retriever=retriever,
            llm=llm,
            config=NaiveRAGConfig(
                top_k=args.top_k,
                max_tokens=args.max_tokens,
                system_prompt=FRAMES_SYSTEM,
                prompt_template=FRAMES_PROMPT,
            ),
        )
    if args.method == "rerank_rag":
        print(f"[3/4] Loading rerank model: {args.rerank_model}")
        reranker = CrossEncoderReranker(args.rerank_model, device=args.rerank_device)
        return RerankRAG(
            retriever=retriever,
            reranker=reranker,
            llm=llm,
            config=RerankRAGConfig(
                retrieve_top_k=args.retrieve_top_k,
                rerank_top_k=args.rerank_top_k,
                max_tokens=args.max_tokens,
                system_prompt=FRAMES_SYSTEM,
                prompt_template=FRAMES_PROMPT,
            ),
        )
    if args.method == "subquery_rag":
        return SubQueryRAG(
            retriever=retriever,
            llm=llm,
            config=SubQueryRAGConfig(
                top_k=args.top_k,
                rerank_top_k=args.rerank_top_k,
                max_tokens=args.max_tokens,
                system_prompt=FRAMES_SYSTEM,
                prompt_template=FRAMES_PROMPT,
            ),
        )
    if args.method == "adaptive_rag":
        return AdaptiveRAG(
            retriever=retriever,
            llm=llm,
            config=AdaptiveRAGConfig(
                top_k=args.top_k,
                max_tokens=args.max_tokens,
                multi_step_max_steps=args.multi_step_max_steps,
                answer_system=FRAMES_SYSTEM,
                answer_template=FRAMES_PROMPT,
            ),
        )
    if args.method == "graph_memory_subquery":
        return GraphMemorySubQueryRAG(
            retriever=retriever,
            llm=llm,
            config=GraphMemorySubQueryConfig(
                top_k=args.top_k,
                graph_expand_k=2,
                max_context_docs=max(args.rerank_top_k * 2, args.top_k),
                max_tokens=args.max_tokens,
                system_prompt=FRAMES_SYSTEM,
                prompt_template=(
                    "Graph memory:\n{memory}\n\nEvidence:\n{context}\n\n"
                    "Question: {question}\nAnswer:"
                ),
            ),
        )
    if args.method == "ircot":
        if not args.ircot_prompt_dataset:
            raise ValueError("Specify --ircot-prompt-dataset to disclose author demonstration transfer for this dataset")
        return IRCoTRAG(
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
    if args.method == "rerank_ircot":
        print(f"[3/4] Loading rerank model: {args.rerank_model}")
        reranker = CrossEncoderReranker(args.rerank_model, device=args.rerank_device)
        return RerankIRCoT(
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
    if args.method == "rat":
        return RAT(
            retriever=retriever,
            llm=llm,
            config=RATConfig(
                top_k=args.top_k,
                max_steps=args.rat_max_steps,
                final_tokens=args.max_tokens,
            ),
        )
    raise ValueError(f"Unsupported method: {args.method}")


def main() -> int:
    args = parse_args()
    n_samples = None if args.n < 0 else args.n
    print(f"[1/4] Loading FRAMES samples from {args.root} (n={args.n})")
    samples = load_frames(
        args.root,
        split=args.split,
        n_samples=n_samples,
        article_cache=args.frames_article_cache,
        skip_missing_articles=args.skip_missing_articles,
    )
    print(f"      loaded {len(samples)} samples")

    if not _needs_retriever(args.method):
        print("[2/4] Method uses local evidence tools without embeddings")

    method = _build_method(args)
    run_id = args.run_id or (
        f"{args.method}__frames__qwen25-7b-instruct__n{len(samples)}__"
        f"top{args.top_k}__8004__{dt.datetime.now().strftime('%Y%m%d')}"
    )
    print(f"[4/4] Running FRAMES {args.method} -> run_id={run_id}")
    metrics = run_method(
        method,
        samples,
        output_dir=args.output_dir,
        run_id=run_id,
        save_traces=not args.no_traces,
    )
    metrics.update(
        {
            "dataset": "frames",
            "method": args.method,
            "source_root": str(Path(args.root)),
            "article_cache": str(Path(args.frames_article_cache)),
            "skip_missing_articles": bool(args.skip_missing_articles),
            "note": "FRAMES Wikipedia URLs resolved to cached article plaintext before retrieval.",
        }
    )
    metric_path = Path(args.output_dir) / "metrics" / f"{run_id}.json"
    metric_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Metrics ===")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"\nPredictions: {Path(args.output_dir) / 'predictions' / (run_id + '.jsonl')}")
    print(f"Metrics:     {metric_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
