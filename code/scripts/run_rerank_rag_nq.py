"""End-to-end CLI: run Rerank RAG on Natural Questions.

Example:
    python -m scripts.run_rerank_rag_nq \
        --jsonl /raid5/zhiyangli/benchmark/NaturalQuestions/nq-dev-all.jsonl \
        --n 100 \
        --retrieve-top-k 10 \
        --rerank-top-k 5 \
        --output-dir results/
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ragbench.data.loaders.natural_questions import load_natural_questions
from ragbench.llm.local_vllm import LocalVLLMClient
from ragbench.methods.process.rerank_rag import RerankRAG, RerankRAGConfig
from ragbench.pipelines.run_method import run_method
from ragbench.retrievers.dense import DenseRetriever
from ragbench.retrievers.reranker import CrossEncoderReranker


DEFAULTS = {
    "jsonl": "/raid5/zhiyangli/benchmark/NaturalQuestions/nq-dev-all.jsonl",
    "embed_model": "/raid5/zhiyangli/model/all-MiniLM-L6-v2",
    "rerank_model": "/raid5/zhiyangli/model/bge-reranker-v2-m3",
    "llm_base_url": "http://localhost:8000/v1",
    "llm_model": "/raid5/zhiyangli/model/Qwen2.5-7B",
    "output_dir": str(ROOT / "results"),
    "retrieve_top_k": 10,
    "rerank_top_k": 5,
    "chunk_mode": "paragraph",
    "max_tokens": 128,
    "n": 100,
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jsonl", default=DEFAULTS["jsonl"])
    p.add_argument("--embed-model", default=DEFAULTS["embed_model"])
    p.add_argument("--rerank-model", default=DEFAULTS["rerank_model"])
    p.add_argument("--llm-base-url", default=DEFAULTS["llm_base_url"])
    p.add_argument("--llm-model", default=DEFAULTS["llm_model"])
    p.add_argument("--output-dir", default=DEFAULTS["output_dir"])
    p.add_argument("--retrieve-top-k", type=int, default=DEFAULTS["retrieve_top_k"])
    p.add_argument("--rerank-top-k", type=int, default=DEFAULTS["rerank_top_k"])
    p.add_argument(
        "--chunk-mode",
        choices=["paragraph", "sentence"],
        default=DEFAULTS["chunk_mode"],
    )
    p.add_argument("--max-tokens", type=int, default=DEFAULTS["max_tokens"])
    p.add_argument(
        "--n",
        type=int,
        default=DEFAULTS["n"],
        help="Number of samples to run (use -1 for full dataset).",
    )
    p.add_argument("--device", default=None, help="Embedding device.")
    p.add_argument("--rerank-device", default=None, help="Reranker device.")
    p.add_argument("--run-id", default=None)
    p.add_argument("--no-traces", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    n_samples = None if args.n < 0 else args.n

    print(f"[1/5] Loading Natural Questions samples from {args.jsonl} (n={args.n})")
    samples = load_natural_questions(args.jsonl, n_samples=n_samples, use_full_html=True)
    print(f"      loaded {len(samples)} samples")

    # Show average paragraph count per sample
    if samples:
        avg_paras = sum(len(s.context_docs) for s in samples) / len(samples)
        print(f"      average {avg_paras:.1f} paragraphs per sample (from HTML)")

    print(f"[2/5] Loading embedding model: {args.embed_model}")
    retriever = DenseRetriever(args.embed_model, device=args.device)

    print(f"[3/5] Loading rerank model: {args.rerank_model}")
    reranker = CrossEncoderReranker(args.rerank_model, device=args.rerank_device)

    print(f"[4/5] Connecting LLM at {args.llm_base_url} (model={args.llm_model})")
    llm = LocalVLLMClient(model=args.llm_model, base_url=args.llm_base_url)

    method = RerankRAG(
        retriever=retriever,
        reranker=reranker,
        llm=llm,
        config=RerankRAGConfig(
            retrieve_top_k=args.retrieve_top_k,
            rerank_top_k=args.rerank_top_k,
            chunk_mode=args.chunk_mode,
            max_tokens=args.max_tokens,
        ),
    )

    run_id = args.run_id or (
        f"rerank_rag__nq-html__qwen25-7b__n{len(samples)}__"
        f"top{args.retrieve_top_k}to{args.rerank_top_k}__"
        f"{dt.datetime.now().strftime('%Y%m%d-%H%M')}"
    )
    print(f"[5/5] Running pipeline -> run_id={run_id}")

    metrics = run_method(
        method,
        samples,
        output_dir=args.output_dir,
        run_id=run_id,
        save_traces=not args.no_traces,
        judge_llm=llm,
    )

    print("\n=== Metrics ===")
    print(json.dumps(metrics, indent=2))
    print(f"\nPredictions: {Path(args.output_dir) / 'predictions' / (run_id + '.jsonl')}")
    print(f"Metrics:     {Path(args.output_dir) / 'metrics' / (run_id + '.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
