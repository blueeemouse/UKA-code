"""End-to-end CLI: run Adaptive-RAG on TriviaQA.

Example:
    python -m scripts.run_adaptive_rag_triviaqa \
        --parquet /raid5/zhiyangli/benchmark/trivia_qa/rc/validation-00000-of-00004.parquet \
        --n 100 \
        --top-k 5 \
        --output-dir results/

Defaults assume the local vLLM server is at http://localhost:8001 and the
embedding model lives at /raid5/zhiyangli/model/all-MiniLM-L6-v2.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

# Allow running as a script without `pip install -e`.
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ragbench.data.loaders.triviaqa import load_triviaqa
from ragbench.llm.local_vllm import LocalVLLMClient
from ragbench.methods.process.adaptive_rag import AdaptiveRAG, AdaptiveRAGConfig
from ragbench.pipelines.run_method import run_method
from ragbench.retrievers.dense import DenseRetriever


DEFAULTS = {
    "parquet": "/raid5/zhiyangli/benchmark/trivia_qa/rc/validation-00000-of-00004.parquet",
    "embed_model": "/raid5/zhiyangli/model/all-MiniLM-L6-v2",
    "llm_base_url": "http://localhost:8001/v1",
    "llm_model": "/raid5/zhiyangli/model/Qwen2.5-7B-Instruct",
    "output_dir": str(ROOT / "results"),
    "top_k": 5,
    "chunk_mode": "paragraph",
    "max_tokens": 128,
    "max_search_results": 10,
    "temperature": 0.0,
    "classify_temperature": 0.0,
    "decompose_temperature": 0.0,
    "n": 100,
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parquet", default=DEFAULTS["parquet"])
    p.add_argument("--embed-model", default=DEFAULTS["embed_model"])
    p.add_argument("--llm-base-url", default=DEFAULTS["llm_base_url"])
    p.add_argument("--llm-model", default=DEFAULTS["llm_model"])
    p.add_argument("--output-dir", default=DEFAULTS["output_dir"])
    p.add_argument("--top-k", type=int, default=DEFAULTS["top_k"])
    p.add_argument(
        "--chunk-mode",
        choices=["paragraph", "sentence"],
        default=DEFAULTS["chunk_mode"],
    )
    p.add_argument("--max-tokens", type=int, default=DEFAULTS["max_tokens"])
    p.add_argument(
        "--max-search-results",
        type=int,
        default=DEFAULTS["max_search_results"],
        help="Maximum search results to include as context.",
    )
    p.add_argument("--temperature", type=float, default=DEFAULTS["temperature"])
    p.add_argument(
        "--classify-temperature",
        type=float,
        default=DEFAULTS["classify_temperature"],
    )
    p.add_argument(
        "--decompose-temperature",
        type=float,
        default=DEFAULTS["decompose_temperature"],
    )
    p.add_argument(
        "--n",
        type=int,
        default=DEFAULTS["n"],
        help="Number of samples to run (use -1 for full validation set).",
    )
    p.add_argument("--device", default=None, help="Embedding device, e.g. 'cuda' or 'cpu'.")
    p.add_argument("--run-id", default=None)
    p.add_argument("--no-traces", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    n_samples = None if args.n < 0 else args.n

    print(f"[1/4] Loading TriviaQA samples from {args.parquet} (n={args.n})")
    samples = load_triviaqa(
        args.parquet, n_samples=n_samples, max_search_results=args.max_search_results
    )
    print(f"      loaded {len(samples)} samples")

    print(f"[2/4] Loading embedding model: {args.embed_model}")
    retriever = DenseRetriever(args.embed_model, device=args.device)

    print(f"[3/4] Connecting LLM at {args.llm_base_url} (model={args.llm_model})")
    llm = LocalVLLMClient(model=args.llm_model, base_url=args.llm_base_url)

    method = AdaptiveRAG(
        retriever=retriever,
        llm=llm,
        config=AdaptiveRAGConfig(
            top_k=args.top_k,
            chunk_mode=args.chunk_mode,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            classify_temperature=args.classify_temperature,
            decompose_temperature=args.decompose_temperature,
        ),
    )

    run_id = args.run_id or (
        f"adaptive_rag__triviaqa__qwen25-7b-instruct__n{len(samples)}__"
        f"top{args.top_k}__{dt.datetime.now().strftime('%Y%m%d-%H%M')}"
    )
    print(f"[4/4] Running pipeline -> run_id={run_id}")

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
