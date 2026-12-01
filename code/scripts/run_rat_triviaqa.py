"""End-to-end CLI: run RAT on TriviaQA."""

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

from ragbench.data.loaders.triviaqa import load_triviaqa
from ragbench.llm.local_vllm import LocalVLLMClient
from ragbench.methods.process.rat import RAT, RATConfig
from ragbench.pipelines.run_method import run_method
from ragbench.retrievers.dense import DenseRetriever


DEFAULTS = {
    "parquet": "/raid5/zhiyangli/benchmark/trivia_qa/rc/validation-00000-of-00004.parquet",
    "embed_model": "/raid5/zhiyangli/model/all-MiniLM-L6-v2",
    "llm_base_url": "http://localhost:8002/v1",
    "llm_model": "/raid5/zhiyangli/model/Qwen2.5-7B-Instruct",
    "output_dir": "/raid5/zhiyangli/LLM-KnowledgeArena-Results",
    "top_k": 3,
    "chunk_mode": "paragraph",
    "max_steps": 4,
    "max_search_results": 10,
    "n": 1000,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", default=DEFAULTS["parquet"])
    parser.add_argument("--embed-model", default=DEFAULTS["embed_model"])
    parser.add_argument("--llm-base-url", default=DEFAULTS["llm_base_url"])
    parser.add_argument("--llm-model", default=DEFAULTS["llm_model"])
    parser.add_argument("--output-dir", default=DEFAULTS["output_dir"])
    parser.add_argument("--top-k", type=int, default=DEFAULTS["top_k"])
    parser.add_argument(
        "--chunk-mode",
        choices=["paragraph", "sentence"],
        default=DEFAULTS["chunk_mode"],
    )
    parser.add_argument("--max-steps", type=int, default=DEFAULTS["max_steps"])
    parser.add_argument(
        "--max-search-results",
        type=int,
        default=DEFAULTS["max_search_results"],
        help="Maximum search results to include as context.",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=DEFAULTS["n"],
        help="Number of samples to run (use -1 for full validation set).",
    )
    parser.add_argument("--device", default=None, help="Embedding device, e.g. 'cuda' or 'cpu'.")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--no-traces", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    n_samples = None if args.n < 0 else args.n

    print(f"[1/4] Loading TriviaQA samples from {args.parquet} (n={args.n})")
    samples = load_triviaqa(
        args.parquet,
        n_samples=n_samples,
        max_search_results=args.max_search_results,
    )
    print(f"      loaded {len(samples)} samples")

    print(f"[2/4] Loading embedding model: {args.embed_model}")
    retriever = DenseRetriever(args.embed_model, device=args.device)

    print(f"[3/4] Connecting LLM at {args.llm_base_url} (model={args.llm_model})")
    llm = LocalVLLMClient(model=args.llm_model, base_url=args.llm_base_url)

    method = RAT(
        retriever=retriever,
        llm=llm,
        config=RATConfig(
            top_k=args.top_k,
            chunk_mode=args.chunk_mode,
            max_steps=args.max_steps,
        ),
    )

    run_id = args.run_id or (
        f"rat__triviaqa__qwen25-7b-instruct__n{len(samples)}__"
        f"top{args.top_k}_steps{args.max_steps}__{dt.datetime.now().strftime('%Y%m%d-%H%M')}"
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
