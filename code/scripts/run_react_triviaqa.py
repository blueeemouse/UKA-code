"""End-to-end CLI: run ReAct on TriviaQA.

Example:
    python -m scripts.run_react_triviaqa \
        --parquet /raid5/zhiyangli/benchmark/trivia_qa/rc/validation-00000-of-00004.parquet \
        --n 1000 \
        --llm-base-url http://localhost:8002/v1 \
        --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results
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

from ragbench.data.loaders.triviaqa import load_triviaqa
from ragbench.llm.local_vllm import LocalVLLMClient
from ragbench.methods.agentic.react import ReActConfig, ReActRAG
from ragbench.pipelines.run_method import run_method


DEFAULTS = {
    "parquet": "/raid5/zhiyangli/benchmark/trivia_qa/rc/validation-00000-of-00004.parquet",
    "llm_base_url": "http://localhost:8002/v1",
    "llm_model": "/raid5/zhiyangli/model/Qwen2.5-7B-Instruct",
    "output_dir": "/raid5/zhiyangli/LLM-KnowledgeArena-Results",
    "max_search_results": 10,
    "max_steps": 6,
    "max_tokens_per_step": 128,
    "observation_chars": 900,
    "n": 1000,
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parquet", default=DEFAULTS["parquet"])
    p.add_argument("--llm-base-url", default=DEFAULTS["llm_base_url"])
    p.add_argument("--llm-model", default=DEFAULTS["llm_model"])
    p.add_argument("--output-dir", default=DEFAULTS["output_dir"])
    p.add_argument("--max-search-results", type=int, default=DEFAULTS["max_search_results"])
    p.add_argument("--max-steps", type=int, default=DEFAULTS["max_steps"])
    p.add_argument("--max-tokens-per-step", type=int, default=DEFAULTS["max_tokens_per_step"])
    p.add_argument("--observation-chars", type=int, default=DEFAULTS["observation_chars"])
    p.add_argument("--n", type=int, default=DEFAULTS["n"])
    p.add_argument("--run-id", default=None)
    p.add_argument("--no-traces", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    n_samples = None if args.n < 0 else args.n

    print(f"[1/3] Loading TriviaQA samples from {args.parquet} (n={args.n})")
    samples = load_triviaqa(
        args.parquet,
        n_samples=n_samples,
        max_search_results=args.max_search_results,
    )
    print(f"      loaded {len(samples)} samples")

    print(f"[2/3] Connecting LLM at {args.llm_base_url} (model={args.llm_model})")
    llm = LocalVLLMClient(model=args.llm_model, base_url=args.llm_base_url)
    method = ReActRAG(
        llm=llm,
        config=ReActConfig(
            max_steps=args.max_steps,
            max_tokens_per_step=args.max_tokens_per_step,
            observation_chars=args.observation_chars,
        ),
    )

    run_id = args.run_id or (
        f"react__triviaqa__qwen25-7b-instruct__n{len(samples)}__"
        f"steps{args.max_steps}__{dt.datetime.now().strftime('%Y%m%d-%H%M')}"
    )
    print(f"[3/3] Running pipeline -> run_id={run_id}")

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
