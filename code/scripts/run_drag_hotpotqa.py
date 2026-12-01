"""Run the official, unmodified DRAG method on HotpotQA distractor."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ragbench.data.loaders.hotpotqa import load_hotpotqa
from ragbench.methods.agentic.drag import OfficialDRAG
from ragbench.pipelines.run_method import run_method


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", default="/raid5/zhiyangli/CompareMethod/Debate-Augmented-RAG")
    p.add_argument("--parquet", default="/raid5/zhiyangli/benchmark/HotpotQA/distractor/validation-00000-of-00001.parquet")
    p.add_argument("--llm-base-url", default="http://localhost:7010/v1")
    p.add_argument("--llm-model", default="/raid5/zhiyangli/model/Qwen2.5-7B-Instruct")
    p.add_argument("--embedding-model", default=str(ROOT / ".reference_models/e5-base-v2"))
    p.add_argument("--output-dir", default="/raid5/zhiyangli/LLM-KnowledgeArena-Results")
    p.add_argument("--n", type=int, default=1)
    p.add_argument("--run-id", default=None)
    p.add_argument("--no-traces", action="store_true")
    p.add_argument("--max-query-debate-rounds", type=int, default=3)
    p.add_argument("--max-answer-debate-rounds", type=int, default=3)
    args = p.parse_args()
    if args.n < 1:
        p.error("--n must be positive")
    if min(args.max_query_debate_rounds, args.max_answer_debate_rounds) < 0:
        p.error("Debate round counts must be nonnegative")
    run_id = args.run_id or "drag_smoke_hotpotqa_" + dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    if Path(run_id).name != run_id:
        p.error("run-id must be a filename, not a path")
    output = Path(args.output_dir)
    for directory, suffix in [("predictions", ".jsonl"), ("metrics", ".json"), ("traces", ".jsonl")]:
        if (output / directory / (run_id + suffix)).exists():
            raise FileExistsError(f"Refusing to overwrite existing run {run_id}")
    import torch
    torch.set_num_threads(4)
    samples = load_hotpotqa(args.parquet, n_samples=args.n)
    if len(samples) != args.n:
        raise ValueError("Requested sample count exceeds dataset size")
    method = OfficialDRAG(args.repo, args.llm_base_url, args.llm_model, args.embedding_model,
                          max_query_debate_rounds=args.max_query_debate_rounds,
                          max_answer_debate_rounds=args.max_answer_debate_rounds)
    metrics = run_method(method, samples, output, run_id, save_traces=not args.no_traces)
    print(json.dumps(metrics, indent=2))
    records = [json.loads(line) for line in (output / "predictions" / (run_id + ".jsonl")).read_text().splitlines()]
    if len(records) != args.n or any(r["error"] or not r["prediction"].strip() for r in records):
        raise RuntimeError(f"Smoke failed; inspect {output / 'predictions' / (run_id + '.jsonl')}")
    print(f"PASS: {len(records)} predictions without errors; run_id={run_id}")


if __name__ == "__main__":
    main()
