#!/usr/bin/env python3
"""Measure one-context, all-query latency on MemoryAgentBench LongMemEval-S.

This is deliberately a serial speed smoke test.  A single sample contains one
conversation context and all of its questions; the method is prepared once
and then answers every question in that sample.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ragbench.data.loaders.memoryagentbench_longmemeval_s import (  # noqa: E402
    load_memoryagentbench_longmemeval_s,
)
from ragbench.llm.local_vllm import LocalVLLMClient  # noqa: E402
from ragbench.pipelines.run_memory_benchmark import run_memory_benchmark  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--method",
        choices=["mem0", "mem0_g", "amem", "raptor", "memoryos", "zep"],
        required=True,
    )
    parser.add_argument(
        "--data-path",
        default="/raid5/zhiyangli/benchmark/MemoryAgentBench/data/longmemeval_s.jsonl",
    )
    parser.add_argument("--context-index", type=int, default=0)
    parser.add_argument("--llm-model", default="/raid5/zhiyangli/model/Qwen2.5-7B-Instruct")
    parser.add_argument("--llm-base-url", default="http://localhost:8007/v1")
    parser.add_argument("--embed-model", default="/raid5/zhiyangli/model/all-MiniLM-L6-v2")
    parser.add_argument("--output-dir", default="/tmp/mab-lme-speed-smoke")
    parser.add_argument("--timeout", type=float, default=120.0)
    return parser.parse_args()


def build_method(args: argparse.Namespace, output_dir: Path):
    answer_llm = LocalVLLMClient(
        model=args.llm_model,
        base_url=args.llm_base_url,
        api_key="EMPTY",
        timeout=args.timeout,
    )
    runtime = output_dir / "runtime" / args.method

    if args.method == "mem0":
        from ragbench.methods.memory.mem0 import Mem0Config, Mem0MemoryMethod

        return Mem0MemoryMethod(
            config=Mem0Config(
                memory_dir=str(runtime),
                memory_llm_model=args.llm_model,
                memory_llm_base_url=args.llm_base_url,
                memory_embedding_model=args.embed_model,
                method_name="mab_lme_speed_mem0",
                reset_on_init=True,
            ),
            answer_llm=answer_llm,
        )

    if args.method == "mem0_g":
        from ragbench.methods.memory.mem0_g import Mem0GConfig, Mem0GMemoryMethod

        return Mem0GMemoryMethod(
            config=Mem0GConfig(
                memory_dir=str(runtime),
                graph_db_path=str(runtime / "kuzu"),
                memory_llm_model=args.llm_model,
                memory_llm_base_url=args.llm_base_url,
                memory_embedding_model=args.embed_model,
                method_name="mab_lme_speed_mem0_g",
                reset_on_init=True,
            ),
            answer_llm=answer_llm,
        )

    if args.method == "amem":
        from ragbench.methods.memory.amem import AMemConfig, AMemMemoryMethod

        return AMemMemoryMethod(
            config=AMemConfig(
                memory_dir=str(runtime),
                source_path=str(ROOT / "third_party" / "a-mem"),
                memory_llm_model=args.llm_model,
                memory_llm_base_url=args.llm_base_url,
                memory_embedding_model=args.embed_model,
            ),
            answer_llm=answer_llm,
        )

    if args.method == "memoryos":
        from ragbench.methods.memory.memoryos import MemoryOSConfig, MemoryOSMemoryMethod

        return MemoryOSMemoryMethod(
            config=MemoryOSConfig(
                memory_dir=str(runtime),
                method_name="mab_lme_speed_memoryos",
                memory_llm_model=args.llm_model,
                memory_llm_base_url=args.llm_base_url,
                memory_embedding_model=args.embed_model,
                show_ingest_progress=True,
            ),
            answer_llm=answer_llm,
        )

    if args.method == "zep":
        from ragbench.methods.memory.zep import ZepConfig, ZepMemoryMethod

        return ZepMemoryMethod(
            config=ZepConfig(
                method_name="mab_lme_speed_zep",
                memory_llm_model=args.llm_model,
                memory_llm_base_url=args.llm_base_url,
                memory_embedding_model=args.embed_model,
                memory_embedding_base_url="http://localhost:7999/v1",
                falkordb_embedded=True,
                reset_on_init=True,
                use_bulk=True,
            ),
            answer_llm=answer_llm,
        )

    from ragbench.methods.structure.raptor import RAPTOR, RAPTORConfig
    from ragbench.retrievers.dense import DenseRetriever

    return RAPTOR(
        embedding_model=DenseRetriever(model_name_or_path=args.embed_model),
        answer_llm=answer_llm,
        config=RAPTORConfig(source_path=str(ROOT / "third_party" / "raptor")),
    )


def main() -> int:
    args = parse_args()
    samples = load_memoryagentbench_longmemeval_s(args.data_path, n_samples=None)
    try:
        sample = samples[args.context_index]
    except IndexError as exc:
        raise SystemExit(f"context-index {args.context_index} out of range (n={len(samples)})") from exc

    output_dir = Path(args.output_dir) / args.method
    output_dir.mkdir(parents=True, exist_ok=True)
    print(
        json.dumps(
            {
                "method": args.method,
                "context_index": args.context_index,
                "sample_id": sample.sample_id,
                "conversation_turns": len(sample.conversation_turns),
                "queries": len(sample.qa_items),
                "llm_base_url": args.llm_base_url,
                "llm_model": args.llm_model,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    method = build_method(args, output_dir)
    started = time.perf_counter()
    metrics = run_memory_benchmark(
        method,
        [sample],
        output_dir=output_dir,
        run_id=f"mab_lme_s_{args.method}_context{args.context_index}",
        max_questions=None,
        save_traces=True,
        progress=True,
    )
    metrics["outer_wall_clock_s"] = time.perf_counter() - started
    print(json.dumps(metrics, ensure_ascii=False, indent=2, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
