"""Run a zero-shot FRAMES evaluation against an OpenAI-compatible LLM endpoint."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path
from typing import Any

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ragbench.data.loaders.frames import DEFAULT_ROOT, load_frames
from ragbench.llm.local_vllm import LocalVLLMClient
from ragbench.metrics.em_f1 import aggregate, best_score


DEFAULTS = {
    "root": str(DEFAULT_ROOT),
    "llm_base_url": "http://127.0.0.1:8004/v1",
    "llm_model": "/raid5/zhiyangli/model/Qwen2.5-7B-Instruct",
    "output_dir": "/raid5/zhiyangli/LLM-KnowledgeArena-Results",
    "n": -1,
    "max_tokens": 96,
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=DEFAULTS["root"])
    p.add_argument("--split", default="test")
    p.add_argument("--n", type=int, default=DEFAULTS["n"])
    p.add_argument("--llm-base-url", default=DEFAULTS["llm_base_url"])
    p.add_argument("--llm-model", default=DEFAULTS["llm_model"])
    p.add_argument("--output-dir", default=DEFAULTS["output_dir"])
    p.add_argument("--max-tokens", type=int, default=DEFAULTS["max_tokens"])
    p.add_argument("--run-id", default=None)
    p.add_argument("--no-traces", action="store_true")
    return p.parse_args()


def _write_jsonl_record(handle, record: dict[str, Any]) -> None:
    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    handle.flush()


def _prompt(sample) -> str:
    links = "\n".join(
        f"- {doc.title}: {doc.metadata.get('url')}" for doc in sample.context_docs
    )
    return (
        "Answer the FRAMES benchmark question. The local benchmark checkout only "
        "provides the source Wikipedia links, not article text, so use your factual "
        "knowledge and the link titles as hints. Return only the final answer, with "
        "no explanation.\n\n"
        f"Question: {sample.question}\n\n"
        f"Relevant Wikipedia links:\n{links}\n\n"
        "Final answer:"
    )


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _by_reasoning_type(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    buckets: dict[str, dict[str, list[float]]] = {}
    for row in rows:
        raw = row.get("type") or "unknown"
        types = [part.strip() for part in str(raw).split("|") if part.strip()] or ["unknown"]
        for typ in types:
            bucket = buckets.setdefault(typ, {"em": [], "f1": [], "latency_ms": []})
            bucket["em"].append(float(row.get("em") or 0.0))
            bucket["f1"].append(float(row.get("f1") or 0.0))
            bucket["latency_ms"].append(float(row.get("latency_ms") or 0.0))
    return {
        typ: {
            "em": _mean(vals["em"]),
            "f1": _mean(vals["f1"]),
            "avg_latency_ms": _mean(vals["latency_ms"]),
            "n": float(len(vals["em"])),
        }
        for typ, vals in sorted(buckets.items())
    }


def main() -> int:
    args = parse_args()
    n_samples = None if args.n < 0 else args.n
    samples = load_frames(args.root, split=args.split, n_samples=n_samples)
    run_id = args.run_id or (
        f"frames_zero_shot_links__qwen25-7b-instruct__n{len(samples)}__8004__"
        f"{dt.datetime.now().strftime('%Y%m%d')}"
    )

    output_dir = Path(args.output_dir)
    pred_dir = output_dir / "predictions"
    metric_dir = output_dir / "metrics"
    trace_dir = output_dir / "traces"
    for directory in (pred_dir, metric_dir, trace_dir):
        directory.mkdir(parents=True, exist_ok=True)

    pred_path = pred_dir / f"{run_id}.jsonl"
    trace_path = trace_dir / f"{run_id}.jsonl"
    metric_path = metric_dir / f"{run_id}.json"

    llm = LocalVLLMClient(model=args.llm_model, base_url=args.llm_base_url, timeout=180.0)
    em_list: list[float] = []
    f1_list: list[float] = []
    latencies: list[float] = []
    prompt_tokens_total = 0
    completion_tokens_total = 0
    rows: list[dict[str, Any]] = []

    print(f"[1/2] Loaded {len(samples)} FRAMES samples from {args.root}")
    print(f"[2/2] Running {run_id} against {args.llm_base_url}")
    t0 = time.perf_counter()
    with pred_path.open("w", encoding="utf-8") as fpred, trace_path.open(
        "w", encoding="utf-8"
    ) as ftrace:
        for sample in tqdm(samples, desc=run_id):
            prompt = _prompt(sample)
            item_t0 = time.perf_counter()
            error = None
            response = None
            prediction = ""
            try:
                response = llm.complete(
                    prompt,
                    system="You answer factual benchmark questions concisely.",
                    max_tokens=args.max_tokens,
                    temperature=0.0,
                )
                prediction = response.text
            except Exception as exc:
                error = repr(exc)
            latency_ms = (time.perf_counter() - item_t0) * 1000
            latencies.append(latency_ms)

            if response is not None:
                prompt_tokens_total += int(response.prompt_tokens or 0)
                completion_tokens_total += int(response.completion_tokens or 0)

            em, f1 = best_score(prediction, sample.answers)
            em_list.append(em)
            f1_list.append(f1)
            row = {
                "qid": sample.qid,
                "question": sample.question,
                "gold_answers": sample.answers,
                "prediction": prediction,
                "em": em,
                "f1": f1,
                "level": sample.metadata.get("level"),
                "type": sample.metadata.get("type"),
                "latency_ms": latency_ms,
                "wiki_links": sample.metadata.get("wiki_links"),
                "error": error,
            }
            rows.append(row)
            _write_jsonl_record(fpred, row)
            if not args.no_traces:
                _write_jsonl_record(
                    ftrace,
                    {
                        "qid": sample.qid,
                        "prompt": prompt,
                        "raw_completion": prediction,
                        "token_usage": {
                            "prompt_tokens": int(response.prompt_tokens or 0)
                            if response is not None
                            else 0,
                            "completion_tokens": int(response.completion_tokens or 0)
                            if response is not None
                            else 0,
                        },
                        "latency_ms": latency_ms,
                        "error": error,
                    },
                )

    wall_s = time.perf_counter() - t0
    metrics = aggregate(em_list, f1_list)
    metrics.update(
        {
            "wall_clock_s": wall_s,
            "avg_latency_ms": _mean(latencies),
            "prompt_tokens_total": prompt_tokens_total,
            "completion_tokens_total": completion_tokens_total,
            "run_id": run_id,
            "dataset": "frames",
            "method": "zero_shot_links",
            "source_root": str(Path(args.root)),
            "note": (
                "Local FRAMES checkout includes questions, answers, and Wikipedia URLs, "
                "but no article text; this is not a full retrieval run."
            ),
            "by_reasoning_type": _by_reasoning_type(rows),
        }
    )
    metric_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Metrics ===")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"\nPredictions: {pred_path}")
    print(f"Metrics:     {metric_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
