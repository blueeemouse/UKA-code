#!/usr/bin/env python3
"""Run a LoCoMo-Refined-style judge on original LoCoMo C1-C4 predictions."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_memory_llm_judge import (  # noqa: E402
    BENCHMARKS,
    _judge_one,
    _read_jsonl,
)

DEFAULT_CATEGORIES = {
    name: config["categories"] for name, config in BENCHMARKS.items()
}


def _row_category(row: dict[str, Any]) -> str:
    return str(row.get("category", row.get("type")))


# The root SUMMARY.md still points MemoryBank at the historical 2026-07-08
# run.  The current latex-ustc/MEMORY_SUMMARY main-table row is the 2026-09-25
# 7B baseline below (14.55 EM / 33.28 F1).  Keep this override explicit so a
# stale summary index cannot silently contaminate the judge suite.
MAIN_TABLE_PRIMARY_PREDICTIONS = {
    "memorybank": Path(
        "/raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/"
        "memorybank__locomo__qwen25-7b-instruct__amem__8008__seed42__top10.jsonl"
    ),
}


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def _load_candidates(summary_path: Path) -> list[dict[str, Any]]:
    text = summary_path.read_text(encoding="utf-8")
    if "### LoCoMo\n" not in text:
        raise ValueError(f"LoCoMo section not found in {summary_path}")
    section = text.split("### LoCoMo\n", 1)[1].split("\n### ", 1)[0]
    refs = dict(re.findall(r"^\[(P\d+)\]:\s*(\S+)$", text, flags=re.MULTILINE))
    candidates: list[dict[str, Any]] = []
    for line in section.splitlines():
        match = re.match(
            r"^\|(RAG Systems|Memory Systems)\|([^|]+)\|.*?\|\[(P\d+)\]",
            line,
        )
        if not match:
            continue
        family, method, source_ref = match.groups()
        method = method.strip()
        # ReAct is present in the historical SUMMARY.md, but is not one of
        # the 21 rows in the current paper main table. IRCoT is also excluded.
        if method.lower() in {"react", "ircot"}:
            continue
        if source_ref not in refs:
            raise FileNotFoundError(f"Missing {source_ref} in {summary_path}")
        prediction_path = Path(refs[source_ref])
        manifest_source_ref = f"[{source_ref}]"
        primary_path = MAIN_TABLE_PRIMARY_PREDICTIONS.get(method.lower())
        if primary_path is not None:
            if not primary_path.is_file():
                raise FileNotFoundError(
                    f"Missing current main-table artifact for {method}: {primary_path}"
                )
            prediction_path = primary_path
            manifest_source_ref = "[MEMORY_SUMMARY:LOCOMO-7B-main]"
        if not prediction_path.is_file():
            raise FileNotFoundError(f"Missing prediction file for {method}: {prediction_path}")
        candidates.append(
            {
                "family": family,
                "method": method,
                "source_ref": manifest_source_ref,
                "prediction_path": str(prediction_path),
            }
        )
    if len(candidates) != 21:
        raise ValueError(f"Expected 21 non-IRCoT LoCoMo methods, found {len(candidates)}")
    return candidates


def _artifact_root(candidate: dict[str, Any]) -> str | None:
    if candidate["method"].lower() != "raptor":
        return None
    prediction_path = Path(candidate["prediction_path"])
    trace_path = prediction_path.parent.parent / "traces" / prediction_path.name
    if not trace_path.is_file():
        return None
    try:
        row = json.loads(trace_path.open(encoding="utf-8").readline())
    except Exception:
        return None
    cache_path = ((row.get("extra") or {}).get("tree_cache_path"))
    if cache_path:
        return str(Path(cache_path).parent)
    return None


def _eligible_rows(rows: list[dict[str, Any]], *, limit: int | None) -> list[dict[str, Any]]:
    protocol = [row for row in rows if _row_category(row) in DEFAULT_CATEGORIES["locomo"]]
    eligible = [row for row in protocol if not row.get("error") and str(row.get("prediction", "")).strip()]
    return eligible[:limit] if limit is not None else eligible


def _run_method(
    candidate: dict[str, Any],
    *,
    output_dir: Path,
    base_url: str,
    model: str,
    workers: int,
    timeout: float,
    retries: int,
    max_tokens: int,
    limit: int | None,
) -> dict[str, Any]:
    rows = _read_jsonl(Path(candidate["prediction_path"]))
    eligible = _eligible_rows(rows, limit=limit)
    results: list[dict[str, Any]] = []
    endpoint = base_url.rstrip("/") + "/chat/completions"
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [
            pool.submit(
                _judge_one,
                index,
                row,
                benchmark="locomo",
                url=endpoint,
                model=model,
                timeout=timeout,
                retries=retries,
                max_tokens=max_tokens,
                mab_types={},
            )
            for index, row in enumerate(eligible)
        ]
        for done, future in enumerate(concurrent.futures.as_completed(futures), 1):
            result = future.result()
            result["method"] = candidate["method"]
            result["family"] = candidate["family"]
            result["source_ref"] = candidate["source_ref"]
            result["prediction_path"] = candidate["prediction_path"]
            result["artifact_root"] = candidate.get("artifact_root")
            results.append(result)
            if done % 20 == 0 or done == len(futures):
                print(f"{candidate['method']}: judged {done}/{len(futures)}", flush=True)
    results.sort(key=lambda item: item["index"])
    output_path = output_dir / f"{_slug(candidate['method'])}.jsonl"
    with output_path.open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
    labels = Counter(result["judge"].get("label", "ERROR") for result in results)
    return {
        **candidate,
        "artifact_root": candidate.get("artifact_root"),
        "n_input": len(rows),
        "n_protocol": sum(_row_category(row) in DEFAULT_CATEGORIES["locomo"] for row in rows),
        "n_eligible": len(eligible),
        "labels": dict(labels),
        "correct_rate": labels.get("CORRECT", 0) / len(results) if results else None,
        "judge_output": str(output_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("/raid5/zhiyangli/LLM-KnowledgeArena-Results/SUMMARY.md"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results/llm_judge/locomo"))
    parser.add_argument("--base-url", default="http://127.0.0.1:8014/v1")
    parser.add_argument("--model", default="qwen25-32b-judge")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--methods",
        default=None,
        help="Comma-separated method names to run; defaults to all 21 main-table methods.",
    )
    args = parser.parse_args()

    candidates = _load_candidates(args.summary)
    if args.methods:
        requested = {item.strip().lower() for item in args.methods.split(",") if item.strip()}
        candidates = [candidate for candidate in candidates if candidate["method"].lower() in requested]
        if not candidates:
            raise SystemExit(f"No requested methods found: {sorted(requested)}")
    for candidate in candidates:
        candidate["artifact_root"] = _artifact_root(candidate)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "benchmark": "locomo",
        "protocol": "Original LoCoMo C1-C4 + LoCoMo-Refined-style judge",
        "prompt_version": BENCHMARKS["locomo"]["evaluator"],
        "base_url": args.base_url,
        "model": args.model,
        "limit_per_method": args.limit,
        "methods": [],
    }
    (args.output_dir / "candidate_manifest.json").write_text(
        json.dumps(candidates, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    for number, candidate in enumerate(candidates, 1):
        print(f"[{number}/{len(candidates)}] {candidate['method']} -> {candidate['prediction_path']}", flush=True)
        summary["methods"].append(
            _run_method(
                candidate,
                output_dir=args.output_dir,
                base_url=args.base_url,
                model=args.model,
                workers=args.workers,
                timeout=args.timeout,
                retries=args.retries,
                max_tokens=args.max_tokens,
                limit=args.limit,
            )
        )
    summary_path = args.output_dir / "suite_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
