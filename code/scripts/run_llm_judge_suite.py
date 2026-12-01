#!/usr/bin/env python3
"""Run the unified LLM judge over multiple prediction artifacts.

The evaluator itself lives in :mod:`eval_memory_llm_judge`; this script only
handles manifest-driven batching across methods and benchmarks.  A manifest is
either JSON or YAML and can contain one benchmark block or a list of blocks.

Example YAML::

    benchmarks:
      - benchmark: hotpotqa
        methods:
          - name: zep
            predictions: /path/to/zep.jsonl
          - name: memorybank
            predictions: /path/to/memorybank.jsonl
      - benchmark: mab_lme
        mab_source: /path/to/longmemeval_s.jsonl
        methods:
          - name: letta
            predictions: /path/to/letta.jsonl

The LoCoMo-specific legacy runner can still resolve historical SUMMARY.md
references.  This runner intentionally requires explicit prediction paths so
that stale experiment indexes cannot silently select the wrong artifact.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from eval_memory_llm_judge import (
    BENCHMARKS,
    JUDGE_PROTOCOL_ALIASES,
    DEFAULT_MAB_SOURCE,
    _judge_one,
    _cache_key,
    _load_cached_results,
    _load_mab_types,
    _prediction,
    _read_jsonl,
    benchmark_config,
)


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_") or "method"


def _load_manifest(path: Path, *, benchmark_hint: str | None = None) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    text = path.read_text(encoding="utf-8")
    if suffix == ".md":
        return _load_artifact_index(path, benchmark_hint=benchmark_hint)
    if suffix in {".yaml", ".yml"}:
        try:
            import yaml  # type: ignore
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise SystemExit(
                "YAML manifest requested but PyYAML is unavailable; use JSON "
                "or install PyYAML."
            ) from exc
        payload = yaml.safe_load(text)
    else:
        payload = json.loads(text)

    if isinstance(payload, dict) and "benchmarks" in payload:
        blocks = payload["benchmarks"]
    elif isinstance(payload, dict) and "benchmark" in payload:
        blocks = [payload]
    else:
        raise ValueError(
            f"{path} must contain either 'benchmark' or a 'benchmarks' list"
        )
    if not isinstance(blocks, list) or not blocks:
        raise ValueError(f"{path} contains no benchmark blocks")

    normalized: list[dict[str, Any]] = []
    for block_index, block in enumerate(blocks):
        if not isinstance(block, dict):
            raise ValueError(f"Benchmark block {block_index} is not an object")
        benchmark = str(block.get("benchmark") or "").strip()
        if benchmark not in BENCHMARKS:
            choices = ", ".join(sorted(BENCHMARKS))
            raise ValueError(
                f"Unsupported benchmark {benchmark!r}; choose from: {choices}"
            )
        methods = block.get("methods")
        if not isinstance(methods, list) or not methods:
            raise ValueError(f"Benchmark {benchmark!r} must contain a non-empty methods list")

        normalized_methods: list[dict[str, Any]] = []
        for method_index, method in enumerate(methods):
            if not isinstance(method, dict):
                raise ValueError(
                    f"{benchmark} method {method_index} is not an object"
                )
            name = str(method.get("name") or "").strip()
            prediction_path = str(method.get("predictions") or "").strip()
            if not name or not prediction_path:
                raise ValueError(
                    f"{benchmark} method {method_index} needs name and predictions"
                )
            normalized_methods.append(
                {
                    "name": name,
                    "predictions": prediction_path,
                    "family": method.get("family"),
                    "source_ref": method.get("source_ref"),
                    "categories": method.get("categories", block.get("categories")),
                    "mab_source": method.get("mab_source", block.get("mab_source")),
                    "judge_protocol": method.get(
                        "judge_protocol", block.get("judge_protocol")
                    ),
                }
            )
        normalized.append(
            {
                "benchmark": benchmark,
                "methods": normalized_methods,
                "categories": block.get("categories"),
                "mab_source": block.get("mab_source"),
                "judge_protocol": block.get("judge_protocol"),
            }
        )
    return normalized


def _load_artifact_index(path: Path, *, benchmark_hint: str | None) -> list[dict[str, Any]]:
    """Convert a Markdown artifact table into one explicit suite block.

    The current artifact indexes keep prediction links relative to the index
    file.  Only rows with a ``Prediction`` column are imported; reports,
    metrics, and traces are intentionally ignored.
    """
    text = path.read_text(encoding="utf-8")
    benchmark_match = re.search(r"(?im)^#\s+MAB-LME\b", text)
    if benchmark_hint:
        benchmark = benchmark_hint
    elif benchmark_match or "mab_lme" in path.name.lower():
        benchmark = "mab_lme"
    else:
        raise ValueError(
            f"Could not infer benchmark from artifact index {path}; "
            "pass --benchmark or use a JSON/YAML manifest."
        )
    if benchmark not in BENCHMARKS:
        raise ValueError(f"Unsupported benchmark in artifact index: {benchmark}")

    # ``hotpotqa_2wiki_7b_artifacts.md`` intentionally contains two independent
    # tables.  Restrict parsing to the requested level-2 section, otherwise a
    # HotpotQA run would silently ingest the following 2Wiki table as well.
    section_patterns: dict[str, tuple[str, str]] = {
        "hotpotqa": (r"^##\s+HotpotQA\b", r"^##\s+"),
        "twowikimultihopqa": (r"^##\s+2WikiMultihopQA\b", r"^##\s+"),
        "nq_rear": (r"^#\s+NQ-REAR\b", r"^#\s+"),
        "mab_lme": (r"^#\s+MAB-LME\b", r"^#\s+"),
        "graphrag_bench_medical": (
            r"^##\s+GraphRAG-Bench\s+Medical\b",
            r"^##\s+",
        ),
        "graphrag_bench_novel": (
            r"^##\s+GraphRAG-Bench\s+Novel\b",
            r"^##\s+",
        ),
    }
    section = section_patterns.get(benchmark)
    if section is not None:
        start_match = re.search(section[0], text, flags=re.IGNORECASE | re.MULTILINE)
        if start_match is None:
            raise ValueError(
                f"Could not find the {benchmark} section in artifact index {path}"
            )
        end_match = re.search(
            section[1], text[start_match.end() :], flags=re.IGNORECASE | re.MULTILINE
        )
        end = start_match.end() + end_match.start() if end_match else len(text)
        text = text[start_match.start() : end]

    lines = text.splitlines()
    header_index: int | None = None
    columns: list[str] = []
    for index, line in enumerate(lines):
        if not line.lstrip().startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        lowered = {cell.lower(): position for position, cell in enumerate(cells)}
        if "method" in lowered and "prediction" in lowered:
            header_index = index
            columns = cells
            break
    if header_index is None:
        raise ValueError(f"No Method/Prediction Markdown table found in {path}")

    column_positions = {cell.lower(): index for index, cell in enumerate(columns)}
    method_position = column_positions["method"]
    prediction_position = column_positions["prediction"]
    methods: list[dict[str, Any]] = []
    link_pattern = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
    for line in lines[header_index + 2 :]:
        if not line.lstrip().startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) <= max(method_position, prediction_position):
            continue
        method_name = cells[method_position].strip()
        prediction_cell = cells[prediction_position]
        link_match = link_pattern.search(prediction_cell)
        if not method_name or not link_match:
            continue
        prediction_path = Path(link_match.group(1))
        if not prediction_path.is_absolute():
            prediction_path = (path.parent / prediction_path).resolve()
        methods.append(
            {
                "name": method_name,
                "predictions": str(prediction_path),
                "source_ref": str(path),
                "categories": None,
                "mab_source": str(DEFAULT_MAB_SOURCE) if benchmark == "mab_lme" else None,
                "judge_protocol": None,
            }
        )
    if not methods:
        raise ValueError(f"No prediction artifacts found in {path}")
    return [{
        "benchmark": benchmark,
        "methods": methods,
        "categories": None,
        "mab_source": str(DEFAULT_MAB_SOURCE) if benchmark == "mab_lme" else None,
        "judge_protocol": None,
    }]


def _categories(value: Any, default: set[str] | None) -> set[str] | None:
    if value == "all":
        return None
    if value is None or value == "":
        return default
    if isinstance(value, str):
        return {item.strip() for item in value.split(",") if item.strip()}
    if isinstance(value, (list, tuple, set)):
        return {str(item).strip() for item in value if str(item).strip()}
    raise ValueError(f"Unsupported categories value: {value!r}")


def _row_category(row: dict[str, Any]) -> str:
    return str(row.get("category", row.get("type")))


def _eligible_rows(
    rows: list[dict[str, Any]],
    *,
    categories: set[str] | None,
    limit: int | None,
) -> tuple[list[dict[str, Any]], int]:
    protocol_rows = [
        row for row in rows
        if categories is None or _row_category(row) in categories
    ]
    if limit is not None:
        protocol_rows = protocol_rows[:limit]
    return protocol_rows, len(protocol_rows)


def _score_summary(
    results: list[dict[str, Any]],
    *,
    benchmark: str,
    method: dict[str, Any],
    prediction_path: Path,
    n_input: int,
    n_protocol: int,
    n_llm_judged: int,
    n_reused: int,
    n_skipped_zero: int,
    model: str,
    endpoint: str,
    protocol: str | None,
) -> dict[str, Any]:
    scores = [
        float(result["judge"]["score"])
        for result in results
        if isinstance(result.get("judge", {}).get("score"), (int, float))
        and math.isfinite(float(result["judge"]["score"]))
    ]
    raw_scores = [
        float(result["judge"]["raw_score_1_5"])
        for result in results
        if isinstance(result.get("judge", {}).get("raw_score_1_5"), (int, float))
        and math.isfinite(float(result["judge"]["raw_score_1_5"]))
    ]
    labels = Counter(
        result.get("judge", {}).get("label", result.get("judge", {}).get("metric", "ERROR"))
        for result in results
    )
    by_category: dict[str, list[float]] = defaultdict(list)
    raw_by_category: dict[str, list[float]] = defaultdict(list)
    for result in results:
        score = result.get("judge", {}).get("score")
        if isinstance(score, (int, float)) and math.isfinite(float(score)):
            category = str(result.get("judge_category", result.get("category")))
            by_category[category].append(float(score))
        raw_score = result.get("judge", {}).get("raw_score_1_5")
        if isinstance(raw_score, (int, float)) and math.isfinite(float(raw_score)):
            category = str(result.get("judge_category", result.get("category")))
            raw_by_category[category].append(float(raw_score))

    def mean(values: list[float]) -> float | None:
        return sum(values) / len(values) if values else None

    score = mean(scores)
    return {
        "benchmark": benchmark,
        "evaluator": benchmark_config(benchmark, protocol)["evaluator"],
        "prompt_version": benchmark_config(benchmark, protocol)["evaluator"],
        "judge_protocol": protocol,
        "method": method["name"],
        "family": method.get("family"),
        "source_ref": method.get("source_ref"),
        "predictions": str(prediction_path),
        "model": model,
        "endpoint": endpoint,
        "n_input": n_input,
        "n_protocol": n_protocol,
        "n_eligible": n_protocol,
        "n_llm_judged": n_llm_judged,
        "n_reused": n_reused,
        "n_skipped_zero": n_skipped_zero,
        "n_scored": len(scores),
        "n_errors": len(results) - len(scores),
        "score": score,
        "score_percent": 100 * score if score is not None else None,
        "raw_score_1_5": mean(raw_scores) if raw_scores else None,
        "labels": dict(labels),
        "by_category": {
            key: {
                "n": len(values),
                "score": mean(values),
                "score_percent": 100 * mean(values) if values else None,
                **({"raw_score_1_5": mean(raw_by_category.get(key, []))}
                   if raw_by_category.get(key) else {}),
            }
            for key, values in sorted(by_category.items())
        },
    }


def _run_method(
    block: dict[str, Any],
    method: dict[str, Any],
    *,
    output_dir: Path,
    base_url: str,
    model: str,
    workers: int,
    timeout: float,
    retries: int,
    max_tokens: int,
    limit: int | None,
    include_errors: bool,
    cli_mab_source: Path | None,
    cli_judge_protocol: str | None,
    resume: bool,
) -> dict[str, Any]:
    benchmark = block["benchmark"]
    requested_protocol = (
        method.get("judge_protocol")
        or block.get("judge_protocol")
        or cli_judge_protocol
    )
    config = benchmark_config(benchmark, requested_protocol)
    protocol = config["judge_protocol"]
    prediction_path = Path(method["predictions"])
    if not prediction_path.is_file():
        raise FileNotFoundError(f"Prediction file not found: {prediction_path}")
    rows = _read_jsonl(prediction_path)

    block_categories = _categories(
        method.get("categories", block.get("categories")), config["categories"]
    )
    eligible, n_protocol = _eligible_rows(rows, categories=block_categories, limit=limit)
    if include_errors:
        eligible = [
            row for row in rows
            if block_categories is None or _row_category(row) in block_categories
        ]
        if limit is not None:
            eligible = eligible[:limit]
        n_protocol = sum(
            block_categories is None or _row_category(row) in block_categories
            for row in rows
        )
    if not eligible:
        raise ValueError(f"No eligible rows in {prediction_path}")

    # Empty/error predictions cannot be correct. Keep them in the denominator
    # as explicit zero-score records, but do not spend judge requests on them.
    zero_results: list[dict[str, Any]] = []
    judge_items: list[tuple[int, dict[str, Any]]] = []
    if not include_errors:
        judged_rows: list[tuple[int, dict[str, Any]]] = []
        for index, row in enumerate(eligible):
            if row.get("error") or not _prediction(row).strip():
                reason = (
                    "prediction row has generation error"
                    if row.get("error")
                    else "empty prediction"
                )
                if config["kind"] in {"msrs_geval", "unified_llm_score"}:
                    skipped_judge = {
                        "score": 0.0,
                        "raw_score_1_5": 1.0,
                        "score_percent": 0.0,
                        "label": "GEVAL" if config["kind"] == "msrs_geval" else "SCORE",
                        "metric": (
                            "msrs_geval_relevance"
                            if config["kind"] == "msrs_geval"
                            else "unified_llm_score"
                        ),
                        "reason": reason,
                    }
                else:
                    skipped_judge = {"score": 0, "label": "WRONG", "reason": reason}
                zero_results.append(
                    {
                        "index": index,
                        "sample_id": row.get("sample_id"),
                        "qid": row.get("qid"),
                        "prediction_id": row.get("prediction_id"),
                        "artifact_id": row.get("artifact_id"),
                        "category": row.get("category", row.get("type")),
                        "question": row.get("question"),
                        "gold_answers": row.get("gold_answers", row.get("gold_answer")),
                        "prediction": row.get("prediction"),
                        "evaluator": config["evaluator"],
                        "prompt_version": config["evaluator"],
                        "judge_protocol": protocol,
                        "cache_key": _cache_key(
                            index,
                            row,
                            benchmark=benchmark,
                            protocol=protocol,
                            model=model,
                        ),
                        "error": row.get("error"),
                        "skipped": True,
                        "skip_reason": reason,
                        "judge": skipped_judge,
                        "raw_response": "",
                        "usage": None,
                    }
                )
            else:
                judged_rows.append((index, row))
        judge_items = judged_rows
        eligible = [row for _, row in judged_rows]
    else:
        judge_items = list(enumerate(eligible))

    mab_source_value = method.get("mab_source") or block.get("mab_source")
    mab_source = Path(mab_source_value) if mab_source_value else cli_mab_source
    mab_types: dict[tuple[str, str], str] = {}
    if config["kind"] == "mab_lme":
        if mab_source is not None and mab_source.is_file():
            mab_types = _load_mab_types(mab_source)
        elif not any(
            row.get("question_type") or (row.get("metadata") or {}).get("question_type")
            for row in eligible
        ):
            raise FileNotFoundError(
                "MAB-LME requires a valid mab_source or question_type in predictions; "
                f"checked {mab_source}"
            )

    endpoint = base_url.rstrip("/") + "/chat/completions"
    benchmark_dir = output_dir / benchmark
    benchmark_dir.mkdir(parents=True, exist_ok=True)
    protocol_suffix = (
        ""
        if protocol in {None, "factuality_f1"}
        else f".{_slug(protocol)}"
    )
    output_path = benchmark_dir / f"{_slug(method['name'])}{protocol_suffix}.jsonl"
    cached = (
        _load_cached_results(
            output_path,
            judge_items,
            benchmark=benchmark,
            protocol=protocol,
            model=model,
        )
        if resume
        else {}
    )
    judge_items = [item for item in judge_items if item[0] not in cached]
    results: list[dict[str, Any]] = list(zero_results) + list(cached.values())
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [
            pool.submit(
                _judge_one,
                index,
                row,
                benchmark=benchmark,
                url=endpoint,
                model=model,
                timeout=timeout,
                retries=retries,
                max_tokens=max_tokens,
                mab_types=mab_types,
                protocol=protocol,
            )
            for index, row in judge_items
        ]
        for done, future in enumerate(concurrent.futures.as_completed(futures), 1):
            result = future.result()
            result.update(
                {
                    "method": method["name"],
                    "family": method.get("family"),
                    "source_ref": method.get("source_ref"),
                    "prediction_path": str(prediction_path),
                }
            )
            results.append(result)
            if done % 20 == 0 or done == len(futures):
                print(
                    f"{benchmark}/{method['name']}: judged {done}/{len(futures)} "
                    f"(reused {len(cached)})",
                    flush=True,
                )
    results.sort(key=lambda item: item["index"])

    with output_path.open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")

    summary = _score_summary(
        results,
        benchmark=benchmark,
        method=method,
        prediction_path=prediction_path,
        n_input=len(rows),
        n_protocol=n_protocol,
        n_llm_judged=len(judge_items),
        n_reused=len(cached),
        n_skipped_zero=len(zero_results),
        model=model,
        endpoint=endpoint,
        protocol=protocol,
    )
    summary["judge_output"] = str(output_path)
    summary["mab_source"] = str(mab_source) if mab_source else None
    (benchmark_dir / f"{_slug(method['name'])}{protocol_suffix}.summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", type=Path)
    source.add_argument(
        "--artifact-index",
        type=Path,
        help="Markdown artifact index; pass --benchmark when it is not inferable",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results/llm_judge/suite"))
    parser.add_argument("--base-url", default="http://127.0.0.1:8009/v1")
    parser.add_argument("--model", default="/raid5/zhiyangli/model/Qwen2.5-32B-Instruct")
    parser.add_argument("--mab-source", type=Path, default=None)
    parser.add_argument(
        "--judge-protocol",
        "--graphrag-protocol",
        default=None,
        choices=sorted(JUDGE_PROTOCOL_ALIASES),
        help=(
            "Override the GraphRAG-Bench or LoCoMo protocol for blocks without "
            "judge_protocol."
        ),
    )
    parser.add_argument(
        "--benchmark",
        default=None,
        help="Run one benchmark, or a comma-separated list (e.g. hotpotqa,twowikimultihopqa)",
    )
    parser.add_argument(
        "--methods",
        default=None,
        help="Run only these comma-separated method names after loading the manifest",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--limit", type=int, default=None, help="Limit rows per method")
    parser.add_argument("--include-errors", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse valid scored rows already present in the protocol-specific output.",
    )
    args = parser.parse_args()

    source_path = args.manifest or args.artifact_index
    assert source_path is not None
    requested_benchmarks = (
        [item.strip() for item in args.benchmark.split(",") if item.strip()]
        if args.benchmark
        else []
    )
    if source_path.suffix.lower() == ".md" and len(requested_benchmarks) > 1:
        blocks = []
        for benchmark in requested_benchmarks:
            blocks.extend(_load_manifest(source_path, benchmark_hint=benchmark))
    else:
        blocks = _load_manifest(
            source_path,
            benchmark_hint=requested_benchmarks[0] if requested_benchmarks else None,
        )
    if args.benchmark:
        blocks = [
            block for block in blocks if block["benchmark"] in requested_benchmarks
        ]
        if not blocks:
            raise SystemExit(
                f"No benchmark(s) {', '.join(requested_benchmarks)!r} found in {source_path}"
            )

    if args.methods:
        requested_methods = {
            item.strip() for item in args.methods.split(",") if item.strip()
        }
        for block in blocks:
            block["methods"] = [
                method for method in block["methods"]
                if method["name"] in requested_methods
            ]
        blocks = [block for block in blocks if block["methods"]]
        if not blocks:
            raise SystemExit(
                f"No requested methods found: {', '.join(sorted(requested_methods))}"
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_summaries: list[dict[str, Any]] = []
    for block_index, block in enumerate(blocks, 1):
        print(
            f"[{block_index}/{len(blocks)}] {block['benchmark']} "
            f"({len(block['methods'])} methods)",
            flush=True,
        )
        for method in block["methods"]:
            print(
                f"  {method['name']} -> {method['predictions']}",
                flush=True,
            )
            all_summaries.append(
                _run_method(
                    block,
                    method,
                    output_dir=args.output_dir,
                    base_url=args.base_url,
                    model=args.model,
                    workers=args.workers,
                    timeout=args.timeout,
                    retries=args.retries,
                    max_tokens=args.max_tokens,
                    limit=args.limit,
                    include_errors=args.include_errors,
                    cli_mab_source=args.mab_source,
                    cli_judge_protocol=args.judge_protocol,
                    resume=args.resume,
                )
            )

    manifest_copy = args.output_dir / "manifest.normalized.json"
    manifest_copy.write_text(
        json.dumps(blocks, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    suite_summary = {
        "suite_version": 1,
        "manifest": str(source_path),
        "model": args.model,
        "base_url": args.base_url,
        "workers": args.workers,
        "limit_per_method": args.limit,
        "benchmarks": sorted({summary["benchmark"] for summary in all_summaries}),
        "methods": all_summaries,
    }
    summary_path = args.output_dir / "suite_summary.json"
    summary_path.write_text(
        json.dumps(suite_summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(suite_summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
