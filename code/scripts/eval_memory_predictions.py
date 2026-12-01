#!/usr/bin/env python
"""Evaluate memory benchmark predictions with deterministic NLP metrics.

This script intentionally excludes LLM-as-judge evaluation. Lexical/semantic
metrics and judge-based metrics should be runnable as separate stages because
they have different dependencies, costs, and reproducibility properties.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from tqdm import tqdm

from ragbench.metrics.memory_nlp import average_dicts, check_nltk_resources, score_prediction
from ragbench.metrics.answer_simplify import AnswerSimplifier


DEFAULT_SEMANTIC_MODEL = "/raid5/zhiyangli/model/Qwen3-Embedding-0.6B"
DEFAULT_NLTK_DATA = "/raid5/zhiyangli/LLM-KnowledgeArena-Results/resources/nltk_data"
DEFAULT_HF_HOME = "/raid5/zhiyangli/model/huggingface-cache"
DEFAULT_HF_HUB_CACHE = "/raid5/zhiyangli/model/huggingface-cache/hub"
DEFAULT_TRANSFORMERS_CACHE = "/raid5/zhiyangli/model/huggingface-cache/transformers"


BENCHMARK_CONFIGS = {
    "locomo": {
        "display_name": "LOCOMO",
        "categories": {"1", "2", "3", "4"},
    },
    "longmemeval": {
        "display_name": "LongMemEval",
        "categories": {
            "multi-session",
            "temporal-reasoning",
            "knowledge-update",
            "single-session-user",
            "single-session-assistant",
            "single-session-preference",
        },
    },
    "mab_lme": {
        "display_name": "MemoryAgentBench LongMemEval-S",
        "categories": {"longmemeval_s"},
    },
}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as file_obj:
        for line in file_obj:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _git_info(path: Path) -> dict[str, Any]:
    def git(args: list[str]) -> str:
        return subprocess.check_output(
            ["git", "-C", str(path), *args],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()

    try:
        status = git(["status", "--short"])
        return {
            "path": str(path),
            "branch": git(["rev-parse", "--abbrev-ref", "HEAD"]),
            "commit": git(["rev-parse", "HEAD"]),
            "dirty": bool(status),
            "status_short": status,
        }
    except Exception as exc:
        return {"path": str(path), "error": repr(exc)}


def _invocation() -> dict[str, Any]:
    return {
        "command": " ".join([sys.executable, *sys.argv]),
        "argv": [sys.executable, *sys.argv],
        "cwd": os.getcwd(),
        "python_executable": sys.executable,
    }


def _eval_environment() -> dict[str, str | None]:
    keys = [
        "CUDA_VISIBLE_DEVICES",
        "NLTK_DATA",
        "HF_HOME",
        "HF_HUB_CACHE",
        "TRANSFORMERS_CACHE",
    ]
    return {key: os.environ.get(key) for key in keys}


def _run_id_from_path(path: Path) -> str:
    name = path.name
    if name.endswith(".jsonl"):
        return name[:-6]
    return path.stem


def _safe_float_dict(values: dict[str, Any]) -> dict[str, float]:
    return {key: float(value) for key, value in values.items()}


def _aggregate(records: list[dict[str, Any]], *, simplified: bool = False) -> dict[str, Any]:
    metric_key = "metrics_simplified" if simplified else "metrics"
    lexical_items = []
    semantic_items = []
    for record in records:
        metrics = record.get(metric_key)
        if not metrics:
            continue
        lex = metrics.get("lexical", {})
        sem = metrics.get("semantic", {})
        if lex:
            lexical_items.append(_safe_float_dict(lex))
        if sem:
            semantic_items.append(_safe_float_dict(sem))
    return {
        "n": len(records),
        "lexical": average_dicts(lexical_items),
        "semantic": average_dicts(semantic_items),
    }


def _build_statistics(records: list[dict[str, Any]], *, has_simplified: bool = False) -> dict[str, Any]:
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_sample: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_category[str(record["category"])].append(record)
        by_sample[str(record["sample_id"])].append(record)

    def _sample_stats(sample_records: list[dict[str, Any]]) -> dict[str, Any]:
        sample_by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in sample_records:
            sample_by_category[str(r["category"])].append(r)
        result: dict[str, Any] = {
            "total_questions": len(sample_records),
            "overall": _aggregate(sample_records),
            "categories": {
                cat: _aggregate(cat_records)
                for cat, cat_records in sorted(sample_by_category.items())
            },
        }
        if has_simplified:
            result["overall_simplified"] = _aggregate(sample_records, simplified=True)
            result["categories_simplified"] = {
                cat: _aggregate(cat_records, simplified=True)
                for cat, cat_records in sorted(sample_by_category.items())
            }
        return result

    sample_statistics = {
        sid: _sample_stats(s_records)
        for sid, s_records in sorted(by_sample.items())
    }

    overall: dict[str, Any] = {
        "summary": {
            "total_samples": len(by_sample),
            "total_questions": len(records),
            "category_totals": {
                cat: len(cat_records)
                for cat, cat_records in sorted(by_category.items())
            },
        },
        "overall": _aggregate(records),
        "categories": {
            cat: _aggregate(cat_records)
            for cat, cat_records in sorted(by_category.items())
        },
        "samples": sample_statistics,
    }
    if has_simplified:
        overall["overall_simplified"] = _aggregate(records, simplified=True)
        overall["categories_simplified"] = {
            cat: _aggregate(cat_records, simplified=True)
            for cat, cat_records in sorted(by_category.items())
        }
    return overall


def _write_markdown(path: Path, run_id: str, statistics: dict[str, Any], *, has_simplified: bool = False) -> None:
    lines = [
        f"# Memory Evaluation: {run_id}",
        "",
        "## Summary",
        f"- Total samples: {statistics['summary']['total_samples']}",
        f"- Total questions: {statistics['summary']['total_questions']}",
        "",
        "## Overall",
    ]

    def _fmt_group(label: str, metrics_dict: dict[str, Any], groups: list[str]):
        for group_name in groups:
            metrics = metrics_dict.get(group_name, {})
            if metrics:
                lines.append(f"- {label}{group_name}: " + ", ".join(f"{k}={v:.4f}" for k, v in metrics.items()))

    overall = statistics.get("overall", {})
    _fmt_group("", overall, ["lexical", "semantic"])
    if has_simplified:
        overall_s = statistics.get("overall_simplified", {})
        _fmt_group("simplified_", overall_s, ["lexical", "semantic"])

    lines.extend(["", "## By Category"])
    for category, category_stats in statistics["categories"].items():
        lines.append(f"- Category {category}: n={category_stats['n']}")
        _fmt_group("  ", category_stats, ["lexical", "semantic"])
        if has_simplified:
            cat_s = statistics.get("categories_simplified", {}).get(category, {})
            _fmt_group("  simplified_", cat_s, ["lexical", "semantic"])

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parse_categories(raw: str | None, benchmark: str) -> set[str] | None:
    if raw is None:
        return set(BENCHMARK_CONFIGS[benchmark]["categories"])
    if raw.strip().lower() in {"all", "none", ""}:
        return None
    return {item.strip() for item in raw.split(",") if item.strip()}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=sorted(BENCHMARK_CONFIGS), default="locomo")
    parser.add_argument("--predictions", required=True, help="Prediction JSONL path.")
    parser.add_argument(
        "--output-dir",
        default="/raid5/zhiyangli/LLM-KnowledgeArena-Results",
        help="Result root containing reports/.",
    )
    parser.add_argument(
        "--categories",
        default=None,
        help="Comma-separated categories to evaluate, or 'all'. Defaults are benchmark-specific.",
    )
    parser.add_argument(
        "--semantic-model",
        default=DEFAULT_SEMANTIC_MODEL,
        help="SentenceTransformer model/path for semantic similarity.",
    )
    parser.add_argument(
        "--simplify",
        action="store_true",
        default=False,
        help="Run LLM answer simplification before computing lexical metrics.",
    )
    parser.add_argument(
        "--simplify-base-url",
        default="http://localhost:8001/v1",
        help="Base URL for the simplification LLM endpoint (used with --simplify).",
    )
    parser.add_argument(
        "--simplify-model",
        default="/raid5/zhiyangli/model/Qwen2.5-7B-Instruct",
        help="Model name for answer simplification.",
    )
    parser.add_argument(
        "--no-semantic",
        action="store_true",
        default=False,
        help="Skip SentenceTransformer/BERTScore metrics; useful when only lexical EM/F1 is needed.",
    )
    return parser.parse_args()


def main() -> int:
    os.environ.setdefault("NLTK_DATA", DEFAULT_NLTK_DATA)
    os.environ.setdefault("HF_HOME", DEFAULT_HF_HOME)
    os.environ.setdefault("HF_HUB_CACHE", DEFAULT_HF_HUB_CACHE)
    os.environ.setdefault("TRANSFORMERS_CACHE", DEFAULT_TRANSFORMERS_CACHE)

    args = _parse_args()
    predictions_path = Path(args.predictions)
    output_dir = Path(args.output_dir)
    reports_dir = output_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    check_nltk_resources()

    include_categories = _parse_categories(args.categories, args.benchmark)
    run_id = _run_id_from_path(predictions_path)
    predictions = _read_jsonl(predictions_path)

    simplifier: AnswerSimplifier | None = None
    if args.simplify:
        simplifier = AnswerSimplifier(
            base_url=args.simplify_base_url,
            model=args.simplify_model,
        )

    # --- try loading existing report for raw metrics reuse ---
    json_path = reports_dir / f"{run_id}.memory_eval.json"
    existing_raw: dict[tuple[str, str], dict[str, Any]] = {}
    has_existing = json_path.exists()
    if has_existing:
        existing = json.loads(json_path.read_text())
        for r in existing.get("records", []):
            key = (str(r.get("sample_id")), str(r.get("qid")))
            existing_raw[key] = r

    records = []
    include_semantic = not args.no_semantic
    for prediction in tqdm(predictions, desc=f"Evaluating {run_id}"):
        category = str(prediction.get("category"))
        if include_categories is not None and category not in include_categories:
            continue
        gold_answers = [str(answer) for answer in prediction.get("gold_answers", []) if str(answer).strip()]
        if not gold_answers:
            continue

        pred_text = str(prediction.get("prediction") or "")
        key = (str(prediction.get("sample_id")), str(prediction.get("qid")))

        # --- raw metrics: reuse from existing report, or compute fresh ---
        existing = existing_raw.get(key)
        if existing is not None:
            raw_lexical = existing.get("metrics", {}).get("lexical", {})
            raw_semantic = existing.get("metrics", {}).get("semantic", {})
            best_gold = existing.get("best_gold")
        else:
            raw = score_prediction(
                pred_text, gold_answers,
                include_lexical=True, include_semantic=include_semantic,
                semantic_model=args.semantic_model,
            )
            raw_lexical = raw.get("lexical", {})
            raw_semantic = raw.get("semantic", {})
            best_gold = raw.get("best_gold")

        # --- simplified metrics ---
        simple_lexical: dict[str, float] | None = None
        simple_semantic: dict[str, float] | None = None
        pred_simple = ""
        if simplifier is not None:
            pred_simple = simplifier.simplify(
                str(prediction.get("question") or ""),
                pred_text,
            )
            simple = score_prediction(
                pred_simple, gold_answers,
                include_lexical=True, include_semantic=include_semantic,
                semantic_model=args.semantic_model,
            )
            simple_lexical = simple.get("lexical", {})
            simple_semantic = simple.get("semantic", {})

        record: dict[str, Any] = {
            "sample_id": prediction.get("sample_id"),
            "qid": prediction.get("qid"),
            "question": prediction.get("question"),
            "category": int(category) if category.isdigit() else category,
            "prediction": pred_text,
            "prediction_simplified": pred_simple,
            "gold_answers": gold_answers,
            "best_gold": best_gold,
            "metrics": {
                "lexical": raw_lexical,
                "semantic": raw_semantic,
            },
        }
        if simple_lexical is not None:
            record["metrics_simplified"] = {
                "lexical": simple_lexical,
                "semantic": simple_semantic,
            }
        records.append(record)

    statistics = _build_statistics(records, has_simplified=simplifier is not None)
    payload = {
        "run_id": run_id,
        "benchmark": args.benchmark,
        "predictions": str(predictions_path),
        "semantic_model": args.semantic_model,
        "simplification": {
            "enabled": simplifier is not None,
            "base_url": args.simplify_base_url if simplifier is not None else None,
            "model": args.simplify_model if simplifier is not None else None,
            "reused_raw": has_existing,
        },
        "include_categories": sorted(include_categories) if include_categories is not None else None,
        "eval": {
            "invocation": _invocation(),
            "environment": _eval_environment(),
            "metrics": {
                "lexical": [
                    "exact_match",
                    "f1",
                    "meteor",
                    "rouge1_f",
                    "rouge2_f",
                    "rougeL_f",
                    "bleu1",
                    "bleu2",
                    "bleu3",
                    "bleu4",
                ],
                "semantic": {
                    "similarity": {
                        "model": args.semantic_model,
                        "formula": "1 - scipy.spatial.distance.cosine(gold_embedding, prediction_embedding)",
                    },
                    "bert_f1": {
                        "lang": "en",
                        "rescale_with_baseline": True,
                    },
                },
                "llm_judge": None,
            },
            "git": {
                "root": _git_info(Path(__file__).resolve().parents[1]),
            },
        },
        "records": records,
        "statistics": statistics,
    }

    json_path = reports_dir / f"{run_id}.memory_eval.json"
    md_path = reports_dir / f"{run_id}.memory_eval.md"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _write_markdown(md_path, run_id, statistics, has_simplified=simplifier is not None)

    print(f"Saved detailed memory eval to {json_path}")
    print(f"Saved memory eval summary to {md_path}")
    print(json.dumps(statistics["overall"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
