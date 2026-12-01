"""Run official GraphRAG local/global search with corpus-scope-correct indexes.

Question-local benchmarks get one persistent standard GraphRAG workspace per
sample. Shared-corpus benchmarks get one standard workspace for the whole
subset. Both query modes reuse the same index and write independent result
files. Runs are resumable from their prediction JSONL files and workspaces.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

from tqdm import tqdm

from scripts import run_graphrag_eval as base
from scripts.graphrag_local_query import serialize_context


SHARED_DATASETS = {"nq-rear", "graphrag-bench-medical", "graphrag-bench-novel"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--dataset",
        choices=[
            "nq-rear",
            "hotpotqa",
            "triviaqa",
            "frames",
            "graphrag-bench-medical",
            "graphrag-bench-novel",
            "2wikimultihopqa",
        ],
        required=True,
    )
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--parquet", default=None)
    p.add_argument("--nq-questions", default="/raid5/zhiyangli/benchmark/HippoRAG2/nq_rear.json")
    p.add_argument("--nq-corpus", default="/raid5/zhiyangli/benchmark/HippoRAG2/nq_rear_corpus.json")
    p.add_argument("--split", default="dev")
    p.add_argument("--graphrag-bench-root", default=base.DEFAULTS["graphrag_bench_root"])
    p.add_argument("--multihoprag-root", default=base.DEFAULTS["multihoprag_root"])
    p.add_argument("--two-wiki-root", default=base.DEFAULTS["two_wiki_root"])
    p.add_argument("--frames-root", default=base.DEFAULTS["frames_root"])
    p.add_argument("--frames-article-cache", default=base.DEFAULTS["frames_article_cache"])
    p.add_argument("--skip-missing-articles", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--max-search-results", type=int, default=base.DEFAULTS["max_search_results"])
    p.add_argument("--llm-base-url", default="http://127.0.0.1:8010/v1")
    p.add_argument("--llm-model", default=base.DEFAULTS["llm_model"])
    p.add_argument("--embed-base-url", default="http://127.0.0.1:8012/v1")
    p.add_argument("--embed-model", default=base.DEFAULTS["embed_model"])
    p.add_argument("--workspace-dir", default=str(base.ROOT / "workspaces" / "graphrag_official"))
    p.add_argument("--ms-graphrag-root", default=base.DEFAULTS["ms_graphrag_root"])
    p.add_argument("--prompt-dir", default=base.DEFAULTS["prompt_dir"])
    p.add_argument("--output-dir", default=base.DEFAULTS["output_dir"])
    p.add_argument("--corpus-scope", choices=["auto", "question-local", "shared"], default="auto")
    p.add_argument("--modes", nargs="+", choices=["local", "global"], default=["local"])
    p.add_argument("--community-level", type=int, default=2)
    p.add_argument("--response-type", default="Single Short Answer")
    p.add_argument("--local-search-prompt", help="Explicit Local QA prompt override; use a fresh run prefix.")
    p.add_argument("--include-unclustered-entities", action="store_true",
                   help="Retain indexed entities without community membership during Local queries.")
    p.add_argument("--cluster-use-lcc", action=argparse.BooleanOptionalAction, default=True,
                   help="For new indexes only. Disable to cluster all connected components.")
    p.add_argument("--chunk-size", type=int, default=600)
    p.add_argument("--chunk-overlap", type=int, default=80)
    p.add_argument("--llm-max-tokens", type=int, default=128)
    p.add_argument("--community-report-max-tokens", type=int, default=2048)
    p.add_argument("--index-max-tokens", type=int, default=2048)
    p.add_argument("--llm-timeout", type=int, default=120)
    p.add_argument("--index-timeout", type=int, default=None)
    p.add_argument("--run-prefix", default=None)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--no-traces", action="store_true")
    p.add_argument("--embed-device", default=None)
    # Fields consumed by the shared implementation.
    p.set_defaults(
        query_method="local",
        index_method="standard",
        skip_community_reports=False,
        sync_ms_input=False,
        hybrid_max_docs=12,
        hybrid_max_entities=40,
        hybrid_max_relationships=20,
        hybrid_context_chars=14000,
    )
    return p.parse_args()


def _scope(args: argparse.Namespace) -> str:
    if args.corpus_scope != "auto":
        return args.corpus_scope
    return "shared" if args.dataset in SHARED_DATASETS else "question-local"


def _safe_id(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._")
    return cleaned[:120] or "sample"


def _result_paths(args: argparse.Namespace, run_ids: dict[str, str]) -> dict[str, dict[str, Path]]:
    root = Path(args.output_dir)
    paths: dict[str, dict[str, Path]] = {}
    for mode, run_id in run_ids.items():
        paths[mode] = {
            "prediction": root / "predictions" / f"{run_id}.jsonl",
            "trace": root / "traces" / f"{run_id}.jsonl",
            "metric": root / "metrics" / f"{run_id}.json",
        }
        for path in paths[mode].values():
            path.parent.mkdir(parents=True, exist_ok=True)
    return paths


def _read_existing(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as fin:
        for line in fin:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _check_query_config(args, paths):
    """Prevent an adapted query run from silently reusing old predictions."""
    prompt = Path(args.local_search_prompt).read_text() if args.local_search_prompt else None
    if prompt is not None:
        prompt.format(context_data="", response_type=args.response_type)
    config = {
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest() if prompt is not None else None,
        "include_unclustered_entities": args.include_unclustered_entities,
        "response_type": args.response_type,
        "community_level": args.community_level,
    }
    adapted = bool(prompt is not None or args.include_unclustered_entities)
    for mode_paths in paths.values():
        prediction = mode_paths["prediction"]
        manifest = prediction.with_suffix(".query_config.json")
        has_predictions = prediction.exists() and prediction.stat().st_size > 0
        if has_predictions and manifest.exists():
            if json.loads(manifest.read_text()) != config:
                raise ValueError("Query configuration changed; use a fresh --run-prefix.")
        elif has_predictions and adapted:
            raise ValueError("Existing predictions have no query provenance; use a fresh --run-prefix.")
        if not has_predictions:
            manifest.write_text(json.dumps(config, indent=2))


def _write_metrics(
    args: argparse.Namespace,
    mode: str,
    run_id: str,
    rows: list[dict[str, Any]],
    wall_clock_s: float,
    workspace: str,
    scope: str,
) -> dict[str, Any]:
    scores = base.aggregate(
        [float(row["em"]) for row in rows],
        [float(row["f1"]) for row in rows],
    )
    latencies = [float(row["latency_ms"]) for row in rows if row.get("latency_ms") is not None]
    scores.update(
        {
            "wall_clock_s": wall_clock_s,
            "avg_latency_ms": sum(latencies) / len(latencies) if latencies else None,
            "prompt_tokens_total": None,
            "completion_tokens_total": None,
            "run_id": run_id,
            "query_method": mode,
            "index_method": "standard",
            "corpus_scope": scope,
            "workspace": workspace,
            "errors": sum(row.get("error") is not None for row in rows),
            "local_search_prompt": getattr(args, "local_search_prompt", None),
            "include_unclustered_entities": getattr(args, "include_unclustered_entities", False),
            "requested_cluster_use_lcc": getattr(args, "cluster_use_lcc", True),
        }
    )
    metric_path = Path(args.output_dir) / "metrics" / f"{run_id}.json"
    metric_path.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    if base._graphrag_bench_subset(args.dataset) is not None:
        pred_path = Path(args.output_dir) / "predictions" / f"{run_id}.jsonl"
        scores.update(base._long_form_metrics_from_predictions(pred_path))
        metric_path.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    return scores


def _query_one(
    workspace: Path,
    args: argparse.Namespace,
    sample: Any,
    mode: str,
) -> tuple[dict[str, Any], Any]:
    query_args = copy.copy(args)
    query_args.query_method = mode
    usage = base.UsageCounter()
    try:
        prediction, context, latency_ms = base._query(workspace, query_args, sample, None, usage)
        error = None
    except Exception as exc:
        prediction, context, latency_ms = "", None, None
        error = repr(exc)
    em, f1 = base.best_score(prediction, sample.answers)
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
        "error": error,
    }
    return row, context


def _configure_index_model(workspace: Path, args: argparse.Namespace) -> None:
    # Extraction and global map JSON need more room than final QA answers.
    settings_path = workspace / "settings.yaml"
    settings = base.yaml.safe_load(settings_path.read_text())
    index_model = copy.deepcopy(settings["completion_models"]["default_completion_model"])
    index_model["call_args"]["max_tokens"] = args.index_max_tokens
    settings["completion_models"]["index_completion_model"] = index_model
    for key in ("extract_graph", "summarize_descriptions", "global_search"):
        settings[key]["completion_model_id"] = "index_completion_model"
    settings_path.write_text(base.yaml.safe_dump(settings, sort_keys=False))


def _run_shared(
    args: argparse.Namespace,
    samples: list[Any],
    run_ids: dict[str, str],
    paths: dict[str, dict[str, Path]],
) -> dict[str, dict[str, Any]]:
    workspace = Path(args.workspace_dir) / args.dataset / f"n{len(samples)}"
    marker = workspace / "index_complete.json"
    index_started = time.perf_counter()
    if not (args.resume and marker.exists()):
        workspace = base.prepare_workspace(args, samples)
        _configure_index_model(workspace, args)
        base.run_index(workspace, args)
        for name in ("entities", "relationships", "community_reports", "text_units"):
            table = base.pd.read_parquet(workspace / "output" / f"{name}.parquet")
            if table.empty:
                raise RuntimeError(f"Empty index table: {name}")
        marker.write_text(json.dumps({"index_wall_clock_s": time.perf_counter() - index_started}))
    index_info = json.loads(marker.read_text())
    existing = {mode: _read_existing(paths[mode]["prediction"]) if args.resume else [] for mode in args.modes}
    done = {mode: {str(row["qid"]) for row in rows} for mode, rows in existing.items()}
    started = time.perf_counter()
    # The first sample exercises both official modes before the remaining batch.
    for sample in tqdm(samples, desc=f"graphrag-official-{args.dataset}"):
        for mode in args.modes:
            if str(sample.qid) in done[mode]:
                continue
            row, context = _query_one(workspace, args, sample, mode)
            if row["error"] is not None:
                raise RuntimeError(f"{mode} query {sample.qid} failed: {row['error']}")
            with paths[mode]["prediction"].open("a" if args.resume or existing[mode] else "w") as out:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            if not args.no_traces:
                with paths[mode]["trace"].open("a" if args.resume or existing[mode] else "w") as out:
                    out.write(json.dumps({"qid": sample.qid, "mode": mode, "latency_ms": row["latency_ms"],
                                          "context": serialize_context(context)}, ensure_ascii=False) + "\n")
            existing[mode].append(row)
            done[mode].add(str(sample.qid))
            if len(existing[mode]) == 1:
                print(f"SMOKE_OK mode={mode} qid={sample.qid} prediction={row['prediction'][:180]!r}", flush=True)
    metrics = {}
    for mode in args.modes:
        metrics[mode] = _write_metrics(args, mode, run_ids[mode], existing[mode],
                                       time.perf_counter() - started, str(workspace), "shared")
        metrics[mode].update(index_info)
        metrics[mode]["prompt_tokens_total"] = None
        metrics[mode]["completion_tokens_total"] = None
        metrics[mode]["token_usage_note"] = "Official CLI does not return usage to runner; see query.log."
        metrics[mode]["wall_clock_note"] = "Joint local/global query loop for this invocation; index time separate."
        paths[mode]["metric"].write_text(json.dumps(metrics[mode], indent=2))
    return metrics


def _run_question_local(
    args: argparse.Namespace,
    samples: list[Any],
    run_ids: dict[str, str],
    paths: dict[str, dict[str, Path]],
) -> dict[str, dict[str, Any]]:
    existing = {mode: _read_existing(paths[mode]["prediction"]) if args.resume else [] for mode in args.modes}
    done = {mode: {str(row["qid"]) for row in rows} for mode, rows in existing.items()}
    file_mode = "a" if args.resume else "w"
    pred_files = {mode: paths[mode]["prediction"].open(file_mode, encoding="utf-8") for mode in args.modes}
    trace_files = {
        mode: paths[mode]["trace"].open(file_mode, encoding="utf-8")
        for mode in args.modes
        if not args.no_traces
    }
    started = time.perf_counter()
    item_root = Path(args.workspace_dir) / args.dataset / "question-local"
    try:
        for sample in tqdm(samples, desc=f"graphrag-official-{args.dataset}"):
            pending = [mode for mode in args.modes if str(sample.qid) not in done[mode]]
            if not pending:
                continue
            item_args = copy.copy(args)
            item_args.workspace_dir = str(item_root / _safe_id(str(sample.qid)))
            workspace = Path(item_args.workspace_dir) / args.dataset / "n1"
            marker = workspace / "index_complete.json"
            try:
                if not (args.resume and marker.exists()):
                    workspace = base.prepare_workspace(item_args, [sample])
                    _configure_index_model(workspace, item_args)
                    index_started = time.perf_counter()
                    base.run_index(workspace, item_args)
                    for name in ("entities", "community_reports", "text_units"):
                        table = base.pd.read_parquet(workspace / "output" / f"{name}.parquet")
                        if table.empty:
                            raise RuntimeError(f"Empty index table: {name}")
                    marker.write_text(json.dumps({"index_wall_clock_s": time.perf_counter() - index_started}))
                index_error = None
            except Exception as exc:
                index_error = repr(exc)

            if index_error is not None:
                raise RuntimeError(f"Index failed for {sample.qid}: {index_error}")
            for mode in pending:
                if index_error is None:
                    row, context = _query_one(workspace, args, sample, mode)
                else:
                    em, f1 = base.best_score("", sample.answers)
                    row = {
                        "qid": sample.qid,
                        "question": sample.question,
                        "gold_answers": sample.answers,
                        "prediction": "",
                        "em": em,
                        "f1": f1,
                        "level": sample.metadata.get("level"),
                        "type": sample.metadata.get("type"),
                        "latency_ms": None,
                        "error": f"index: {index_error}",
                    }
                    context = None
                if row.get("error"):
                    raise RuntimeError(f"{mode} query failed for {sample.qid}: {row['error']}")
                pred_files[mode].write(json.dumps(row, ensure_ascii=False) + "\n")
                pred_files[mode].flush()
                existing[mode].append(row)
                done[mode].add(str(sample.qid))
                if mode in trace_files:
                    trace_files[mode].write(
                        json.dumps(
                            {
                                "qid": sample.qid,
                                "query_method": mode,
                                "corpus_scope": "question-local",
                                "workspace": str(workspace),
                                "latency_ms": row["latency_ms"],
                                "context": serialize_context(context),
                                "error": row["error"],
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    trace_files[mode].flush()
    finally:
        for fp in pred_files.values():
            fp.close()
        for fp in trace_files.values():
            fp.close()

    wall = time.perf_counter() - started
    return {
        mode: _write_metrics(
            args,
            mode,
            run_ids[mode],
            existing[mode],
            wall,
            str(item_root),
            "question-local",
        )
        for mode in args.modes
    }


def main() -> int:
    args = parse_args()
    samples, source = base._load_samples(args)
    scope = _scope(args)
    date_tag = dt.datetime.now().strftime("%Y%m%d")
    prefix = args.run_prefix or f"graphrag_official_{{mode}}__{args.dataset}__qwen25-7b-instruct__n{len(samples)}__standard_{scope}__{date_tag}"
    run_ids = {mode: prefix.format(mode=mode) for mode in args.modes}
    paths = _result_paths(args, run_ids)
    _check_query_config(args, paths)
    print(f"Loaded {len(samples)} samples from {source}; corpus_scope={scope}")
    print(f"Modes={args.modes}; run_ids={run_ids}")
    if scope == "shared":
        metrics = _run_shared(args, samples, run_ids, paths)
    else:
        metrics = _run_question_local(args, samples, run_ids, paths)
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
