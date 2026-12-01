"""Build and evaluate the Mem0-G MAB-LME graph with two endpoint workers.

The graph is shared at the Neo4j database level, while each sample uses its
own Mem0-G user namespaces. Worker graph-state manifests are merged only
after both workers finish; the merged manifest is the one intended for reuse.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = Path("/raid5/zhiyangli/LLM-KnowledgeArena-Results")
DEFAULT_DATA = Path("/raid5/zhiyangli/benchmark/MemoryAgentBench/data/longmemeval_s.jsonl")


def _safe(value: str) -> str:
    return "".join(char if char.isalnum() or char in "_.-" else "_" for char in str(value))[:160]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"Expected JSON object in {path}")
                rows.append(value)
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _load_records(path: Path) -> list[dict[str, Any]]:
    records = _read_jsonl(path)
    seen: set[str] = set()
    normalized: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        sample_id = str(record.get("sample_id") or f"sample_{index}")
        if sample_id in seen:
            raise ValueError(f"Duplicate sample_id in input: {sample_id}")
        seen.add(sample_id)
        normalized.append({"sample_index": index, "sample_id": sample_id, "record": record})
    return normalized


def _parse_int_list(value: str, *, name: str) -> list[int]:
    try:
        parsed = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as error:
        raise ValueError(f"Invalid {name}: {value!r}") from error
    if not parsed or any(item <= 0 for item in parsed):
        raise ValueError(f"{name} must contain positive integers")
    return parsed


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-path", default=str(DEFAULT_DATA))
    parser.add_argument(
        "--sample-ids",
        default=None,
        help="Optional comma-separated sample IDs to select from the input dataset.",
    )
    parser.add_argument("--output-dir", default=str(RESULTS_ROOT))
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--ports", default="8007,8012")
    parser.add_argument("--shard-sizes", default="2,3")
    parser.add_argument("--worker-gpu", default="7")
    parser.add_argument("--python", dest="python_bin", default=str(ROOT / ".venv-mem0_g/bin/python"))
    parser.add_argument("--timeout", type=int, default=None)
    parser.add_argument("--graph-state-path", required=True)
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Prepare each sample and record overhead without running QA.",
    )
    return parser.parse_args()


def _worker_command(
    *,
    args: argparse.Namespace,
    config_path: Path,
    input_path: Path,
    output_dir: Path,
    run_id: str,
    graph_state_path: Path,
    port: int,
) -> list[str]:
    command = [
        args.python_bin,
        "-u",
        str(ROOT / "scripts/run_mem0_g_longmemeval.py"),
        "--config",
        str(config_path),
        "--data-path",
        str(input_path),
        "--output-dir",
        str(output_dir),
        "--run-id",
        run_id,
        "--llm-base-url",
        f"http://127.0.0.1:{port}/v1",
        "--memory-llm-base-url",
        f"http://127.0.0.1:{port}/v1",
        "--save-graph-state",
        str(graph_state_path),
    ]
    if args.prepare_only:
        command.append("--prepare-only")
    return command


def _run_worker(
    *,
    args: argparse.Namespace,
    config_path: Path,
    run_root: Path,
    sample_batch: list[dict[str, Any]],
    port: int,
    worker_index: int,
    final_run_id: str,
) -> dict[str, Any]:
    worker_name = f"worker-{port}-{worker_index}"
    worker_root = run_root / worker_name
    worker_root.mkdir(parents=True, exist_ok=True)
    input_path = worker_root / "input.jsonl"
    with input_path.open("w", encoding="utf-8") as handle:
        for item in sample_batch:
            handle.write(json.dumps(item["record"], ensure_ascii=False) + "\n")
    worker_run_id = f"{final_run_id}__{worker_name}"
    worker_state_path = worker_root / "graph_state.json"
    command = _worker_command(
        args=args,
        config_path=config_path,
        input_path=input_path,
        output_dir=worker_root / "results",
        run_id=worker_run_id,
        graph_state_path=worker_state_path,
        port=port,
    )
    log_path = worker_root / "worker.log"
    environment = os.environ.copy()
    environment.update(
        {
            "CUDA_VISIBLE_DEVICES": str(args.worker_gpu),
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_OFFLINE": "1",
            "PYTHONUNBUFFERED": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    with log_path.open("w", encoding="utf-8") as log:
        log.write("COMMAND " + shlex.join(command) + "\n")
        log.flush()
        completed = subprocess.run(
            command,
            cwd=ROOT,
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=args.timeout,
            check=False,
        )
    if completed.returncode != 0:
        raise RuntimeError(f"{worker_name} failed with exit code {completed.returncode}; see {log_path}")
    return {
        "worker": worker_name,
        "port": port,
        "sample_ids": [item["sample_id"] for item in sample_batch],
        "root": str(worker_root),
        "state_path": str(worker_state_path),
        "results_dir": str(worker_root / "results"),
        "command": shlex.join(command),
    }


def _one_file(directory: Path, subdir: str, suffix: str) -> Path:
    matches = sorted((directory / subdir).glob(f"*{suffix}"))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one {subdir} file in {directory}, found {matches}")
    return matches[0]


def _merge_results(
    *,
    output_dir: Path,
    run_id: str,
    workers: list[dict[str, Any]],
    graph_state_path: Path,
    prepare_only: bool = False,
) -> None:
    predictions: list[dict[str, Any]] = []
    traces: list[dict[str, Any]] = []
    metadata: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    states: list[dict[str, Any]] = []
    for worker in workers:
        results_dir = Path(worker["results_dir"])
        worker_predictions = _read_jsonl(_one_file(results_dir, "predictions", ".jsonl"))
        worker_traces = _read_jsonl(_one_file(results_dir, "traces", ".jsonl"))
        worker_metadata = _read_jsonl(_one_file(results_dir, "metadata", ".jsonl"))
        metric_path = _one_file(results_dir, "metrics", ".json")
        metric_rows.append(json.loads(metric_path.read_text(encoding="utf-8")))
        for row in worker_predictions:
            sample_id = str(row.get("sample_id") or "")
            qid = str(row.get("qid") or "")
            key = (sample_id, qid)
            if key in seen:
                raise RuntimeError(f"Duplicate qid within sample {sample_id}: {qid}")
            seen.add(key)
            row["prediction_id"] = run_id
            row["run_id"] = run_id
            predictions.append(row)
        for rows, target in ((worker_traces, traces), (worker_metadata, metadata)):
            for row in rows:
                row["prediction_id"] = run_id
                row["run_id"] = run_id
                target.append(row)
        states.append(json.loads(Path(worker["state_path"]).read_text(encoding="utf-8")))

    sum_keys = (
        "n_samples",
        "n_questions",
        "prepare_records",
        "prepare_errors",
        "prepare_llm_call_count_total",
        "prepare_llm_latency_total_ms",
        "prepare_prompt_tokens_total",
        "prepare_completion_tokens_total",
        "prepare_total_tokens",
        "prepare_latency_total_ms",
        "inference_latency_total_ms",
        "inference_prompt_tokens_total",
        "inference_completion_tokens_total",
        "inference_total_tokens",
    )
    aggregate: dict[str, Any] = {
        "run_id": run_id,
        "prediction_id": run_id,
        "method": "mem0_g",
        "dataset": "mab_lme",
        "n_shards": len(workers),
        "wall_clock_s": None,
    }
    if prepare_only:
        aggregate["prepare_only"] = True
    for key in sum_keys:
        aggregate[key] = sum(float(row.get(key, 0) or 0) for row in metric_rows)
    aggregate["n_samples"] = int(aggregate["n_samples"])
    aggregate["n_questions"] = int(aggregate["n_questions"])
    aggregate["prepare_records"] = int(aggregate["prepare_records"])
    aggregate["prepare_errors"] = int(aggregate["prepare_errors"])
    aggregate["prepare_latency_avg_ms"] = (
        aggregate["prepare_latency_total_ms"] / aggregate["prepare_records"]
        if aggregate["prepare_records"]
        else None
    )
    aggregate["inference_latency_avg_ms"] = (
        aggregate["inference_latency_total_ms"] / aggregate["n_questions"]
        if aggregate["n_questions"]
        else None
    )
    aggregate["prepare_token_usage_available"] = all(
        bool(row.get("prepare_token_usage_available", False)) for row in metric_rows
    )
    aggregate["n_errors"] = sum(1 for row in predictions if row.get("error"))
    aggregate["sample_ids"] = [worker_sample for worker in workers for worker_sample in worker["sample_ids"]]
    categories: dict[str, int] = {}
    for row in metric_rows:
        for category, count in (row.get("category_counts") or {}).items():
            categories[str(category)] = categories.get(str(category), 0) + int(count)
    aggregate["category_counts"] = categories

    _write_jsonl(output_dir / "predictions" / f"{run_id}.jsonl", predictions)
    _write_jsonl(output_dir / "traces" / f"{run_id}.jsonl", traces)
    _write_jsonl(output_dir / "metadata" / f"{run_id}.jsonl", metadata)
    _write_json(output_dir / "metrics" / f"{run_id}.json", aggregate)

    sample_ids = [sample_id for worker in workers for sample_id in worker["sample_ids"]]
    graph_stats: dict[str, Any] = {
        "complete": all(bool(state.get("graph_stats", {}).get("complete")) for state in states),
        "record_count": sum(int(state.get("graph_stats", {}).get("record_count", 0) or 0) for state in states),
        "expected_sample_count": len(sample_ids),
        "missing_sample_ids": sorted(
            {
                item
                for state in states
                for item in state.get("graph_stats", {}).get("missing_sample_ids", [])
            }
        ),
    }
    for key in (
        "prepare_errors",
        "memory_add_failed_batches",
        "graph_degraded_batches",
        "edge_write_failures",
        "entity_type_fallbacks",
        "invalid_entity_items_skipped",
        "invalid_relations_skipped",
    ):
        graph_stats[key] = sum(
            int(state.get("graph_stats", {}).get(key, 0) or 0) for state in states
        )
    graph_stats["complete"] = bool(
        graph_stats["complete"]
        and not graph_stats["missing_sample_ids"]
        and graph_stats["prepare_errors"] == 0
        and graph_stats["memory_add_failed_batches"] == 0
        and graph_stats["graph_degraded_batches"] == 0
        and graph_stats["edge_write_failures"] == 0
    )
    first_state = states[0]
    merged_state = dict(first_state)
    merged_state.update(
        {
            "status": "complete" if graph_stats["complete"] else "partial",
            "run_id": run_id,
            "sample_ids": sample_ids,
            "user_ids": [user_id for state in states for user_id in state.get("user_ids", [])],
            "graph_stats": graph_stats,
            "worker_states": [worker["state_path"] for worker in workers],
        }
    )
    _write_json(graph_state_path, merged_state)
    _write_json(output_dir / "parallel" / run_id / "merge_manifest.json", {
        "prediction_id": run_id,
        "method": "mem0_g",
        "dataset": "mab_lme",
        "sample_ids": sample_ids,
        "workers": workers,
        "graph_state": str(graph_state_path),
        "outputs": {
            "predictions": str(output_dir / "predictions" / f"{run_id}.jsonl"),
            "traces": str(output_dir / "traces" / f"{run_id}.jsonl"),
            "metadata": str(output_dir / "metadata" / f"{run_id}.jsonl"),
            "metrics": str(output_dir / "metrics" / f"{run_id}.json"),
        },
    })


def main() -> int:
    args = _parse_args()
    ports = _parse_int_list(args.ports, name="ports")
    shard_sizes = _parse_int_list(args.shard_sizes, name="shard-sizes")
    if len(ports) != len(shard_sizes):
        raise ValueError("ports and shard-sizes must have the same length")
    records = _load_records(Path(args.data_path).resolve())
    if args.sample_ids:
        requested_ids = [item.strip() for item in args.sample_ids.split(",") if item.strip()]
        if len(requested_ids) != len(set(requested_ids)):
            raise ValueError("--sample-ids must not contain duplicates")
        by_id = {item["sample_id"]: item for item in records}
        missing = [sample_id for sample_id in requested_ids if sample_id not in by_id]
        if missing:
            raise ValueError(f"Requested sample IDs are missing from input: {missing}")
        records = [by_id[sample_id] for sample_id in requested_ids]
    if sum(shard_sizes) != len(records):
        raise ValueError(
            f"shard-sizes sum to {sum(shard_sizes)}, but input contains {len(records)} samples"
        )
    run_id = args.run_id or (
        f"mem0_g__mab_lme__qwen25-7b__graph-parallel__{dt.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    )
    output_dir = Path(args.output_dir).resolve()
    run_root = output_dir / "parallel" / run_id
    config_path = Path(args.config).resolve()
    cursor = 0
    batches: list[tuple[int, int, list[dict[str, Any]]]] = []
    for worker_index, (port, size) in enumerate(zip(ports, shard_sizes)):
        batch = records[cursor : cursor + size]
        cursor += size
        batches.append((worker_index, port, batch))

    workers: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=len(batches)) as executor:
        futures = [
            executor.submit(
                _run_worker,
                args=args,
                config_path=config_path,
                run_root=run_root,
                sample_batch=batch,
                port=port,
                worker_index=worker_index,
                final_run_id=run_id,
            )
            for worker_index, port, batch in batches
        ]
        for future in as_completed(futures):
            workers.append(future.result())
    workers.sort(key=lambda item: item["worker"])
    _merge_results(
        output_dir=output_dir,
        run_id=run_id,
        workers=workers,
        graph_state_path=Path(args.graph_state_path).resolve(),
        prepare_only=args.prepare_only,
    )
    print(f"Completed {run_id}: {len(records)} samples across {len(workers)} workers")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
