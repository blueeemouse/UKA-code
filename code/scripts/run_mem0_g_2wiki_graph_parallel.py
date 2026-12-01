"""Build the Mem0-G 2Wiki graph with disjoint sample shards.

Each worker owns a deterministic row range and uses its own 7B endpoint. The
workers share one fresh Neo4j database, but Mem0-G stores every sample under a
sample-specific ``<sample_id>::documents`` namespace. The final graph-state
manifest is written only after both worker manifests have been checked.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shlex
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = Path("/raid5/zhiyangli/LLM-KnowledgeArena-Results")
DEFAULT_CONFIG = ROOT / "configs/experiments/mem0_g_docqa_neo4j_twowikimultihopqa.yaml"


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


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


def _parse_int_list(value: str, name: str) -> list[int]:
    try:
        values = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as error:
        raise ValueError(f"Invalid {name}: {value!r}") from error
    if not values or any(value <= 0 for value in values):
        raise ValueError(f"{name} must contain positive integers")
    return values


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--n-samples", type=int, default=1000)
    parser.add_argument("--ports", default="8010,8011")
    parser.add_argument("--shard-sizes", default="500,500")
    parser.add_argument("--neo4j-url", default="bolt://127.0.0.1:7715")
    parser.add_argument("--output-dir", default=str(RESULTS_ROOT))
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--graph-state-path", required=True)
    parser.add_argument(
        "--worker-gpus",
        default="7,4",
        help="One CUDA_VISIBLE_DEVICES value per worker; use an empty value for CPU.",
    )
    parser.add_argument("--python", dest="python_bin", default=str(ROOT / ".venv-mem0_g/bin/python"))
    parser.add_argument("--timeout", type=int, default=None)
    return parser.parse_args()


def _worker_command(
    *,
    args: argparse.Namespace,
    worker_root: Path,
    run_id: str,
    port: int,
    sample_start: int,
    sample_end: int,
    state_path: Path,
) -> list[str]:
    return [
        args.python_bin,
        "-u",
        str(ROOT / "scripts/run_document_qa_memory.py"),
        "--config",
        str(Path(args.config).resolve()),
        "--n-samples",
        str(args.n_samples),
        "--sample-start",
        str(sample_start),
        "--sample-end",
        str(sample_end),
        "--scope",
        "sample",
        "--prepare-only",
        "--output-dir",
        str(worker_root / "results"),
        "--run-id",
        run_id,
        "--neo4j-url",
        args.neo4j_url,
        "--llm-base-url",
        f"http://127.0.0.1:{port}/v1",
        "--memory-llm-base-url",
        f"http://127.0.0.1:{port}/v1",
        "--save-graph-state",
        str(state_path),
    ]


def _run_worker(
    *, args: argparse.Namespace, run_root: Path, port: int, worker_index: int,
    sample_start: int, sample_end: int, final_run_id: str, worker_gpu: str,
) -> dict[str, Any]:
    worker_name = f"worker-{port}-{worker_index}"
    worker_root = run_root / worker_name
    worker_root.mkdir(parents=True, exist_ok=True)
    worker_run_id = f"{final_run_id}__{worker_name}__rows{sample_start}-{sample_end}"
    state_path = worker_root / "graph_state.json"
    command = _worker_command(
        args=args,
        worker_root=worker_root,
        run_id=worker_run_id,
        port=port,
        sample_start=sample_start,
        sample_end=sample_end,
        state_path=state_path,
    )
    log_path = worker_root / "worker.log"
    environment = os.environ.copy()
    environment.update({
        "CUDA_VISIBLE_DEVICES": str(worker_gpu),
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_OFFLINE": "1",
        "PYTHONUNBUFFERED": "1",
        "TOKENIZERS_PARALLELISM": "false",
    })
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
        "sample_range": [sample_start, sample_end],
        "root": str(worker_root),
        "state_path": str(state_path),
        "results_dir": str(worker_root / "results"),
        "log_path": str(log_path),
        "command": shlex.join(command),
    }


def _one_file(directory: Path, subdir: str, suffix: str) -> Path:
    matches = sorted((directory / subdir).glob(f"*{suffix}"))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one {subdir} file in {directory}, found {matches}")
    return matches[0]


def _merge(args: argparse.Namespace, run_id: str, run_root: Path, workers: list[dict[str, Any]]) -> None:
    metadata: list[dict[str, Any]] = []
    states: list[dict[str, Any]] = []
    seen_sample_ids: set[str] = set()
    metric_rows: list[dict[str, Any]] = []
    for worker in workers:
        results_dir = Path(worker["results_dir"])
        metadata_rows = _read_jsonl(_one_file(results_dir, "metadata", ".jsonl"))
        metadata.extend(metadata_rows)
        metric_rows.append(json.loads(_one_file(results_dir, "metrics", ".json").read_text(encoding="utf-8")))
        state = json.loads(Path(worker["state_path"]).read_text(encoding="utf-8"))
        states.append(state)
        for sample_id in state.get("sample_ids", []):
            sample_id = str(sample_id)
            if sample_id in seen_sample_ids:
                raise RuntimeError(f"Duplicate sample_id across shards: {sample_id}")
            seen_sample_ids.add(sample_id)

    sample_ids = [str(sample_id) for state in states for sample_id in state.get("sample_ids", [])]
    graph_stats: dict[str, Any] = {
        "record_count": sum(int(state.get("graph_stats", {}).get("record_count", 0) or 0) for state in states),
        "expected_sample_count": len(sample_ids),
        "missing_sample_ids": sorted({
            str(sample_id)
            for state in states
            for sample_id in state.get("graph_stats", {}).get("missing_sample_ids", [])
        }),
    }
    for key in (
        "prepare_errors", "memory_add_failed_batches", "graph_degraded_batches",
        "edge_write_failures", "entity_type_fallbacks", "invalid_entity_items_skipped",
        "invalid_relations_skipped",
    ):
        graph_stats[key] = sum(int(state.get("graph_stats", {}).get(key, 0) or 0) for state in states)
    graph_stats["complete"] = bool(
        all(bool(state.get("graph_stats", {}).get("complete")) for state in states)
        and not graph_stats["missing_sample_ids"]
        and graph_stats["prepare_errors"] == 0
        and graph_stats["memory_add_failed_batches"] == 0
        and graph_stats["graph_degraded_batches"] == 0
        and graph_stats["edge_write_failures"] == 0
        and graph_stats["record_count"] == len(sample_ids)
    )

    first_state = states[0]
    merged_state = dict(first_state)
    merged_state.update({
        "status": "complete" if graph_stats["complete"] else "partial",
        "run_id": run_id,
        "sample_ids": sample_ids,
        "user_ids": [user_id for state in states for user_id in state.get("user_ids", [])],
        "graph_stats": graph_stats,
        "worker_states": [worker["state_path"] for worker in workers],
        "workers": workers,
    })
    final_state_path = Path(args.graph_state_path).resolve()
    _write_json(final_state_path, merged_state)

    aggregate: dict[str, Any] = {
        "run_id": run_id,
        "prediction_id": run_id,
        "method": "mem0_g",
        "dataset": "2wikimultihopqa-dev",
        "n_shards": len(workers),
        "n_samples": len(sample_ids),
        "sample_ids": sample_ids,
        "neo4j_url": args.neo4j_url,
        "graph_state": str(final_state_path),
        "prepare_only": True,
        "wall_clock_s": None,
    }
    for key in (
        "prepare_records", "prepare_errors", "prepare_llm_call_count_total",
        "prepare_llm_latency_total_ms", "prepare_prompt_tokens_total",
        "prepare_completion_tokens_total", "prepare_total_tokens", "prepare_latency_total_ms",
    ):
        aggregate[key] = sum(float(row.get(key, 0) or 0) for row in metric_rows)
    for key in ("prepare_records", "prepare_errors"):
        aggregate[key] = int(aggregate[key])
    aggregate["prepare_latency_avg_ms"] = (
        aggregate["prepare_latency_total_ms"] / aggregate["prepare_records"]
        if aggregate["prepare_records"] else None
    )
    aggregate["prepare_token_usage_available"] = all(
        bool(row.get("prepare_token_usage_available", True)) for row in metric_rows
    )

    output_dir = Path(args.output_dir).resolve()
    _write_jsonl(output_dir / "metadata" / f"{run_id}.jsonl", metadata)
    _write_json(output_dir / "metrics" / f"{run_id}.json", aggregate)
    _write_json(run_root / "merge_manifest.json", {
        "prediction_id": run_id,
        "method": "mem0_g",
        "dataset": "2wikimultihopqa-dev",
        "sample_ids": sample_ids,
        "workers": workers,
        "neo4j_url": args.neo4j_url,
        "graph_state": str(final_state_path),
        "metadata": str(output_dir / "metadata" / f"{run_id}.jsonl"),
        "metrics": str(output_dir / "metrics" / f"{run_id}.json"),
        "graph_stats": graph_stats,
    })


def main() -> int:
    args = _parse_args()
    ports = _parse_int_list(args.ports, "ports")
    shard_sizes = _parse_int_list(args.shard_sizes, "shard-sizes")
    worker_gpus = [item.strip() for item in args.worker_gpus.split(",")]
    if len(ports) != len(shard_sizes):
        raise ValueError("ports and shard-sizes must have the same length")
    if len(worker_gpus) != len(ports):
        raise ValueError("worker-gpus and ports must have the same length")
    if sum(shard_sizes) != args.n_samples:
        raise ValueError("shard-sizes must sum to --n-samples")
    run_id = args.run_id or (
        f"mem0_g__2wikimultihopqa-dev__qwen25-7b__graph-parallel__"
        f"{dt.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    )
    output_dir = Path(args.output_dir).resolve()
    run_root = output_dir / "parallel" / run_id
    workers: list[dict[str, Any]] = []
    cursor = 0
    jobs = []
    for index, (port, size, worker_gpu) in enumerate(zip(ports, shard_sizes, worker_gpus)):
        start, end = cursor, cursor + size
        cursor = end
        print(f"[dispatch] rows=[{start},{end}) port={port} gpu={worker_gpu or 'cpu'}", flush=True)
        jobs.append((port, index, start, end, worker_gpu))
    with ThreadPoolExecutor(max_workers=len(jobs)) as executor:
        futures = [executor.submit(
            _run_worker,
            args=args,
            run_root=run_root,
            port=port,
            worker_index=index,
            sample_start=start,
            sample_end=end,
            final_run_id=run_id,
            worker_gpu=worker_gpu,
        ) for port, index, start, end, worker_gpu in jobs]
        for future in as_completed(futures):
            worker = future.result()
            workers.append(worker)
            print(
                f"[complete] worker={worker['worker']} rows={worker['sample_range']} port={worker['port']}",
                flush=True,
            )
    workers.sort(key=lambda item: item["worker"])
    _merge(args, run_id, run_root, workers)
    print(json.dumps({"run_id": run_id, "workers": workers, "graph_state": args.graph_state_path}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
