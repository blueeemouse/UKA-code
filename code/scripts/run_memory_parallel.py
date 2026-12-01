"""Run one memory-benchmark sample per local 7B endpoint.

This controller deliberately keeps the existing method runners as workers.  A
worker receives exactly one sample, writes to its own shard directory, and
uses one endpoint for the complete sample.  The controller then merges the
shards into the normal predictions/traces/metadata/metrics layout.

Examples:
    .venv/bin/python scripts/run_memory_parallel.py \
        --method naive_rag --dataset locomo \
        --config configs/experiments/naive_rag_locomo.yaml

    .venv-raptor/bin/python scripts/run_memory_parallel.py \
        --method raptor --dataset mab_lme \
        --config configs/experiments/raptor_mab_lme.yaml

Port 8011 is intentionally not used.  The default pool is 8006--8010.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shlex
import subprocess
import sys
import time
import threading
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = Path("/raid5/zhiyangli/LLM-KnowledgeArena-Results")
DEFAULT_PORTS = (8006, 8007, 8008, 8009, 8010)
DEFAULT_SINGLE_PORT = (8006,)
DEFAULT_DATA = {
    "locomo": "/raid5/zhiyangli/benchmark/locomo/data/locomo10.json",
    "mab_lme": "/raid5/zhiyangli/benchmark/MemoryAgentBench/data/longmemeval_s.jsonl",
}
METHODS = {
    "naive_rag": {"locomo": "scripts/run_naive_rag_locomo.py", "mab_lme": "scripts/run_naive_rag_longmemeval.py"},
    "rerank_rag": {"locomo": "scripts/run_rerank_rag_locomo.py", "mab_lme": "scripts/run_rerank_rag_longmemeval.py"},
    "subquery_rag": {"locomo": "scripts/run_subquery_rag_locomo.py", "mab_lme": "scripts/run_subquery_rag_longmemeval.py"},
    "adaptive_rag": {"locomo": "scripts/run_adaptive_rag_locomo.py", "mab_lme": "scripts/run_adaptive_rag_longmemeval.py"},
    "ircot": {"locomo": "scripts/run_ircot_rag_locomo.py", "mab_lme": "scripts/run_ircot_rag_longmemeval.py"},
    "rat": {"locomo": "scripts/run_rat_locomo.py", "mab_lme": "scripts/run_rat_longmemeval.py"},
    "raptor": {"locomo": "scripts/run_raptor_locomo.py", "mab_lme": "scripts/run_raptor_longmemeval.py"},
    "graphrag_ms": {"locomo": "scripts/run_graphrag_ms_memory.py", "mab_lme": "scripts/run_graphrag_ms_memory.py"},
}
HEAVY = {"raptor", "graphrag_ms"}


def _safe(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value).strip())[:160] or "sample"


def _json_write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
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


def _load_records(dataset: str, path: Path, n_samples: int | None) -> list[dict[str, Any]]:
    if dataset == "locomo":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and "samples" in payload:
            records = list(payload["samples"])
        elif isinstance(payload, dict) and "conversation" in payload:
            records = [payload]
        elif isinstance(payload, list):
            records = list(payload)
        else:
            raise ValueError(f"Unsupported LOCOMO payload: {path}")
    elif dataset == "mab_lme":
        records = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    records.append(json.loads(line))
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")
    if n_samples is not None:
        records = records[:n_samples]
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"Sample {index} is not an object")
        sample_id = str(record.get("sample_id") or f"sample_{index}")
        if sample_id in seen:
            raise ValueError(f"Duplicate sample_id in input: {sample_id}")
        seen.add(sample_id)
        normalized.append({"sample_index": index, "sample_id": sample_id, "record": record})
    return normalized


def _sample_payload(dataset: str, record: dict[str, Any]) -> str:
    if dataset == "locomo":
        return json.dumps([record], ensure_ascii=False, indent=2) + "\n"
    return json.dumps(record, ensure_ascii=False) + "\n"


def _default_python(method: str) -> Path:
    if method == "raptor":
        return ROOT / ".venv-raptor/bin/python"
    if method == "graphrag_ms":
        return ROOT / ".venv-graphrag/bin/python"
    return ROOT / ".venv/bin/python"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=sorted(METHODS), required=True)
    parser.add_argument("--dataset", choices=("locomo", "mab_lme"), required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--output-dir", default=str(RESULTS_ROOT))
    parser.add_argument("--run-id", default=None, help="Final prediction_id; generated when omitted.")
    parser.add_argument("--input-version", default="ctx-ts-v1")
    parser.add_argument("--n-samples", type=int, default=None)
    parser.add_argument(
        "--ports",
        default=None,
        help="Override worker ports; ordinary methods default to 8006, RAPTOR/GraphRAG to 8006-8010.",
    )
    parser.add_argument("--python", dest="python_bin", default=None)
    parser.add_argument("--worker-gpu", default="7", help="Physical GPU for local embedding/reranking workers.")
    parser.add_argument("--cpu-retrieval", action="store_true", help="Keep local embedding/reranking on CPU.")
    parser.add_argument("--timeout", type=int, default=None)
    parser.add_argument("--rebuild-trees", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _prediction_id(args: argparse.Namespace) -> str:
    if args.run_id:
        return str(args.run_id)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    model = "qwen25-7b"
    return f"{args.method}__{args.dataset}__{model}__{args.input_version}__{stamp}"


def _artifact_id(method: str, dataset: str, input_version: str, sample_id: str) -> str | None:
    if method not in HEAVY:
        return None
    return f"{method}__{dataset}__{input_version}__{_safe(sample_id)}"


def _artifact_run_id(method: str, dataset: str, input_version: str) -> str:
    return f"{method}__{dataset}__{input_version}__artifacts"


def _make_job(
    *,
    args: argparse.Namespace,
    prediction_id: str,
    run_root: Path,
    artifact_root: Path,
    sample: dict[str, Any],
    port: int,
) -> dict[str, Any]:
    sample_id = sample["sample_id"]
    shard_id = f"sample-{_safe(sample_id)}"
    artifact_id = _artifact_id(args.method, args.dataset, args.input_version, sample_id)
    return {
        "sample_index": sample["sample_index"],
        "sample_id": sample_id,
        "shard_id": shard_id,
        "port": port,
        "state": "queued",
        "artifact_id": artifact_id,
        "input_path": str(run_root / "inputs" / f"{shard_id}.{'json' if args.dataset == 'locomo' else 'jsonl'}"),
        "shard_dir": str(run_root / "shards" / shard_id),
        "artifact_root": str(artifact_root),
    }


def _find_single_jsonl(directory: Path, kind: str) -> Path:
    matches = sorted((directory / kind).glob("*.jsonl"))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one {kind} JSONL in {directory}, found {matches}")
    return matches[0]


def _child_command(
    *, args: argparse.Namespace, job: dict[str, Any], prediction_id: str
) -> list[str]:
    method = args.method
    script = ROOT / METHODS[method][args.dataset]
    python_bin = Path(args.python_bin) if args.python_bin else _default_python(method)
    worker_run_id = _artifact_run_id(method, args.dataset, args.input_version) if method in HEAVY else f"{prediction_id}__{job['shard_id']}"
    command = [
        str(python_bin), "-u", str(script),
        "--config", str(Path(args.config).resolve()),
        "--data-path", job["input_path"],
        "--output-dir", job["shard_dir"],
        "--run-id", worker_run_id,
        "--llm-base-url", f"http://127.0.0.1:{job['port']}/v1",
    ]
    if method not in {"graphrag_ms"} and not args.cpu_retrieval:
        # CUDA_VISIBLE_DEVICES remaps physical GPU7 to cuda:0 inside workers.
        command.extend(["--device", "cuda:0"])
    if method == "rerank_rag" and not args.cpu_retrieval:
        command.extend(["--reranker-device", "cuda:0"])
    if method == "raptor":
        command.extend(["--tree-cache-dir", str(Path(job["artifact_root"]) / "raptor-trees")])
        if args.rebuild_trees:
            command.append("--rebuild-trees")
    elif method == "graphrag_ms":
        command.extend(["--workspace-root", str(Path(job["artifact_root"]) / "graphrag-workspaces")])
    return command


def _run_job(*, args: argparse.Namespace, job: dict[str, Any], prediction_id: str) -> tuple[str, int, str]:
    shard_dir = Path(job["shard_dir"])
    shard_dir.mkdir(parents=True, exist_ok=True)
    command = _child_command(args=args, job=job, prediction_id=prediction_id)
    env = os.environ.copy()
    env.update({
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "NUMBA_NUM_THREADS": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_OFFLINE": "1",
        "PYTHONUNBUFFERED": "1",
    })
    if args.cpu_retrieval:
        env["CUDA_VISIBLE_DEVICES"] = ""
    else:
        env["CUDA_VISIBLE_DEVICES"] = str(args.worker_gpu)
    log_path = shard_dir / "worker.log"
    with log_path.open("w", encoding="utf-8") as log:
        log.write("COMMAND " + shlex.join(command) + "\n")
        log.flush()
        completed = subprocess.run(
            command,
            cwd=ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=args.timeout,
            check=False,
        )
    return job["sample_id"], completed.returncode, shlex.join(command)


def _decorate(rows: list[dict[str, Any]], *, prediction_id: str, sample_id: str, artifact_id: str | None) -> list[dict[str, Any]]:
    decorated = []
    for row in rows:
        value = dict(row)
        value["prediction_id"] = prediction_id
        value.setdefault("sample_id", sample_id)
        if artifact_id is not None:
            value["artifact_id"] = artifact_id
        decorated.append(value)
    return decorated


def _aggregate_metrics(
    metrics: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    *,
    prediction_id: str,
    method: str,
    dataset: str,
    n_shards: int,
) -> dict[str, Any]:
    sum_keys = {
        "n_samples", "n_questions", "prepare_records", "prepare_errors",
        "prepare_llm_call_count_total", "prepare_llm_latency_total_ms",
        "prepare_prompt_tokens_total", "prepare_completion_tokens_total",
        "prepare_total_tokens", "prepare_latency_total_ms",
        "inference_latency_total_ms",
        "inference_prompt_tokens_total", "inference_completion_tokens_total",
        "inference_total_tokens",
    }
    result: dict[str, Any] = {
        "run_id": prediction_id,
        "prediction_id": prediction_id,
        "method": method,
        "dataset": dataset,
        "n_shards": n_shards,
        "wall_clock_s": None,
    }
    for key in sum_keys:
        result[key] = sum(float(item.get(key, 0) or 0) for item in metrics)
        if key.startswith("n_") or key.endswith("records") or key.endswith("errors") or key.endswith("count_total"):
            result[key] = int(result[key])
    categories: dict[str, int] = {}
    for item in metrics:
        for category, count in (item.get("category_counts") or {}).items():
            categories[str(category)] = categories.get(str(category), 0) + int(count)
    result["category_counts"] = categories
    result["prepare_latency_avg_ms"] = (
        result["prepare_latency_total_ms"] / result["prepare_records"]
        if result["prepare_records"] else None
    )
    result["inference_latency_avg_ms"] = (
        result["inference_latency_total_ms"] / result["n_questions"]
        if result["n_questions"] else None
    )
    result["prepare_token_usage_available"] = all(
        bool(item.get("prepare_token_usage_available", False)) for item in metrics
    ) if metrics else False
    result["n_errors"] = sum(1 for row in predictions if row.get("error"))
    result["sample_ids"] = sorted({str(row.get("sample_id")) for row in predictions})
    return result


def _merge(args: argparse.Namespace, jobs: list[dict[str, Any]], prediction_id: str, run_root: Path) -> None:
    prediction_rows: list[dict[str, Any]] = []
    trace_rows: list[dict[str, Any]] = []
    metadata_rows: list[dict[str, Any]] = []
    metrics: list[dict[str, Any]] = []
    seen_samples: set[str] = set()
    # qid is only guaranteed to be unique within a sample.  In particular,
    # MAB-LME reuses identifiers such as ``longmemeval_s*_no0`` across its
    # sample files, so the merge key must include sample_id.
    seen_question_keys: set[tuple[str, str]] = set()
    for job in sorted(jobs, key=lambda item: int(item["sample_index"])):
        sample_id = str(job["sample_id"])
        if sample_id in seen_samples:
            raise RuntimeError(f"Duplicate sample assignment: {sample_id}")
        seen_samples.add(sample_id)
        shard_dir = Path(job["shard_dir"])
        pred_path = _find_single_jsonl(shard_dir, "predictions")
        trace_path = _find_single_jsonl(shard_dir, "traces")
        metadata_path = _find_single_jsonl(shard_dir, "metadata")
        pred = _decorate(_read_jsonl(pred_path), prediction_id=prediction_id, sample_id=sample_id, artifact_id=job.get("artifact_id"))
        for row in pred:
            qid = str(row.get("qid") or "")
            question_key = (sample_id, qid)
            if question_key in seen_question_keys:
                raise RuntimeError(f"Duplicate qid within sample {sample_id}: {qid}")
            seen_question_keys.add(question_key)
        prediction_rows.extend(pred)
        trace_rows.extend(_decorate(_read_jsonl(trace_path), prediction_id=prediction_id, sample_id=sample_id, artifact_id=job.get("artifact_id")))
        metadata_rows.extend(_decorate(_read_jsonl(metadata_path), prediction_id=prediction_id, sample_id=sample_id, artifact_id=job.get("artifact_id")))
        metric_files = sorted((shard_dir / "metrics").glob("*.json"))
        if len(metric_files) != 1:
            raise RuntimeError(f"Expected one metrics JSON in {shard_dir}, found {metric_files}")
        metrics.append(json.loads(metric_files[0].read_text(encoding="utf-8")))
    output_dir = Path(args.output_dir)
    _write_jsonl(output_dir / "predictions" / f"{prediction_id}.jsonl", prediction_rows)
    _write_jsonl(output_dir / "traces" / f"{prediction_id}.jsonl", trace_rows)
    _write_jsonl(output_dir / "metadata" / f"{prediction_id}.jsonl", metadata_rows)
    aggregate = _aggregate_metrics(metrics, prediction_rows, prediction_id=prediction_id, method=args.method, dataset=args.dataset, n_shards=len(jobs))
    _json_write(output_dir / "metrics" / f"{prediction_id}.json", aggregate)
    _json_write(run_root / "merge_manifest.json", {
        "prediction_id": prediction_id,
        "method": args.method,
        "dataset": args.dataset,
        "n_samples": len(jobs),
        "n_questions": len(prediction_rows),
        "sample_ids": [job["sample_id"] for job in sorted(jobs, key=lambda item: int(item["sample_index"]))],
        "artifacts": [job["artifact_id"] for job in jobs if job.get("artifact_id")],
        "sample_artifacts": {
            job["sample_id"]: job.get("artifact_id")
            for job in sorted(jobs, key=lambda item: int(item["sample_index"]))
        },
        "outputs": {
            "predictions": str(output_dir / "predictions" / f"{prediction_id}.jsonl"),
            "traces": str(output_dir / "traces" / f"{prediction_id}.jsonl"),
            "metrics": str(output_dir / "metrics" / f"{prediction_id}.json"),
        },
    })


def main() -> int:
    args = _parse_args()
    default_ports = DEFAULT_PORTS if args.method in HEAVY else DEFAULT_SINGLE_PORT
    port_spec = args.ports or ",".join(str(port) for port in default_ports)
    ports = tuple(int(value.strip()) for value in port_spec.split(",") if value.strip())
    if not ports or 8011 in ports:
        raise ValueError("Use at least one port and do not include unavailable port 8011")
    unknown = set(ports) - set(DEFAULT_PORTS)
    if unknown:
        raise ValueError(f"Unexpected ports: {sorted(unknown)}; allowed default pool is 8006-8010")
    config_path = Path(args.config).resolve()
    data_path = Path(args.data_path or DEFAULT_DATA[args.dataset]).resolve()
    prediction_id = _prediction_id(args)
    output_dir = Path(args.output_dir).resolve()
    run_root = output_dir / "parallel" / prediction_id
    artifact_root = output_dir / "artifacts" / args.method / args.dataset / args.input_version
    records = _load_records(args.dataset, data_path, args.n_samples)
    if not records:
        raise ValueError("No samples found")
    inputs_dir = run_root / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    for sample in records:
        path = inputs_dir / f"sample-{_safe(sample['sample_id'])}.{'json' if args.dataset == 'locomo' else 'jsonl'}"
        if not path.exists():
            path.write_text(_sample_payload(args.dataset, sample["record"]), encoding="utf-8")
    controller_path = run_root / "controller.json"
    existing = json.loads(controller_path.read_text(encoding="utf-8")) if controller_path.exists() else None
    if existing and existing.get("prediction_id") == prediction_id:
        expected_sample_ids = {str(sample["sample_id"]) for sample in records}
        existing_sample_ids = set(existing.get("jobs", {}))
        if existing_sample_ids != expected_sample_ids:
            raise RuntimeError(
                "Existing controller sample set does not match current input; "
                "use a new --run-id or remove the incomplete run directory."
            )
        jobs = list(existing["jobs"].values())
        for job in jobs:
            if job.get("state") in {"running", "dispatched"}:
                job["state"] = "queued"
            if job.get("state") != "complete":
                job["port"] = ports[int(job["sample_index"]) % len(ports)]
    else:
        jobs = []
        for index, sample in enumerate(records):
            jobs.append(_make_job(args=args, prediction_id=prediction_id, run_root=run_root, artifact_root=artifact_root, sample=sample, port=ports[index % len(ports)]))
        _json_write(controller_path, {
            "prediction_id": prediction_id,
            "method": args.method,
            "dataset": args.dataset,
            "config": str(config_path),
            "data_path": str(data_path),
            "input_version": args.input_version,
            "ports": list(ports),
            "jobs": {job["sample_id"]: job for job in jobs},
        })
    for job in jobs:
        if job.get("state") == "complete":
            continue
        job["state"] = "queued"
    _json_write(controller_path, {
        "prediction_id": prediction_id,
        "method": args.method,
        "dataset": args.dataset,
        "config": str(config_path),
        "data_path": str(data_path),
        "input_version": args.input_version,
        "ports": list(ports),
        "jobs": {job["sample_id"]: job for job in jobs},
    })
    if args.dry_run:
        for job in jobs:
            print(job["sample_id"], job["port"], shlex.join(_child_command(args=args, job=job, prediction_id=prediction_id)))
        return 0

    pending = [job for job in jobs if job.get("state") != "complete"]
    futures: dict[Future[tuple[str, int, str]], dict[str, Any]] = {}
    port_locks = {port: threading.Lock() for port in ports}

    def run_serialized(job: dict[str, Any]) -> tuple[str, int, str]:
        # A port may be reused after one sample finishes, but never by two
        # samples concurrently.  This remains true after partial resume.
        with port_locks[int(job["port"])]:
            return _run_job(args=args, job=job, prediction_id=prediction_id)

    with ThreadPoolExecutor(max_workers=len(ports)) as pool:
        for job in pending:
            job["state"] = "dispatched"
            print(f"[dispatch] sample={job['sample_id']} port={job['port']}", flush=True)
            future = pool.submit(run_serialized, job)
            futures[future] = job
        for future in as_completed(futures):
            job = futures[future]
            sample_id, returncode, command = future.result()
            job["command"] = command
            job["finished_at"] = time.time()
            if returncode == 0:
                job["state"] = "complete"
            else:
                job["state"] = "failed"
                job["returncode"] = returncode
                raise RuntimeError(f"Sample {sample_id} failed with status {returncode}; see {job['shard_dir']}/worker.log")
            print(f"[complete] sample={sample_id} port={job['port']}", flush=True)
            _json_write(controller_path, {
                "prediction_id": prediction_id,
                "method": args.method,
                "dataset": args.dataset,
                "config": str(config_path),
                "data_path": str(data_path),
                "input_version": args.input_version,
                "ports": list(ports),
                "jobs": {item["sample_id"]: item for item in jobs},
            })
    _merge(args, jobs, prediction_id, run_root)
    print(f"Completed {prediction_id}: {len(jobs)} samples")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
