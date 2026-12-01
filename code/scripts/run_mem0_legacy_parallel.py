"""Run one legacy Mem0 experiment with five parallel endpoint workers.

The experiment itself is deliberately single-run: invoke this script once for
one dataset/config, wait for all five workers to finish, then invoke it for the
next dataset or variant.  Within one run, samples are sharded round-robin over
the five supplied vLLM endpoints.

Examples:
    .venv-mem0-legacy/bin/python scripts/run_mem0_legacy_parallel.py \
        --dataset locomo \
        --config configs/experiments/mem0_legacy_locomo.yaml

    .venv-mem0-legacy/bin/python scripts/run_mem0_legacy_parallel.py \
        --dataset mab_lme \
        --config configs/experiments/mem0_legacy_no_infer_mab_lme.yaml
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import os
import shlex
import subprocess
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PORTS = (8006, 8008, 8009, 8010, 8012)
DEFAULT_DATA = {
    "locomo": "/raid5/zhiyangli/benchmark/locomo/data/locomo10.json",
    "mab_lme": "/raid5/zhiyangli/benchmark/MemoryAgentBench/data/longmemeval_s.jsonl",
}


def _csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _safe(value: str) -> str:
    safe = "".join(char if char.isalnum() or char in "-_." else "_" for char in str(value))
    return safe.strip("._") or "sample"


def _load_records(dataset: str, path: Path) -> list[dict[str, Any]]:
    if dataset == "locomo":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and isinstance(payload.get("samples"), list):
            records = payload["samples"]
        elif isinstance(payload, dict) and "conversation" in payload:
            records = [payload]
        elif isinstance(payload, list):
            records = payload
        else:
            raise ValueError(f"Unsupported LOCOMO payload: {path}")
    else:
        rows = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            payload = None
        if len(rows) > 1:
            records = [json.loads(line) for line in rows]
        elif isinstance(payload, list):
            records = payload
        elif isinstance(payload, dict):
            records = payload.get("samples") or payload.get("data") or [payload]
        else:
            raise ValueError(f"Unsupported MAB-LME payload: {path}")

    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"Record {index} in {path} is not an object")
        sample_id = str(
            record.get("sample_id")
            or record.get("question_id")
            or f"sample_{index}"
        )
        if sample_id in seen:
            raise ValueError(f"Duplicate sample_id: {sample_id}")
        seen.add(sample_id)
        result.append({**record, "sample_id": sample_id})
    return result


def _write_worker_input(dataset: str, path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if dataset == "locomo":
        path.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    else:
        # MemoryAgentBench's compatibility loader intentionally consumes JSONL.
        path.write_text(
            "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
            encoding="utf-8",
        )


def _worker_command(
    *,
    dataset: str,
    config: Path,
    input_path: Path,
    output_dir: Path,
    run_id: str,
    port: int,
    python_bin: Path,
) -> list[str]:
    runner = "scripts/run_mem0_locomo.py" if dataset == "locomo" else "scripts/run_mem0_longmemeval.py"
    endpoint = f"http://127.0.0.1:{port}/v1"
    return [
        str(python_bin),
        "-u",
        str(ROOT / runner),
        "--config",
        str(config),
        "--data-path",
        str(input_path),
        "--output-dir",
        str(output_dir),
        "--run-id",
        run_id,
        "--llm-base-url",
        endpoint,
        "--memory-llm-base-url",
        endpoint,
    ]


def _run_worker(
    *,
    index: int,
    records: list[dict[str, Any]],
    dataset: str,
    config: Path,
    run_root: Path,
    run_id: str,
    port: int,
    python_bin: Path,
    embedding_gpu: str,
    timeout: int | None,
) -> dict[str, Any]:
    worker = f"worker-{index + 1}"
    worker_root = run_root / worker
    worker_results = worker_root / "results"
    input_suffix = "json" if dataset == "locomo" else "jsonl"
    input_path = worker_root / f"input.{input_suffix}"
    _write_worker_input(dataset, input_path, records)
    worker_run_id = f"{run_id}__{worker}"
    command = _worker_command(
        dataset=dataset,
        config=config,
        input_path=input_path,
        output_dir=worker_results,
        run_id=worker_run_id,
        port=port,
        python_bin=python_bin,
    )
    worker_root.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": embedding_gpu,
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "NUMBA_NUM_THREADS": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_OFFLINE": "1",
            "PYTHONUNBUFFERED": "1",
        }
    )
    log_path = worker_root / "worker.log"
    with log_path.open("w", encoding="utf-8") as log:
        log.write("COMMAND " + shlex.join(command) + "\n")
        log.write(f"CUDA_VISIBLE_DEVICES={embedding_gpu}\n")
        log.flush()
        completed = subprocess.run(
            command,
            cwd=ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
        )
    if completed.returncode:
        raise RuntimeError(f"{worker} exited {completed.returncode}; see {log_path}")
    return {
        "worker": worker,
        "run_id": worker_run_id,
        "sample_ids": [str(record["sample_id"]) for record in records],
        "port": port,
        "embedding_gpu": embedding_gpu,
        "root": str(worker_root),
        "log": str(log_path),
        "command": shlex.join(command),
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _merge(workers: list[dict[str, Any]], output_dir: Path, run_root: Path, run_id: str, dataset: str) -> None:
    merged_rows: dict[str, list[dict[str, Any]]] = {kind: [] for kind in ("predictions", "traces", "metadata")}
    metrics: list[dict[str, Any]] = []
    for worker in sorted(workers, key=lambda item: item["worker"]):
        worker_results = Path(worker["root"]) / "results"
        for kind in merged_rows:
            source = worker_results / kind / f"{worker['run_id']}.jsonl"
            merged_rows[kind].extend(_read_jsonl(source))
        metric_path = worker_results / "metrics" / f"{worker['run_id']}.json"
        if metric_path.is_file():
            metrics.append(json.loads(metric_path.read_text(encoding="utf-8")))

    for kind, rows in merged_rows.items():
        target = output_dir / kind / f"{run_id}.jsonl"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )

    numeric_sum_keys = {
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
    }
    aggregate: dict[str, Any] = {
        "run_id": run_id,
        "dataset": dataset,
        "n_workers": len(workers),
        "sample_ids": [sample_id for worker in workers for sample_id in worker["sample_ids"]],
        "worker_run_ids": [worker["run_id"] for worker in workers],
        "parallel": True,
    }
    for key in numeric_sum_keys:
        value = sum(float(item.get(key, 0) or 0) for item in metrics)
        aggregate[key] = (
            int(value)
            if key.startswith("n_") or key.endswith("records") or key.endswith("errors")
            else value
        )
    categories: dict[str, int] = {}
    for item in metrics:
        for category, count in (item.get("category_counts") or {}).items():
            categories[str(category)] = categories.get(str(category), 0) + int(count)
    aggregate["category_counts"] = categories
    aggregate["prepare_latency_avg_ms"] = (
        aggregate["prepare_latency_total_ms"] / aggregate["prepare_records"]
        if aggregate.get("prepare_records")
        else None
    )
    aggregate["inference_latency_avg_ms"] = (
        aggregate["inference_latency_total_ms"] / aggregate["n_questions"]
        if aggregate.get("n_questions")
        else None
    )
    metrics_path = output_dir / "metrics" / f"{run_id}.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(aggregate, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    manifest = {
        "schema_version": 1,
        "status": "complete",
        "dataset": dataset,
        "run_id": run_id,
        "workers": workers,
        "outputs": {
            kind: str(output_dir / kind / f"{run_id}.jsonl") for kind in merged_rows
        },
        "metrics": str(metrics_path),
    }
    (run_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("locomo", "mab_lme"), required=True)
    parser.add_argument("--config", required=True, help="One legacy Mem0 experiment YAML config.")
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--output-dir", default="/raid5/zhiyangli/LLM-KnowledgeArena-Results")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--ports", default=",".join(str(port) for port in DEFAULT_PORTS))
    parser.add_argument("--python", dest="python_bin", default=str(ROOT / ".venv-mem0-legacy/bin/python"))
    parser.add_argument("--embedding-gpu", default="4", help="CUDA device for local SentenceTransformer embeddings.")
    parser.add_argument("--n-samples", type=int, default=None)
    parser.add_argument("--timeout", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    ports = [int(value) for value in _csv(args.ports)]
    if len(ports) != 5 or len(set(ports)) != 5:
        raise ValueError("Exactly five distinct endpoint ports are required")
    data_path = Path(args.data_path or DEFAULT_DATA[args.dataset]).resolve()
    config = Path(args.config).resolve()
    # Keep the venv launcher symlink intact.  Resolving it points at uv's base
    # interpreter and bypasses the venv site-packages (e.g. numpy).
    python_bin = Path(args.python_bin).expanduser()
    if not python_bin.is_absolute():
        python_bin = ROOT / python_bin
    if not data_path.is_file():
        raise FileNotFoundError(data_path)
    if not config.is_file():
        raise FileNotFoundError(config)
    if not python_bin.is_file():
        raise FileNotFoundError(python_bin)

    records = _load_records(args.dataset, data_path)
    if args.n_samples is not None:
        records = records[: args.n_samples]
    if len(records) < 5:
        raise ValueError(f"Need at least five samples for five workers; found {len(records)}")
    batches = [records[index::5] for index in range(5)]
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_id = args.run_id or f"{config.stem}__{args.dataset}__fiveway__{stamp}"
    output_dir = Path(args.output_dir).resolve()
    run_root = output_dir / "parallel" / run_id
    run_root.mkdir(parents=True, exist_ok=False)

    worker_specs = [
        {
            "index": index,
            "records": batches[index],
            "port": ports[index],
            "command": shlex.join(
                _worker_command(
                    dataset=args.dataset,
                    config=config,
                    input_path=run_root
                    / f"worker-{index + 1}"
                    / f"input.{'json' if args.dataset == 'locomo' else 'jsonl'}",
                    output_dir=run_root / f"worker-{index + 1}" / "results",
                    run_id=f"{run_id}__worker-{index + 1}",
                    port=ports[index],
                    python_bin=python_bin,
                )
            ),
        }
        for index in range(5)
    ]
    (run_root / "plan.json").write_text(
        json.dumps(
            {
                "dataset": args.dataset,
                "config": str(config),
                "data_path": str(data_path),
                "run_id": run_id,
                "ports": ports,
                "embedding_gpu": args.embedding_gpu,
                "workers": [
                    {
                        "worker": f"worker-{spec['index'] + 1}",
                        "port": spec["port"],
                        "sample_ids": [str(record["sample_id"]) for record in spec["records"]],
                        "command": spec["command"],
                    }
                    for spec in worker_specs
                ],
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    if args.dry_run:
        print(json.dumps(json.loads((run_root / "plan.json").read_text(encoding="utf-8")), indent=2, ensure_ascii=False))
        return 0

    workers: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        futures = [
            pool.submit(
                _run_worker,
                index=spec["index"],
                records=spec["records"],
                dataset=args.dataset,
                config=config,
                run_root=run_root,
                run_id=run_id,
                port=spec["port"],
                python_bin=python_bin,
                embedding_gpu=args.embedding_gpu,
                timeout=args.timeout,
            )
            for spec in worker_specs
        ]
        for future in concurrent.futures.as_completed(futures):
            worker = future.result()
            workers.append(worker)
            print(
                f"[complete] {worker['worker']} port={worker['port']} samples={len(worker['sample_ids'])}",
                flush=True,
            )

    _merge(workers, output_dir, run_root, run_id, args.dataset)
    print(json.dumps({"run_id": run_id, "dataset": args.dataset, "workers": workers}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
