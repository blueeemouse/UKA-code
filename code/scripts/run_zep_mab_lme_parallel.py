"""Build one shared Zep/Graphiti MAB-LME graph from disjoint sample shards.

Each worker owns a disjoint set of MAB-LME context samples and uses one LLM
endpoint. Workers share only the Neo4j workspace; Graphiti's ``group_id`` is
the MAB-LME ``sample_id``, so graph data remains sample-isolated.

Example (replace the ports and embedding URLs with the services actually
started for the run):

    .venv-zep/bin/python scripts/run_zep_mab_lme_parallel.py \
        --ports 8006,8007,8008 \
        --embedding-base-urls http://localhost:7996/v1,http://localhost:7997/v1,http://localhost:7998/v1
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
DEFAULT_DATA = "/raid5/zhiyangli/benchmark/MemoryAgentBench/data/longmemeval_s.jsonl"
DEFAULT_OUTPUT = "/raid5/zhiyangli/LLM-KnowledgeArena-Results"
DEFAULT_NEO4J_URI = "bolt://localhost:7744"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/experiments/zep_mab_lme_graph_parallel_3port.yaml",
    )
    parser.add_argument("--data-path", default=DEFAULT_DATA)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--workspace-dir", default=None)
    parser.add_argument("--neo4j-uri", default=DEFAULT_NEO4J_URI)
    parser.add_argument("--neo4j-database", default="neo4j")
    parser.add_argument("--ports", default="8006,8007,8008")
    parser.add_argument(
        "--embedding-base-urls",
        default="http://localhost:7996/v1,http://localhost:7997/v1,http://localhost:7998/v1",
        help="One embedding URL per LLM port, in the same order.",
    )
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--python", dest="python_bin", default=str(ROOT / ".venv-zep/bin/python"))
    return parser.parse_args()


def _read_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"Expected JSON object in {path}")
            sample_id = str(record.get("sample_id") or "")
            if not sample_id:
                raise ValueError(f"MAB-LME record is missing sample_id in {path}")
            if sample_id in seen:
                raise ValueError(f"Duplicate MAB-LME sample_id: {sample_id}")
            seen.add(sample_id)
            records.append(record)
    return records


def _read_metadata(result_dir: Path) -> list[dict[str, Any]]:
    files = sorted((result_dir / "metadata").glob("*.jsonl"))
    if len(files) != 1:
        raise RuntimeError(f"Expected one metadata file in {result_dir}, found {files}")
    rows: list[dict[str, Any]] = []
    for line in files[0].read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _worker_command(
    *,
    args: argparse.Namespace,
    input_path: Path,
    output_dir: Path,
    run_id: str,
    port: int,
    embedding_url: str,
) -> list[str]:
    return [
        args.python_bin,
        "-u",
        str(ROOT / "scripts/run_zep_longmemeval.py"),
        "--config",
        str(Path(args.config).resolve()),
        "--data-path",
        str(input_path),
        "--output-dir",
        str(output_dir),
        "--run-id",
        run_id,
        "--llm-base-url",
        f"http://127.0.0.1:{port}/v1",
        "--embedding-base-url",
        embedding_url,
        "--neo4j-uri",
        args.neo4j_uri,
        "--graph-only",
    ]


def _run_worker(
    *,
    args: argparse.Namespace,
    run_root: Path,
    records: list[dict[str, Any]],
    port: int,
    worker_index: int,
    run_id: str,
    embedding_url: str,
) -> dict[str, Any]:
    worker_name = f"worker-{port}-{worker_index}"
    worker_root = run_root / worker_name
    worker_root.mkdir(parents=True, exist_ok=True)
    input_path = worker_root / "input.jsonl"
    with input_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    worker_run_id = f"{run_id}__{worker_name}"
    result_dir = worker_root / "results"
    command = _worker_command(
        args=args,
        input_path=input_path,
        output_dir=result_dir,
        run_id=worker_run_id,
        port=port,
        embedding_url=embedding_url,
    )
    log_path = worker_root / "worker.log"
    environment = os.environ.copy()
    environment.update(
        {
            "CUDA_VISIBLE_DEVICES": "",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_OFFLINE": "1",
            "PYTHONUNBUFFERED": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    with log_path.open("w", encoding="utf-8") as log:
        log.write("COMMAND " + shlex.join(command) + "\n")
        log.flush()
        print(
            f"[dispatch] worker={worker_name} llm_port={port} embedding={embedding_url} "
            f"samples={[str(r['sample_id']) for r in records]}",
            flush=True,
        )
        completed = subprocess.run(
            command,
            cwd=ROOT,
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if completed.returncode != 0:
        raise RuntimeError(f"{worker_name} failed with exit code {completed.returncode}; see {log_path}")

    metadata = _read_metadata(result_dir)
    completed_ids = [str(row.get("sample_id")) for row in metadata]
    episode_errors = sum(int(row.get("episode_error_count", 0) or 0) for row in metadata)
    print(
        f"[complete] worker={worker_name} samples={len(completed_ids)}/{len(records)} "
        f"episode_errors={episode_errors}",
        flush=True,
    )
    return {
        "worker": worker_name,
        "port": port,
        "embedding_base_url": embedding_url,
        "sample_ids": [str(record["sample_id"]) for record in records],
        "completed_sample_ids": completed_ids,
        "episode_error_count": episode_errors,
        "root": str(worker_root),
        "results_dir": str(result_dir),
        "log": str(log_path),
        "command": shlex.join(command),
    }


def main() -> int:
    args = _parse_args()
    ports = [int(item.strip()) for item in args.ports.split(",") if item.strip()]
    if len(ports) != 3 or len(set(ports)) != 3:
        raise ValueError("This controller expects exactly three distinct LLM ports")
    embedding_urls = [item.strip() for item in args.embedding_base_urls.split(",") if item.strip()]
    if len(embedding_urls) != len(ports):
        raise ValueError("--embedding-base-urls must have one URL per LLM port")

    records = _read_records(Path(args.data_path).resolve())
    if len(records) < len(ports):
        raise ValueError(f"Need at least {len(ports)} MAB-LME samples for a three-port run")

    run_id = args.run_id or (
        f"zep__mab_lme__qwen25-7b__graph-parallel__ports{'-'.join(str(p) for p in ports)}__"
        f"{dt.datetime.now():%Y%m%d-%H%M%S}"
    )
    run_root = Path(args.output_dir).resolve() / "parallel" / run_id
    workspace = Path(args.workspace_dir or (
        f"/raid5/lhz/neo4j/zep/mab_lme/qwen25-7b-parallel-{'-'.join(str(p) for p in ports)}"
    )).resolve()

    # Contiguous 2/2/1 assignment is explicit and deterministic. Every sample
    # is written to exactly one worker input file and recorded in the manifest.
    base, remainder = divmod(len(records), len(ports))
    batches: list[list[dict[str, Any]]] = []
    cursor = 0
    for index in range(len(ports)):
        size = base + (1 if index < remainder else 0)
        batches.append(records[cursor : cursor + size])
        cursor += size

    workers: list[dict[str, Any]] = []
    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=len(ports)) as executor:
        futures = [
            executor.submit(
                _run_worker,
                args=args,
                run_root=run_root,
                records=batch,
                port=port,
                worker_index=index,
                run_id=run_id,
                embedding_url=embedding_url,
            )
            for index, (port, batch, embedding_url) in enumerate(zip(ports, batches, embedding_urls))
        ]
        for future in as_completed(futures):
            try:
                workers.append(future.result())
            except Exception as exc:
                errors.append(str(exc))

    workers.sort(key=lambda row: row["worker"])
    expected = [str(record["sample_id"]) for record in records]
    requested_ids = {str(sample_id) for worker in workers for sample_id in worker["sample_ids"]}
    completed_ids = {str(sample_id) for worker in workers for sample_id in worker["completed_sample_ids"]}
    manifest = {
        "schema_version": 1,
        "status": "complete" if not errors and requested_ids == set(expected) and completed_ids == set(expected) and all(not w["episode_error_count"] for w in workers) else "partial",
        "dataset_name": "mab_lme",
        "scope": "context_sample",
        "run_id": run_id,
        "backend": "neo4j",
        "neo4j_uri": args.neo4j_uri,
        "neo4j_database": args.neo4j_database,
        "workspace_dir": str(workspace),
        "sample_ids": expected,
        "group_ids": expected,
        "community_enabled": False,
        "worker_count": len(workers),
        "workers": workers,
        "errors": errors,
    }
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "graph_state.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    if errors:
        raise RuntimeError("; ".join(errors))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
