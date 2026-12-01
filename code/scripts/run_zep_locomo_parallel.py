"""Build one shared Zep/Graphiti LoCoMo graph from disjoint sample shards.

Each worker owns a disjoint set of conversation sample IDs and points to its
own LLM endpoint. Workers share only the Neo4j workspace; Graphiti's group_id
is the LoCoMo sample ID, so graph data remains sample-isolated.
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


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/experiments/zep_locomo_graph_parallel_8008_8012.yaml")
    p.add_argument("--data-path", default="/raid5/zhiyangli/benchmark/locomo/data/locomo10.json")
    p.add_argument("--output-dir", default="/raid5/zhiyangli/LLM-KnowledgeArena-Results")
    p.add_argument("--workspace-dir", default="/raid5/lhz/neo4j/zep/locomo/qwen25-7b-parallel-8008-8012")
    p.add_argument("--neo4j-uri", default="bolt://localhost:7743")
    p.add_argument("--neo4j-database", default="neo4j")
    p.add_argument(
        "--embedding-base-urls",
        default="http://localhost:7994/v1,http://localhost:7995/v1",
        help="Embedding URLs in the same order as --ports.",
    )
    p.add_argument("--ports", default="8008,8012")
    p.add_argument("--run-id")
    return p.parse_args()


def _load_records(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "samples" in payload:
        payload = payload["samples"]
    if not isinstance(payload, list) or not all(isinstance(item, dict) for item in payload):
        raise ValueError(f"Expected a LOCOMO list or {{samples: [...]}} payload: {path}")
    records = []
    seen: set[str] = set()
    for index, record in enumerate(payload):
        sample_id = str(record.get("sample_id") or f"sample_{index}")
        if sample_id in seen:
            raise ValueError(f"Duplicate LoCoMo sample_id: {sample_id}")
        seen.add(sample_id)
        records.append({**record, "sample_id": sample_id})
    return records


def _worker_command(
    *, args: argparse.Namespace, input_path: Path, output_dir: Path, run_id: str, port: int,
    embedding_base_url: str,
) -> list[str]:
    return [
        sys.executable,
        str(ROOT / "scripts" / "run_zep_locomo.py"),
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
        embedding_base_url,
        "--neo4j-uri",
        args.neo4j_uri,
        "--graph-only",
    ]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _run_worker(
    *, args: argparse.Namespace, run_root: Path, records: list[dict[str, Any]], port: int, index: int,
    run_id: str, embedding_base_url: str,
) -> dict[str, Any]:
    worker_name = f"worker-{port}-{index}"
    worker_root = run_root / worker_name
    worker_root.mkdir(parents=True, exist_ok=True)
    input_path = worker_root / "input.json"
    input_path.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    worker_run_id = f"{run_id}__{worker_name}"
    command = _worker_command(
        args=args,
        input_path=input_path,
        output_dir=worker_root / "results",
        run_id=worker_run_id,
        port=port,
        embedding_base_url=embedding_base_url,
    )
    log_path = worker_root / "worker.log"
    env = os.environ.copy()
    env.update(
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
            f"[dispatch] worker={worker_name} llm_port={port} embedding={embedding_base_url} "
            f"samples={len(records)}",
            flush=True,
        )
        completed = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"{worker_name} failed with exit code {completed.returncode}; see {log_path}")

    result_dir = worker_root / "results"
    metadata_files = sorted((result_dir / "metadata").glob("*.jsonl"))
    metadata = _read_jsonl(metadata_files[0]) if len(metadata_files) == 1 else []
    completed_ids = [str(row.get("sample_id")) for row in metadata]
    print(
        f"[complete] worker={worker_name} samples={len(completed_ids)}/{len(records)} "
        f"episode_errors={sum(int(row.get('episode_error_count', 0) or 0) for row in metadata)}",
        flush=True,
    )
    return {
        "worker": worker_name,
        "port": port,
        "embedding_base_url": embedding_base_url,
        "sample_ids": [str(record["sample_id"]) for record in records],
        "completed_sample_ids": completed_ids,
        "episode_error_count": sum(int(row.get("episode_error_count", 0) or 0) for row in metadata),
        "root": str(worker_root),
        "results_dir": str(result_dir),
        "log": str(log_path),
        "command": shlex.join(command),
    }


def main() -> int:
    args = _parse_args()
    ports = [int(item.strip()) for item in args.ports.split(",") if item.strip()]
    if len(ports) != 2:
        raise ValueError("This controller expects exactly two LLM ports")
    embedding_urls = [item.strip() for item in args.embedding_base_urls.split(",") if item.strip()]
    if len(embedding_urls) != len(ports):
        raise ValueError("--embedding-base-urls must have one URL per LLM port")
    records = _load_records(Path(args.data_path).resolve())
    if len(records) < 2:
        raise ValueError("Need at least two LoCoMo samples for a two-port run")
    run_id = args.run_id or (
        f"zep__locomo__qwen25-7b__graph-parallel__ports{ports[0]}-{ports[1]}__"
        f"{dt.datetime.now():%Y%m%d-%H%M%S}"
    )
    run_root = Path(args.output_dir).resolve() / "parallel" / run_id
    split = (len(records) + 1) // 2
    batches = [records[:split], records[split:]]
    workers: list[dict[str, Any]] = []
    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(
                _run_worker,
                args=args,
                run_root=run_root,
                records=batch,
                port=port,
                index=index,
                run_id=run_id,
                embedding_base_url=embedding_url,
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
    completed = [sample_id for worker in workers for sample_id in worker["completed_sample_ids"]]
    manifest = {
        "schema_version": 1,
        "status": "complete" if not errors and completed == expected and all(not w["episode_error_count"] for w in workers) else "partial",
        "dataset_name": "locomo",
        "scope": "conversation",
        "run_id": run_id,
        "backend": "neo4j",
        "neo4j_uri": args.neo4j_uri,
        "neo4j_database": args.neo4j_database,
        "workspace_dir": str(Path(args.workspace_dir).resolve()),
        "sample_ids": expected,
        "group_ids": expected,
        "community_enabled": False,
        "worker_count": len(workers),
        "workers": workers,
        "errors": errors,
    }
    workspace = Path(args.workspace_dir).resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "graph_state.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    if errors:
        raise RuntimeError("; ".join(errors))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
