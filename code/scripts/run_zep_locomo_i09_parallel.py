"""Run the current I09 LoCoMo experiment across isolated five-way shards.

Every worker gets a disjoint conversation subset, its own LLM endpoint,
embedding endpoint, Neo4j instance, artifact directory, and run ID.  This is
important because Graphiti's process-local temporal hook and each graph must
never cross worker boundaries.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def _csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _records(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        payload = payload.get("samples")
    if not isinstance(payload, list):
        raise ValueError(f"Expected LoCoMo sample list in {path}")
    result = []
    ids: set[str] = set()
    for index, row in enumerate(payload):
        if not isinstance(row, dict):
            raise ValueError(f"Non-object sample at index {index}")
        sample_id = str(row.get("sample_id") or f"sample_{index}")
        if sample_id in ids:
            raise ValueError(f"Duplicate sample_id: {sample_id}")
        ids.add(sample_id)
        result.append({**row, "sample_id": sample_id})
    return result


def _run_worker(
    *,
    index: int,
    records: list[dict[str, Any]],
    llm_url: str,
    embedding_url: str,
    neo4j_uri: str,
    run_root: Path,
    config: Path,
    output_dir: Path,
    run_id: str,
) -> dict[str, Any]:
    worker = f"worker-{index + 1}"
    worker_root = run_root / worker
    worker_root.mkdir(parents=True, exist_ok=True)
    input_path = worker_root / "input.json"
    input_path.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    worker_run_id = f"{run_id}__{worker}"
    command = [
        str(ROOT / ".venv-zep/bin/python"), "-u", str(ROOT / "scripts/run_zep_locomo.py"),
        "--config", str(config), "--data-path", str(input_path),
        "--output-dir", str(worker_root / "results"), "--run-id", worker_run_id,
        "--llm-base-url", llm_url, "--embedding-base-url", embedding_url,
        "--neo4j-uri", neo4j_uri,
    ]
    env = os.environ.copy()
    env.update({"PYTHONUNBUFFERED": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_OFFLINE": "1"})
    log_path = worker_root / "worker.log"
    with log_path.open("w", encoding="utf-8") as log:
        log.write("COMMAND " + shlex.join(command) + "\n")
        completed = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    if completed.returncode:
        raise RuntimeError(f"{worker} exited {completed.returncode}; see {log_path}")
    return {
        "worker": worker,
        "run_id": worker_run_id,
        "sample_ids": [str(row["sample_id"]) for row in records],
        "llm_url": llm_url,
        "embedding_url": embedding_url,
        "neo4j_uri": neo4j_uri,
        "root": str(worker_root),
        "log": str(log_path),
    }


def _merge(workers: list[dict[str, Any]], run_root: Path, output_dir: Path, run_id: str) -> None:
    for kind in ("predictions", "traces", "metadata", "maintenance"):
        target_dir = output_dir / kind
        target_dir.mkdir(parents=True, exist_ok=True)
        with (target_dir / f"{run_id}.jsonl").open("w", encoding="utf-8") as out:
            for worker in workers:
                source = Path(worker["root"]) / "results" / kind / f"{worker['run_id']}.jsonl"
                if source.exists():
                    out.write(source.read_text(encoding="utf-8"))
    (run_root / "manifest.json").write_text(
        json.dumps({"schema_version": 1, "status": "complete", "run_id": run_id,
                    "workers": workers}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiments/zep_i09_no_temporal_versioning_locomo.yaml")
    parser.add_argument("--data-path", default="/raid5/zhiyangli/benchmark/locomo/data/locomo10.json")
    parser.add_argument("--output-dir", default="/raid5/zhiyangli/LLM-KnowledgeArena-Results")
    parser.add_argument("--llm-urls", required=True, help="Five comma-separated OpenAI /v1 URLs")
    parser.add_argument("--embedding-urls", required=True, help="One comma-separated /v1 URL per LLM")
    parser.add_argument("--neo4j-uris", required=True, help="One comma-separated Bolt URI per LLM")
    parser.add_argument("--run-id")
    args = parser.parse_args()

    llm_urls, embedding_urls, neo4j_uris = map(_csv, (args.llm_urls, args.embedding_urls, args.neo4j_uris))
    if not (len(llm_urls) == len(embedding_urls) == len(neo4j_uris) == 5):
        raise ValueError("Exactly five LLM, embedding, and Neo4j endpoints are required")
    samples = _records(Path(args.data_path).resolve())
    if len(samples) < 5:
        raise ValueError("Need at least five LoCoMo samples")
    batches = [samples[index::5] for index in range(5)]
    run_id = args.run_id or f"zep_i09_no_temporal_versioning__locomo__fiveway__{dt.datetime.now():%Y%m%d-%H%M%S}"
    output_dir = Path(args.output_dir).resolve()
    run_root = output_dir / "parallel" / run_id
    run_root.mkdir(parents=True, exist_ok=False)
    config = Path(args.config).resolve()
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        futures = [
            pool.submit(_run_worker, index=index, records=batches[index], llm_url=llm_urls[index],
                        embedding_url=embedding_urls[index], neo4j_uri=neo4j_uris[index],
                        run_root=run_root, config=config, output_dir=output_dir, run_id=run_id)
            for index in range(5)
        ]
        workers = [future.result() for future in futures]
    _merge(workers, run_root, output_dir, run_id)
    print(json.dumps({"run_id": run_id, "workers": workers}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
