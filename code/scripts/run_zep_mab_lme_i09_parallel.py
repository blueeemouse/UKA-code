"""Run the current I09 MAB-LME experiment on five isolated graph shards.

Each MAB-LME context is assigned to one worker.  A worker has a dedicated LLM,
embedding service, Neo4j instance, artifact root, and Graphiti process, so no
graph state or process-local temporal hook can cross sample boundaries.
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


def _csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _records(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = [str(row.get("sample_id") or "") for row in rows]
    if not rows or any(not item for item in ids) or len(set(ids)) != len(ids):
        raise ValueError(f"Expected unique non-empty sample_id values in {path}")
    return rows


def _run_worker(index: int, record: dict[str, Any], llm_url: str, embedding_url: str,
                neo4j_uri: str, run_root: Path, config: Path, output_dir: Path,
                run_id: str) -> dict[str, Any]:
    worker = f"worker-{index + 1}"
    worker_root = run_root / worker
    worker_root.mkdir(parents=True, exist_ok=True)
    input_path = worker_root / "input.jsonl"
    input_path.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
    worker_run_id = f"{run_id}__{worker}"
    command = [
        str(ROOT / ".venv-zep/bin/python"), "-u", str(ROOT / "scripts/run_zep_longmemeval.py"),
        "--config", str(config), "--data-path", str(input_path),
        "--output-dir", str(worker_root / "results"), "--run-id", worker_run_id,
        "--llm-base-url", llm_url, "--embedding-base-url", embedding_url,
        "--neo4j-uri", neo4j_uri,
    ]
    env = os.environ.copy()
    env.update({"CUDA_VISIBLE_DEVICES": "", "PYTHONUNBUFFERED": "1", "TRANSFORMERS_OFFLINE": "1",
                "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"})
    log_path = worker_root / "worker.log"
    with log_path.open("w", encoding="utf-8") as log:
        log.write("COMMAND " + shlex.join(command) + "\n")
        complete = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    if complete.returncode:
        raise RuntimeError(f"{worker} exited {complete.returncode}; see {log_path}")
    return {"worker": worker, "run_id": worker_run_id, "sample_id": record["sample_id"],
            "llm_url": llm_url, "embedding_url": embedding_url, "neo4j_uri": neo4j_uri,
            "root": str(worker_root), "log": str(log_path), "command": shlex.join(command)}


def _merge(workers: list[dict[str, Any]], run_root: Path, output_dir: Path, run_id: str) -> None:
    for kind in ("predictions", "traces", "metadata", "maintenance"):
        target = output_dir / kind / f"{run_id}.jsonl"
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as out:
            for worker in workers:
                source = Path(worker["root"]) / "results" / kind / f"{worker['run_id']}.jsonl"
                if source.exists():
                    out.write(source.read_text(encoding="utf-8"))
    (run_root / "manifest.json").write_text(json.dumps(
        {"schema_version": 1, "status": "complete", "dataset_name": "mab_lme", "run_id": run_id,
         "workers": workers}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiments/zep_i09_no_temporal_versioning_mab_lme.yaml")
    parser.add_argument("--data-path", default="/raid5/zhiyangli/benchmark/MemoryAgentBench/data/longmemeval_s.jsonl")
    parser.add_argument("--output-dir", default="/raid5/zhiyangli/LLM-KnowledgeArena-Results")
    parser.add_argument("--llm-urls", required=True)
    parser.add_argument("--embedding-urls", required=True)
    parser.add_argument("--neo4j-uris", required=True)
    parser.add_argument("--run-id")
    args = parser.parse_args()
    llms, embeddings, neo4j = map(_csv, (args.llm_urls, args.embedding_urls, args.neo4j_uris))
    records = _records(Path(args.data_path).resolve())
    if not (len(records) == len(llms) == len(embeddings) == len(neo4j) == 5):
        raise ValueError("I09 MAB-LME requires exactly five samples and five endpoint triplets")
    run_id = args.run_id or f"zep_i09_no_temporal_versioning__mab_lme__fiveway__{dt.datetime.now():%Y%m%d-%H%M%S}"
    output_dir, config = Path(args.output_dir).resolve(), Path(args.config).resolve()
    run_root = output_dir / "parallel" / run_id
    run_root.mkdir(parents=True, exist_ok=False)
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        futures = [pool.submit(_run_worker, i, records[i], llms[i], embeddings[i], neo4j[i], run_root, config,
                               output_dir, run_id) for i in range(5)]
        workers = [future.result() for future in futures]
    _merge(workers, run_root, output_dir, run_id)
    print(json.dumps({"run_id": run_id, "workers": workers}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
