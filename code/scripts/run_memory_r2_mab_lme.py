"""Run Memory-R2 on MemoryAgentBench LongMemEval-S."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def _load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as file_obj:
        payload = yaml.safe_load(file_obj)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected mapping in {path}")
    return payload


def _load_ref_config(section: dict[str, Any], root: Path) -> dict[str, Any]:
    path = Path(str(section["ref"]))
    payload = _load_yaml(path if path.is_absolute() else root / path)
    payload["config"] = {**dict(payload.get("config") or {}), **dict(section.get("overrides") or {})}
    return payload


def _short_model_name(model: str | None) -> str:
    return Path(str(model)).name.lower() if model else "unknown-model"


def _make_run_id(method: str, dataset: str, model: str, seed: int, top_k: int) -> str:
    return f"{method}__{dataset}__{model}__seed{seed}__top{top_k}__{dt.datetime.now():%Y%m%d-%H%M}"


def _git_info(root: Path) -> dict[str, Any]:
    def run(*args: str) -> str | None:
        try:
            return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True).stdout.strip()
        except Exception:
            return None
    return {"path": str(root), "commit": run("rev-parse", "HEAD"), "branch": run("branch", "--show-current")}


def _set_torch_seed(seed: int) -> dict[str, Any]:
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        return {"available": True, "cuda_available": torch.cuda.is_available()}
    except ImportError:
        return {"available": False}


def _write_resolved_config(output_dir: Path, run_id: str, payload: dict[str, Any]) -> None:
    path = output_dir / "logs" / f"{run_id}.config.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ragbench.data.loaders.memoryagentbench_longmemeval_s import load_memoryagentbench_longmemeval_s
from ragbench.llm.local_vllm import LocalVLLMClient
from ragbench.methods.memory.memory_r2 import MemoryR2Config, MemoryR2MemoryMethod
from ragbench.pipelines.run_memory_benchmark import run_memory_benchmark


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-path")
    parser.add_argument("--n-samples", type=int)
    parser.add_argument(
        "--sample-ids",
        nargs="+",
        metavar="SAMPLE_ID",
        help="Run only the listed context sample IDs (for example, one MAB-LME context).",
    )
    parser.add_argument("--max-turns", type=int, help="Smoke-only cap on turns per sample.")
    parser.add_argument("--max-questions", type=int, help="Smoke-only cap on QA items per run.")
    parser.add_argument("--output-dir")
    parser.add_argument("--run-id")
    parser.add_argument("--llm-model")
    parser.add_argument("--llm-base-url")
    parser.add_argument("--manager-llm-model")
    parser.add_argument("--manager-llm-base-url")
    parser.add_argument("--memory-snapshot-mode", choices=("off", "save", "load"), help="Explicit Memory-R2 snapshot lifecycle.")
    parser.add_argument("--memory-snapshot-dir", help="Shared snapshot root for explicit Memory-R2 save/load reuse.")
    args = parser.parse_args()
    experiment_path = Path(args.config).resolve()
    experiment = _load_yaml(experiment_path)
    method_config = dict(_load_ref_config(experiment["method"], ROOT).get("config") or {})
    dataset_config = dict(_load_ref_config(experiment["dataset"], ROOT).get("config") or {})
    llm_config = dict(_load_ref_config(experiment["llm"], ROOT).get("config") or {})
    if isinstance(experiment.get("retriever"), dict) and experiment["retriever"].get("top_k") is not None:
        method_config["top_k"] = int(experiment["retriever"]["top_k"])
    if args.data_path:
        dataset_config["path"] = args.data_path
    if args.sample_ids and args.n_samples is not None:
        parser.error("--sample-ids and --n-samples cannot be used together")
    if args.n_samples is not None:
        dataset_config["n_samples"] = args.n_samples
    if args.llm_model:
        llm_config["model"] = args.llm_model
    if args.llm_base_url:
        llm_config["base_url"] = args.llm_base_url
    if args.manager_llm_model:
        method_config["manager_model"] = args.manager_llm_model
    if args.manager_llm_base_url:
        method_config["manager_base_url"] = args.manager_llm_base_url
    if args.memory_snapshot_mode:
        method_config["memory_snapshot_mode"] = args.memory_snapshot_mode
    if args.memory_snapshot_dir:
        method_config["memory_snapshot_dir"] = args.memory_snapshot_dir
    seed = int(experiment.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch_seed_info = _set_torch_seed(seed)
    output_dir = Path(args.output_dir or experiment.get("output_dir") or ROOT / "results")
    run_id = args.run_id or _make_run_id(str(method_config["method_name"]), "mab_lme", _short_model_name(llm_config.get("model")), seed, int(method_config["top_k"]))
    method_config["memory_dir"] = str(output_dir / "runtime" / str(method_config["method_name"]) / str(run_id))
    samples = load_memoryagentbench_longmemeval_s(
        dataset_config["path"],
        n_samples=None if args.sample_ids else dataset_config.get("n_samples"),
    )
    if args.sample_ids:
        samples_by_id = {sample.sample_id: sample for sample in samples}
        missing_sample_ids = [sample_id for sample_id in args.sample_ids if sample_id not in samples_by_id]
        if missing_sample_ids:
            raise ValueError(f"Unknown MAB-LME sample IDs: {missing_sample_ids}")
        samples = [samples_by_id[sample_id] for sample_id in args.sample_ids]
    if args.max_turns is not None:
        for sample in samples:
            sample.conversation_turns = sample.conversation_turns[: args.max_turns]
    method = MemoryR2MemoryMethod(MemoryR2Config(**method_config), LocalVLLMClient(**llm_config), LocalVLLMClient(model=method_config["manager_model"], base_url=method_config["manager_base_url"], api_key=llm_config.get("api_key", "EMPTY"), timeout=llm_config.get("timeout", 120.0)))
    metrics = run_memory_benchmark(
        method,
        samples,
        output_dir,
        str(run_id),
        max_questions=args.max_questions,
        fail_on_prepare_error=True,
    )
    _write_resolved_config(output_dir, str(run_id), {
        "run_id": run_id,
        "experiment": experiment,
        "resolved": {
            "method_config": method_config,
            "dataset_config": dataset_config,
            "llm_config": llm_config,
            "manager_llm_config": {
                "model": method_config["manager_model"],
                "base_url": method_config["manager_base_url"],
            },
            "run_config": {
                "config_path": str(Path(args.config).resolve()),
                "seed": seed,
                "torch_seed": torch_seed_info,
                "git": {"root": _git_info(ROOT)},
                "argv": [sys.executable, *sys.argv],
            },
        },
    })
    print(metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
