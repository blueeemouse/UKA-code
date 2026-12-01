"""Run MemoryBank on LongMemEval from a lightweight experiment YAML.

Example:
    .venv-mem0/bin/python scripts/run_memorybank_longmemeval.py \
        --config configs/experiments/memorybank_longmemeval_demo.yaml
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ragbench.data.loaders.longmemeval import load_longmemeval
from ragbench.llm.local_vllm import LocalVLLMClient
from ragbench.methods.memory.memorybank import MemoryBankConfig, MemoryBankMemoryMethod
from ragbench.pipelines.run_memory_benchmark import run_memory_benchmark
from ragbench.pipelines.prepare_tracking import prepare_with_metadata


def _load_yaml(path: str | Path) -> dict[str, Any]:
    input_path = Path(path)
    with input_path.open("r", encoding="utf-8") as file_obj:
        payload = yaml.safe_load(file_obj)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected mapping in YAML config: {input_path}")
    return payload


def _resolve_ref(ref: str, base_dir: Path) -> Path:
    path = Path(ref)
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def _load_ref_config(section: dict[str, Any], base_dir: Path) -> dict[str, Any]:
    ref = section.get("ref")
    if not ref:
        raise ValueError(f"Missing ref in config section: {section}")
    payload = _load_yaml(_resolve_ref(str(ref), base_dir))
    overrides = section.get("overrides") or {}
    if not isinstance(overrides, dict):
        raise ValueError(f"Expected mapping overrides for ref {ref}")
    config = dict(payload.get("config") or {})
    config.update(overrides)
    payload["config"] = config
    return payload


def _write_resolved_config(
    output_dir: Path,
    run_id: str,
    *,
    experiment: dict[str, Any],
    run_config: dict[str, Any],
    method_config: dict[str, Any],
    dataset_config: dict[str, Any],
    llm_config: dict[str, Any],
    embedder_config: dict[str, Any],
) -> None:
    logs_dir = output_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    resolved = {
        "run_id": run_id,
        "experiment": experiment,
        "resolved": {
            "run_config": run_config,
            "method_config": method_config,
            "dataset_config": dataset_config,
            "llm_config": llm_config,
            "embedder_config": embedder_config,
        },
    }
    config_path = logs_dir / f"{run_id}.config.json"
    config_path.write_text(
        json.dumps(resolved, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def _git_info(path: Path) -> dict[str, Any]:
    def run_git(*args: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", *args],
                cwd=path,
                check=True,
                capture_output=True,
                text=True,
            )
        except Exception:
            return None
        return result.stdout.strip()

    status = run_git("status", "--short")
    return {
        "path": str(path),
        "branch": run_git("branch", "--show-current"),
        "commit": run_git("rev-parse", "HEAD"),
        "dirty": bool(status),
        "status_short": status or "",
    }


def _run_invocation() -> dict[str, Any]:
    argv = [sys.executable, *sys.argv]
    return {
        "command": " ".join(shlex.quote(part) for part in argv),
        "argv": argv,
        "cwd": str(Path.cwd()),
        "python_executable": sys.executable,
    }


def _short_model_name(model: str | None) -> str:
    if not model:
        return "unknown-model"
    return Path(str(model)).name.lower()


def _make_run_id(
    *,
    method_name: str,
    dataset_name: str,
    model_name: str,
    seed: int,
    top_k: int | None,
) -> str:
    timestamp = dt.datetime.now().strftime("%Y%m%d-%H%M")
    top_k_part = f"top{top_k}" if top_k is not None else "topna"
    return (
        f"{method_name}__{dataset_name}__{model_name}__seed{seed}__"
        f"{top_k_part}__{timestamp}"
    )


def _set_torch_seed(seed: int) -> dict[str, Any]:
    try:
        import torch
    except ImportError:
        return {"available": False, "reason": "torch_not_installed"}

    torch.manual_seed(seed)
    cuda_available = bool(torch.cuda.is_available())
    if cuda_available:
        torch.cuda.manual_seed_all(seed)
    return {
        "available": True,
        "cuda_available": cuda_available,
        "torch_version": getattr(torch, "__version__", None),
        "cuda_version": getattr(torch.version, "cuda", None),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Experiment YAML path.")
    parser.add_argument(
        "--data-path", default=None, help="Override LongMemEval raw JSON path."
    )
    parser.add_argument(
        "--n-samples", type=int, default=None, help="Override sample count."
    )
    parser.add_argument(
        "--output-dir", default=None, help="Override output directory."
    )
    parser.add_argument("--run-id", default=None, help="Override run id.")
    parser.add_argument(
        "--llm-model", default=None, help="Override final answer LLM model."
    )
    parser.add_argument(
        "--llm-base-url", default=None, help="Override final answer LLM base URL."
    )
    parser.add_argument(
        "--llm-api-key", default=None, help="Override final answer LLM API key."
    )
    parser.add_argument(
        "--memory-llm-model", default=None, help="Override memory LLM model."
    )
    parser.add_argument(
        "--memory-llm-base-url", default=None, help="Override memory LLM base URL."
    )
    parser.add_argument(
        "--memory-snapshot-mode",
        choices=("off", "save", "load"),
        default=None,
        help="Optional reusable MemoryBank prepare-state lifecycle.",
    )
    parser.add_argument(
        "--memory-snapshot-dir",
        default=None,
        help="Directory containing reusable MemoryBank prepare artifacts.",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Build sample memories and record prepare metrics without answering QA.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    experiment_path = Path(args.config).resolve()
    experiment = _load_yaml(experiment_path)

    method_payload = _load_ref_config(experiment["method"], ROOT)
    dataset_payload = _load_ref_config(experiment["dataset"], ROOT)
    llm_payload = _load_ref_config(experiment["llm"], ROOT)
    embedder_payload = None
    if experiment.get("embedder"):
        embedder_payload = _load_ref_config(experiment["embedder"], ROOT)

    method_config = dict(method_payload.get("config") or {})
    dataset_config = dict(dataset_payload.get("config") or {})
    llm_config = dict(llm_payload.get("config") or {})
    embedder_config = (
        dict(embedder_payload.get("config") or {}) if embedder_payload else {}
    )

    if embedder_config.get("model_name_or_path"):
        method_config["memory_embedding_model"] = embedder_config["model_name_or_path"]
    retriever_config = experiment.get("retriever") or {}
    if isinstance(retriever_config, dict) and retriever_config.get("top_k") is not None:
        method_config["top_k"] = retriever_config["top_k"]

    if args.data_path:
        dataset_config["path"] = args.data_path
    if args.n_samples is not None:
        dataset_config["n_samples"] = args.n_samples
    if args.llm_model:
        llm_config["model"] = args.llm_model
    if args.llm_base_url:
        llm_config["base_url"] = args.llm_base_url
    if args.llm_api_key:
        llm_config["api_key"] = args.llm_api_key
    if args.memory_llm_model:
        method_config["memory_llm_model"] = args.memory_llm_model
    if args.memory_llm_base_url:
        method_config["memory_llm_base_url"] = args.memory_llm_base_url
    if args.memory_snapshot_mode is not None:
        method_config["memory_snapshot_mode"] = args.memory_snapshot_mode
    if args.memory_snapshot_dir is not None:
        method_config["memory_snapshot_dir"] = args.memory_snapshot_dir

    output_dir = Path(
        args.output_dir or experiment.get("output_dir") or ROOT / "results"
    )
    seed = int(experiment.get("seed", 42) or 42)
    top_k = (
        int(method_config["top_k"])
        if method_config.get("top_k") is not None
        else None
    )
    include_categories_raw = experiment.get("include_categories")
    include_categories = None
    if include_categories_raw is not None:
        include_categories = {str(category) for category in include_categories_raw}

    run_id = args.run_id or experiment.get("run_id")
    if not run_id:
        run_id = _make_run_id(
            method_name=str(method_config.get("method_name") or "memorybank"),
            dataset_name=str(experiment.get("dataset_name") or "longmemeval"),
            model_name=_short_model_name(llm_config.get("model")),
            seed=seed,
            top_k=top_k,
        )

    method_config["memory_dir"] = str(
        output_dir / "runtime" / "memorybank" / str(run_id)
    )
    save_traces = True
    progress = True
    random.seed(seed)
    np.random.seed(seed)
    torch_seed_info = _set_torch_seed(seed)

    print(f"Loading LongMemEval samples from {dataset_config['path']}")
    samples = load_longmemeval(
        dataset_config["path"], n_samples=dataset_config.get("n_samples")
    )
    print(f"Loaded {len(samples)} samples")

    print(
        f"Connecting answer LLM at {llm_config.get('base_url')} (model={llm_config.get('model')})"
    )
    answer_llm = LocalVLLMClient(**llm_config)

    print(f"Initializing MemoryBank method")
    method = MemoryBankMemoryMethod(
        config=MemoryBankConfig(**method_config), answer_llm=answer_llm
    )

    print(f"Running benchmark: run_id={run_id}")
    if args.prepare_only:
        metadata_dir = output_dir / "metadata"
        metrics_dir = output_dir / "metrics"
        metadata_dir.mkdir(parents=True, exist_ok=True)
        metrics_dir.mkdir(parents=True, exist_ok=True)
        metadata_path = metadata_dir / f"{run_id}.jsonl"
        prepare_records = prepare_errors = 0
        prepare_latency_total_ms = prepare_llm_latency_total_ms = 0.0
        prepare_prompt_tokens_total = prepare_completion_tokens_total = 0
        prepare_total_tokens = prepare_llm_call_count_total = 0
        token_usage_available = True
        started = time.perf_counter()
        with metadata_path.open("w", encoding="utf-8") as metadata_file:
            for sample in samples:
                ingest_record, prepare_error = prepare_with_metadata(method, sample, scope="sample")
                metadata_file.write(json.dumps(ingest_record, ensure_ascii=False, default=str) + "\n")
                prepare_records += 1
                prepare_errors += int(prepare_error is not None)
                prepare_latency_total_ms += float(ingest_record.get("prepare_latency_ms", 0.0) or 0.0)
                prepare_prompt_tokens_total += int(ingest_record.get("prepare_llm_prompt_tokens", 0) or 0)
                prepare_completion_tokens_total += int(ingest_record.get("prepare_llm_completion_tokens", 0) or 0)
                prepare_total_tokens += int(ingest_record.get("prepare_llm_total_tokens", 0) or 0)
                prepare_llm_latency_total_ms += float(ingest_record.get("prepare_llm_latency_ms", 0.0) or 0.0)
                prepare_llm_call_count_total += int(ingest_record.get("prepare_llm_call_count", 0) or 0)
                token_usage_available &= bool(ingest_record.get("prepare_token_usage_available", False))
                cleanup = getattr(method, "cleanup_sample", None)
                if cleanup is not None:
                    cleanup(sample)
        metrics = {
            "run_id": str(run_id), "prepare_only": True, "n_samples": len(samples),
            "prepare_records": prepare_records, "prepare_errors": prepare_errors,
            "prepare_token_usage_available": token_usage_available and prepare_records > 0,
            "prepare_latency_total_ms": prepare_latency_total_ms,
            "prepare_latency_avg_ms": prepare_latency_total_ms / prepare_records if prepare_records else None,
            "prepare_prompt_tokens_total": prepare_prompt_tokens_total,
            "prepare_completion_tokens_total": prepare_completion_tokens_total,
            "prepare_total_tokens": prepare_total_tokens,
            "prepare_llm_call_count_total": prepare_llm_call_count_total,
            "prepare_llm_latency_total_ms": prepare_llm_latency_total_ms,
            "wall_clock_s": time.perf_counter() - started,
            "metadata_path": str(metadata_path),
        }
        metrics_path = metrics_dir / f"{run_id}.json"
        metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    else:
        metrics = run_memory_benchmark(
            method,
            samples,
            output_dir=output_dir,
            run_id=str(run_id),
            include_categories=include_categories,
            save_traces=save_traces,
            progress=progress,
        )
    _write_resolved_config(
        output_dir,
        str(run_id),
        experiment=experiment,
        run_config={
            "config_path": str(experiment_path),
            "output_dir": str(output_dir),
            "save_traces": save_traces,
            "progress": progress,
            "seed": seed,
            "torch_seed": torch_seed_info,
            "include_categories": (
                sorted(include_categories) if include_categories else None
            ),
            "invocation": _run_invocation(),
            "git": {
                "root": _git_info(ROOT),
            },
        },
        method_config=method_config,
        dataset_config=dataset_config,
        llm_config=llm_config,
        embedder_config=embedder_config,
    )
    print(metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
