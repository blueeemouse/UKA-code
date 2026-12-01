"""Run MemGPT/Letta on LOCOMO from a lightweight experiment YAML.

Example:
    .venv-letta/bin/python scripts/run_memgpt_letta_locomo.py \
        --config configs/experiments/memgpt_letta_locomo_demo.yaml
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ragbench.llm.local_vllm import LocalVLLMClient
from ragbench.methods.memory.letta import MemGPTLettaConfig, MemGPTLettaMemoryMethod
from ragbench.pipelines.run_memory_benchmark import run_memory_benchmark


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


def _submodule_info(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"path": str(path), "exists": False}
    info = _git_info(path)
    info["exists"] = True
    return info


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
        "git": {
            "root": _git_info(ROOT),
            "letta_submodule": _submodule_info(ROOT / "third_party" / "letta"),
        },
        "resolved": {
            "run_config": run_config,
            "method_config": method_config,
            "dataset_config": dataset_config,
            "llm_config": llm_config,
            "embedder_config": embedder_config,
        },
    }
    config_path = logs_dir / f"{run_id}.config.json"
    config_path.write_text(json.dumps(resolved, indent=2, ensure_ascii=False), encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Experiment YAML path.")
    parser.add_argument("--data-path", default=None, help="Override LOCOMO raw JSON path.")
    parser.add_argument("--n-samples", type=int, default=None, help="Override sample count.")
    parser.add_argument("--max-questions", type=int, default=None, help="Stop after this many QA items.")
    parser.add_argument("--output-dir", default=None, help="Override output directory.")
    parser.add_argument("--run-id", default=None, help="Override run id.")
    parser.add_argument("--letta-base-url", default=None, help="Override Letta REST base URL.")
    parser.add_argument("--memory-llm-base-url", default=None, help="Override Letta agent LLM base URL.")
    parser.add_argument("--answer-mode", default=None, help="Override answer mode (agent_loop / retrieval_prompt / workflow).")
    parser.add_argument("--memory-llm-model", default=None, help="Override Letta agent LLM model.")
    parser.add_argument("--llm-model", default=None, help="Override final answer LLM model.")
    parser.add_argument("--llm-base-url", default=None, help="Override final answer LLM base URL.")
    parser.add_argument("--llm-api-key", default=None, help="Override final answer LLM API key.")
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
    embedder_config = dict(embedder_payload.get("config") or {}) if embedder_payload else {}

    if embedder_config.get("model_name_or_path"):
        method_config["memory_embedding_model"] = embedder_config["model_name_or_path"]
    retriever_config = experiment.get("retriever") or {}
    if isinstance(retriever_config, dict) and retriever_config.get("top_k") is not None:
        method_config["top_k"] = retriever_config["top_k"]

    if args.data_path:
        dataset_config["path"] = args.data_path
    if args.n_samples is not None:
        dataset_config["n_samples"] = args.n_samples
    if args.answer_mode:
        method_config["answer_mode"] = args.answer_mode
    if args.letta_base_url:
        method_config["letta_base_url"] = args.letta_base_url
    if args.memory_llm_base_url:
        method_config["memory_llm_base_url"] = args.memory_llm_base_url
    if args.memory_llm_model:
        method_config["memory_llm_model"] = args.memory_llm_model
    if args.llm_model:
        llm_config["model"] = args.llm_model
    if args.llm_base_url:
        llm_config["base_url"] = args.llm_base_url
    if args.llm_api_key:
        llm_config["api_key"] = args.llm_api_key

    output_dir = Path(args.output_dir or experiment.get("output_dir") or ROOT / "results")
    seed = int(experiment.get("seed", 42) or 42)
    top_k = int(method_config["top_k"]) if method_config.get("top_k") is not None else None
    include_categories_raw = experiment.get("include_categories")
    include_categories = None
    if include_categories_raw is not None:
        include_categories = {str(category) for category in include_categories_raw}

    run_id = args.run_id or experiment.get("run_id")
    if not run_id:
        run_id = _make_run_id(
            method_name=str(method_config.get("method_name") or "memgpt_letta"),
            dataset_name=str(experiment.get("dataset_name") or "locomo"),
            model_name=_short_model_name(llm_config.get("model")),
            seed=seed,
            top_k=top_k,
        )
    method_config["run_id"] = str(run_id)

    save_traces = True
    progress = True
    random.seed(seed)
    np.random.seed(seed)
    torch_seed_info = _set_torch_seed(seed)

    dataset_loader_name = dataset_payload.get("loader", "ragbench.data.loaders.locomo:load_locomo")
    module_path, _, func_name = dataset_loader_name.partition(":")
    import importlib
    loader_module = importlib.import_module(module_path)
    dataset_loader = getattr(loader_module, func_name)
    print(f"Loading {dataset_payload.get('name', 'dataset')} samples from {dataset_config['path']}")
    samples = dataset_loader(dataset_config["path"], n_samples=dataset_config.get("n_samples"))
    print(f"Loaded {len(samples)} samples")

    print(f"Connecting answer LLM at {llm_config.get('base_url')} (model={llm_config.get('model')})")
    answer_llm = LocalVLLMClient(**llm_config)

    print(f"Connecting Letta server at {method_config.get('letta_base_url')}")
    method = MemGPTLettaMemoryMethod(
        config=MemGPTLettaConfig(**method_config),
        answer_llm=answer_llm,
    )

    print(f"Running benchmark: run_id={run_id}")
    metrics = run_memory_benchmark(
        method,
        samples,
        output_dir=output_dir,
        run_id=str(run_id),
        include_categories=include_categories,
        max_questions=args.max_questions,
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
            "include_categories": sorted(include_categories) if include_categories else None,
            "invocation": _run_invocation(),
            "git": {
                "root": _git_info(ROOT),
                "letta_submodule": _git_info(ROOT / "third_party" / "letta"),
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
