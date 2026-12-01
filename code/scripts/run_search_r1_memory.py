"""Run Search-R1 on a conversation-level memory benchmark.

This runner intentionally uses ``run_memory_benchmark`` rather than the
document-QA runner.  Search-R1 owns the complete model-facing prompt and
agent loop; there is no separate ``answer_max_tokens`` stage here.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib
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
from ragbench.pipelines.run_memory_benchmark import run_memory_benchmark
from ragbench.retrievers.dense import DenseRetriever


def _load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as file_obj:
        payload = yaml.safe_load(file_obj)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected YAML mapping: {path}")
    return payload


def _load_ref(section: dict[str, Any], base_dir: Path) -> dict[str, Any]:
    ref = section.get("ref")
    if not ref:
        raise ValueError(f"Missing config ref: {section}")
    path = Path(str(ref))
    if not path.is_absolute():
        path = base_dir / path
    payload = _load_yaml(path)
    config = dict(payload.get("config") or {})
    overrides = section.get("overrides") or {}
    if not isinstance(overrides, dict):
        raise ValueError(f"Expected mapping overrides for {ref}")
    config.update(overrides)
    payload["config"] = config
    return payload


def _symbol(path: str):
    module_name, symbol_name = path.split(":", 1)
    return getattr(importlib.import_module(module_name), symbol_name)


def _short_model_name(model: str | None) -> str:
    return Path(str(model or "unknown-model")).name.lower()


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
    parser.add_argument("--config", required=True)
    parser.add_argument("--n-samples", type=int)
    parser.add_argument("--max-questions", type=int)
    parser.add_argument("--output-dir")
    parser.add_argument("--run-id")
    parser.add_argument("--llm-base-url")
    parser.add_argument("--llm-api-key")
    parser.add_argument("--llm-model")
    parser.add_argument("--data-path")
    parser.add_argument("--embed-model")
    parser.add_argument("--device")
    parser.add_argument("--top-k", type=int)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    experiment_path = Path(args.config).resolve()
    experiment = _load_yaml(experiment_path)
    base_dir = experiment_path.parent.parent.parent

    method_payload = _load_ref(experiment["method"], base_dir)
    dataset_payload = _load_ref(experiment["dataset"], base_dir)
    llm_payload = _load_ref(experiment["llm"], base_dir)
    embedder_payload = (
        _load_ref(experiment["embedder"], base_dir)
        if experiment.get("embedder")
        else None
    )

    method_config = dict(method_payload.get("config") or {})
    dataset_config = dict(dataset_payload.get("config") or {})
    llm_config = dict(llm_payload.get("config") or {})
    embedder_config = dict((embedder_payload or {}).get("config") or {})

    retriever_config = experiment.get("retriever") or {}
    if isinstance(retriever_config, dict) and retriever_config.get("top_k") is not None:
        method_config["top_k"] = retriever_config["top_k"]

    if args.n_samples is not None:
        dataset_config["n_samples"] = args.n_samples
    if args.data_path:
        dataset_config["path"] = args.data_path
    if args.llm_base_url:
        llm_config["base_url"] = args.llm_base_url
    if args.llm_api_key:
        llm_config["api_key"] = args.llm_api_key
    if args.llm_model:
        llm_config["model"] = args.llm_model
    if args.top_k is not None:
        method_config["top_k"] = args.top_k

    config_cls = _symbol(str(method_payload["config_class"]))
    if args.embed_model:
        embedder_config["model_name_or_path"] = args.embed_model
    if args.device:
        embedder_config["device"] = args.device

    dataset_loader = _symbol(str(dataset_payload["loader"]))
    samples = list(dataset_loader(**dataset_config))
    seed = int(experiment.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch_seed_info = _set_torch_seed(seed)

    method_name = str(method_config.get("method_name") or method_payload["name"])
    dataset_name = str(experiment.get("dataset_name") or dataset_payload["name"])
    output_dir = Path(args.output_dir or experiment.get("output_dir") or ROOT / "results")
    run_id = args.run_id or (
        f"{method_name}__{dataset_name}__{_short_model_name(llm_config.get('model'))}"
        f"__n{len(samples)}__seed{seed}__top{method_config.get('top_k', 'na')}"
        f"__{dt.datetime.now():%Y%m%d-%H%M}"
    )

    include_categories = experiment.get("include_categories")
    if include_categories is not None:
        include_categories = {str(category) for category in include_categories}

    if not embedder_config.get("model_name_or_path"):
        raise ValueError("Search-R1 memory runner requires an embedder.ref")
    retriever = DenseRetriever(**embedder_config)
    answer_llm = LocalVLLMClient(**llm_config)
    method_cls = _symbol(str(method_payload["class"]))
    method = method_cls(
        retriever=retriever,
        config=config_cls(**method_config),
        answer_llm=answer_llm,
    )

    print(f"Loaded {len(samples)} {dataset_name} samples; running {method_name}: {run_id}")
    metrics = run_memory_benchmark(
        method,
        samples,
        output_dir=output_dir,
        run_id=str(run_id),
        include_categories=include_categories,
        max_questions=args.max_questions,
        save_traces=True,
        progress=True,
    )

    log_dir = output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / f"{run_id}.config.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "experiment_path": str(experiment_path),
                "experiment": experiment,
                "git": {"root": _git_info(ROOT)},
                "resolved": {
                    "run_config": {
                        "config_path": str(experiment_path),
                        "output_dir": str(output_dir),
                        "save_traces": True,
                        "progress": True,
                        "seed": seed,
                        "torch_seed": torch_seed_info,
                        "n_samples": len(samples),
                        "dataset_n_samples": dataset_config.get("n_samples"),
                        "max_questions": args.max_questions,
                        "include_categories": (
                            sorted(include_categories) if include_categories else None
                        ),
                        "invocation": _run_invocation(),
                    },
                    "method_config": method_config,
                    "dataset_config": dataset_config,
                    "llm_config": llm_config,
                    "embedder_config": embedder_config,
                },
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
