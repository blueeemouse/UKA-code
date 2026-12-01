"""Run MemoChat on LOCOMO from a lightweight experiment YAML."""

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

from ragbench.data.loaders.locomo import load_locomo
from ragbench.llm.local_vllm import LocalVLLMClient
from ragbench.methods.memory.memochat import MemoChatConfig, MemoChatMemoryMethod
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


def _write_resolved_config(output_dir: Path, run_id: str, payload: dict[str, Any]) -> None:
    logs_dir = output_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    (logs_dir / f"{run_id}.config.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def _git_info(path: Path) -> dict[str, Any]:
    def run_git(*args: str) -> str | None:
        try:
            result = subprocess.run(["git", *args], cwd=path, check=True, capture_output=True, text=True)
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


def _short_model_name(model: str | None) -> str:
    return Path(str(model)).name.lower() if model else "unknown-model"


def _make_run_id(method_name: str, dataset_name: str, model_name: str, seed: int, top_k: int | None) -> str:
    timestamp = dt.datetime.now().strftime("%Y%m%d-%H%M")
    top_k_part = f"top{top_k}" if top_k is not None else "topna"
    return f"{method_name}__{dataset_name}__{model_name}__seed{seed}__{top_k_part}__{timestamp}"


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
    parser.add_argument("--data-path", default=None, help="Override LOCOMO raw JSON path.")
    parser.add_argument("--n-samples", type=int, default=None, help="Override sample count.")
    parser.add_argument("--output-dir", default=None, help="Override output directory.")
    parser.add_argument("--run-id", default=None, help="Override run id.")
    parser.add_argument("--llm-model", default=None, help="Override final answer LLM model.")
    parser.add_argument("--llm-base-url", default=None, help="Override final answer LLM base URL.")
    parser.add_argument("--llm-api-key", default=None, help="Override final answer LLM API key.")
    parser.add_argument("--memory-llm-model", default=None, help="Override memory LLM model.")
    parser.add_argument("--memory-llm-base-url", default=None, help="Override memory LLM base URL.")
    parser.add_argument(
        "--disable-thinking",
        action="store_true",
        help="Send enable_thinking=false to Qwen-compatible chat endpoints.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    experiment_path = Path(args.config).resolve()
    experiment = _load_yaml(experiment_path)

    method_payload = _load_ref_config(experiment["method"], ROOT)
    dataset_payload = _load_ref_config(experiment["dataset"], ROOT)
    llm_payload = _load_ref_config(experiment["llm"], ROOT)
    method_config = dict(method_payload.get("config") or {})
    dataset_config = dict(dataset_payload.get("config") or {})
    llm_config = dict(llm_payload.get("config") or {})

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
    if args.disable_thinking:
        llm_config["extra_body"] = {
            **dict(llm_config.get("extra_body") or {}),
            "chat_template_kwargs": {
                **dict((llm_config.get("extra_body") or {}).get("chat_template_kwargs") or {}),
                "enable_thinking": False,
            },
        }

    memory_llm_config = dict(llm_config)
    if args.memory_llm_model:
        memory_llm_config["model"] = args.memory_llm_model
    if args.memory_llm_base_url:
        memory_llm_config["base_url"] = args.memory_llm_base_url

    output_dir = Path(args.output_dir or experiment.get("output_dir") or ROOT / "results")
    seed = int(experiment.get("seed", 42) or 42)
    top_k = int(method_config["top_k"]) if method_config.get("top_k") is not None else None
    include_categories_raw = experiment.get("include_categories")
    include_categories = {str(category) for category in include_categories_raw} if include_categories_raw else None
    run_id = args.run_id or experiment.get("run_id") or _make_run_id(
        str(method_config.get("method_name") or "memochat"),
        str(experiment.get("dataset_name") or "locomo"),
        _short_model_name(llm_config.get("model")),
        seed,
        top_k,
    )
    method_config["memory_dir"] = str(output_dir / "runtime" / "memochat" / str(run_id))

    random.seed(seed)
    np.random.seed(seed)
    torch_seed_info = _set_torch_seed(seed)

    print(f"Loading LOCOMO samples from {dataset_config['path']}")
    samples = load_locomo(dataset_config["path"], n_samples=dataset_config.get("n_samples"))
    print(f"Loaded {len(samples)} samples")
    print(f"Connecting answer LLM at {llm_config.get('base_url')} (model={llm_config.get('model')})")
    answer_llm = LocalVLLMClient(**llm_config)
    print(f"Connecting memory LLM at {memory_llm_config.get('base_url')} (model={memory_llm_config.get('model')})")
    memory_llm = LocalVLLMClient(**memory_llm_config)
    method = MemoChatMemoryMethod(MemoChatConfig(**method_config), answer_llm=answer_llm, memory_llm=memory_llm)

    print(f"Running benchmark: run_id={run_id}")
    metrics = run_memory_benchmark(
        method,
        samples,
        output_dir=output_dir,
        run_id=str(run_id),
        include_categories=include_categories,
        save_traces=True,
        progress=True,
    )
    _write_resolved_config(
        output_dir,
        str(run_id),
        {
            "run_id": run_id,
            "experiment": experiment,
            "resolved": {
                "run_config": {
                    "config_path": str(experiment_path),
                    "output_dir": str(output_dir),
                    "save_traces": True,
                    "progress": True,
                    "seed": seed,
                    "torch_seed": torch_seed_info,
                    "include_categories": sorted(include_categories) if include_categories else None,
                    "invocation": {
                        "command": " ".join(shlex.quote(part) for part in [sys.executable, *sys.argv]),
                        "argv": [sys.executable, *sys.argv],
                        "cwd": str(Path.cwd()),
                        "python_executable": sys.executable,
                    },
                    "git": {"root": _git_info(ROOT)},
                },
                "method_config": method_config,
                "dataset_config": dataset_config,
                "llm_config": llm_config,
                "memory_llm_config": memory_llm_config,
            },
        },
    )
    print(metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
