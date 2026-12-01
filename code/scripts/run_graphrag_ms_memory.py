"""Run the migrated Microsoft GraphRAG method on a memory benchmark.

Run this script with the dedicated environment:

    .venv-graphrag/bin/python scripts/run_graphrag_ms_memory.py \
        --config configs/experiments/graphrag_ms_locomo.yaml
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib
import json
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ragbench.llm.local_vllm import LocalVLLMClient
from ragbench.methods.structure.graphrag_ms import GraphRAGConfig, MicrosoftGraphRAG
from ragbench.pipelines.run_memory_benchmark import run_memory_benchmark


def _load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as file_obj:
        payload = yaml.safe_load(file_obj)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected mapping in YAML config: {path}")
    return payload


def _resolve_ref(ref: str, base_dir: Path) -> Path:
    path = Path(ref)
    return (base_dir / path).resolve() if not path.is_absolute() else path.resolve()


def _load_ref_config(section: dict[str, Any], base_dir: Path) -> dict[str, Any]:
    ref = section.get("ref")
    if not ref:
        raise ValueError(f"Missing ref in config section: {section}")
    payload = _load_yaml(_resolve_ref(str(ref), base_dir))
    config = dict(payload.get("config") or {})
    overrides = section.get("overrides") or {}
    if not isinstance(overrides, dict):
        raise ValueError(f"Expected mapping overrides for ref {ref}")
    config.update(overrides)
    payload["config"] = config
    return payload


def _short_model_name(model: str | None) -> str:
    return Path(str(model or "unknown-model")).name.lower()


def _git_info(path: Path) -> dict[str, Any]:
    def run_git(*args: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", *args], cwd=path, check=True, capture_output=True, text=True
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


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--n-samples", type=int, default=None)
    parser.add_argument("--max-questions", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--workspace-root", default=None)
    parser.add_argument("--llm-model", default=None)
    parser.add_argument("--llm-base-url", default=None)
    parser.add_argument("--llm-api-key", default=None)
    parser.add_argument("--embed-model", default=None)
    parser.add_argument("--embed-base-url", default=None)
    parser.add_argument("--answer-max-tokens", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--index-timeout", type=int, default=None)
    parser.add_argument("--no-progress", action="store_true")
    return parser.parse_args()


def _load_samples(dataset_payload: dict[str, Any], dataset_config: dict[str, Any]):
    loader_spec = dataset_payload.get("loader")
    if not loader_spec or ":" not in loader_spec:
        raise ValueError(f"Dataset config must provide loader module:function: {dataset_payload}")
    module_name, function_name = str(loader_spec).split(":", 1)
    loader = getattr(importlib.import_module(module_name), function_name)
    return loader(**dataset_config)


def _make_run_id(method_config: dict[str, Any], dataset_name: str, llm_config: dict[str, Any], seed: int) -> str:
    timestamp = dt.datetime.now().strftime("%Y%m%d-%H%M")
    return (
        f"{method_config.get('method_name', 'graphrag_ms')}__{dataset_name}__"
        f"{_short_model_name(llm_config.get('model'))}__seed{seed}__{timestamp}"
    )


def main() -> int:
    args = _parse_args()
    experiment_path = Path(args.config).resolve()
    experiment = _load_yaml(experiment_path)
    method_payload = _load_ref_config(experiment["method"], ROOT)
    dataset_payload = _load_ref_config(experiment["dataset"], ROOT)
    llm_payload = _load_ref_config(experiment["llm"], ROOT)
    embedder_payload = _load_ref_config(experiment["embedder"], ROOT)

    method_config = dict(method_payload.get("config") or {})
    dataset_config = dict(dataset_payload.get("config") or {})
    llm_config = dict(llm_payload.get("config") or {})
    embedder_config = dict(embedder_payload.get("config") or {})
    dataset_name = str(experiment.get("dataset_name") or dataset_payload.get("name") or "memory")
    seed = int(experiment.get("seed", 42) or 42)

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
    if args.embed_model:
        embedder_config["model_name_or_path"] = args.embed_model
    if args.embed_base_url:
        embedder_config["base_url"] = args.embed_base_url
    if args.workspace_root:
        method_config["workspace_root"] = args.workspace_root
    if args.answer_max_tokens is not None:
        method_config["answer_max_tokens"] = args.answer_max_tokens
    if args.temperature is not None:
        method_config["temperature"] = args.temperature
    if args.index_timeout is not None:
        method_config["index_timeout"] = args.index_timeout

    output_dir = Path(args.output_dir or experiment.get("output_dir") or ROOT / "results")
    run_id = str(args.run_id or experiment.get("run_id") or _make_run_id(
        method_config, dataset_name, llm_config, seed
    ))
    method_config.update({
        "dataset_name": dataset_name,
        "run_id": run_id,
        "graphrag_llm_model": llm_config.get("model"),
        "graphrag_llm_base_url": llm_config.get("base_url"),
        "graphrag_llm_api_key": llm_config.get("api_key", "EMPTY"),
        "embedding_model": embedder_config.get("model_name_or_path"),
        "embedding_base_url": embedder_config.get(
            "base_url", method_config.get("embedding_base_url")
        ),
    })

    include_categories = experiment.get("include_categories")
    include_category_set = (
        {str(category) for category in include_categories}
        if include_categories is not None else None
    )
    print(f"Loading {dataset_name} samples from {dataset_config.get('path')}")
    samples = _load_samples(dataset_payload, dataset_config)
    print(f"Loaded {len(samples)} samples")
    print(f"Connecting answer LLM at {llm_config.get('base_url')} (model={llm_config.get('model')})")
    answer_llm = LocalVLLMClient(**llm_config)
    method = MicrosoftGraphRAG(
        answer_llm=answer_llm,
        config=GraphRAGConfig(**method_config),
    )
    print(f"Running benchmark: run_id={run_id}")
    metrics = run_memory_benchmark(
        method, samples, output_dir=output_dir, run_id=run_id,
        include_categories=include_category_set, max_questions=args.max_questions,
        save_traces=True, progress=not args.no_progress,
    )

    logs_dir = output_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    (logs_dir / f"{run_id}.config.json").write_text(json.dumps({
        "run_id": run_id,
        "experiment": experiment,
        "resolved": {
            "method_config": method_config,
            "dataset_config": dataset_config,
            "llm_config": llm_config,
            "embedder_config": embedder_config,
        },
        "runtime": {
            "command": " ".join(shlex.quote(part) for part in [sys.executable, *sys.argv]),
            "cwd": str(Path.cwd()),
            "python_executable": sys.executable,
            "git": _git_info(ROOT),
        },
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
