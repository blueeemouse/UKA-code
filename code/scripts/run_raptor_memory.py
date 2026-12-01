"""Run RAPTOR on LOCOMO or LongMemEval with the memory benchmark pipeline."""

from __future__ import annotations

import argparse
import datetime as dt
import importlib
import json
import os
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
from ragbench.methods.structure.raptor import RAPTOR, RAPTORConfig
from ragbench.pipelines.run_memory_benchmark import run_memory_benchmark
from ragbench.retrievers.dense import DenseRetriever
from ragbench.retrievers.openai_embeddings import OpenAIEmbeddingClient


def _load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as file_obj:
        payload = yaml.safe_load(file_obj)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected mapping in config: {path}")
    return payload


def _resolve_ref(ref: str, base_dir: Path) -> Path:
    path = Path(ref)
    return (base_dir / path).resolve() if not path.is_absolute() else path.resolve()


def _load_ref_config(section: dict[str, Any], base_dir: Path) -> dict[str, Any]:
    ref = section.get("ref")
    if not ref:
        raise ValueError(f"Missing config ref: {section}")
    payload = _load_yaml(_resolve_ref(str(ref), base_dir))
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


def _load_samples(dataset_payload: dict[str, Any], dataset_config: dict[str, Any]):
    loader_ref = dataset_payload.get("loader")
    if not loader_ref or ":" not in str(loader_ref):
        raise ValueError(f"Dataset config must specify loader module:function: {dataset_payload}")
    module_name, function_name = str(loader_ref).rsplit(":", 1)
    loader = getattr(importlib.import_module(module_name), function_name)
    return loader(dataset_config["path"], n_samples=dataset_config.get("n_samples"))


def _short_model_name(model: str | None) -> str:
    return Path(str(model)).name.lower() if model else "unknown-model"


def _make_run_id(method_name: str, dataset_name: str, model: str | None, seed: int, top_k: int) -> str:
    return (
        f"{method_name}__{dataset_name}__{_short_model_name(model)}__seed{seed}__"
        f"top{top_k}__{dt.datetime.now().strftime('%Y%m%d-%H%M')}"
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


def _write_resolved_config(
    output_dir: Path,
    run_id: str,
    *,
    experiment: dict[str, Any],
    run_config: dict[str, Any],
    method_config: dict[str, Any],
    dataset_config: dict[str, Any],
    llm_config: dict[str, Any],
    summary_llm_config: dict[str, Any],
    embedder_config: dict[str, Any],
) -> None:
    logs_dir = output_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    resolved = {
        "run_id": run_id,
        "experiment": experiment,
        "git": {"root": _git_info(ROOT), "raptor": _git_info(ROOT / "vendor" / "raptor")},
        "resolved": {
            "run_config": run_config,
            "method_config": method_config,
            "dataset_config": dataset_config,
            "llm_config": llm_config,
            "summary_llm_config": summary_llm_config,
            "embedder_config": embedder_config,
        },
    }
    (logs_dir / f"{run_id}.config.json").write_text(
        json.dumps(resolved, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Experiment YAML path.")
    parser.add_argument("--data-path", default=None, help="Override dataset path.")
    parser.add_argument("--n-samples", type=int, default=None)
    parser.add_argument("--max-questions", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--llm-model", default=None)
    parser.add_argument("--llm-base-url", default=None)
    parser.add_argument("--llm-api-key", default=None)
    parser.add_argument("--summary-model", default=None)
    parser.add_argument("--summary-base-url", default=None)
    parser.add_argument("--embed-model", default=None)
    parser.add_argument("--embed-base-url", default=None)
    parser.add_argument("--embed-api-key", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--preselect-top-docs", type=int, default=None)
    parser.add_argument("--tree-cache-dir", default=None)
    parser.add_argument("--rebuild-trees", action="store_true")
    parser.add_argument("--include-category", action="append", dest="include_categories")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    experiment_path = Path(args.config).resolve()
    experiment = _load_yaml(experiment_path)
    method_payload = _load_ref_config(experiment["method"], ROOT)
    dataset_payload = _load_ref_config(experiment["dataset"], ROOT)
    llm_payload = _load_ref_config(experiment["llm"], ROOT)
    embedder_payload = _load_ref_config(experiment["embedder"], ROOT)

    method_config = dict(method_payload.get("config") or {})
    method_cls = _symbol(str(method_payload["class"])) if method_payload.get("class") else RAPTOR
    config_cls = _symbol(str(method_payload["config_class"])) if method_payload.get("config_class") else RAPTORConfig
    dataset_config = dict(dataset_payload.get("config") or {})
    llm_config = dict(llm_payload.get("config") or {})
    embedder_config = dict(embedder_payload.get("config") or {})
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
    summary_llm_config = dict(llm_config)
    if args.summary_model:
        summary_llm_config["model"] = args.summary_model
    if args.summary_base_url:
        summary_llm_config["base_url"] = args.summary_base_url
    if args.embed_model:
        embedder_config["model_name_or_path"] = args.embed_model
    if args.embed_base_url:
        embedder_config["base_url"] = args.embed_base_url
    if args.embed_api_key:
        embedder_config["api_key"] = args.embed_api_key
    if args.device:
        embedder_config["device"] = args.device
    if args.top_k is not None:
        method_config["top_k"] = args.top_k
    if args.preselect_top_docs is not None:
        method_config["preselect_top_docs"] = args.preselect_top_docs
    if args.tree_cache_dir is not None:
        method_config["tree_cache_dir"] = args.tree_cache_dir
    if args.rebuild_trees:
        method_config["rebuild_trees"] = True

    # Tree artifacts are reusable for repeated runs of one actual bench/model
    # pair, but must not be shared across different pairs. Build this after CLI
    # overrides so --llm-model cannot accidentally reuse another model's tree.
    cache_namespace = "__".join(
        (
            "raptor",
            str(experiment.get("dataset_name") or "memory"),
            _short_model_name(llm_config.get("model")),
            _short_model_name(summary_llm_config.get("model")),
        )
    )
    if not method_config.get("cache_namespace"):
        method_config["cache_namespace"] = cache_namespace

    seed = int(experiment.get("seed", 42) or 42)
    random.seed(seed)
    np.random.seed(seed)
    torch_seed = _set_torch_seed(seed)
    include_categories_raw = args.include_categories or experiment.get("include_categories")
    include_categories = (
        {str(category) for category in include_categories_raw}
        if include_categories_raw
        else None
    )
    output_dir = Path(args.output_dir or experiment.get("output_dir") or ROOT / "results")
    samples = _load_samples(dataset_payload, dataset_config)
    print(f"Loaded {len(samples)} {experiment.get('dataset_name', 'memory')} samples")
    if method_config.get("hf_home"):
        os.environ.setdefault("HF_HOME", str(method_config["hf_home"]))
    if embedder_config.get("base_url"):
        print(
            f"Connecting embedding API at {embedder_config['base_url']} "
            f"(model={embedder_config.get('model_name_or_path')})"
        )
        embedding_model = OpenAIEmbeddingClient(
            model=str(embedder_config.get("model_name_or_path")),
            base_url=str(embedder_config["base_url"]),
            api_key=embedder_config.get("api_key"),
        )
    else:
        print(f"Loading embedding model: {embedder_config.get('model_name_or_path')}")
        embedding_model = DenseRetriever(**embedder_config)
    method_config.setdefault("embedding_model_id", str(embedder_config.get("model_name_or_path")))
    print(f"Connecting answer LLM at {llm_config.get('base_url')} (model={llm_config.get('model')})")
    answer_llm = LocalVLLMClient(**llm_config)
    summary_llm = None
    if summary_llm_config != llm_config:
        print(
            f"Connecting summary LLM at {summary_llm_config.get('base_url')} "
            f"(model={summary_llm_config.get('model')})"
        )
        summary_llm = LocalVLLMClient(**summary_llm_config)
    method = method_cls(
        embedding_model=embedding_model,
        answer_llm=answer_llm,
        config=config_cls(**method_config),
        summary_llm=summary_llm,
    )

    run_id = args.run_id or experiment.get("run_id")
    if not run_id:
        run_id = _make_run_id(
            str(method_config.get("method_name") or "raptor"),
            str(experiment.get("dataset_name") or "memory"),
            llm_config.get("model"),
            seed,
            method.config.top_k,
        )
    print(f"Running benchmark: run_id={run_id}")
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
    _write_resolved_config(
        output_dir,
        str(run_id),
        experiment=experiment,
        run_config={
            "config_path": str(experiment_path),
            "output_dir": str(output_dir),
            "save_traces": True,
            "progress": True,
            "seed": seed,
            "torch_seed": torch_seed,
            "include_categories": sorted(include_categories) if include_categories else None,
            "invocation": {
                "command": " ".join(shlex.quote(part) for part in [sys.executable, *sys.argv]),
                "cwd": str(Path.cwd()),
                "python_executable": sys.executable,
            },
        },
        method_config=method_config,
        dataset_config=dataset_config,
        llm_config=llm_config,
        summary_llm_config=summary_llm_config,
        embedder_config=embedder_config,
    )
    print(metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
