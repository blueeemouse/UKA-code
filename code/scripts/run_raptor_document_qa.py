"""Run RAPTOR (including I03) on per-question document-QA datasets."""

from __future__ import annotations

import argparse
import importlib
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ragbench.data.loaders.hotpotqa import load_hotpotqa
from ragbench.llm.local_vllm import LocalVLLMClient
from ragbench.pipelines.run_document_qa_benchmark import run_document_qa_benchmark
from ragbench.retrievers.dense import DenseRetriever


def _load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as file_obj:
        value = yaml.safe_load(file_obj)
    if not isinstance(value, dict):
        raise ValueError(f"Expected YAML mapping: {path}")
    return value


def _ref(section: dict[str, Any]) -> dict[str, Any]:
    path = Path(str(section["ref"]))
    if not path.is_absolute():
        path = ROOT / path
    payload = _load_yaml(path)
    config = dict(payload.get("config") or {})
    config.update(section.get("overrides") or {})
    payload["config"] = config
    return payload


def _symbol(path: str):
    module_name, symbol_name = path.split(":", 1)
    return getattr(importlib.import_module(module_name), symbol_name)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--n-samples", type=int)
    parser.add_argument("--output-dir")
    parser.add_argument("--run-id")
    parser.add_argument("--llm-base-url")
    parser.add_argument("--embed-model")
    parser.add_argument("--embed-base-url")
    parser.add_argument("--tree-cache-dir")
    parser.add_argument("--device")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    experiment_path = Path(args.config).resolve()
    experiment = _load_yaml(experiment_path)
    method_payload = _ref(experiment["method"])
    dataset_payload = _ref(experiment["dataset"])
    llm_payload = _ref(experiment["llm"])
    embedder_payload = _ref(experiment["embedder"])
    method_config = dict(method_payload.get("config") or {})
    dataset_config = dict(dataset_payload.get("config") or {})
    llm_config = dict(llm_payload.get("config") or {})
    embedder_config = dict(embedder_payload.get("config") or {})

    if args.n_samples is not None:
        dataset_config["n_samples"] = args.n_samples
    if args.llm_base_url:
        llm_config["base_url"] = args.llm_base_url
    if args.embed_model:
        embedder_config["model_name_or_path"] = args.embed_model
    if args.embed_base_url:
        embedder_config["base_url"] = args.embed_base_url
    if args.tree_cache_dir:
        method_config["tree_cache_dir"] = args.tree_cache_dir
    if args.device:
        embedder_config["device"] = args.device

    loader = str(dataset_config.pop("loader"))
    if loader != "hotpotqa":
        raise ValueError(f"This runner currently supports only hotpotqa, got {loader}")
    samples = load_hotpotqa(dataset_config["path"], n_samples=dataset_config.get("n_samples"))
    seed = int(experiment.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    dataset_name = str(experiment.get("dataset_name") or "hotpotqa")
    model_name = Path(str(llm_config.get("model"))).name.lower()
    cache_namespace = "__".join(("raptor", dataset_name, model_name, model_name))
    method_config.setdefault("cache_namespace", cache_namespace)
    method_config.setdefault("embedding_model_id", str(embedder_config.get("model_name_or_path")))

    method_cls = _symbol(str(method_payload["class"]))
    config_cls = _symbol(str(method_payload["config_class"]))
    embedding_model = DenseRetriever(**embedder_config)
    answer_llm = LocalVLLMClient(**llm_config)
    method = method_cls(
        embedding_model=embedding_model,
        answer_llm=answer_llm,
        config=config_cls(**method_config),
    )
    output_dir = Path(args.output_dir or experiment.get("output_dir") or ROOT / "results")
    run_id = args.run_id or f"{method_config.get('method_name', 'raptor')}__{dataset_name}__{model_name}"
    print(f"Loaded {len(samples)} {dataset_name} samples; running {run_id}")
    metrics = run_document_qa_benchmark(method, samples, output_dir, run_id)
    log_dir = output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / f"{run_id}.config.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "experiment_path": str(experiment_path),
                "experiment": experiment,
                "method_config": method_config,
                "dataset_config": dataset_config,
                "llm_config": llm_config,
                "embedder_config": embedder_config,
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
