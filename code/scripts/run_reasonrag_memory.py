"""Run ReasonRAG on conversation-level memory benchmarks.

This runner reuses the Search-R1 memory runner's audit helpers and output
conventions, but switches the method to ReasonRAG's chat checkpoint and marks
the adapter's memory-transfer prompt mode explicitly.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np

from run_search_r1_memory import (
    ROOT,
    _git_info,
    _load_ref,
    _load_yaml,
    _run_invocation,
    _set_torch_seed,
    _short_model_name,
)

SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ragbench.llm.local_vllm import LocalVLLMClient
from ragbench.pipelines.run_memory_benchmark import run_memory_benchmark
from ragbench.retrievers.dense import DenseRetriever


def _symbol(path: str):
    module_name, symbol_name = path.split(":", 1)
    return getattr(importlib.import_module(module_name), symbol_name)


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
    if experiment.get("answer_max_tokens") is not None:
        method_config["answer_max_tokens"] = int(experiment["answer_max_tokens"])
    if experiment.get("answer_prompt_profile") is not None:
        method_config["answer_prompt_profile"] = str(experiment["answer_prompt_profile"])
    if args.embed_model:
        embedder_config["model_name_or_path"] = args.embed_model
    if args.device:
        embedder_config["device"] = args.device

    # The policy protocol is retained, but memory benchmarks provide
    # conversation turns rather than Wiki18 passages.
    method_config.update(
        {
            "memory_mode": True,
            "reference_item_label": "Session",
            "truncate_answer_at_period": False,
        }
    )
    config_cls = _symbol(str(method_payload["config_class"]))
    dataset_loader = _symbol(str(dataset_payload["loader"]))
    samples = list(dataset_loader(**dataset_config))

    seed = int(experiment.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch_seed_info = _set_torch_seed(seed)

    method_name = str(method_config.get("method_name") or method_payload["name"])
    dataset_name = str(experiment.get("dataset_name") or dataset_payload["name"])
    method_config["dataset_name"] = dataset_name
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
        raise ValueError("ReasonRAG memory runner requires an embedder.ref")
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
