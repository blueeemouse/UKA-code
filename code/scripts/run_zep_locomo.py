"""Run Zep (Graphiti) on LOCOMO.

Usage:
    .venv-zep/bin/python scripts/run_zep_locomo.py \
        --config configs/experiments/zep_locomo.yaml
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import re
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


def _load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        payload = yaml.safe_load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected mapping in YAML config: {path}")
    return payload


def _resolve_ref(ref: str, base_dir: Path) -> Path:
    p = Path(ref)
    return (base_dir / p).resolve() if not p.is_absolute() else p.resolve()


def _load_ref_config(section: dict[str, Any], base_dir: Path) -> dict[str, Any]:
    ref = section.get("ref")
    if not ref:
        raise ValueError(f"Missing ref in config section: {section}")
    payload = _load_yaml(_resolve_ref(str(ref), base_dir))
    overrides = section.get("overrides") or {}
    cfg = dict(payload.get("config") or {})
    cfg.update(overrides)
    payload["config"] = cfg
    return payload


def _write_resolved_config(output_dir: Path, run_id: str, **kwargs: Any) -> None:
    logs_dir = output_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    (logs_dir / f"{run_id}.config.json").write_text(
        json.dumps({"run_id": run_id, **kwargs}, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def _git_info(path: Path) -> dict[str, Any]:
    def run(*a):
        try:
            return subprocess.run(["git", *a], cwd=path, capture_output=True, text=True).stdout.strip() or None
        except Exception:
            return None
    return {"path": str(path), "branch": run("branch", "--show-current"), "commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--short"))}


def _invocation() -> dict[str, Any]:
    argv = [sys.executable, *sys.argv]
    return {"command": " ".join(shlex.quote(p) for p in argv), "argv": argv, "cwd": str(Path.cwd())}


def _short_model_name(model: str | None) -> str:
    return Path(str(model)).name.lower() if model else "unknown"


def _make_run_id(method: str, dataset: str, model: str, seed: int, top_k: int | None) -> str:
    return f"{method}__{dataset}__{model}__seed{seed}__top{top_k or 0}__{dt.datetime.now():%Y%m%d-%H%M}"


def _safe_db_name(name: str) -> str:
    safe = re.sub(r"[^a-zA-Z0-9_.-]", "_", name)
    return safe.lstrip("_.-")[:250]


def _set_torch_seed(seed: int) -> dict[str, Any]:
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        return {"available": True, "cuda_available": torch.cuda.is_available(), "torch_version": getattr(torch, "__version__", None)}
    except ImportError:
        return {"available": False}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--data-path")
    p.add_argument("--n-samples", type=int)
    p.add_argument("--output-dir")
    p.add_argument("--run-id")
    p.add_argument("--llm-model")
    p.add_argument("--tokenizer-model", help="Local tokenizer path used for extraction input budgeting.")
    p.add_argument("--llm-base-url")
    p.add_argument("--llm-api-key")
    p.add_argument("--disable-thinking", action="store_true", help="Disable Qwen3.5 thinking for answer calls.")
    p.add_argument("--embedding-base-url")
    p.add_argument("--neo4j-uri")
    graph_mode = p.add_mutually_exclusive_group()
    graph_mode.add_argument(
        "--graph-only",
        action="store_true",
        help="Ingest conversations into Graphiti but skip all QA/search/answer calls.",
    )
    graph_mode.add_argument(
        "--load-graph-state",
        help="Load a complete Zep graph manifest and skip all graph ingestion.",
    )
    args = p.parse_args()

    experiment = _load_yaml(args.config)
    method_payload = _load_ref_config(experiment["method"], ROOT)
    dataset_payload = _load_ref_config(experiment["dataset"], ROOT)
    llm_payload = _load_ref_config(experiment["llm"], ROOT)

    method_config = dict(method_payload.get("config") or {})
    dataset_config = dict(dataset_payload.get("config") or {})
    llm_config = dict(llm_payload.get("config") or {})

    if args.data_path:
        dataset_config["path"] = args.data_path
    if args.n_samples is not None:
        dataset_config["n_samples"] = args.n_samples
    if args.llm_base_url:
        method_config["memory_llm_base_url"] = llm_config["base_url"] = args.llm_base_url
    if args.llm_model:
        method_config["memory_llm_model"] = llm_config["model"] = args.llm_model
    if args.tokenizer_model:
        method_config["ingest_tokenizer_model"] = args.tokenizer_model
    if args.disable_thinking:
        method_config["answer_extra_body"] = {"enable_thinking": False, "chat_template_kwargs": {"enable_thinking": False}}
    if args.embedding_base_url:
        method_config["memory_embedding_base_url"] = args.embedding_base_url
    if args.neo4j_uri:
        method_config["neo4j_uri"] = args.neo4j_uri

    output_dir = Path(args.output_dir or experiment.get("output_dir") or ROOT / "results")
    seed = int(experiment.get("seed", 42) or 42)
    top_k = int(method_config["top_k"]) if method_config.get("top_k") is not None else None
    include_categories_raw = experiment.get("include_categories")
    include_categories = {str(c) for c in include_categories_raw} if include_categories_raw is not None else None

    run_id = args.run_id or experiment.get("run_id") or _make_run_id(
        method=str(method_config.get("method_name", "zep")),
        dataset=str(experiment.get("dataset_name", "locomo")),
        model=_short_model_name(llm_config.get("model")),
        seed=seed, top_k=top_k,
    )

    if method_config.get("neo4j_enabled") and not method_config.get("neo4j_database"):
        method_config["neo4j_database"] = f"zep_{_safe_db_name(run_id)}"

    random.seed(seed)
    np.random.seed(seed)
    torch_seed_info = _set_torch_seed(seed)

    samples = list(load_locomo(dataset_config["path"], n_samples=dataset_config.get("n_samples")))
    loaded_graph_state = None
    if args.load_graph_state:
        state_path = Path(args.load_graph_state).resolve()
        loaded_graph_state = json.loads(state_path.read_text(encoding="utf-8"))
        if loaded_graph_state.get("schema_version") != 1:
            raise ValueError(f"Unsupported Zep graph state: {state_path}")
        if loaded_graph_state.get("status") != "complete":
            raise ValueError(f"Zep graph state is not complete: {state_path}")
        if loaded_graph_state.get("dataset_name") != "locomo":
            raise ValueError(f"Zep graph state dataset mismatch: {state_path}")
        requested_ids = {str(s.sample_id or s.qid) for s in samples}
        state_ids = {str(sid) for sid in loaded_graph_state.get("group_ids", [])}
        missing = sorted(requested_ids - state_ids)
        if missing:
            raise ValueError(f"Zep graph state does not cover samples: {missing}")
        if loaded_graph_state.get("neo4j_uri") and not args.neo4j_uri:
            method_config["neo4j_uri"] = loaded_graph_state["neo4j_uri"]
        if loaded_graph_state.get("neo4j_database"):
            method_config["neo4j_database"] = loaded_graph_state["neo4j_database"]
    if include_categories is not None and not args.graph_only:
        samples = [s for s in samples if any(str(qa.get("category")) in include_categories for qa in s.qa_items)]
    print(f"Loaded {len(samples)} samples")

    import asyncio
    method_name = str(method_config.get("method_name", "zep"))
    if method_name not in {"zep", "zep_fact_only", "zep_no_entity_summary"}:
        raise ValueError(
            f"Unknown conversational method_name {method_name!r}; expected "
            "'zep', 'zep_fact_only', or 'zep_no_entity_summary'"
        )
    if method_name == "zep_fact_only":
        from ragbench.methods.memory.zep_fact_only import async_run_fact_only as run_zep
    elif method_name == "zep_no_entity_summary":
        from ragbench.methods.memory.zep_fact_only import (
            async_run_no_entity_summary as run_zep,
        )
    else:
        from ragbench.methods.memory._run_zep_async import async_run as run_zep

    # Keep ingesting each complete conversation once, but apply the category
    # filter inside the QA loop so excluded categories are never answered.
    if args.graph_only:
        # An empty set makes _select_qa_items return no QA rows, while keeping
        # every loaded conversation available for graph ingestion.
        include_categories = set()

    metrics = asyncio.run(
        run_zep(
            samples,
            method_config,
            output_dir,
            run_id,
            include_categories=include_categories,
            load_existing_graph=loaded_graph_state is not None,
        )
    )

    _write_resolved_config(output_dir, run_id,
        experiment=experiment,
        run_config={"config_path": str(Path(args.config).resolve()), "output_dir": str(output_dir), "seed": seed, "torch_seed": torch_seed_info, "include_categories": sorted(include_categories) if include_categories else None, "graph_only": args.graph_only, "invocation": _invocation(), "git": {"root": _git_info(ROOT), "graphiti": _git_info(ROOT / "third_party" / "graphiti")}},
        method_config=method_config, dataset_config=dataset_config, llm_config=llm_config,
    )
    print(metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
