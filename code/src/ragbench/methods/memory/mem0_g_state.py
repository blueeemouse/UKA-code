"""Lightweight graph-state manifests for the Neo4j-backed Mem0-G adapter.

The manifest is a locator and completion marker, not a dump of the graph itself.
Neo4j remains the source of truth for nodes and relations. Runtime model
configuration is recorded for provenance only; it must not prevent reusing a
graph built by a different LLM.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

GRAPH_STATE_SCHEMA_VERSION = 1


def safe_graph_state_id(value: str) -> str:
    """Return a filesystem-safe, bounded identifier for a sample."""
    original = str(value)
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", original)
    if not cleaned:
        return "sample"
    if cleaned != original or len(cleaned) > 180:
        digest = hashlib.sha256(original.encode("utf-8")).hexdigest()[:12]
        cleaned = f"{cleaned[:180]}-{digest}"
    return cleaned[:250]


def graph_state_user_ids(sample_ids: Iterable[str], *, scope: str = "conversation") -> list[str]:
    """Expand logical sample IDs into the namespaces used by a Mem0-G graph."""
    if scope == "conversation":
        suffixes = ("speaker_a", "speaker_b")
    elif scope in {"document_qa", "docqa"}:
        suffixes = ("documents",)
    else:
        raise ValueError(f"Unsupported Mem0-G graph state scope: {scope!r}")
    return [
        f"{sample_id}::{suffix}"
        for sample_id in sample_ids
        for suffix in suffixes
    ]


def graph_config_fingerprint(config: Any) -> str:
    """Fingerprint runtime settings for provenance (not load compatibility)."""
    payload = {
        "graph_provider": config.graph_provider,
        "neo4j_url": config.neo4j_url,
        "neo4j_user": config.neo4j_user,
        "neo4j_database": config.neo4j_database,
        "memory_llm_provider": config.memory_llm_provider,
        "memory_llm_model": config.memory_llm_model,
        "memory_llm_base_url": config.memory_llm_base_url,
        "memory_llm_max_tokens": config.memory_llm_max_tokens,
        "graph_llm_max_tokens": config.graph_llm_max_tokens,
        "memory_embedding_model": config.memory_embedding_model,
        "memory_embedding_dim": config.memory_embedding_dim,
        "batch_size": config.batch_size,
        "infer": config.infer,
        "temperature": config.temperature,
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_graph_state(
    *,
    config: Any,
    dataset_name: str,
    sample_ids: Iterable[str],
    status: str,
    run_id: str | None = None,
    graph_stats: dict[str, Any] | None = None,
    scope: str = "conversation",
    corpus_scope: str | None = None,
) -> dict[str, Any]:
    sample_ids = [str(sample_id) for sample_id in sample_ids]
    state = {
        "schema_version": GRAPH_STATE_SCHEMA_VERSION,
        "status": status,
        "backend": config.graph_provider,
        "dataset_name": dataset_name,
        "scope": scope,
        "run_id": run_id,
        "neo4j_url": config.neo4j_url,
        "neo4j_user": config.neo4j_user,
        "neo4j_database": config.neo4j_database,
        "sample_ids": sample_ids,
        "user_ids": graph_state_user_ids(sample_ids, scope=scope),
        "graph_config_fingerprint": graph_config_fingerprint(config),
        "graph_stats": graph_stats or {},
    }
    if corpus_scope is not None:
        state["corpus_scope"] = corpus_scope
    return state


def write_graph_state(path: str | Path, state: dict[str, Any]) -> None:
    """Write a manifest atomically enough for interrupted benchmark runs."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp")
    temporary.write_text(
        json.dumps(state, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(target)


def load_graph_state(path: str | Path, *, allow_partial: bool = False) -> dict[str, Any]:
    """Load and validate the small structural minimum required for graph reuse."""
    state_path = Path(path)
    if not state_path.exists():
        raise ValueError(f"Mem0-G graph state does not exist: {state_path}")
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read Mem0-G graph state: {state_path}: {error}") from error
    if not isinstance(state, dict):
        raise ValueError(f"Mem0-G graph state must be a JSON object: {state_path}")
    required = {
        "schema_version",
        "status",
        "backend",
        "dataset_name",
        "scope",
        "neo4j_url",
        "neo4j_database",
        "sample_ids",
        "user_ids",
    }
    missing = sorted(key for key in required if key not in state)
    if missing:
        raise ValueError(f"Mem0-G graph state is missing fields {missing}: {state_path}")
    if state["schema_version"] != GRAPH_STATE_SCHEMA_VERSION:
        raise ValueError(f"Unsupported Mem0-G graph state schema: {state_path}")
    accepted_statuses = {"complete"}
    if allow_partial:
        accepted_statuses.add("partial")
    if state["status"] not in accepted_statuses:
        raise ValueError(
            f"Mem0-G graph state is not complete (status={state['status']!r}): {state_path}"
        )
    if state["backend"] != "neo4j":
        raise ValueError(f"Mem0-G graph state backend is not neo4j: {state_path}")
    if not isinstance(state["scope"], str) or not state["scope"].strip():
        raise ValueError(f"Mem0-G graph state scope is invalid: {state_path}")
    if not isinstance(state["sample_ids"], list) or not state["sample_ids"]:
        raise ValueError(f"Mem0-G graph state has no sample_ids: {state_path}")
    if not isinstance(state["user_ids"], list) or not state["user_ids"]:
        raise ValueError(f"Mem0-G graph state has no user_ids: {state_path}")
    if "graph_stats" in state and not isinstance(state["graph_stats"], dict):
        raise ValueError(f"Mem0-G graph state graph_stats must be an object: {state_path}")
    return state


def validate_graph_state_for_run(
    state: dict[str, Any],
    *,
    config: Any,
    dataset_name: str,
    sample_ids: Iterable[str],
    scope: str | None = None,
    corpus_scope: str | None = None,
) -> None:
    """Validate graph location, dataset identity, and requested-scope coverage.

    The current runtime's LLM, embedder, batching, and temperature are
    intentionally absent from this validation. They describe the caller, not
    the identity of the already persisted Neo4j graph.
    """
    if state.get("backend") != config.graph_provider:
        raise ValueError(
            f"Graph state backend {state.get('backend')!r} does not match "
            f"configured backend {config.graph_provider!r}"
        )
    if state.get("neo4j_url") != config.neo4j_url:
        raise ValueError(
            f"Graph state Neo4j URL {state.get('neo4j_url')!r} does not match "
            f"configured URL {config.neo4j_url!r}"
        )
    if state.get("neo4j_database") != config.neo4j_database:
        raise ValueError(
            f"Graph state Neo4j database {state.get('neo4j_database')!r} does not match "
            f"configured database {config.neo4j_database!r}"
        )
    if state.get("dataset_name") not in (None, dataset_name):
        raise ValueError(
            f"Graph state dataset {state.get('dataset_name')!r} does not match {dataset_name!r}"
        )
    if scope is not None and state.get("scope") != scope:
        raise ValueError(
            f"Graph state scope {state.get('scope')!r} does not match configured scope {scope!r}"
        )
    if corpus_scope is not None and state.get("corpus_scope") not in (None, corpus_scope):
        raise ValueError(
            f"Graph state corpus scope {state.get('corpus_scope')!r} does not match {corpus_scope!r}"
        )
    requested = {str(sample_id) for sample_id in sample_ids}
    available = {str(sample_id) for sample_id in state.get("sample_ids", [])}
    missing = sorted(requested - available)
    if missing:
        raise ValueError(f"Mem0-G graph state is missing {len(missing)} requested sample_ids: {missing[:5]}")
    try:
        expected_users = set(graph_state_user_ids(requested, scope=state.get("scope", "conversation")))
    except ValueError:
        # Unknown scopes can still be reused when the manifest explicitly lists
        # the namespaces. The sample-id coverage check above remains active.
        expected_users = set()
    available_users = {str(user_id) for user_id in state.get("user_ids", [])}
    missing_users = sorted(expected_users - available_users)
    if missing_users:
        raise ValueError(
            f"Mem0-G graph state is missing {len(missing_users)} requested user_ids: {missing_users[:5]}"
        )


def summarize_graph_build_metadata(
    metadata_path: str | Path, expected_sample_ids: Iterable[str]
) -> dict[str, Any]:
    """Summarize adapter ingest metadata before marking a graph state complete."""
    records: list[dict[str, Any]] = []
    path = Path(metadata_path)
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict) and record.get("record_type") == "ingest":
                records.append(record)

    expected = {str(sample_id) for sample_id in expected_sample_ids}
    observed = {str(record.get("sample_id")) for record in records}
    # These malformed extraction items are intentionally non-fatal: the
    # upstream adapter skips them and continues writing the remaining graph.
    # Only failures that can leave the runtime/graph incomplete block reuse.
    diagnostic_skip_keys = (
        "invalid_relations_skipped",
        "invalid_entity_items_skipped",
    )
    failure_keys = (
        "memory_add_failed_batches",
        "edge_write_failures",
        "graph_degraded_batches",
    )
    diagnostic_keys = ("entity_type_fallbacks",)
    failures = {
        key: sum(int(record.get(key, 0) or 0) for record in records)
        for key in failure_keys
    }
    prepare_errors = sum(1 for record in records if record.get("error"))
    missing = sorted(expected - observed)
    return {
        "record_count": len(records),
        "expected_sample_count": len(expected),
        "missing_sample_ids": missing,
        "prepare_errors": prepare_errors,
        **failures,
        **{
            key: sum(int(record.get(key, 0) or 0) for record in records)
            for key in diagnostic_skip_keys
        },
        **{
            key: sum(int(record.get(key, 0) or 0) for record in records)
            for key in diagnostic_keys
        },
        "complete": bool(records)
        and not missing
        and prepare_errors == 0
        and all(value == 0 for value in failures.values()),
    }
