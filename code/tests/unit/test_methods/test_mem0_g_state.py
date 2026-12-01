from __future__ import annotations

import json

import pytest

from ragbench.core.types import Sample
from ragbench.methods.memory.mem0_g import Mem0GConfig, Mem0GMemoryMethod
from ragbench.methods.memory.mem0_g_state import (
    build_graph_state,
    load_graph_state,
    summarize_graph_build_metadata,
    validate_graph_state_for_run,
    write_graph_state,
)


class _AnswerLLM:
    def complete(self, **_: object) -> dict[str, object]:
        return {"content": "answer"}


def _config(tmp_path):
    return Mem0GConfig(
        memory_dir=str(tmp_path),
        graph_provider="neo4j",
        neo4j_url="bolt://localhost:7688",
        neo4j_user="neo4j",
        neo4j_database="mem0g-test",
    )


def test_graph_state_round_trip_and_scope_validation(tmp_path) -> None:
    config = _config(tmp_path)
    stats = {"record_count": 1, "expected_sample_count": 1, "complete": True}
    state = build_graph_state(
        config=config,
        dataset_name="locomo",
        sample_ids=["sample-1"],
        status="complete",
        graph_stats=stats,
    )
    path = tmp_path / "graph_state.json"
    write_graph_state(path, state)

    loaded = load_graph_state(path)
    validate_graph_state_for_run(
        loaded,
        config=config,
        dataset_name="locomo",
        sample_ids=["sample-1"],
    )

    broken = dict(state)
    broken["status"] = "partial"
    path.write_text(json.dumps(broken), encoding="utf-8")
    with pytest.raises(ValueError, match="not complete"):
        load_graph_state(path)
    loaded_partial = load_graph_state(path, allow_partial=True)
    assert loaded_partial["status"] == "partial"


def test_document_qa_graph_state_uses_document_namespace(tmp_path) -> None:
    config = _config(tmp_path)
    state = build_graph_state(
        config=config,
        dataset_name="nq_rear",
        sample_ids=["nq_rear::corpus"],
        status="complete",
        scope="document_qa",
        corpus_scope="shared",
    )

    assert state["user_ids"] == ["nq_rear::corpus::documents"]
    validate_graph_state_for_run(
        state,
        config=config,
        dataset_name="nq_rear",
        sample_ids=["nq_rear::corpus"],
        scope="document_qa",
        corpus_scope="shared",
    )


def test_graph_state_load_does_not_bind_to_runtime_llm(tmp_path) -> None:
    config = _config(tmp_path)
    state = build_graph_state(
        config=config,
        dataset_name="locomo",
        sample_ids=["sample-1"],
        status="complete",
        graph_stats={"complete": True},
    )
    # These fields were present in the first manifest format, but are
    # provenance only and must not be required for graph reuse.
    state.pop("graph_config_fingerprint")
    state.pop("graph_stats")
    path = tmp_path / "graph_state.json"
    write_graph_state(path, state)

    loaded = load_graph_state(path)
    changed_config = _config(tmp_path)
    changed_config.memory_llm_model = "a-different-llm"
    changed_config.memory_llm_base_url = "http://another-host/v1"
    changed_config.memory_embedding_model = "another-embedder"
    changed_config.batch_size = 64
    changed_config.temperature = 0.7
    validate_graph_state_for_run(
        loaded,
        config=changed_config,
        dataset_name="locomo",
        sample_ids=["sample-1"],
    )


def test_graph_state_summary_rejects_missing_or_failed_ingest(tmp_path) -> None:
    metadata_path = tmp_path / "metadata.jsonl"
    metadata_path.write_text(
        json.dumps(
            {
                "record_type": "ingest",
                "sample_id": "sample-1",
                "memory_add_failed_batches": 0,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    summary = summarize_graph_build_metadata(metadata_path, ["sample-1", "sample-2"])
    assert summary["complete"] is False
    assert summary["missing_sample_ids"] == ["sample-2"]


def test_graph_state_summary_tolerates_skipped_malformed_extractions(tmp_path) -> None:
    metadata_path = tmp_path / "metadata.jsonl"
    metadata_path.write_text(
        json.dumps(
            {
                "record_type": "ingest",
                "sample_id": "sample-1",
                "memory_add_failed_batches": 0,
                "invalid_relations_skipped": 229,
                "invalid_entity_items_skipped": 6,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    summary = summarize_graph_build_metadata(metadata_path, ["sample-1"])

    assert summary["complete"] is True
    assert summary["invalid_relations_skipped"] == 229
    assert summary["invalid_entity_items_skipped"] == 6


def test_load_mode_builds_vector_only_runtime(tmp_path) -> None:
    config = _config(tmp_path)
    config.graph_state_mode = "load"
    config.loaded_graph_state = {"status": "complete"}
    runtime_kinds: list[bool] = []

    class _Runtime:
        def add(self, **_: object) -> dict[str, object]:
            return {"results": [{"id": "memory-1"}]}

    method = Mem0GMemoryMethod(config, _AnswerLLM())
    method._close_memory_runtime = lambda: None  # type: ignore[method-assign]

    def _create_runtime(_, *, enable_graph: bool = True):
        runtime_kinds.append(enable_graph)
        return _Runtime()

    method._create_memory_runtime = _create_runtime  # type: ignore[method-assign]
    sample = Sample(
        qid="q",
        sample_id="sample-1",
        question="question",
        answers=["answer"],
        qa_items=[],
        conversation_turns=[
            {
                "turn_id": "t1",
                "speaker": "A",
                "timestamp": "2024-01-01",
                "content": "one",
                "session_id": "s",
            }
        ],
        metadata={"speaker_a": "A", "speaker_b": "B"},
    )

    method.prepare_sample(sample)

    assert runtime_kinds == [True, False]
    assert method._last_prepare_stats["graph_ingest_skipped"] is True
