from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from ragbench.core.types import Document, Query, Sample
from ragbench.llm.base import LLMResponse
from ragbench.methods.memory.mem0_g_document_qa import (
    Mem0GDocumentQAConfig,
    Mem0GDocumentQAMethod,
)


class _AnswerLLM:
    def complete(self, *_args, **_kwargs):
        return LLMResponse(text="answer")


class _Graph:
    def __init__(self):
        self.calls = []

    def search(self, query, filters, top_k):
        self.calls.append((query, filters, top_k))
        return [{"source": "alice", "relationship": "works_at", "destination": "acme"}]


class _Runtime:
    def __init__(self, with_graph: bool):
        self.graph = _Graph() if with_graph else None
        self.add_calls = []

    def add(self, **kwargs):
        self.add_calls.append(kwargs)
        return {
            "results": [{
                "id": "memory-1",
                "memory": "Alice works at Acme.",
                "metadata": {"source_id": "doc-1", "title": "Doc 1"},
            }],
            "relations": {"added_entities": ["alice"]},
        }

    def search(self, **_kwargs):
        return {
            "results": [{
                "id": "memory-1",
                "memory": "Alice works at Acme.",
                "metadata": {"source_id": "doc-1", "title": "Doc 1"},
                "score": 0.9,
            }]
        }


def _config(tmp_path: Path, mode: str) -> Mem0GDocumentQAConfig:
    return Mem0GDocumentQAConfig(
        memory_dir=str(tmp_path),
        graph_provider="neo4j",
        neo4j_url="bolt://localhost:7688",
        neo4j_database="mem0g-test",
        graph_state_mode=mode,
        loaded_graph_state={"status": "complete"} if mode == "load" else None,
    )


def _sample() -> Sample:
    return Sample(
        qid="q1",
        sample_id="dataset::corpus",
        question="Where does Alice work?",
        answers=["Acme"],
        context_docs=[Document(doc_id="doc-1", text="Alice works at Acme.", title="Doc 1")],
    )


def test_build_mode_uses_graph_runtime_for_ingest(tmp_path):
    method = Mem0GDocumentQAMethod(_config(tmp_path, "build"), _AnswerLLM())
    created = []
    runtime = _Runtime(with_graph=True)
    method._create_memory_runtime = lambda config, *, enable_graph=True: (  # type: ignore[method-assign]
        created.append(enable_graph) or runtime
    )

    method.prepare_sample(_sample())

    assert created == [True]
    assert len(runtime.add_calls) == 1
    assert method._last_prepare_stats["graph_ingest_skipped"] is False


def test_load_mode_ingests_vectors_but_searches_loaded_graph(tmp_path):
    method = Mem0GDocumentQAMethod(_config(tmp_path, "load"), _AnswerLLM())
    created = []
    vector_runtime = _Runtime(with_graph=False)
    graph_runtime = _Runtime(with_graph=True)

    def ensure_graph_runtime():
        method.graph_memory = graph_runtime

    method._ensure_graph_runtime = ensure_graph_runtime  # type: ignore[method-assign]
    method._create_memory_runtime = lambda config, *, enable_graph=True: (  # type: ignore[method-assign]
        created.append(enable_graph) or vector_runtime
    )

    method.prepare_sample(_sample())
    answer, trace = method.answer(Query(qid="q1", question="Where does Alice work?"))

    assert created == [False]
    assert len(vector_runtime.add_calls) == 1
    assert len(graph_runtime.graph.calls) == 1
    assert trace.extra["graph_reused"] is True
    assert trace.extra["graph_ingest_skipped"] is True
    assert trace.extra["n_graph_relations"] == 1
    assert answer.text == "answer"


def test_prepare_usage_metadata_separates_vector_and_graph_llms(tmp_path):
    method = Mem0GDocumentQAMethod(_config(tmp_path, "build"), _AnswerLLM())
    method._memory_llm_usage_tracker = SimpleNamespace(
        snapshot=lambda: {
            "call_count": 2,
            "successful_call_count": 2,
            "failed_call_count": 0,
            "usage_call_count": 2,
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "latency_ms": 12.5,
        }
    )
    method._graph_llm_usage_tracker = SimpleNamespace(
        snapshot=lambda: {
            "call_count": 3,
            "successful_call_count": 2,
            "failed_call_count": 1,
            "usage_call_count": 2,
            "prompt_tokens": 150,
            "completion_tokens": 30,
            "latency_ms": 25.0,
        }
    )

    stats = method._prepare_usage_metadata()

    assert stats["prepare_llm_call_count"] == 5
    assert stats["prepare_llm_prompt_tokens"] == 250
    assert stats["prepare_llm_completion_tokens"] == 50
    assert stats["prepare_llm_total_tokens"] == 300
    assert stats["prepare_llm_latency_ms"] == 37.5
    assert stats["prepare_vector_llm_total_tokens"] == 120
    assert stats["prepare_graph_llm_total_tokens"] == 180
    assert stats["prepare_graph_llm_failed_call_count"] == 1


def test_load_mode_excludes_graph_ingest_but_counts_graph_query_delta(tmp_path):
    method = Mem0GDocumentQAMethod(_config(tmp_path, "load"), _AnswerLLM())
    state = {
        "call_count": 4,
        "successful_call_count": 4,
        "failed_call_count": 0,
        "usage_call_count": 4,
        "prompt_tokens": 400,
        "completion_tokens": 40,
        "latency_ms": 20.0,
    }
    method._memory_llm_usage_tracker = SimpleNamespace(snapshot=lambda: state.copy())
    method._graph_llm_usage_tracker = SimpleNamespace(snapshot=lambda: state.copy())

    prepare = method._prepare_usage_metadata()
    assert prepare["prepare_llm_total_tokens"] == 440
    assert prepare["prepare_graph_llm_total_tokens"] == 0

    state.update(
        call_count=5,
        successful_call_count=5,
        prompt_tokens=475,
        completion_tokens=48,
        latency_ms=24.0,
    )
    query = method._query_usage_metadata()
    assert query["query_llm_prompt_tokens"] == 75
    assert query["query_llm_completion_tokens"] == 8
    assert query["graph_query_llm_total_tokens"] == 83


def test_graph_search_timer_covers_embedded_memory_search(tmp_path):
    method = Mem0GDocumentQAMethod(_config(tmp_path, "build"), _AnswerLLM())
    runtime = _Runtime(with_graph=True)

    method._install_graph_search_timer(runtime)
    method._reset_graph_search_timer()
    runtime.graph.search("where", {"user_id": "sample::documents"}, 5)

    assert method._graph_search_latency_ms > 0.0
