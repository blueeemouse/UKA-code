from __future__ import annotations

from types import MethodType

from ragbench.methods.memory.memoryos import (
    MemoryOSConfig,
    _MemoryOSRuntime,
    _PageRecord,
)


def _runtime(policy: str) -> _MemoryOSRuntime:
    runtime = _MemoryOSRuntime.__new__(_MemoryOSRuntime)
    runtime.config = MemoryOSConfig(
        retention_policy=policy,
        mid_term_capacity=2,
        topic_similarity_threshold=0.6,
    )
    runtime.next_session_index = 1
    runtime.next_write_sequence = 1
    runtime.sessions = {}
    runtime.access_frequency = {}
    runtime.eviction_events = []

    embeddings = {
        "A": [1.0, 0.0, 0.0, 0.0],
        "B": [0.0, 1.0, 0.0, 0.0],
        "C": [0.0, 0.0, 1.0, 0.0],
        "D": [0.0, 0.0, 0.0, 1.0],
    }
    runtime._embed = MethodType(lambda self, text: embeddings[text], runtime)
    runtime._extract_keywords = MethodType(lambda self, text: [], runtime)
    runtime._timestamp_now = MethodType(lambda self: "2024-01-01 00:00:00", runtime)
    return runtime


def _page(label: str, source_id: str) -> _PageRecord:
    return _PageRecord(
        page_id=f"page-{source_id}",
        user_input=label,
        agent_response="",
        timestamp="2024-01-01 00:00:00",
        page_embedding=[1.0, 0.0, 0.0],
        page_keywords=[],
        source_ids=[source_id],
    )


def _victim(policy: str) -> str:
    runtime = _runtime(policy)
    runtime._insert_pages("A", [], [_page("A", "source-a-1")])
    runtime._insert_pages("B", [], [_page("B", "source-b")])
    # Rewrite the older A session after B exists. This is the non-degeneracy
    # event that can separate cold-ingest LFU from write-recency retention.
    runtime._insert_pages("A", [], [_page("A", "source-a-2")])
    runtime._insert_pages("C", [], [_page("C", "source-c")])
    return runtime.eviction_events[-1]["victim_session_id"]


def _cold_ingest_victims(policy: str) -> list[str]:
    runtime = _runtime(policy)
    for label in ("A", "B", "C", "D"):
        runtime._insert_pages(label, [], [_page(label, f"source-{label.lower()}")])
    return [event["victim_session_id"] for event in runtime.eviction_events]


def test_i10_matches_cold_ingest_lfu_without_an_older_session_rewrite():
    assert _cold_ingest_victims("lfu") == ["session_000001", "session_000002"]
    assert _cold_ingest_victims("recency") == ["session_000001", "session_000002"]


def test_i10_recency_can_diverge_from_cold_ingest_lfu_after_an_older_rewrite():
    assert _victim("lfu") == "session_000001"
    assert _victim("recency") == "session_000002"
