from __future__ import annotations

import datetime as dt
import math
from types import SimpleNamespace

import numpy as np

from ragbench.core.types import Query
from ragbench.methods.memory.memorybank import MemoryBankMemoryMethod
from ragbench.methods.memory.memorybank_forgetting import (
    MemoryBankForgettingConfig,
    MemoryBankForgettingMemoryMethod,
)


class _FakeEmbedder:
    def encode(self, texts, show_progress_bar=False):
        del show_progress_bar
        return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32)


class _FakeAnswerLLM:
    def complete(self, *args, **kwargs):
        del args, kwargs
        return SimpleNamespace(text="answer", prompt_tokens=1, completion_tokens=1)


def _method(*, enabled: bool, doc_dates: list[dt.date], latest: dt.date):
    method = MemoryBankForgettingMemoryMethod.__new__(MemoryBankForgettingMemoryMethod)
    method.config = MemoryBankForgettingConfig(
        top_k=1,
        enable_forgetting=enabled,
        initial_forget_ratio=0.0,
        lifetime_forget_ratio=1.0,
        max_forget_ratio_per_query=0.5,
        min_active_docs=1,
    )
    method.answer_llm = _FakeAnswerLLM()
    method._embedder = _FakeEmbedder()
    method._current_sample_id = "sample"
    method._memory_docs = [f"doc-{index}" for index in range(len(doc_dates))]
    method._memory_doc_source_ids = [[] for _ in doc_dates]
    method._doc_embeddings = np.asarray(
        [[1.0, 0.0] for _ in doc_dates], dtype=np.float32
    )
    method._last_prepare_stats = {}
    method._memory_doc_session_dates = doc_dates
    method._memory_doc_last_recall_dates = list(doc_dates)
    method._memory_doc_logical_last_recall_days = [0.0 for _ in doc_dates]
    method._logical_time_days = 0.0
    method._memory_doc_strengths = [1.0 for _ in doc_dates]
    method._latest_session_date = latest
    method._initial_doc_count = len(doc_dates)
    method._initial_deleted_count = 0
    method._lifetime_deleted_count = 0
    method._deletion_events = []
    method._query_index = 0
    return method


def test_ebbinghaus_curve_uses_parenthesized_strength_denominator():
    assert MemoryBankMemoryMethod._forgetting_retrievability(5, 1) == math.exp(-1)
    assert MemoryBankMemoryMethod._forgetting_retrievability(5, 5) == math.exp(-0.2)


def test_forgetting_reinforces_recalled_memory(monkeypatch):
    import ragbench.methods.memory.memorybank as memorybank_module

    latest = dt.date(2024, 1, 11)
    method = _method(
        enabled=True,
        doc_dates=[dt.date(2024, 1, 1), latest],
        latest=latest,
    )
    monkeypatch.setattr(memorybank_module.random, "random", lambda: 0.0)

    _, trace = method.answer(Query(qid="q", question="question"))

    assert trace.extra["n_forgotten_docs"] == 0
    assert [doc.text for doc in trace.retrieved_docs] == ["doc-0"]
    assert method._memory_doc_strengths == [2.0, 1.0]
    assert method._memory_doc_last_recall_dates == [dt.date(2024, 1, 1), latest]
    assert method._memory_doc_logical_last_recall_days == [0.0, 0.0]
    assert trace.extra["logical_time_days"] == 0.0


def test_forgetting_permanently_deletes_bounded_old_candidates(monkeypatch):
    import ragbench.methods.memory.memorybank as memorybank_module

    method = _method(
        enabled=True,
        doc_dates=[dt.date(2024, 1, 1), dt.date(2024, 1, 11)],
        latest=dt.date(2024, 1, 11),
    )
    method._logical_time_days = 1.0
    method._memory_doc_logical_last_recall_days = [0.0, 1.0]
    monkeypatch.setattr(memorybank_module.random, "random", lambda: 0.99)

    deleted = method._forget_with_budget(phase="query")

    assert deleted == 1
    assert method._memory_docs == ["doc-1"]
    assert method._lifetime_deleted_count == 1
    assert method._deletion_events[0]["phase"] == "query"


def test_prepare_history_age_is_separate_from_query_logical_age():
    method = _method(
        enabled=True,
        doc_dates=[dt.date(2024, 1, 1), dt.date(2024, 1, 11)],
        latest=dt.date(2024, 1, 11),
    )

    old_source_retention = method._source_retention(0, method._reference_date)
    recent_source_retention = method._source_retention(1, method._reference_date)
    assert old_source_retention < recent_source_retention

    method._memory_doc_logical_last_recall_days = [0.0, 0.0]
    method._logical_time_days = 0.0
    assert method._logical_retention(0, method._logical_time_days) == 1.0
    assert method._logical_retention(1, method._logical_time_days) == 1.0


def test_disabling_forgetting_preserves_memory_and_strength(monkeypatch):
    import ragbench.methods.memory.memorybank as memorybank_module

    latest = dt.date(2024, 1, 11)
    method = _method(
        enabled=False,
        doc_dates=[dt.date(2024, 1, 1)],
        latest=latest,
    )
    monkeypatch.setattr(memorybank_module.random, "random", lambda: 0.99)

    _, trace = method.answer(Query(qid="q", question="question"))

    assert trace.extra["n_forgotten_docs"] == 0
    assert [doc.text for doc in trace.retrieved_docs] == ["doc-0"]
    assert method._memory_doc_strengths == [1.0]
