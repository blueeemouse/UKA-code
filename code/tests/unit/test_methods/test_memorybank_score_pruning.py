from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from ragbench.core.types import Query
from ragbench.core.types import Sample
from ragbench.methods.memory.memorybank_score_pruning import (
    MemoryBankScorePruningConfig,
    MemoryBankScorePruningMemoryMethod,
    select_evidence_prefix,
)


class _FakeEmbedder:
    def encode(self, texts, show_progress_bar=False):
        del show_progress_bar
        if len(texts) == 1 and texts[0] == "question":
            return np.asarray([[1.0, 0.0]], dtype=np.float32)
        return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32)


class _FakeAnswerLLM:
    def complete(self, prompt, **kwargs):
        del kwargs
        return SimpleNamespace(text="answer", prompt_tokens=len(prompt), completion_tokens=1)


def _config(**overrides):
    values = {
        "top_k": 4,
        "raw_top_k": 4,
        "min_evidence_k": 1,
        "max_evidence_k": 4,
        "selection_method": "cumulative",
        "cumulative_mass": 0.85,
        "score_temperature": 0.05,
    }
    values.update(overrides)
    return MemoryBankScorePruningConfig(**values)


def test_cumulative_selector_prunes_a_concentrated_score_distribution():
    count, stats = select_evidence_prefix(
        np.asarray([0.95, 0.50, 0.20, -0.20], dtype=np.float32), _config()
    )

    assert count == 1
    assert stats["selected_cumulative_mass"] >= 0.85
    assert abs(sum(stats["normalized_score_weights"]) - 1.0) < 1e-9


def test_cumulative_selector_keeps_more_for_a_flat_distribution():
    count, stats = select_evidence_prefix(
        np.asarray([0.50, 0.50, 0.50, 0.50], dtype=np.float32), _config()
    )

    assert count == 4
    assert stats["normalized_entropy"] == 1.0


def test_selector_obeys_minimum_and_maximum_budget():
    count, _ = select_evidence_prefix(
        np.asarray([0.99, 0.1, 0.0], dtype=np.float32),
        _config(min_evidence_k=2, max_evidence_k=2),
    )
    assert count == 2


def test_method_only_sends_the_selected_prefix_to_the_answer_llm():
    method = MemoryBankScorePruningMemoryMethod.__new__(MemoryBankScorePruningMemoryMethod)
    method.config = _config(raw_top_k=3, max_evidence_k=3)
    method.answer_llm = _FakeAnswerLLM()
    method._embedder = _FakeEmbedder()
    method._current_sample_id = "sample"
    method._memory_docs = ["first", "second", "third"]
    method._memory_doc_source_ids = [["a"], ["b"], ["c"]]
    method._doc_embeddings = np.asarray(
        [[1.0, 0.0], [0.50, 0.8660254], [0.20, 0.9797959]], dtype=np.float32
    )
    method._last_prepare_stats = {}

    _, trace = method.answer(Query(qid="q", question="question"))

    assert trace.extra["n_raw_candidates"] == 3
    assert trace.extra["n_selected_memories"] == 1
    assert [doc.text for doc in trace.retrieved_docs] == ["first"]
    assert "first" in trace.prompt
    assert "second" not in trace.prompt


def test_memorybank_snapshot_round_trip(tmp_path):
    config = _config(memory_snapshot_mode="save", memory_snapshot_dir=str(tmp_path))
    sample = Sample(qid="sample", question="q", answers=[], conversation_turns=[])
    method = MemoryBankScorePruningMemoryMethod.__new__(MemoryBankScorePruningMemoryMethod)
    method.config = config
    method._current_sample_id = "sample"
    method._memory_docs = ["saved memory"]
    method._memory_doc_source_ids = [["turn-1"]]
    method._doc_embeddings = np.asarray([[1.0, 0.0]], dtype=np.float32)
    method._memory_doc_session_dates = [None]
    method._memory_doc_strengths = [1.0]
    method._latest_session_date = None
    method._last_prepare_stats = {}
    method._save_memorybank_snapshot(sample)

    loaded = MemoryBankScorePruningMemoryMethod.__new__(MemoryBankScorePruningMemoryMethod)
    loaded.config = _config(memory_snapshot_mode="load", memory_snapshot_dir=str(tmp_path))
    loaded._last_prepare_stats = {}
    loaded._load_memorybank_snapshot(sample)

    assert loaded._memory_docs == ["saved memory"]
    assert loaded._memory_doc_source_ids == [["turn-1"]]
    assert np.array_equal(loaded._doc_embeddings, method._doc_embeddings)
    assert loaded._last_prepare_stats["memory_snapshot_mode"] == "load"
