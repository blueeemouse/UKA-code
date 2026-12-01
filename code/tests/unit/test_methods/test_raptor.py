from __future__ import annotations

from pathlib import Path

import numpy as np

from ragbench.core.types import Document, Query, Sample
from ragbench.llm.base import LLMClient, LLMResponse
from ragbench.methods.structure.raptor import (
    RAPTOR,
    RAPTORConfig,
    RAPTORSourceRead,
    RAPTORSourceReadConfig,
)


ROOT = Path(__file__).resolve().parents[3]


class FakeEmbedding:
    def encode(self, texts: list[str]) -> np.ndarray:
        rows = []
        for text in texts:
            value = float(sum(ord(char) for char in text) % 97)
            rows.append([value + 1.0, value + 2.0, value + 3.0, value + 4.0])
        return np.asarray(rows, dtype=np.float32)


class FakeLLM(LLMClient):
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def complete(self, prompt: str, *, system: str | None = None, max_tokens: int = 256,
                 temperature: float = 0.0, stop: list[str] | None = None) -> LLMResponse:
        self.calls.append({"prompt": prompt, "system": system, "max_tokens": max_tokens})
        return LLMResponse(
            text="fake answer",
            prompt_tokens=7,
            completion_tokens=2,
        )


def _sample() -> Sample:
    return Sample(
        qid="conversation-1",
        sample_id="conversation-1",
        question="",
        answers=[],
        context_docs=[
            Document("turn-1", "Alice visited the museum and bought a blue notebook.", title="session_1"),
            Document("turn-2", "Bob later called Alice about the blue notebook.", title="session_1"),
            Document("turn-3", "They planned to meet again at the museum next week.", title="session_2"),
        ],
    )


def test_raptor_builds_once_and_answers_multiple_queries(tmp_path: Path) -> None:
    llm = FakeLLM()
    method = RAPTOR(
        embedding_model=FakeEmbedding(),
        answer_llm=llm,
        config=RAPTORConfig(
            source_path=str(ROOT / "vendor" / "raptor"),
            numba_cache_dir=str(tmp_path / "numba-cache"),
            tree_cache_dir=str(tmp_path / "tree-cache"),
            top_k=0,
            tree_max_tokens=150,
            tree_num_layers=1,
        ),
    )

    method.prepare_sample(_sample())
    prepare = method.get_prepare_metadata()
    first_answer, first_trace = method.answer(Query("q1", "Who bought the notebook?"))
    second_answer, second_trace = method.answer(Query("q2", "Where did they plan to meet?"))

    assert first_answer.text == "fake answer"
    assert second_answer.text == "fake answer"
    assert len(llm.calls) == 2
    assert first_trace.extra["tree_node_count"] == 1
    assert first_trace.extra["effective_query_top_k"] == first_trace.extra["tree_node_count"]
    assert first_trace.extra["context_doc_count"] == 3
    assert first_trace.extra["tree_build_latency_ms"] >= 0
    assert first_trace.token_usage == {"prompt_tokens": 7, "completion_tokens": 2}
    assert second_trace.extra["query_qid"] == "q2"
    assert prepare["prepare_token_usage_available"] is True
    assert prepare["prepare_token_usage_source"] == "raptor_llm_response_usage"
    assert prepare["prepare_llm_prompt_tokens"] == method._tree_usage[0]
    assert prepare["prepare_llm_completion_tokens"] == method._tree_usage[1]
    assert prepare["prepare_llm_total_tokens"] == sum(method._tree_usage)


def test_raptor_preselection_is_sample_level_and_skips_empty_locomo_question(tmp_path: Path) -> None:
    method = RAPTOR(
        embedding_model=FakeEmbedding(),
        answer_llm=FakeLLM(),
        config=RAPTORConfig(
            source_path=str(ROOT / "vendor" / "raptor"),
            numba_cache_dir=str(tmp_path / "numba-cache"),
            tree_cache_dir=str(tmp_path / "tree-cache"),
            preselect_top_docs=1,
        ),
    )

    method.prepare_sample(_sample())

    assert method._prepare_meta["preselection"]["reason"] == "sample_question_empty"
    assert method._prepare_meta["tree_doc_count"] == 3


def test_raptor_builds_summary_layer_with_mock_models(tmp_path: Path) -> None:
    llm = FakeLLM()
    sample = _sample()
    sample.context_docs = [
        Document(f"turn-{index}", f"Person {index} visited location {index} and saved fact {index}.", title="session_1")
        for index in range(12)
    ]
    method = RAPTOR(
        embedding_model=FakeEmbedding(),
        answer_llm=llm,
        config=RAPTORConfig(
            source_path=str(ROOT / "vendor" / "raptor"),
            numba_cache_dir=str(tmp_path / "numba-cache"),
            tiktoken_cache_dir=str(tmp_path / "tiktoken-cache"),
            tree_cache_dir=str(tmp_path / "tree-cache"),
            top_k=2,
            tree_max_tokens=12,
            tree_num_layers=2,
        ),
    )

    method.prepare_sample(sample)
    answer, trace = method.answer(Query("q1", "Which location was visited?"))

    assert answer.text == "fake answer"
    assert trace.extra["tree_node_count"] > len(sample.context_docs)
    assert trace.extra["tree_build_usage"]["prompt_tokens"] > 0
    assert len(llm.calls) > 1


def test_raptor_reuses_serialized_tree_cache(tmp_path: Path) -> None:
    config = RAPTORConfig(
        source_path=str(ROOT / "vendor" / "raptor"),
        numba_cache_dir=str(tmp_path / "numba-cache"),
        tree_cache_dir=str(tmp_path / "tree-cache"),
        tree_num_layers=1,
    )
    first_llm = FakeLLM()
    first = RAPTOR(FakeEmbedding(), first_llm, config=config)
    first.prepare_sample(_sample())
    first.answer(Query("q1", "Who bought the notebook?"))

    second_llm = FakeLLM()
    second = RAPTOR(FakeEmbedding(), second_llm, config=config)
    second.prepare_sample(_sample())
    second.answer(Query("q2", "Where did they meet?"))

    assert second._prepare_meta["tree_cache_hit"] is True
    assert second._prepare_meta["tree_original_build"]["time_s"] >= 0
    assert second._tree_usage == (0, 0)
    assert second.get_prepare_metadata()["prepare_llm_call_count"] == 0
    assert second.get_prepare_metadata()["prepare_llm_total_tokens"] == 0
    assert len(first_llm.calls) == 1
    assert len(second_llm.calls) == 1


def test_raptor_tree_cache_isolated_by_experiment_namespace(tmp_path: Path) -> None:
    common = {
        "source_path": str(ROOT / "vendor" / "raptor"),
        "numba_cache_dir": str(tmp_path / "numba-cache"),
        "tree_cache_dir": str(tmp_path / "tree-cache"),
    }
    local = RAPTOR(
        FakeEmbedding(), FakeLLM(),
        config=RAPTORConfig(**common, cache_namespace="locomo__qwen25-7b-instruct"),
    )
    bench = RAPTOR(
        FakeEmbedding(), FakeLLM(),
        config=RAPTORConfig(**common, cache_namespace="graphrag-bench__qwen25-7b-instruct"),
    )

    local_path = local._tree_cache_paths(_sample(), "same context", {"tree": 1})
    bench_path = bench._tree_cache_paths(_sample(), "same context", {"tree": 1})

    assert local_path is not None and bench_path is not None
    assert local_path[0].parent != bench_path[0].parent


def test_raptor_source_read_uses_only_hit_descendant_leaves_and_records_budget():
    class Tokenizer:
        def encode(self, text):
            return text.split()

        def decode(self, tokens):
            return " ".join(tokens)

    class Retriever:
        context_embedding_model = "EMB"
        tokenizer = Tokenizer()

        def __init__(self):
            self.embedding_calls = 0

        def create_embedding(self, question):
            self.embedding_calls += 1
            return [1.0, 0.0]

    class Node:
        def __init__(self, index, text, children=(), embedding=(1.0, 0.0)):
            self.index = index
            self.text = text
            self.children = set(children)
            self.embeddings = {"EMB": np.asarray(embedding, dtype=np.float32)}

    leaves = {
        1: Node(1, "source text", embedding=(1.0, 0.0)),
        2: Node(2, "other fact", embedding=(0.0, 1.0)),
        4: Node(4, "unrelated global leaf", embedding=(1.0, 0.0)),
    }
    tree = type("Tree", (), {"all_nodes": {**leaves, 3: Node(3, "summary", (1, 2))}})()
    method = object.__new__(RAPTORSourceRead)
    method.config = RAPTORSourceReadConfig(retrieval_max_tokens=5)
    retriever = Retriever()
    method._ra = type("RA", (), {"tree": tree, "retriever": retriever})()
    method._docs = [Document("source-1", "source text")]

    context, docs, audit = method._source_read_evidence(
        "question",
        [
            {"node_index": 3, "layer_number": 1},
            {"node_index": 1, "layer_number": 0},
        ],
    )

    assert [doc.doc_id for doc in docs] == ["raptor:leaf:1", "raptor:leaf:2"]
    assert "unrelated global leaf" not in context
    assert audit["source_read_hit_node_count"] == 2
    assert audit["source_read_selected_leaf_indices"] == [1, 2]
    assert audit["source_read_sent_leaf_count"] == 2
    assert audit["source_read_duplicate_removed_count"] == 1
    assert audit["source_read_token_budget"] == 5
    assert audit["source_read_hit_records"][0]["descendant_leaf_indices"] == [1, 2]
    assert audit["source_read_hit_records"][1]["dedup_skipped_indices"] == [1]
    assert retriever.embedding_calls == 1
    mapping = audit["source_read_source_mapping_audit"]
    assert mapping[0]["status"] == "heuristic_single_match"
    assert mapping[0]["ambiguous"] is False
    assert mapping[1]["status"] == "unmapped"
    assert mapping[1]["issue"] == "empty"
