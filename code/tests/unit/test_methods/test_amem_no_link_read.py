from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from ragbench.core.types import Document, Sample
from ragbench.methods.memory.amem_no_link_read import (
    AMemRawKeyConfig,
    AMemRawKeyMethod,
    AMemNoLinkReadConfig,
    AMemNoLinkReadMethod,
)
from ragbench.methods.memory.amem_document_qa import (
    AMemDocumentQAConfig,
    AMemDocumentQAMethod,
)


class _Retriever:
    def __init__(self) -> None:
        self.requests: list[tuple[str, int]] = []

    def search(self, question: str, k: int):
        self.requests.append((question, k))
        return list(range(k))


def _memory(index: int, links: list[int]):
    return SimpleNamespace(
        id=f"note-{index}",
        content=f"content-{index}",
        context=f"context-{index}",
        keywords=[f"keyword-{index}"],
        tags=[f"tag-{index}"],
        timestamp="",
        links=links,
    )


def test_i02_uses_direct_dense_capacity_and_never_reads_links():
    config = AMemNoLinkReadConfig(
        memory_dir="unused",
        top_k=2,
        max_linked_neighbors=3,
        direct_candidate_limit=8,
    )
    method = AMemNoLinkReadMethod(config, answer_llm=SimpleNamespace())
    retriever = _Retriever()
    memories = {f"note-{index}": _memory(index, [5]) for index in range(8)}
    method.memory_system = SimpleNamespace(retriever=retriever, memories=memories)
    method._note_source_map = {f"note-{index}": [f"source-{index}"] for index in range(8)}

    roots, context_memories, docs, _, _, _ = method._retrieve_context("question")

    # 2 roots plus at most 3 links per root is the baseline capacity of 8.
    assert retriever.requests == [("question", 8)]
    assert len(roots) == 8
    assert len(context_memories) == 8
    assert [doc.doc_id for doc in docs] == [f"note-{index}" for index in range(8)]
    expected_read_stats = {
        "read_mode": "direct_dense_fill_no_link",
        "root_top_k": 2,
        "direct_candidate_limit": 8,
        "n_direct_candidates": 8,
        "n_link_expanded": 0,
    }
    assert {key: method._last_read_stats[key] for key in expected_read_stats} == expected_read_stats
    assert method._last_read_stats["direct_note_ids"] == [f"note-{index}" for index in range(8)]
    assert method._last_read_stats["direct_source_id_groups"] == [
        [f"source-{index}"] for index in range(8)
    ]


def test_i02_rejects_link_expansion_and_too_small_direct_limit():
    with pytest.raises(ValueError, match="expand_linked_neighbors=false"):
        AMemNoLinkReadMethod(
            AMemNoLinkReadConfig(
                memory_dir="unused", expand_linked_neighbors=True, direct_candidate_limit=1
            ),
            answer_llm=SimpleNamespace(),
        )
    with pytest.raises(ValueError, match="benchmark-calibrated"):
        AMemNoLinkReadMethod(
            AMemNoLinkReadConfig(memory_dir="unused"),
            answer_llm=SimpleNamespace(),
        )
    with pytest.raises(ValueError, match="at least top_k"):
        AMemNoLinkReadMethod(
            AMemNoLinkReadConfig(memory_dir="unused", top_k=3, direct_candidate_limit=2),
            answer_llm=SimpleNamespace(),
        )


def test_i02_snapshot_round_trip_reuses_notes_and_existing_embeddings(tmp_path):
    sample = Sample(
        qid="sample-1",
        sample_id="sample-1",
        question="",
        answers=[],
        context_docs=[Document("doc-1", "source text")],
    )
    save = AMemNoLinkReadMethod(
        AMemNoLinkReadConfig(
            memory_dir="unused",
            direct_candidate_limit=10,
            memory_snapshot_mode="save",
            memory_snapshot_dir=str(tmp_path),
        ),
        answer_llm=SimpleNamespace(),
    )
    save.memory_system = SimpleNamespace(
        memories={"note-0": _memory(0, [])},
        retriever=SimpleNamespace(
            corpus=["content: content-0 context: context-0 keywords: keyword-0 tags: tag-0"],
            embeddings=np.asarray([[1.0, 2.0]], dtype=np.float32),
        ),
    )
    save._note_source_map = {"note-0": ["doc-1"]}
    save._save_memory_snapshot(sample)

    class FakeRetriever:
        def __init__(self, model_name):
            self.model_name = model_name

    class FakeNote:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    load = AMemNoLinkReadMethod(
        AMemNoLinkReadConfig(
            memory_dir="unused",
            direct_candidate_limit=10,
            memory_snapshot_mode="load",
            memory_snapshot_dir=str(tmp_path),
        ),
        answer_llm=SimpleNamespace(),
    )
    load._import_memory_layer = lambda: SimpleNamespace(  # type: ignore[method-assign]
        SimpleEmbeddingRetriever=FakeRetriever,
        MemoryNote=FakeNote,
    )

    load.prepare_sample(sample)

    assert load._memory_count() == 1
    assert load._note_source_map == {"note-0": ["doc-1"]}
    assert load.memory_system.retriever.corpus == save.memory_system.retriever.corpus
    np.testing.assert_array_equal(load.memory_system.retriever.embeddings, [[1.0, 2.0]])
    assert load._last_prepare_stats["memory_snapshot_mode"] == "load"


def test_normal_docqa_baseline_class_loads_existing_snapshot(tmp_path):
    """Snapshot reuse belongs to the normal DocQA class, not a variant class."""
    sample = Sample(
        qid="docqa-sample",
        sample_id="docqa-sample",
        question="question",
        answers=[],
        context_docs=[Document("doc-1", "source text")],
    )
    save = AMemDocumentQAMethod(
        AMemDocumentQAConfig(
            memory_dir="unused",
            memory_snapshot_mode="save",
            memory_snapshot_dir=str(tmp_path),
        ),
        answer_llm=SimpleNamespace(),
    )
    save.memory_system = SimpleNamespace(
        memories={"note-0": _memory(0, [])},
        retriever=SimpleNamespace(
            corpus=["content: content-0 context: context-0 keywords: keyword-0 tags: tag-0"],
            embeddings=np.asarray([[1.0, 2.0]], dtype=np.float32),
        ),
    )
    save._note_source_map = {"note-0": ["doc-1"]}
    save._last_prepare_stats = {}
    save._save_memory_snapshot(sample)

    class FakeRetriever:
        def __init__(self, model_name):
            self.model_name = model_name

    class FakeNote:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    load = AMemDocumentQAMethod(
        AMemDocumentQAConfig(
            memory_dir="unused",
            memory_snapshot_mode="load",
            memory_snapshot_dir=str(tmp_path),
        ),
        answer_llm=SimpleNamespace(),
    )
    load._import_memory_layer = lambda: SimpleNamespace(  # type: ignore[method-assign]
        SimpleEmbeddingRetriever=FakeRetriever,
        MemoryNote=FakeNote,
    )

    load.prepare_sample(sample)

    assert type(load) is AMemDocumentQAMethod
    assert load._memory_count() == 1
    assert load._note_source_map == {"note-0": ["doc-1"]}
    np.testing.assert_array_equal(load.memory_system.retriever.embeddings, [[1.0, 2.0]])
    assert load._last_prepare_stats["memory_snapshot_mode"] == "load"
    assert load._last_prepare_stats["memory_add_count"] == 0


def test_i01_rebuilds_only_the_retrieval_keys_from_note_content(tmp_path):
    sample = Sample(
        qid="sample-raw",
        sample_id="sample-raw",
        question="",
        answers=[],
        context_docs=[Document("doc-raw", "source text")],
    )
    save = AMemRawKeyMethod(
        AMemRawKeyConfig(
            memory_dir="unused",
            memory_snapshot_mode="save",
            memory_snapshot_dir=str(tmp_path),
        ),
        answer_llm=SimpleNamespace(),
    )
    save.memory_system = SimpleNamespace(
        memories={"note-0": _memory(0, ["note-0"])},
        retriever=SimpleNamespace(
            corpus=["semantic key"],
            embeddings=np.asarray([[1.0, 2.0]], dtype=np.float32),
        ),
    )
    save._note_source_map = {"note-0": ["doc-raw"]}
    save._save_memory_snapshot(sample)

    class FakeModel:
        def encode(self, documents):
            return np.asarray([[len(document), 0.0] for document in documents], dtype=np.float32)

    class FakeRetriever:
        def __init__(self, model_name):
            self.model = FakeModel()

    class FakeNote:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    load = AMemRawKeyMethod(
        AMemRawKeyConfig(
            memory_dir="unused",
            memory_snapshot_mode="load",
            memory_snapshot_dir=str(tmp_path),
        ),
        answer_llm=SimpleNamespace(),
    )
    load._import_memory_layer = lambda: SimpleNamespace(  # type: ignore[method-assign]
        SimpleEmbeddingRetriever=FakeRetriever,
        MemoryNote=FakeNote,
    )

    load.prepare_sample(sample)

    assert load.config.expand_linked_neighbors is True
    assert load.memory_system.retriever.corpus == ["content-0"]
    assert load.memory_system.memories["note-0"].context == "context-0"
    assert load.memory_system.memories["note-0"].keywords == ["keyword-0"]
    assert load.memory_system.memories["note-0"].tags == ["tag-0"]
    assert load.memory_system.memories["note-0"].links == ["note-0"]
    assert load._last_prepare_stats["retrieval_key_mode"] == "raw_content"
    assert load._last_prepare_stats["retrieval_key_field"] == "note.content"
