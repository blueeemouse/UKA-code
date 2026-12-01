from __future__ import annotations

from types import SimpleNamespace

from ragbench.methods.memory.amem_temporal import (
    AMemTemporalConfig,
    AMemTemporalMethod,
    AMemNoLinkTemporalConfig,
    AMemNoLinkTemporalDocumentQAConfig,
    AMemNoLinkTemporalDocumentQAMethod,
    AMemNoLinkTemporalMethod,
    TemporalAnnotation,
    parse_temporal_response,
    _parse_reference_time,
)
from ragbench.methods.memory.document_qa import (
    DOCUMENT_QA_ANSWER_PROMPT,
    DOCUMENT_QA_SYSTEM_PROMPT,
)


class _Retriever:
    def __init__(self) -> None:
        self.requests: list[tuple[str, int]] = []

    def search(self, question: str, k: int):
        self.requests.append((question, k))
        return list(range(k))


def _memory(index: int, timestamp: str = "1:56 pm on 8 May, 2023"):
    return SimpleNamespace(
        id=f"note-{index}",
        content=f"content-{index}",
        context=f"context-{index}",
        keywords=[],
        tags=[],
        timestamp=timestamp,
        links=[0],
    )


def _method(**overrides) -> AMemNoLinkTemporalMethod:
    values = {
        "memory_dir": "unused",
        "top_k": 1,
        "direct_candidate_limit": 3,
        **overrides,
    }
    return AMemNoLinkTemporalMethod(
        AMemNoLinkTemporalConfig(**values),
        answer_llm=SimpleNamespace(),
    )


def _baseline_temporal_method(**overrides) -> AMemTemporalMethod:
    values = {
        "memory_dir": "unused",
        "top_k": 1,
        **overrides,
    }
    return AMemTemporalMethod(
        AMemTemporalConfig(**values),
        answer_llm=SimpleNamespace(),
    )


def test_temporal_parser_normalizes_dates_and_resolves_nulls():
    annotation = parse_temporal_response(
        '{"valid_at":"2024-01-02", "invalid_at":null}',
        reference_time="2024-05-08T13:56:00Z",
    )

    assert annotation == TemporalAnnotation(
        valid_at="2024-01-02T00:00:00Z",
        invalid_at=None,
        reference_time="2024-05-08T13:56:00Z",
        status="ok",
    )

    no_temporal = parse_temporal_response(
        '{"valid_at":null,"invalid_at":null}',
        reference_time="2024-05-08T13:56:00Z",
    )
    assert no_temporal.status == "no_temporal"
    assert not no_temporal.has_temporal_info


def test_temporal_parser_rejects_malformed_or_reversed_intervals():
    malformed = parse_temporal_response("not json", reference_time=None)
    assert malformed.status == "invalid_output"

    reversed_interval = parse_temporal_response(
        '{"valid_at":"2024-02-01T00:00:00Z", "invalid_at":"2024-01-01T00:00:00Z"}',
        reference_time=None,
    )
    assert reversed_interval.status == "invalid_output"


def test_reference_time_accepts_a_mem_compact_timestamp():
    assert _parse_reference_time("202610020845") == "2026-10-02T08:45:00Z"


def test_no_link_temporal_preserves_direct_dense_read_and_adds_metadata():
    method = _method()
    retriever = _Retriever()
    memories = {f"note-{index}": _memory(index) for index in range(3)}
    method.memory_system = SimpleNamespace(retriever=retriever, memories=memories)
    method._note_source_map = {f"note-{index}": [f"source-{index}"] for index in range(3)}
    method._temporal_annotations = {
        "note-0": TemporalAnnotation(
            valid_at="2023-05-07T00:00:00Z",
            reference_time="2023-05-08T13:56:00Z",
            status="ok",
        )
    }

    roots, context_memories, docs, _, _, _ = method._retrieve_context("question")

    assert retriever.requests == [("question", 3)]
    assert len(roots) == 3
    assert len(context_memories) == 3
    assert method._last_read_stats["n_link_expanded"] == 0
    assert method._last_read_stats["read_mode"] == "direct_dense_fill_no_link"
    assert docs[0].metadata["temporal_status"] == "ok"
    assert docs[0].metadata["valid_at"] == "2023-05-07T00:00:00Z"
    assert "valid_at: 2023-05-07T00:00:00Z" in docs[0].text
    assert docs[1].metadata.get("temporal_status") is None


def test_baseline_temporal_preserves_link_expansion_and_adds_metadata():
    method = _baseline_temporal_method()
    retriever = _Retriever()
    memories = {f"note-{index}": _memory(index) for index in range(3)}
    memories["note-0"].links = ["note-1"]
    method.memory_system = SimpleNamespace(retriever=retriever, memories=memories)
    method._temporal_annotations = {
        "note-0": TemporalAnnotation(
            valid_at="2023-05-07T00:00:00Z",
            reference_time="2023-05-08T13:56:00Z",
            status="ok",
        )
    }

    roots, context_memories, docs, _, _, _ = method._retrieve_context("question")

    assert retriever.requests == [("question", 1)]
    assert [memory.id for memory in roots] == ["note-0"]
    assert [memory.id for memory in context_memories] == ["note-0", "note-1"]
    assert len(docs) == 2
    assert docs[0].metadata["valid_at"] == "2023-05-07T00:00:00Z"
    assert "valid_at: 2023-05-07T00:00:00Z" in docs[0].text
    assert method.config.expand_linked_neighbors is True


def test_temporal_extraction_failure_retries_then_degrades_without_blocking(monkeypatch):
    class _Controller:
        def __init__(self):
            self.responses = ["not json", '{"valid_at":null,"invalid_at":null}']
            self.prompt_tokens = 0
            self.completion_tokens = 0

        def get_completion(self, prompt, response_format=None, temperature=0.0):
            self.prompt_tokens += 10
            self.completion_tokens += 3
            return self.responses.pop(0)

    method = _method()
    controller = _Controller()

    def fake_prepare(_self, _sample):
        _self.memory_system = SimpleNamespace(
            memories={"note-0": _memory(0)},
            llm_controller=SimpleNamespace(llm=controller),
        )
        _self._last_prepare_stats = {}

    from ragbench.methods.memory.amem_no_link_read import AMemNoLinkReadMethod

    monkeypatch.setattr(AMemNoLinkReadMethod, "prepare_sample", fake_prepare)
    method.prepare_sample(SimpleNamespace())

    annotation = method._temporal_annotations["note-0"]
    assert annotation.status == "no_temporal"
    assert method._last_prepare_stats["temporal_extraction_call_count"] == 2
    assert method._last_prepare_stats["temporal_extraction_retry_count"] == 1
    assert method._last_prepare_stats["temporal_extraction_failed_count"] == 0
    assert method._last_prepare_stats["temporal_extraction_no_temporal_count"] == 1


def test_temporal_annotations_use_a_separate_snapshot_sidecar(tmp_path, monkeypatch):
    class _Controller:
        prompt_tokens = 0
        completion_tokens = 0

        def get_completion(self, prompt, response_format=None, temperature=0.0):
            return '{"valid_at":"2023-05-01T00:00:00Z","invalid_at":null}'

    def fake_prepare(_self, _sample):
        _self.memory_system = SimpleNamespace(
            memories={"note-0": _memory(0)},
            llm_controller=SimpleNamespace(llm=_Controller()),
        )
        _self._last_prepare_stats = {}

    from ragbench.methods.memory.amem_no_link_read import AMemNoLinkReadMethod

    monkeypatch.setattr(AMemNoLinkReadMethod, "prepare_sample", fake_prepare)
    sample = SimpleNamespace(qid="sample", sample_id="sample", context_docs=[], conversation_turns=[])
    save = _method(
        memory_snapshot_mode="save",
        memory_snapshot_dir=str(tmp_path),
    )
    save.prepare_sample(sample)
    assert save._last_prepare_stats["temporal_snapshot_mode"] == "save"

    load = _method(
        memory_snapshot_mode="load",
        memory_snapshot_dir=str(tmp_path),
    )
    load.prepare_sample(sample)
    assert load._last_prepare_stats["temporal_snapshot_mode"] == "load"
    assert load._temporal_annotations["note-0"].valid_at == "2023-05-01T00:00:00Z"


def test_document_qa_variant_keeps_baseline_answer_prompt():
    config = AMemNoLinkTemporalDocumentQAConfig(
        memory_dir="unused",
        top_k=5,
        direct_candidate_limit=8,
    )

    assert config.answer_system_prompt == DOCUMENT_QA_SYSTEM_PROMPT
    assert config.prompt_template == DOCUMENT_QA_ANSWER_PROMPT
    assert config.method_name == "amem_no_link_temporal_docqa"
    assert AMemNoLinkTemporalDocumentQAMethod.name == "amem_no_link_temporal_docqa"
