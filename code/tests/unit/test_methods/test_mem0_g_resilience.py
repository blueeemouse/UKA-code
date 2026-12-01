from __future__ import annotations

from ragbench.core.types import Query, Sample
from ragbench.methods.memory.mem0_g import Mem0GConfig, Mem0GMemoryMethod


class _AnswerLLM:
    def complete(self, **_: object) -> dict[str, object]:
        return {"content": "answer"}


class _MemoryWithOneFailedBatch:
    def __init__(self) -> None:
        self.calls = 0

    def add(self, **_: object) -> dict[str, object]:
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("vector write failed")
        return {
            "results": [{"id": f"memory-{self.calls}"}],
            "relations": {
                "added_entities": [],
                "stats": {"entity_type_fallbacks": 1},
                "graph_degraded": self.calls == 2,
            },
        }

    def reset(self) -> None:
        pass


def test_prepare_sample_keeps_ingesting_after_one_failed_batch(tmp_path) -> None:
    runtime = _MemoryWithOneFailedBatch()
    method = Mem0GMemoryMethod(
        Mem0GConfig(memory_dir=str(tmp_path), batch_size=1),
        answer_llm=_AnswerLLM(),
    )
    method._close_memory_runtime = lambda: None  # type: ignore[method-assign]
    method._create_memory_runtime = lambda _: runtime  # type: ignore[method-assign]
    sample = Sample(
        qid="q",
        question="question",
        answers=["answer"],
        sample_id="sample",
        qa_items=[{"qid": "q", "question": "question", "answers": ["answer"]}],
        conversation_turns=[
            {"turn_id": "t1", "speaker": "A", "timestamp": "2024-01-01", "content": "one", "session_id": "s"},
            {"turn_id": "t2", "speaker": "B", "timestamp": "2024-01-01", "content": "two", "session_id": "s"},
            {"turn_id": "t3", "speaker": "A", "timestamp": "2024-01-01", "content": "three", "session_id": "s"},
        ],
        metadata={"speaker_a": "A", "speaker_b": "B"},
    )

    method.prepare_sample(sample)

    assert runtime.calls == 6
    assert method._last_prepare_stats["memory_add_failed_batches"] == 1
    assert method._last_prepare_stats["memory_add_failed_batch_error_types"] == ["RuntimeError"]
    assert method._last_prepare_stats["entity_type_fallbacks"] == 5
    assert method._last_prepare_stats["graph_degraded_batches"] == 1
    assert len(method._source_map) == 5
