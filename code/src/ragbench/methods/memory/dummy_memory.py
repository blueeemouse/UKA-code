from __future__ import annotations

from ...core.method import RAGMethod
from ...core.types import Answer, Query, Sample, Trace


class DummyMemoryMethod(RAGMethod):
    """Minimal method for smoke-testing the memory benchmark runner."""

    name = "dummy_memory"
    requires_corpus_index = False

    def __init__(self):
        self._sample = None

    def prepare_sample(self, sample: Sample) -> None:
        self._sample = sample

    def answer(self, query: Query) -> tuple[Answer, Trace]:
        retrieved = self._sample.context_docs[:1] if self._sample is not None else []
        return (
            Answer(text=""),
            Trace(
                retrieved_docs=retrieved,
                token_usage={"prompt_tokens": 0, "completion_tokens": 0},
                latency_ms=0.0,
                extra={"sample_id": self._sample.sample_id if self._sample else None},
            ),
        )
