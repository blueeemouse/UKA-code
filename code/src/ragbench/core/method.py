from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from .types import Answer, Query, Sample, Trace


class RAGMethod(ABC):
    name: str = "base"
    requires_corpus_index: bool = True
    requires_training: bool = False
    supports_streaming: bool = False

    def build_index(self, corpus_path: str, index_dir: str) -> None:
        """Build a one-time index. Default no-op for methods that index per-sample."""
        return None

    def load_index(self, index_dir: str) -> None:
        """Load a prebuilt index. Default no-op for methods that index per-sample."""
        return None

    def prepare_sample(self, sample: Sample) -> None:
        """Hook called before `answer` to let methods prepare sample-local state."""
        return None

    def get_prepare_metadata(self) -> dict[str, Any]:
        """Return metadata collected by the latest prepare call, if any."""
        return dict(getattr(self, "_last_prepare_stats", {}))

    def prepare_corpus(self, corpus_sample: Sample) -> None:
        """Prepare a corpus once for a corpus-scoped QA run.

        Existing methods are sample-scoped, so the default deliberately
        delegates to ``prepare_sample``.  A corpus-aware adapter may override
        this hook when its ingest lifecycle differs from one sample.
        """
        self.prepare_sample(corpus_sample)

    def cleanup_corpus(self, corpus_sample: Sample) -> None:
        """Clean up state created by ``prepare_corpus`` when supported."""
        cleanup = getattr(self, "cleanup_sample", None)
        if cleanup is not None:
            cleanup(corpus_sample)

    @abstractmethod
    def answer(self, query: Query) -> tuple[Answer, Trace]:
        """Answer a single query. Trace must include retrieved docs/memories and timing."""

    def batch_answer(self, queries: list[Query]) -> list[tuple[Answer, Trace]]:
        return [self.answer(q) for q in queries]
