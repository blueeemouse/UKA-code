"""Shared ingest/prepare lifecycle tracking for benchmark runners."""

from __future__ import annotations

import time
from typing import Any

from ..core.method import RAGMethod
from ..core.types import Sample


def prepare_with_metadata(
    method: RAGMethod,
    sample: Sample,
    *,
    scope: str,
    use_corpus_prepare: bool = False,
) -> tuple[dict[str, Any], str | None]:
    """Prepare once and return one sample/corpus-level ingest record.

    The runner owns wall-clock timing and lifecycle scope. The method owns
    method-specific metadata, such as token usage from internal LLM calls.
    """
    started = time.perf_counter()
    error: str | None = None
    try:
        if use_corpus_prepare:
            method.prepare_corpus(sample)
        else:
            method.prepare_sample(sample)
    except Exception as exc:
        error = repr(exc)

    record: dict[str, Any] = {
        "record_type": "ingest",
        "scope": scope,
        "sample_id": sample.sample_id or sample.qid,
        "prepare_latency_ms": (time.perf_counter() - started) * 1000.0,
        "error": error,
    }
    if error is None:
        # The runner owns the full prepare wall-clock measurement, including
        # runtime creation/loading. Method-local metadata must not overwrite it.
        method_metadata = method.get_prepare_metadata()
        method_metadata.pop("prepare_latency_ms", None)
        record.update(method_metadata)
    return record, error
