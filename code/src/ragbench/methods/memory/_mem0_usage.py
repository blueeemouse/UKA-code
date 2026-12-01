"""Usage accounting for Mem0's OpenAI-compatible memory LLM clients."""

from __future__ import annotations

import time
from typing import Any


def _usage_value(usage: Any, *names: str) -> int:
    if usage is None:
        return 0
    for name in names:
        if isinstance(usage, dict):
            value = usage.get(name)
        else:
            value = getattr(usage, name, None)
        if value is not None:
            return int(value or 0)
    return 0


class Mem0UsageTracker:
    """Record API-level calls made by one Mem0 memory LLM instance."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._stats: dict[str, int | float] = {
            "call_count": 0,
            "successful_call_count": 0,
            "failed_call_count": 0,
            "usage_call_count": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "latency_ms": 0.0,
        }

    def record(self, response: Any, *, failed: bool = False, latency_ms: float = 0.0) -> None:
        if isinstance(response, dict):
            usage = response.get("usage")
        else:
            usage = getattr(response, "usage", None) if response is not None else None
        prompt_tokens = _usage_value(usage, "prompt_tokens", "input_tokens")
        completion_tokens = _usage_value(usage, "completion_tokens", "output_tokens")
        self._stats["call_count"] += 1
        if failed:
            self._stats["failed_call_count"] += 1
        else:
            self._stats["successful_call_count"] += 1
        if usage is not None:
            self._stats["usage_call_count"] += 1
        self._stats["prompt_tokens"] += prompt_tokens
        self._stats["completion_tokens"] += completion_tokens
        self._stats["latency_ms"] += float(latency_ms)

    def snapshot(self) -> dict[str, int | float]:
        return dict(self._stats)


def empty_mem0_usage() -> dict[str, int | float]:
    return {
        "call_count": 0,
        "successful_call_count": 0,
        "failed_call_count": 0,
        "usage_call_count": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "latency_ms": 0.0,
    }


def subtract_mem0_usage(
    current: dict[str, int | float],
    baseline: dict[str, int | float] | None,
) -> dict[str, int | float]:
    """Return the non-negative usage delta since a previous snapshot."""
    baseline = baseline or empty_mem0_usage()
    return {
        key: max(0, current.get(key, 0) - baseline.get(key, 0))
        for key in (
            "call_count",
            "successful_call_count",
            "failed_call_count",
            "usage_call_count",
            "prompt_tokens",
            "completion_tokens",
            "latency_ms",
        )
    }


class _TrackingCompletions:
    """Transparent sync ``chat.completions`` proxy used by Mem0 providers."""

    def __init__(self, completions: Any, tracker: Mem0UsageTracker) -> None:
        self._completions = completions
        self._tracker = tracker

    def create(self, *args: Any, **kwargs: Any) -> Any:
        started = time.perf_counter()
        try:
            response = self._completions.create(*args, **kwargs)
        except Exception:
            self._tracker.record(
                None,
                failed=True,
                latency_ms=(time.perf_counter() - started) * 1000.0,
            )
            raise
        self._tracker.record(
            response,
            latency_ms=(time.perf_counter() - started) * 1000.0,
        )
        return response

    def __getattr__(self, name: str) -> Any:
        return getattr(self._completions, name)


def install_mem0_usage_tracker(llm: Any) -> Mem0UsageTracker | None:
    """Wrap a Mem0 provider's sync OpenAI-compatible completion endpoint.

    Mem0 providers expose their OpenAI-compatible client as ``llm.client``.
    Providers with a different client shape are left untouched and return
    ``None``; the caller can then report token usage as unavailable.
    """

    client = getattr(llm, "client", None)
    chat = getattr(client, "chat", None)
    completions = getattr(chat, "completions", None)
    if completions is None or not callable(getattr(completions, "create", None)):
        return None

    tracker = Mem0UsageTracker()
    try:
        setattr(chat, "completions", _TrackingCompletions(completions, tracker))
    except Exception:
        return None
    return tracker


def format_mem0_ingest_stats(usage: dict[str, int | float]) -> dict[str, Any]:
    """Return the shared prepare metadata fields used by IRCoT and Zep."""

    prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
    completion_tokens = int(usage.get("completion_tokens", 0) or 0)
    call_count = int(usage.get("call_count", 0) or 0)
    return {
        "prepare_token_usage_available": bool(usage.get("usage_call_count", 0)),
        "prepare_token_usage_source": "mem0_llm_client_usage",
        "prepare_llm_call_count": call_count,
        "prepare_llm_latency_ms": float(usage.get("latency_ms", 0.0) or 0.0),
        "prepare_llm_prompt_tokens": prompt_tokens,
        "prepare_llm_completion_tokens": completion_tokens,
        "prepare_llm_total_tokens": prompt_tokens + completion_tokens,
        "prepare_llm_successful_call_count": int(usage.get("successful_call_count", 0) or 0),
        "prepare_llm_failed_call_count": int(usage.get("failed_call_count", 0) or 0),
    }
