"""Small helpers for method-owned prepare metadata."""

from __future__ import annotations

from typing import Any


def no_llm_prepare_metadata(**extra: Any) -> dict[str, Any]:
    """Return the canonical metadata for a prepare stage with no LLM calls.

    The runner always measures prepare wall-clock latency.  Methods that only
    chunk/index/embed documents should still state explicitly that prepare
    token usage is not applicable, rather than relying on missing metadata to
    produce an ambiguous zero in the run-level metrics.
    """
    return {
        **extra,
        "prepare_token_usage_available": True,
        "prepare_token_usage_source": "not_applicable",
        "prepare_llm_call_count": 0,
        "prepare_llm_latency_ms": 0.0,
        "prepare_llm_prompt_tokens": 0,
        "prepare_llm_completion_tokens": 0,
        "prepare_llm_total_tokens": 0,
    }
