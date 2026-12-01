from ragbench.methods.memory._run_zep_async import format_ingest_stats


def test_zep_prepare_stats_use_only_canonical_prepare_fields():
    stats = format_ingest_stats(
        12.5,
        {
            "call_count": 2,
            "successful_call_count": 2,
            "failed_call_count": 0,
            "usage_call_count": 2,
            "prompt_tokens": 30,
            "completion_tokens": 8,
            "latency_ms": 9.0,
        },
    )

    assert stats["prepare_latency_ms"] == 12.5
    assert stats["prepare_llm_latency_ms"] == 9.0
    assert stats["prepare_llm_prompt_tokens"] == 30
    assert stats["prepare_llm_completion_tokens"] == 8
    assert stats["prepare_llm_total_tokens"] == 38
    assert all(not key.startswith("ingest_") for key in stats)
