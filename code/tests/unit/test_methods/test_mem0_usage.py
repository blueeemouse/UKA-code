from types import SimpleNamespace

from ragbench.methods.memory._mem0_usage import (
    format_mem0_ingest_stats,
    install_mem0_usage_tracker,
)


class _Completions:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error

    def create(self, **kwargs):
        if self.error is not None:
            raise self.error
        return self.response


def test_mem0_usage_tracker_records_prompt_and_completion_tokens():
    completions = _Completions(SimpleNamespace(usage=SimpleNamespace(prompt_tokens=11, completion_tokens=7)))
    llm = SimpleNamespace(client=SimpleNamespace(chat=SimpleNamespace(completions=completions)))

    tracker = install_mem0_usage_tracker(llm)
    assert tracker is not None
    assert llm.client.chat.completions.create(model="memory") is completions.response

    stats = tracker.snapshot()
    assert stats["call_count"] == 1
    assert stats["successful_call_count"] == 1
    assert stats["usage_call_count"] == 1
    assert stats["prompt_tokens"] == 11
    assert stats["completion_tokens"] == 7


def test_mem0_usage_tracker_records_failed_calls():
    completions = _Completions(error=RuntimeError("request failed"))
    llm = SimpleNamespace(client=SimpleNamespace(chat=SimpleNamespace(completions=completions)))
    tracker = install_mem0_usage_tracker(llm)

    try:
        llm.client.chat.completions.create()
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected request failure")

    stats = tracker.snapshot()
    assert stats["call_count"] == 1
    assert stats["failed_call_count"] == 1


def test_mem0_ingest_stats_use_shared_field_names():
    stats = format_mem0_ingest_stats(
        {
            "call_count": 2,
            "successful_call_count": 2,
            "failed_call_count": 0,
            "usage_call_count": 2,
            "prompt_tokens": 30,
            "completion_tokens": 8,
        },
    )

    assert stats["prepare_token_usage_available"] is True
    assert stats["prepare_llm_prompt_tokens"] == 30
    assert stats["prepare_llm_completion_tokens"] == 8
    assert stats["prepare_llm_total_tokens"] == 38
    assert "ingest_llm_total_tokens" not in stats
