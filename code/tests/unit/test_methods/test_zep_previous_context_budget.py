from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

from ragbench.methods.memory._run_zep_async import _ExtractionPreviousContextBudget


class _Budgeter(_ExtractionPreviousContextBudget):
    """Token-count fixture: current text is fixed, each prior episode costs 10."""

    def __init__(self, budget: int):
        self.input_budget_tokens = budget

    def _request_tokens(self, episode_body, reference_time, previous_episodes):
        return 50 + 10 * len(previous_episodes)


class _Graphiti:
    def __init__(self, candidates):
        self.candidates = candidates

    async def retrieve_episodes(self, *args, **kwargs):
        return self.candidates


def _episode(index: int):
    return SimpleNamespace(
        uuid=f"ep-{index}",
        content=f"previous {index}",
        valid_at=datetime(2023, 1, index + 1, tzinfo=timezone.utc),
    )


async def _select(budget: int):
    return await _Budgeter(budget).select_previous_episode_uuids(
        graphiti=_Graphiti([_episode(0), _episode(1), _episode(2)]),
        episode_body="current episode must remain intact",
        reference_time=datetime(2023, 1, 4, tzinfo=timezone.utc),
        group_id="sample",
        source=SimpleNamespace(),
    )


def test_previous_context_budget_keeps_most_recent_that_fit():
    import asyncio

    uuids, audit = asyncio.run(_select(70))

    # Three previous episodes would cost 80; retain the two newest in
    # chronological order, never truncate the current episode.
    assert uuids == ["ep-1", "ep-2"]
    assert audit == {
        "candidate_previous_count": 3,
        "sent_previous_count": 2,
        "dropped_previous_count": 1,
        "current_only_input_tokens": 50,
        "request_input_tokens_sent": 70,
        "current_turn_exceeds_budget": False,
    }


def test_previous_context_budget_detects_current_episode_that_cannot_fit():
    import asyncio

    uuids, audit = asyncio.run(_select(40))

    assert uuids == []
    assert audit["current_turn_exceeds_budget"] is True
    assert audit["request_input_tokens_sent"] == 50
