from datetime import datetime, timezone, timedelta
import sys
import types

from ragbench.methods.memory.zep_guarded_invalidation import (
    GuardedInvalidationHook,
    guard_invalidation_candidate,
)


def _edge(**kwargs):
    values = {
        "uuid": "edge",
        "group_id": "sample",
        "source_node_uuid": "person",
        "target_node_uuid": "value",
        "name": "LIVES_IN",
        "attributes": {},
        "valid_at": datetime(2023, 1, 2, tzinfo=timezone.utc),
        "invalid_at": None,
        "expired_at": None,
    }
    values.update(kwargs)
    return types.SimpleNamespace(**values)


def test_guard_accepts_later_same_relation_even_with_new_target():
    ok, reason = guard_invalidation_candidate(
        _edge(target_node_uuid="london"),
        _edge(uuid="old", target_node_uuid="paris", valid_at=datetime(2023, 1, 1, tzinfo=timezone.utc)),
    )
    assert ok is True
    assert reason == "accepted"


def test_guard_rejects_entity_relation_and_time_mismatches():
    new = _edge()
    old = _edge(uuid="old", valid_at=datetime(2023, 1, 2, tzinfo=timezone.utc))
    assert guard_invalidation_candidate(new, _edge(uuid="old", source_node_uuid="other", valid_at=datetime(2023, 1, 1, tzinfo=timezone.utc)))[1] == "source_entity_mismatch"
    assert guard_invalidation_candidate(new, _edge(uuid="old", name="OWNS", valid_at=datetime(2023, 1, 1, tzinfo=timezone.utc)))[1] == "relation_mismatch"
    assert guard_invalidation_candidate(new, old)[1] == "new_event_not_later"
    assert guard_invalidation_candidate(new, _edge(uuid="old", valid_at=None))[1] == "missing_valid_time"


def test_guard_rejects_malformed_and_non_overlapping_intervals():
    new = _edge(
        valid_at=datetime(2023, 1, 10, tzinfo=timezone.utc),
        invalid_at=datetime(2023, 1, 5, tzinfo=timezone.utc),
    )
    old = _edge(
        uuid="old",
        valid_at=datetime(2023, 1, 1, tzinfo=timezone.utc),
    )
    assert guard_invalidation_candidate(new, old)[1] == "malformed_new_interval"

    malformed_old = _edge(
        uuid="old",
        valid_at=datetime(2023, 1, 10, tzinfo=timezone.utc),
        invalid_at=datetime(2023, 1, 5, tzinfo=timezone.utc),
    )
    valid_new = _edge(valid_at=datetime(2023, 1, 11, tzinfo=timezone.utc))
    assert guard_invalidation_candidate(valid_new, malformed_old)[1] == "malformed_old_interval"

    ended_old = _edge(
        uuid="old",
        valid_at=datetime(2023, 1, 1, tzinfo=timezone.utc),
        invalid_at=datetime(2023, 1, 5, tzinfo=timezone.utc),
    )
    later_new = _edge(valid_at=datetime(2023, 1, 5, tzinfo=timezone.utc))
    assert guard_invalidation_candidate(later_new, ended_old)[1] == "candidate_already_invalid"


def test_guard_hook_filters_candidates_before_original_mutation(monkeypatch):
    module = types.ModuleType("graphiti_core.utils.maintenance.edge_operations")
    parents = {
        "graphiti_core": types.ModuleType("graphiti_core"),
        "graphiti_core.utils": types.ModuleType("graphiti_core.utils"),
        "graphiti_core.utils.maintenance": types.ModuleType("graphiti_core.utils.maintenance"),
    }
    for name, value in parents.items():
        monkeypatch.setitem(sys.modules, name, value)

    def original(resolved_edge, invalidation_candidates):
        for candidate in invalidation_candidates:
            candidate.invalid_at = resolved_edge.valid_at
        return invalidation_candidates

    module.resolve_edge_contradictions = original
    monkeypatch.setitem(sys.modules, module.__name__, module)

    hook = GuardedInvalidationHook().install()
    try:
        new = _edge(uuid="new", target_node_uuid="london")
        accepted = _edge(uuid="accepted", target_node_uuid="paris", valid_at=datetime(2023, 1, 1, tzinfo=timezone.utc))
        rejected = _edge(uuid="rejected", source_node_uuid="other", valid_at=datetime(2023, 1, 1, tzinfo=timezone.utc))
        result = module.resolve_edge_contradictions(new, [accepted, rejected])
        assert [edge.uuid for edge in result] == ["accepted"]
        assert accepted.invalid_at == new.valid_at
        assert rejected.invalid_at is None
        assert hook.snapshot()["rejected_count"] == 1
        record = hook.snapshot()
        assert record["decision_record_count"] == 2
        assert hook.decision_records[0]["target_changed"] is True
        assert hook.decision_records[0]["decision"] == "accepted"
        assert hook.gate_latency_ms >= 0.0
    finally:
        hook.uninstall()
    assert module.resolve_edge_contradictions is original
