import asyncio
import sys
import types
from datetime import datetime, timezone

from ragbench.methods.memory.zep_no_temporal_versioning import (
    NO_TEMPORAL_REFERENCE_TIME,
    NoTemporalVersioningHook,
    ZepNoTemporalVersioningMethod,
)


def test_no_temporal_hook_clears_extracted_intervals_and_blocks_fallback(monkeypatch):
    graphiti_module = types.ModuleType("graphiti_core.graphiti")
    edge_operations = types.ModuleType("graphiti_core.utils.maintenance.edge_operations")
    edge = types.SimpleNamespace(
        valid_at=datetime(2023, 1, 1, tzinfo=timezone.utc),
        invalid_at=datetime(2023, 2, 1, tzinfo=timezone.utc),
        reference_time=datetime(2023, 1, 1, tzinfo=timezone.utc),
    )

    async def extract_edges(*args, **kwargs):
        return [edge]

    async def extract_timestamps(*args, **kwargs):
        raise AssertionError("fallback timestamp extraction must be disabled")

    graphiti_module.extract_edges = extract_edges
    edge_operations._extract_edge_timestamps = extract_timestamps
    for name in ("graphiti_core", "graphiti_core.utils", "graphiti_core.utils.maintenance"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "graphiti_core.graphiti", graphiti_module)
    monkeypatch.setitem(sys.modules, edge_operations.__name__, edge_operations)

    hook = NoTemporalVersioningHook().install()
    try:
        assert asyncio.run(graphiti_module.extract_edges()) == [edge]
        assert asyncio.run(edge_operations._extract_edge_timestamps(edge, None)) is None
        assert (edge.valid_at, edge.invalid_at, edge.reference_time) == (None, None, None)
        assert hook.snapshot() == {
            "extract_calls": 1,
            "timestamp_extraction_calls_suppressed": 1,
            "temporal_fields_cleared": 3,
        }
    finally:
        hook.uninstall()
    assert graphiti_module.extract_edges is extract_edges
    assert edge_operations._extract_edge_timestamps is extract_timestamps


def test_no_temporal_subclass_uses_fixed_interface_time():
    assert ZepNoTemporalVersioningMethod._parse_timestamp(None, "not a real timestamp") == NO_TEMPORAL_REFERENCE_TIME
