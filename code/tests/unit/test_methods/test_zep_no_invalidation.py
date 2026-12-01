import asyncio
import sys
import types

from ragbench.methods.memory.zep_no_invalidation import NoInvalidationHook


def test_no_invalidation_hook_suppresses_only_returned_invalidations(monkeypatch):
    calls = []

    async def resolve(*args, **kwargs):
        calls.append((args, kwargs))
        return ([types.SimpleNamespace(uuid="resolved")], [types.SimpleNamespace(uuid="old")], [types.SimpleNamespace(uuid="new")])

    graphiti_module = types.ModuleType("graphiti_core.graphiti")
    graphiti_module.resolve_extracted_edges = resolve
    graphiti_core_module = types.ModuleType("graphiti_core")
    monkeypatch.setitem(sys.modules, "graphiti_core", graphiti_core_module)
    monkeypatch.setitem(sys.modules, "graphiti_core.graphiti", graphiti_module)

    hook = NoInvalidationHook().install()
    try:
        result = asyncio.run(graphiti_module.resolve_extracted_edges("client"))
        assert result[0][0].uuid == "resolved"
        assert result[1] == []
        assert result[2][0].uuid == "new"
        assert hook.snapshot() == {
            "calls": 1,
            "suppressed_count": 1,
            "suppressed_edge_ids": ["old"],
        }
        assert calls
    finally:
        hook.uninstall()

    assert graphiti_module.resolve_extracted_edges is resolve

