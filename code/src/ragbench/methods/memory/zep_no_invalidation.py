"""Runtime policy hook for the Zep/Graphiti I08 ablation.

The production Zep runner imports ``resolve_extracted_edges`` into
``graphiti_core.graphiti`` and calls that imported symbol from both episode
ingestion paths.  This module wraps that symbol at runtime, records the edges
that native Graphiti would invalidate, and returns an empty invalidation list.
The vendored Graphiti source is therefore left unchanged.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field
from typing import Any


@dataclass
class NoInvalidationHook:
    """Process-local, reversible wrapper for Graphiti edge resolution."""

    installed: bool = False
    calls: int = 0
    suppressed_count: int = 0
    suppressed_edge_ids: list[str] = field(default_factory=list)
    _module: Any = field(default=None, init=False, repr=False)
    _original: Any = field(default=None, init=False, repr=False)
    _wrapped: Any = field(default=None, init=False, repr=False)

    def install(self) -> "NoInvalidationHook":
        if self.installed:
            return self

        import graphiti_core.graphiti as graphiti_module

        original = getattr(graphiti_module, "resolve_extracted_edges", None)
        if original is None or not callable(original):
            raise RuntimeError(
                "I08 hook target graphiti_core.graphiti.resolve_extracted_edges "
                "is unavailable; refusing to run an unverified ablation"
            )
        if getattr(original, "_ragbench_no_invalidation_hook", False):
            raise RuntimeError("I08 hook is already installed by another runner")

        @functools.wraps(original)
        async def wrapped(*args: Any, **kwargs: Any):
            result = await original(*args, **kwargs)
            if not isinstance(result, tuple) or len(result) != 3:
                raise RuntimeError(
                    "Unexpected Graphiti resolve_extracted_edges result; "
                    "refusing to silently run I08"
                )
            resolved_edges, invalidated_edges, new_edges = result
            invalidated = list(invalidated_edges or [])
            self.calls += 1
            self.suppressed_count += len(invalidated)
            self.suppressed_edge_ids.extend(
                str(getattr(edge, "uuid", ""))
                for edge in invalidated
                if getattr(edge, "uuid", None)
            )
            # Native Graphiti has already performed candidate selection.  The
            # only I08 intervention is to prevent those old candidates from
            # reaching the persistence list.
            return resolved_edges, [], new_edges

        wrapped._ragbench_no_invalidation_hook = True
        self._module = graphiti_module
        self._original = original
        self._wrapped = wrapped
        graphiti_module.resolve_extracted_edges = wrapped
        self.installed = True
        return self

    def snapshot(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "suppressed_count": self.suppressed_count,
            "suppressed_edge_ids": list(self.suppressed_edge_ids),
        }

    def delta(self, before: dict[str, Any]) -> dict[str, Any]:
        ids_before = list(before.get("suppressed_edge_ids") or [])
        return {
            "calls": self.calls - int(before.get("calls", 0) or 0),
            "suppressed_count": self.suppressed_count
            - int(before.get("suppressed_count", 0) or 0),
            "suppressed_edge_ids": list(self.suppressed_edge_ids[len(ids_before) :]),
        }

    def uninstall(self) -> None:
        if not self.installed:
            return
        if getattr(self._module, "resolve_extracted_edges", None) is self._wrapped:
            self._module.resolve_extracted_edges = self._original
        self.installed = False
        self._module = None
        self._original = None
        self._wrapped = None

    def __enter__(self) -> "NoInvalidationHook":
        return self.install()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.uninstall()

