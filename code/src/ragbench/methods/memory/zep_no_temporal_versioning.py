"""No-temporal-versioning Zep ablation.

The ablation retains Graphiti's entity/edge extraction, semantic duplicate
resolution, and LLM contradiction-candidate selection.  It removes only the
structured temporal lifecycle: episode reference times are replaced by a
constant at the adapter boundary, extracted edge intervals are cleared, and
Graphiti's fallback timestamp-extraction call is disabled.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from .zep import ZepConfig, ZepMemoryMethod


# Graphiti requires ``EpisodicNode.valid_at``.  This is an interface filler,
# not event time, and is deliberately never rendered or used for edge state.
NO_TEMPORAL_REFERENCE_TIME = datetime(1970, 1, 1, tzinfo=timezone.utc)


def clear_edge_temporal_fields(edge: Any) -> int:
    """Clear temporal/version fields from one extracted Graphiti edge."""
    cleared = 0
    for name in ("valid_at", "invalid_at", "reference_time"):
        if getattr(edge, name, None) is not None:
            setattr(edge, name, None)
            cleared += 1
    return cleared


@dataclass
class NoTemporalVersioningHook:
    """Process-local reversible hook for Graphiti's temporal edge path."""

    installed: bool = False
    extract_calls: int = 0
    timestamp_extraction_calls_suppressed: int = 0
    temporal_fields_cleared: int = 0
    _graphiti_module: Any = field(default=None, init=False, repr=False)
    _edge_operations: Any = field(default=None, init=False, repr=False)
    _original_extract_edges: Any = field(default=None, init=False, repr=False)
    _original_extract_timestamps: Any = field(default=None, init=False, repr=False)
    _wrapped_extract_edges: Any = field(default=None, init=False, repr=False)
    _wrapped_extract_timestamps: Any = field(default=None, init=False, repr=False)

    def install(self) -> "NoTemporalVersioningHook":
        if self.installed:
            return self

        import graphiti_core.graphiti as graphiti_module
        import graphiti_core.utils.maintenance.edge_operations as edge_operations

        original_extract_edges = getattr(graphiti_module, "extract_edges", None)
        original_extract_timestamps = getattr(edge_operations, "_extract_edge_timestamps", None)
        if not callable(original_extract_edges) or not callable(original_extract_timestamps):
            raise RuntimeError(
                "I09 no-temporal hook targets are unavailable; refusing to run an unverified ablation"
            )
        if getattr(original_extract_edges, "_ragbench_no_temporal_versioning_hook", False):
            raise RuntimeError("I09 no-temporal hook is already installed by another runner")

        @functools.wraps(original_extract_edges)
        async def wrapped_extract_edges(*args: Any, **kwargs: Any):
            edges = await original_extract_edges(*args, **kwargs)
            self.extract_calls += 1
            for edge in edges or []:
                self.temporal_fields_cleared += clear_edge_temporal_fields(edge)
            return edges

        @functools.wraps(original_extract_timestamps)
        async def wrapped_extract_timestamps(*args: Any, **kwargs: Any) -> None:
            # This function would reconstruct valid_at/invalid_at after edge
            # extraction, so suppress it rather than relying on the sentinel.
            self.timestamp_extraction_calls_suppressed += 1
            return None

        wrapped_extract_edges._ragbench_no_temporal_versioning_hook = True
        self._graphiti_module = graphiti_module
        self._edge_operations = edge_operations
        self._original_extract_edges = original_extract_edges
        self._original_extract_timestamps = original_extract_timestamps
        self._wrapped_extract_edges = wrapped_extract_edges
        self._wrapped_extract_timestamps = wrapped_extract_timestamps
        graphiti_module.extract_edges = wrapped_extract_edges
        edge_operations._extract_edge_timestamps = wrapped_extract_timestamps
        self.installed = True
        return self

    def snapshot(self) -> dict[str, int]:
        return {
            "extract_calls": self.extract_calls,
            "timestamp_extraction_calls_suppressed": self.timestamp_extraction_calls_suppressed,
            "temporal_fields_cleared": self.temporal_fields_cleared,
        }

    def delta(self, before: dict[str, int]) -> dict[str, int]:
        return {key: value - int(before.get(key, 0) or 0) for key, value in self.snapshot().items()}

    def uninstall(self) -> None:
        if not self.installed:
            return
        if getattr(self._graphiti_module, "extract_edges", None) is self._wrapped_extract_edges:
            self._graphiti_module.extract_edges = self._original_extract_edges
        if getattr(self._edge_operations, "_extract_edge_timestamps", None) is self._wrapped_extract_timestamps:
            self._edge_operations._extract_edge_timestamps = self._original_extract_timestamps
        self.installed = False

    def __enter__(self) -> "NoTemporalVersioningHook":
        return self.install()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.uninstall()


@dataclass
class ZepNoTemporalVersioningConfig(ZepConfig):
    """Configuration for the explicit no-temporal I09 implementation."""

    method_name: str = "zep_i09_no_temporal_versioning"
    maintenance_policy: str = "no_temporal_versioning"


class ZepNoTemporalVersioningMethod(ZepMemoryMethod):
    """Standalone Zep adapter counterpart of the async I09 runner policy."""

    name = "zep_i09_no_temporal_versioning"

    def _parse_timestamp(self, timestamp_str: str | None) -> datetime:
        return NO_TEMPORAL_REFERENCE_TIME

    def prepare_sample(self, sample) -> None:
        with NoTemporalVersioningHook():
            super().prepare_sample(sample)

    def _extract_retrieved_facts(self, results: Any) -> dict[str, list[str]]:
        # Defensive: even a reused graph must not expose temporal labels to the reader.
        for edge in getattr(results, "edges", []) or []:
            clear_edge_temporal_fields(edge)
        return super()._extract_retrieved_facts(results)
