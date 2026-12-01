"""Runtime hook for the Zep/Graphiti I09 guarded invalidation ablation."""

from __future__ import annotations

import functools
import inspect
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from time import perf_counter
from typing import Any


def _utc(value: Any) -> datetime | None:
    if value is None:
        return None
    if not isinstance(value, datetime):
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _relation_name(value: Any) -> str:
    return " ".join(str(value or "").strip().upper().split())


def _iso(value: Any) -> str | None:
    parsed = _utc(value)
    return parsed.isoformat() if parsed is not None else None


def guard_invalidation_candidate(resolved_edge: Any, candidate: Any) -> tuple[bool, str]:
    """Return whether native invalidation may mutate ``candidate``.

    The check is intentionally conservative and deterministic. A changed
    target is allowed for the same source/relation slot (for example, a new
    city of residence); this is a valid temporal replacement rather than an
    entity mismatch.
    """
    source = str(getattr(resolved_edge, "source_node_uuid", "") or "")
    candidate_source = str(getattr(candidate, "source_node_uuid", "") or "")
    target = str(getattr(resolved_edge, "target_node_uuid", "") or "")
    candidate_target = str(getattr(candidate, "target_node_uuid", "") or "")
    if not source or not candidate_source or source != candidate_source:
        return False, "source_entity_mismatch"
    if not target or not candidate_target:
        return False, "target_entity_missing"
    group = str(getattr(resolved_edge, "group_id", "") or "")
    candidate_group = str(getattr(candidate, "group_id", "") or "")
    if not group or not candidate_group or group != candidate_group:
        return False, "group_mismatch"

    relation = _relation_name(getattr(resolved_edge, "name", ""))
    candidate_relation = _relation_name(getattr(candidate, "name", ""))
    if not relation or relation != candidate_relation:
        return False, "relation_mismatch"

    attributes = getattr(resolved_edge, "attributes", None) or {}
    candidate_attributes = getattr(candidate, "attributes", None) or {}
    if attributes and candidate_attributes:
        keys = {_relation_name(key) for key in attributes}
        candidate_keys = {_relation_name(key) for key in candidate_attributes}
        if keys.isdisjoint(candidate_keys):
            return False, "attribute_slot_mismatch"

    old_valid = _utc(getattr(candidate, "valid_at", None))
    new_valid = _utc(getattr(resolved_edge, "valid_at", None))
    if old_valid is None or new_valid is None:
        return False, "missing_valid_time"

    old_invalid = _utc(getattr(candidate, "invalid_at", None))
    new_invalid = _utc(getattr(resolved_edge, "invalid_at", None))
    if old_invalid is not None and old_invalid <= old_valid:
        return False, "malformed_old_interval"
    if new_invalid is not None and new_invalid <= new_valid:
        return False, "malformed_new_interval"
    if new_valid <= old_valid:
        return False, "new_event_not_later"
    if old_invalid is not None and old_invalid <= new_valid:
        return False, "candidate_already_invalid"
    if new_invalid is not None and new_invalid <= old_valid:
        return False, "non_overlapping_interval"

    return True, "accepted"


@dataclass
class GuardedInvalidationHook:
    """Reversible wrapper around Graphiti's pre-mutation invalidation step."""

    installed: bool = False
    calls: int = 0
    candidate_count: int = 0
    accepted_count: int = 0
    rejected_count: int = 0
    accepted_edge_ids: list[str] = field(default_factory=list)
    rejected_edge_ids: list[str] = field(default_factory=list)
    rejection_reasons: Counter[str] = field(default_factory=Counter)
    decision_records: list[dict[str, Any]] = field(default_factory=list)
    gate_latency_ms: float = 0.0
    resolver_calls_with_accepted: int = 0
    _module: Any = field(default=None, init=False, repr=False)
    _original: Any = field(default=None, init=False, repr=False)
    _wrapped: Any = field(default=None, init=False, repr=False)

    def install(self) -> "GuardedInvalidationHook":
        if self.installed:
            return self
        import graphiti_core.utils.maintenance.edge_operations as edge_operations

        original = getattr(edge_operations, "resolve_edge_contradictions", None)
        if original is None or not callable(original):
            raise RuntimeError(
                "I09 hook target edge_operations.resolve_edge_contradictions "
                "is unavailable; refusing to run an unverified ablation"
            )
        if getattr(original, "_ragbench_guarded_invalidation_hook", False):
            raise RuntimeError("I09 hook is already installed by another runner")
        try:
            signature = inspect.signature(original)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                "I09 hook target signature is unavailable; refusing to run "
                "an unverified ablation"
            ) from exc
        parameters = list(signature.parameters.values())
        if len(parameters) != 2 or [p.name for p in parameters] != [
            "resolved_edge",
            "invalidation_candidates",
        ]:
            raise RuntimeError(
                "I09 hook target signature changed; expected "
                "(resolved_edge, invalidation_candidates), got "
                f"{signature}"
            )

        @functools.wraps(original)
        def wrapped(resolved_edge: Any, invalidation_candidates: list[Any]):
            candidates = list(invalidation_candidates or [])
            accepted = []
            self.calls += 1
            self.candidate_count += len(candidates)
            gate_t0 = perf_counter()
            for candidate in candidates:
                ok, reason = guard_invalidation_candidate(resolved_edge, candidate)
                edge_id = str(getattr(candidate, "uuid", "") or "")
                source = str(getattr(resolved_edge, "source_node_uuid", "") or "")
                candidate_source = str(getattr(candidate, "source_node_uuid", "") or "")
                group = str(getattr(resolved_edge, "group_id", "") or "")
                candidate_group = str(getattr(candidate, "group_id", "") or "")
                relation = _relation_name(getattr(resolved_edge, "name", ""))
                candidate_relation = _relation_name(getattr(candidate, "name", ""))
                target = str(getattr(resolved_edge, "target_node_uuid", "") or "")
                candidate_target = str(getattr(candidate, "target_node_uuid", "") or "")
                attributes = getattr(resolved_edge, "attributes", None) or {}
                candidate_attributes = getattr(candidate, "attributes", None) or {}
                if attributes and candidate_attributes:
                    attribute_compatible = not (
                        {
                            _relation_name(key) for key in attributes
                        }.isdisjoint(
                            {_relation_name(key) for key in candidate_attributes}
                        )
                    )
                else:
                    attribute_compatible = True
                self.decision_records.append(
                    {
                        "resolved_edge_id": str(getattr(resolved_edge, "uuid", "") or ""),
                        "candidate_edge_id": edge_id,
                        "source_same": bool(source and source == candidate_source),
                        "group_same": bool(group and group == candidate_group),
                        "relation_same": bool(relation and relation == candidate_relation),
                        "target_changed": bool(
                            target and candidate_target and target != candidate_target
                        ),
                        "attribute_compatible": attribute_compatible,
                        "old_valid_at": _iso(getattr(candidate, "valid_at", None)),
                        "old_invalid_at": _iso(getattr(candidate, "invalid_at", None)),
                        "new_valid_at": _iso(getattr(resolved_edge, "valid_at", None)),
                        "new_invalid_at": _iso(getattr(resolved_edge, "invalid_at", None)),
                        "decision": "accepted" if ok else "rejected",
                        "reason": reason,
                    }
                )
                if ok:
                    accepted.append(candidate)
                    self.accepted_count += 1
                    if edge_id:
                        self.accepted_edge_ids.append(edge_id)
                else:
                    self.rejected_count += 1
                    self.rejection_reasons[reason] += 1
                    if edge_id:
                        self.rejected_edge_ids.append(edge_id)
            self.gate_latency_ms += (perf_counter() - gate_t0) * 1000.0
            if accepted:
                self.resolver_calls_with_accepted += 1
            # Native Graphiti mutates candidates only inside this call. The
            # rejected candidates therefore never receive invalid_at/expired_at.
            return original(resolved_edge, accepted)

        wrapped._ragbench_guarded_invalidation_hook = True
        self._module = edge_operations
        self._original = original
        self._wrapped = wrapped
        edge_operations.resolve_edge_contradictions = wrapped
        self.installed = True
        return self

    def snapshot(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "candidate_count": self.candidate_count,
            "accepted_count": self.accepted_count,
            "rejected_count": self.rejected_count,
            "accepted_edge_ids": list(self.accepted_edge_ids),
            "rejected_edge_ids": list(self.rejected_edge_ids),
            "rejection_reasons": dict(self.rejection_reasons),
            "decision_record_count": len(self.decision_records),
            "gate_latency_ms": self.gate_latency_ms,
            "resolver_calls_with_accepted": self.resolver_calls_with_accepted,
        }

    def delta(self, before: dict[str, Any]) -> dict[str, Any]:
        return {
            "calls": self.calls - int(before.get("calls", 0) or 0),
            "candidate_count": self.candidate_count
            - int(before.get("candidate_count", 0) or 0),
            "accepted_count": self.accepted_count
            - int(before.get("accepted_count", 0) or 0),
            "rejected_count": self.rejected_count
            - int(before.get("rejected_count", 0) or 0),
            "accepted_edge_ids": self.accepted_edge_ids[
                len(before.get("accepted_edge_ids") or []) :
            ],
            "rejected_edge_ids": self.rejected_edge_ids[
                len(before.get("rejected_edge_ids") or []) :
            ],
            "rejection_reasons": {
                key: value
                - int((before.get("rejection_reasons") or {}).get(key, 0) or 0)
                for key, value in self.rejection_reasons.items()
                if value - int((before.get("rejection_reasons") or {}).get(key, 0) or 0)
            },
            "decision_records": self.decision_records[
                int(before.get("decision_record_count", 0) or 0) :
            ],
            "gate_latency_ms": self.gate_latency_ms
            - float(before.get("gate_latency_ms", 0.0) or 0.0),
            "resolver_calls_with_accepted": self.resolver_calls_with_accepted
            - int(before.get("resolver_calls_with_accepted", 0) or 0),
        }

    def uninstall(self) -> None:
        if not self.installed:
            return
        if getattr(self._module, "resolve_edge_contradictions", None) is self._wrapped:
            self._module.resolve_edge_contradictions = self._original
        self.installed = False
        self._module = None
        self._original = None
        self._wrapped = None

    def __enter__(self) -> "GuardedInvalidationHook":
        return self.install()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.uninstall()
