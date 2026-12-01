"""A-MEM no-link read with Zep-style temporal annotations.

The temporal layer is deliberately reader-side and sidecar-backed.  It does
not modify A-MEM notes, embeddings, links, or the I02 direct-dense candidate
set.  Extraction failures therefore degrade to the original I02 behavior.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .amem_no_link_read import (
    AMemSnapshotConfig,
    AMemSnapshotDocumentQAConfig,
    AMemSnapshotDocumentQAMethod,
    AMemSnapshotMethod,
    AMemNoLinkReadConfig,
    AMemNoLinkReadDocumentQAConfig,
    AMemNoLinkReadDocumentQAMethod,
    AMemNoLinkReadMethod,
)

TEMPORAL_ANSWER_PROMPT = """You answer the question using only the retrieved memories below.

Some memories may contain temporal information, while others may not.

When temporal information is available:
- Use valid_at to determine when a fact became true.
- Use invalid_at to determine when a fact stopped being true.
- Treat observation_time as the time when the memory was recorded, not
  necessarily the time when the described event happened.
- If the question asks for the current, latest, or most recent state, prefer
  the fact that is current at the latest supported time.
- If the question asks about a historical time, use the fact valid at that time.
- Resolve relative expressions only when a reliable reference time is given.

When temporal information is absent:
- Answer from the semantic content directly.
- Do not infer dates or timelines from storage order.
- Do not invent dates or temporal relations.

If memories conflict and no reliable temporal evidence is available, do not
assume which memory is newer.

Retrieved memories:
{memories}

Question:
{question}

Answer briefly and directly:"""


TEMPORAL_EXTRACTION_PROMPT = """You extract temporal bounds from one memory.

Return exactly one JSON object with this schema:
{{"valid_at": string|null, "invalid_at": string|null}}

Rules:
- Use ISO 8601 UTC with a Z suffix, for example
  2025-04-30T00:00:00Z.
- Resolve relative expressions such as "yesterday", "last week", or
  "two years ago" using REFERENCE_TIME.
- If the memory explicitly says that a fact or relationship became true,
  set valid_at to that time.
- If it explicitly says that a fact or relationship stopped being true,
  set invalid_at to that time.
- If a fact is clearly stated as ongoing at REFERENCE_TIME, valid_at may be
  set to REFERENCE_TIME.
- If no temporal information is explicit or resolvable, set both fields to
  null.
- If only a date is given, use 00:00:00 UTC. If only a year is given, use
  January 1st at 00:00:00 UTC.
- Never infer temporal bounds from unrelated events.
- Never include explanations, markdown, or extra fields.

REFERENCE_TIME:
{reference_time}

MEMORY:
{memory}
"""


@dataclass(frozen=True)
class TemporalAnnotation:
    """Validated temporal sidecar data for one A-MEM note."""

    valid_at: str | None = None
    invalid_at: str | None = None
    reference_time: str | None = None
    status: str = "no_temporal"
    error: str | None = None

    @property
    def has_temporal_info(self) -> bool:
        return self.valid_at is not None or self.invalid_at is not None


def _normalize_timestamp(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip().strip('"').strip("'")
    if not text or text.lower() in {"null", "none", "unknown"}:
        return None

    if re.fullmatch(r"\d{4}", text):
        parsed = datetime(int(text), 1, 1, tzinfo=timezone.utc)
    elif re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        parsed = datetime.fromisoformat(text).replace(tzinfo=timezone.utc)
    else:
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(f"invalid ISO timestamp: {text!r}") from exc
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        else:
            parsed = parsed.astimezone(timezone.utc)

    return parsed.isoformat().replace("+00:00", "Z")


def _parse_reference_time(value: Any) -> str | None:
    """Normalize known benchmark timestamp spellings for the extraction prompt."""
    if not value:
        return None
    text = str(value).strip()
    if text.startswith("Chat Time: "):
        text = text[len("Chat Time: ") :].strip()
    try:
        return _normalize_timestamp(text)
    except ValueError:
        pass

    for fmt in (
        "%I:%M %p on %d %B, %Y",
        "%Y/%m/%d (%a) %H:%M",
        "%Y-%m-%d",
        "%Y%m%d%H%M",
        "%Y%m%d%H%M%S",
    ):
        try:
            parsed = datetime.strptime(text, fmt).replace(tzinfo=timezone.utc)
            return parsed.isoformat().replace("+00:00", "Z")
        except ValueError:
            continue
    return text


def _json_object(text: str) -> dict[str, Any]:
    candidate = text.strip()
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*", "", candidate, flags=re.IGNORECASE)
        candidate = re.sub(r"\s*```$", "", candidate)
    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", candidate, flags=re.DOTALL)
        if not match:
            raise
        payload = json.loads(match.group(0))
    if not isinstance(payload, dict):
        raise ValueError("temporal response must be a JSON object")
    return payload


def parse_temporal_response(
    text: str,
    *,
    reference_time: str | None,
) -> TemporalAnnotation:
    """Parse and validate one Zep-compatible temporal response."""
    try:
        payload = _json_object(text)
        valid_at = _normalize_timestamp(payload.get("valid_at"))
        invalid_at = _normalize_timestamp(payload.get("invalid_at"))
        if valid_at and invalid_at:
            valid_dt = datetime.fromisoformat(valid_at.replace("Z", "+00:00"))
            invalid_dt = datetime.fromisoformat(invalid_at.replace("Z", "+00:00"))
            if invalid_dt <= valid_dt:
                raise ValueError("invalid_at must be later than valid_at")
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        return TemporalAnnotation(
            reference_time=reference_time,
            status="invalid_output",
            error=str(exc),
        )

    return TemporalAnnotation(
        valid_at=valid_at,
        invalid_at=invalid_at,
        reference_time=reference_time,
        status="ok" if valid_at or invalid_at else "no_temporal",
    )


@dataclass
class AMemNoLinkTemporalConfig(AMemNoLinkReadConfig):
    """No-link configuration with sidecar temporal extraction."""

    method_name: str = "amem_no_link_temporal"
    prompt_template: str = TEMPORAL_ANSWER_PROMPT
    temporal_extraction_enabled: bool = True
    temporal_extraction_max_tokens: int = 256
    temporal_extraction_retries: int = 1
    temporal_extraction_prompt: str = TEMPORAL_EXTRACTION_PROMPT


@dataclass
class AMemNoLinkTemporalPerQueryConfig(AMemNoLinkTemporalConfig):
    """TCR direct reader using per-question A-MEM expanded candidate counts."""

    method_name: str = "amem_no_link_temporal_per_query"
    candidate_counts_path: str | None = None


@dataclass
class AMemNoLinkTemporalDocumentQAConfig(AMemNoLinkReadDocumentQAConfig):
    """Document-QA configuration with the same temporal sidecar layer.

    The answer system prompt and template are intentionally inherited from
    ``AMemDocumentQAConfig``. Temporal information is added to retrieved note
    text/metadata, not by replacing the established document-QA prompt.
    """

    method_name: str = "amem_no_link_temporal_docqa"
    temporal_extraction_enabled: bool = True
    temporal_extraction_max_tokens: int = 256
    temporal_extraction_retries: int = 1
    temporal_extraction_prompt: str = TEMPORAL_EXTRACTION_PROMPT


@dataclass
class AMemTemporalConfig(AMemSnapshotConfig):
    """Baseline A-MEM reader with Zep-style temporal annotations.

    The temporal layer is shared with the no-link instance, while retrieval
    keeps the original A-MEM root-note plus linked-neighbor policy inherited
    from :class:`AMemSnapshotMethod`.
    """

    method_name: str = "amem_temporal"
    prompt_template: str = TEMPORAL_ANSWER_PROMPT
    temporal_extraction_enabled: bool = True
    temporal_extraction_max_tokens: int = 256
    temporal_extraction_retries: int = 1
    temporal_extraction_prompt: str = TEMPORAL_EXTRACTION_PROMPT


@dataclass
class AMemTemporalAmemPromptConfig(AMemTemporalConfig):
    """Linked TCR reader with temporal annotations and the original A-MEM prompt."""

    method_name: str = "amem_temporal_amem_prompt"
    prompt_template: str = "Based on the context: {memories}, write an answer in the form of a short phrase for the following question. Answer with exact words from the context whenever possible.\nQuestion: {question}\nShort answer:"


@dataclass
class AMemTemporalDocumentQAConfig(AMemSnapshotDocumentQAConfig):
    """Baseline A-MEM document-QA reader with temporal annotations."""

    method_name: str = "amem_temporal_docqa"
    temporal_extraction_enabled: bool = True
    temporal_extraction_max_tokens: int = 256
    temporal_extraction_retries: int = 1
    temporal_extraction_prompt: str = TEMPORAL_EXTRACTION_PROMPT


class _TemporalAMemMixin:
    """Add temporal extraction without changing the inherited read policy."""

    def __init__(self, config, answer_llm) -> None:
        super().__init__(config, answer_llm)
        self._temporal_annotations: dict[str, TemporalAnnotation] = {}

    def _temporal_snapshot_path(self, sample) -> Path | None:
        if not getattr(self.config, "memory_snapshot_dir", None):
            return None
        snapshot_path, _ = self._snapshot_paths(sample)
        return snapshot_path.with_suffix(".temporal.json")

    def _save_temporal_snapshot(self, sample) -> None:
        path = self._temporal_snapshot_path(sample)
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": 1,
            "sample_id": sample.sample_id or sample.qid,
            "annotations": {
                note_id: {
                    "valid_at": annotation.valid_at,
                    "invalid_at": annotation.invalid_at,
                    "reference_time": annotation.reference_time,
                    "status": annotation.status,
                    "error": annotation.error,
                }
                for note_id, annotation in self._temporal_annotations.items()
            },
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        self._last_prepare_stats["temporal_snapshot_mode"] = "save"
        self._last_prepare_stats["temporal_snapshot_path"] = str(path)

    def _load_temporal_snapshot(self, sample) -> bool:
        path = self._temporal_snapshot_path(sample)
        if path is None or not path.is_file():
            return False
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("format_version") != 1:
                return False
            if payload.get("sample_id") != (sample.sample_id or sample.qid):
                return False
            annotations = {}
            for note_id, value in (payload.get("annotations") or {}).items():
                if not isinstance(value, dict):
                    return False
                annotations[str(note_id)] = TemporalAnnotation(
                    valid_at=value.get("valid_at"),
                    invalid_at=value.get("invalid_at"),
                    reference_time=value.get("reference_time"),
                    status=str(value.get("status") or "no_temporal"),
                    error=value.get("error"),
                )
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            return False
        self._temporal_annotations = annotations
        self._last_prepare_stats.update(
            {
                "temporal_mode": "snapshot_load",
                "temporal_extraction_call_count": 0,
                "temporal_extraction_retry_count": 0,
                "temporal_extraction_failed_count": sum(
                    annotation.status in {"failed", "invalid_output"}
                    for annotation in annotations.values()
                ),
                "temporal_extraction_no_temporal_count": sum(
                    annotation.status == "no_temporal" for annotation in annotations.values()
                ),
                "temporal_extraction_prompt_tokens": 0,
                "temporal_extraction_completion_tokens": 0,
                "n_temporal_notes": sum(
                    annotation.has_temporal_info for annotation in annotations.values()
                ),
                "n_temporal_facts": 0,
                "n_temporal_version_updates": 0,
                "n_temporal_historical_facts": 0,
                "temporal_snapshot_mode": "load",
                "temporal_snapshot_path": str(path),
            }
        )
        return True

    def prepare_sample(self, sample) -> None:
        super().prepare_sample(sample)
        self._temporal_annotations = {}
        if not self.config.temporal_extraction_enabled:
            self._last_prepare_stats.update(
                {
                    "temporal_mode": "disabled",
                    "temporal_extraction_call_count": 0,
                    "temporal_extraction_retry_count": 0,
                    "temporal_extraction_failed_count": 0,
                    "temporal_extraction_no_temporal_count": 0,
                    "n_temporal_notes": 0,
                }
            )
            return
        if (
            getattr(self.config, "memory_snapshot_mode", "off") == "load"
            and self._load_temporal_snapshot(sample)
        ):
            return

        calls = 0
        retries = 0
        failed = 0
        no_temporal = 0
        temporal_notes = 0
        prompt_tokens = 0
        completion_tokens = 0

        for memory in self._all_memories():
            note_id = str(getattr(memory, "id", ""))
            reference_time = _parse_reference_time(getattr(memory, "timestamp", None))
            annotation = TemporalAnnotation(
                reference_time=reference_time,
                status="failed",
                error="temporal extraction unavailable",
            )
            attempts = max(0, int(self.config.temporal_extraction_retries)) + 1
            for attempt in range(attempts):
                try:
                    raw, used_prompt_tokens, used_completion_tokens = self._complete_temporal(
                        memory=str(getattr(memory, "content", "") or ""),
                        reference_time=reference_time,
                    )
                    calls += 1
                    prompt_tokens += used_prompt_tokens
                    completion_tokens += used_completion_tokens
                    annotation = parse_temporal_response(raw, reference_time=reference_time)
                    if annotation.status in {"ok", "no_temporal"}:
                        break
                except Exception as exc:
                    calls += 1
                    annotation = TemporalAnnotation(
                        reference_time=reference_time,
                        status="failed",
                        error=str(exc),
                    )
                if attempt + 1 < attempts:
                    retries += 1

            self._temporal_annotations[note_id] = annotation
            if annotation.status in {"failed", "invalid_output"}:
                failed += 1
            elif annotation.status == "no_temporal":
                no_temporal += 1
            if annotation.has_temporal_info:
                temporal_notes += 1

        self._last_prepare_stats.update(
            {
                "temporal_mode": "auto",
                "temporal_extraction_call_count": calls,
                "temporal_extraction_retry_count": retries,
                "temporal_extraction_failed_count": failed,
                "temporal_extraction_no_temporal_count": no_temporal,
                "temporal_extraction_prompt_tokens": prompt_tokens,
                "temporal_extraction_completion_tokens": completion_tokens,
                "n_temporal_notes": temporal_notes,
                "n_temporal_facts": 0,
                "n_temporal_version_updates": 0,
                "n_temporal_historical_facts": 0,
            }
        )
        if getattr(self.config, "memory_snapshot_mode", "off") == "save":
            self._save_temporal_snapshot(sample)

    def _complete_temporal(self, *, memory: str, reference_time: str | None) -> tuple[str, int, int]:
        prompt = self.config.temporal_extraction_prompt.format(
            memory=memory,
            reference_time=reference_time or "unknown",
        )
        controller = getattr(getattr(self.memory_system, "llm_controller", None), "llm", None)
        if hasattr(controller, "get_completion"):
            before_prompt = int(getattr(controller, "prompt_tokens", 0) or 0)
            before_completion = int(getattr(controller, "completion_tokens", 0) or 0)
            raw = controller.get_completion(
                prompt,
                response_format={"type": "json_object"},
                temperature=0.0,
            )
            return (
                raw,
                int(getattr(controller, "prompt_tokens", 0) or 0) - before_prompt,
                int(getattr(controller, "completion_tokens", 0) or 0) - before_completion,
            )

        # Snapshot-loaded I02 has no memory LLM controller. Use the benchmark
        # answer client as a safe fallback while retaining the same prompt.
        response = self.answer_llm.complete(
            prompt,
            max_tokens=self.config.temporal_extraction_max_tokens,
            temperature=0.0,
        )
        return response.text, response.prompt_tokens, response.completion_tokens

    def _format_memory_note(self, memory: Any) -> str:
        text = super()._format_memory_note(memory)
        annotation = self._temporal_annotations.get(str(getattr(memory, "id", "")))
        if annotation is None or not annotation.has_temporal_info:
            return text
        fields = []
        if annotation.reference_time:
            fields.append(f"observation_time: {annotation.reference_time}")
        if annotation.valid_at:
            fields.append(f"valid_at: {annotation.valid_at}")
        if annotation.invalid_at:
            fields.append(f"invalid_at: {annotation.invalid_at}")
        return f"{text}temporal information: {'; '.join(fields)}"

    def _retrieve_context(self, question: str):
        result = super()._retrieve_context(question)
        root_memories, context_memories, docs, context, source_id_groups, search_ms = result
        for document in docs:
            annotation = self._temporal_annotations.get(str(document.doc_id))
            if annotation is None:
                continue
            document.metadata.update(
                {
                    "temporal_status": annotation.status,
                    "temporal_reference_time": annotation.reference_time,
                    "valid_at": annotation.valid_at,
                    "invalid_at": annotation.invalid_at,
                }
            )
        return root_memories, context_memories, docs, context, source_id_groups, search_ms


class AMemNoLinkTemporalMethod(_TemporalAMemMixin, AMemNoLinkReadMethod):
    """No-link dense read plus Zep-style temporal annotations."""

    name = "amem_no_link_temporal"


class AMemNoLinkTemporalPerQueryMethod(AMemNoLinkTemporalMethod):
    """Direct TCR whose per-question candidate count comes from A-MEM traces."""

    name = "amem_no_link_temporal_per_query"

    def __init__(self, config: AMemNoLinkTemporalPerQueryConfig, answer_llm) -> None:
        super().__init__(config, answer_llm)
        if not config.candidate_counts_path:
            raise ValueError("candidate_counts_path is required for per-query TCR")
        with open(config.candidate_counts_path, encoding="utf-8") as handle:
            payload = json.load(handle)
        self._candidate_counts = payload.get("counts", payload)
        if not isinstance(self._candidate_counts, dict) or not self._candidate_counts:
            raise ValueError("candidate count file must contain a non-empty qid-to-count mapping")
        self._active_qid: str | None = None

    def _direct_candidate_limit(self) -> int:
        key = f"{self._active_sample_id}::{self._active_qid}"
        if key not in self._candidate_counts:
            raise KeyError(f"No A-MEM expanded candidate count for sample/qid={key!r}")
        count = int(self._candidate_counts[key])
        if count < self.config.top_k:
            raise ValueError(
                f"A-MEM expanded candidate count {count} for sample/qid={key!r} "
                f"is below top_k={self.config.top_k}"
            )
        return count

    def answer(self, query):
        self._active_qid = str(query.qid)
        self._active_sample_id = str(query.metadata.get("sample_id") or query.metadata.get("sample_qid") or "")
        try:
            answer, trace = super().answer(query)
            trace.extra["candidate_count_source"] = "a_mem_trace.n_context_memories"
            trace.extra["candidate_count_qid"] = self._active_qid
            trace.extra["candidate_count_sample_id"] = self._active_sample_id
            return answer, trace
        finally:
            self._active_qid = None
            self._active_sample_id = None


class AMemNoLinkTemporalDocumentQAMethod(
    _TemporalAMemMixin, AMemNoLinkReadDocumentQAMethod
):
    """No-link document-QA reader with Zep-style temporal annotations."""

    name = "amem_no_link_temporal_docqa"


class AMemTemporalMethod(_TemporalAMemMixin, AMemSnapshotMethod):
    """Baseline A-MEM root-plus-links read with temporal annotations."""

    name = "amem_temporal"


class AMemTemporalAmemPromptMethod(AMemTemporalMethod):
    """Linked TCR reader with temporal fields and the original A-MEM prompt."""

    name = "amem_temporal_amem_prompt"


class AMemTemporalDocumentQAMethod(
    _TemporalAMemMixin, AMemSnapshotDocumentQAMethod
):
    """Baseline A-MEM document-QA reader with temporal annotations."""

    name = "amem_temporal_docqa"
