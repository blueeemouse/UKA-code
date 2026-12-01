"""Retrieval recall metrics for memory benchmarks.

This module computes Recall@K over source-id groups, supporting both
turn-level (LoCoMo) and session-level (LongMemEval) gold evidence.

The core formula (aligned with MemoryData's ``_calculate_source_id_recall_metrics``):

    recall@k = |covered_source_ids ∩ gold_source_ids| / |gold_source_ids|

where ``covered_source_ids`` is the union of source-id groups from the
top-k retrieved documents.

For LongMemEval, where gold evidence is session-level but ``source_ids``
are turn-level (``{session_id}:{turn_index}``), a session-level adapter
extracts the session prefix before matching.

Additionally, for LongMemEval turn-level recall, a text-matching approach
(aligned with MemoryData's ``memoryagentbench_longmemeval_recall.py``) is
provided. This is needed because LME's original dataset has no turn-level
id — gold evidence is only ``answer_session_ids`` (session-level). The
text-matching approach synthesizes turn-level gold by identifying user
turns within gold sessions, then matches retrieved text against those
turns via normalized substring/anchor matching.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Sequence


# ---------------------------------------------------------------------------
# Text normalization and anchor building (aligned with MemoryData)
# ---------------------------------------------------------------------------

_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_SPACE_RE = re.compile(r"\s+([,.;:!?])")

_PUNCT_TRANSLATION = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u00a0": " ",
    }
)


def normalize_text(text: object) -> str:
    """Normalize text for substring matching (aligned with MemoryData)."""
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    text = text.translate(_PUNCT_TRANSLATION)
    text = text.replace("\r", "\n")
    text = _WHITESPACE_RE.sub(" ", text.lower()).strip()
    text = _PUNCT_SPACE_RE.sub(r"\1", text)
    return text


def build_text_anchors(
    normalized_text: str,
    min_anchor_tokens: int = 8,
    max_anchors: int = 5,
) -> list[str]:
    """Build text anchors from a normalized text for substring matching.

    Aligned with MemoryData's ``build_text_anchors``: extract several
    fixed-position windows from the text to use as matching anchors.
    """
    tokens = normalized_text.split()
    if not tokens:
        return []
    if len(tokens) <= max(2 * min_anchor_tokens, 16):
        return [normalized_text]

    window = min(16, max(min_anchor_tokens, len(tokens) // 4))
    candidate_starts = [
        0,
        max(0, len(tokens) // 4 - window // 2),
        max(0, len(tokens) // 2 - window // 2),
        max(0, (3 * len(tokens)) // 4 - window // 2),
        max(0, len(tokens) - window),
    ]
    anchors: list[str] = []
    seen: set[str] = set()
    for start in candidate_starts:
        anchor = " ".join(tokens[start : start + window]).strip()
        if len(anchor) < 24 or anchor in seen:
            continue
        anchors.append(anchor)
        seen.add(anchor)
        if len(anchors) >= max_anchors:
            break
    if not anchors:
        anchors.append(normalized_text)
    return anchors


# ---------------------------------------------------------------------------
# Basic source-id utilities
# ---------------------------------------------------------------------------


def normalize_source_ids(values: Sequence[str] | None) -> list[str]:
    if not values:
        return []
    return [str(v).strip() for v in values if str(v).strip()]


def dedupe_preserve_order(values: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for v in values:
        if v not in seen:
            seen.add(v)
            result.append(v)
    return result


def extract_session_id(turn_id: str) -> str:
    """Extract session-level id from a turn-level id.

    Turn-level id format: ``{session_id}:{turn_index}`` (e.g. ``answer_280352e9:4``).
    Session-level id: everything before the last ``:``.
    """
    if ":" in turn_id:
        return turn_id.rsplit(":", 1)[0]
    return turn_id


def calculate_recall_metrics(
    retrieved_source_id_groups: Sequence[Sequence[str]] | None,
    gold_source_ids: Sequence[str] | None,
    *,
    k_values: Sequence[int] = (1, 5, 10),
    session_level: bool = False,
) -> dict[str, float]:
    """Compute Recall@K over source-id groups.

    Args:
        retrieved_source_id_groups: A ranked list of source-id groups.
            Each group is the list of original turn/session ids covered
            by one retrieved document.
        gold_source_ids: Gold evidence ids (turn-level for LoCoMo,
            session-level for LongMemEval).
        k_values: K values for Recall@K.
        session_level: If True, extract session prefix from each source
            id before matching (for LongMemEval where source_ids are
            turn-level but gold is session-level).

    Returns:
        Dict mapping ``recall@{k}`` to float values. Empty dict if no
        gold ids.
    """
    gold = set(normalize_source_ids(gold_source_ids))
    if not gold:
        return {}

    groups: list[list[str]] = []
    for group in retrieved_source_id_groups or []:
        normalized = normalize_source_ids(group)
        if session_level:
            normalized = [extract_session_id(sid) for sid in normalized]
        groups.append(dedupe_preserve_order(normalized))

    if not groups:
        return {f"recall@{k}": 0.0 for k in k_values}

    max_k = len(groups)
    metrics: dict[str, float] = {}
    for k in k_values:
        effective_k = min(k, max_k)
        covered: set[str] = set()
        for group in groups[:effective_k]:
            covered.update(group)
        metrics[f"recall@{k}"] = len(covered & gold) / len(gold)

    return metrics


def calculate_recall_any_all(
    retrieved_source_id_groups: Sequence[Sequence[str]] | None,
    gold_source_ids: Sequence[str] | None,
    *,
    k_values: Sequence[int] = (1, 5, 10),
    session_level: bool = False,
) -> dict[str, float]:
    """Compute recall_any@K and recall_all@K.

    - ``recall_any@K``: 1.0 if any gold id is covered by top-k results.
    - ``recall_all@K``: 1.0 if all gold ids are covered by top-k results.
    - ``coverage@K``: fraction of gold ids covered by top-k results
      (same as ``recall@K``).

    This aligns with MemoryData's LongMemEval recall formulation
    (``compute_prefix_metrics`` in ``memoryagentbench_longmemeval_recall.py``).
    """
    gold = set(normalize_source_ids(gold_source_ids))
    if not gold:
        return {}

    groups: list[list[str]] = []
    for group in retrieved_source_id_groups or []:
        normalized = normalize_source_ids(group)
        if session_level:
            normalized = [extract_session_id(sid) for sid in normalized]
        groups.append(dedupe_preserve_order(normalized))

    if not groups:
        result = {}
        for k in k_values:
            result[f"recall_any@{k}"] = 0.0
            result[f"recall_all@{k}"] = 0.0
            result[f"coverage@{k}"] = 0.0
        return result

    max_k = len(groups)
    metrics: dict[str, float] = {}
    for k in k_values:
        effective_k = min(k, max_k)
        covered: set[str] = set()
        for group in groups[:effective_k]:
            covered.update(group)
        covered_gold = covered & gold
        metrics[f"recall_any@{k}"] = float(bool(covered_gold))
        metrics[f"recall_all@{k}"] = float(gold.issubset(covered))
        metrics[f"coverage@{k}"] = len(covered_gold) / len(gold)

    return metrics


def extract_source_id_groups_from_trace(
    trace_record: dict[str, Any],
) -> list[list[str]]:
    """Extract source-id groups from a trace record's retrieved_docs.

    Each retrieved document should have ``metadata.source_ids`` (a list
    of original turn/session ids). Documents without source_ids contribute
    an empty group.
    """
    docs = trace_record.get("retrieved_docs") or []
    groups: list[list[str]] = []
    for doc in docs:
        if not isinstance(doc, dict):
            continue
        metadata = doc.get("metadata") or {}
        source_ids = metadata.get("source_ids") or []
        if isinstance(source_ids, list):
            groups.append([str(sid) for sid in source_ids if str(sid).strip()])
        else:
            groups.append([])
    return groups


def extract_doc_ids_from_trace(
    trace_record: dict[str, Any],
) -> list[str]:
    """Extract doc_id list from a trace record's retrieved_docs.

    Used for RAG methods where ``doc_id`` directly equals the gold id
    (e.g. LoCoMo dia_id or HotpotQA title).
    """
    docs = trace_record.get("retrieved_docs") or []
    return [
        str(doc.get("doc_id", "")).strip()
        for doc in docs
        if isinstance(doc, dict) and doc.get("doc_id")
    ]


def extract_session_ids_from_trace(
    trace_record: dict[str, Any],
) -> list[str]:
    """Extract session_id list from a trace record's retrieved_docs metadata.

    Used for RAG methods on LongMemEval, where ``metadata.session_id``
    directly matches gold ``answer_session_ids``.
    """
    docs = trace_record.get("retrieved_docs") or []
    return [
        str(doc.get("metadata", {}).get("session_id", "")).strip()
        for doc in docs
        if isinstance(doc, dict) and doc.get("metadata", {}).get("session_id")
    ]


# ---------------------------------------------------------------------------
# Text-matching turn-level recall for LongMemEval
# (aligned with MemoryData's memoryagentbench_longmemeval_recall.py)
# ---------------------------------------------------------------------------

def build_lme_gold_index(
    haystack_session_ids: list[str],
    haystack_sessions: list[list[dict[str, Any]]],
    answer_session_ids: list[str],
    *,
    min_anchor_tokens: int = 8,
    max_anchors_per_turn: int = 5,
) -> dict[str, Any]:
    """Build gold index for LongMemEval turn-level text-matching recall.

    This follows MemoryData's ``build_longmemeval_gold_index``:
    - Gold sessions = sessions whose id is in ``answer_session_ids``.
    - Gold turns = user turns (role=="user") within gold sessions.
    - Each gold turn gets a corpus id and text anchors for matching.

    Args:
        haystack_session_ids: Session ids from the original LME record.
        haystack_sessions: Session turn lists, parallel to session_ids.
        answer_session_ids: Gold session ids (``answer_session_ids`` field).
        min_anchor_tokens: Minimum token window for text anchors.
        max_anchors_per_turn: Maximum anchors generated per user turn.

    Returns:
        Dict with ``gold_turn_ids``, ``gold_session_ids``, and
        ``turn_records`` (list of dicts with corpus ids, normalized text,
        and anchors).
    """
    gold_session_set = set(normalize_source_ids(answer_session_ids))

    turn_records: list[dict[str, Any]] = []
    gold_turn_ids: set[str] = set()
    gold_session_ids: set[str] = set()

    for raw_session_id, session_turns in zip(haystack_session_ids, haystack_sessions):
        if not isinstance(session_turns, list):
            continue
        session_corpus_id = raw_session_id
        if session_corpus_id in gold_session_set:
            gold_session_ids.add(session_corpus_id)

        for turn_index, turn in enumerate(session_turns, start=1):
            if not isinstance(turn, dict):
                continue
            if turn.get("role") != "user":
                continue
            turn_corpus_id = f"{raw_session_id}_{turn_index}"
            if session_corpus_id in gold_session_set:
                gold_turn_ids.add(turn_corpus_id)

            normalized_turn = normalize_text(turn.get("content", ""))
            turn_records.append(
                {
                    "turn_corpus_id": turn_corpus_id,
                    "session_corpus_id": session_corpus_id,
                    "normalized_text": normalized_turn,
                    "anchors": build_text_anchors(
                        normalized_turn,
                        min_anchor_tokens=min_anchor_tokens,
                        max_anchors=max_anchors_per_turn,
                    ),
                }
            )

    return {
        "gold_turn_ids": gold_turn_ids,
        "gold_session_ids": gold_session_ids,
        "turn_records": turn_records,
    }


def match_text_to_gold(
    text: object,
    turn_records: list[dict[str, Any]],
) -> tuple[set[str], set[str]]:
    """Match a retrieved text against gold turn records.

    Aligned with MemoryData's ``match_paragraph_to_gold``:
    - Short turns (<=128 chars): exact substring match.
    - Longer turns: anchor-based substring match.

    Returns:
        Tuple of (matched_turn_ids, matched_session_ids).
    """
    normalized = normalize_text(text)
    matched_turn_ids: set[str] = set()
    matched_session_ids: set[str] = set()
    if not normalized:
        return matched_turn_ids, matched_session_ids

    for record in turn_records:
        normalized_turn = record["normalized_text"]
        if not normalized_turn:
            continue

        matched = False
        if len(normalized_turn) <= 128 and normalized_turn in normalized:
            matched = True
        elif any(anchor in normalized for anchor in record["anchors"]):
            matched = True

        if matched:
            matched_turn_ids.add(record["turn_corpus_id"])
            matched_session_ids.add(record["session_corpus_id"])

    return matched_turn_ids, matched_session_ids


def calculate_text_match_recall(
    retrieved_texts: list[str],
    gold_index: dict[str, Any],
    *,
    k_values: Sequence[int] = (1, 5, 10),
) -> dict[str, float]:
    """Compute turn-level and session-level recall via text matching.

    This is the text-matching approach aligned with MemoryData's
    ``compute_prefix_metrics``. Each retrieved text is matched against
    gold turn records, producing matched turn-id and session-id sets.
    Recall@K is then computed as prefix coverage.

    Returns metrics prefixed with ``text_turn_`` and ``text_session_``
    to distinguish from id-based recall.
    """
    gold_turn_ids: set[str] = gold_index["gold_turn_ids"]
    gold_session_ids: set[str] = gold_index["gold_session_ids"]
    turn_records: list[dict[str, Any]] = gold_index["turn_records"]

    turn_groups: list[set[str]] = []
    session_groups: list[set[str]] = []

    for text in retrieved_texts:
        matched_turns, matched_sessions = match_text_to_gold(text, turn_records)
        turn_groups.append(matched_turns)
        session_groups.append(matched_sessions)

    metrics: dict[str, float] = {}

    for prefix, groups, gold in [
        ("text_turn", turn_groups, gold_turn_ids),
        ("text_session", session_groups, gold_session_ids),
    ]:
        if not gold:
            for k in k_values:
                metrics[f"{prefix}_recall_any@{k}"] = 0.0
                metrics[f"{prefix}_recall_all@{k}"] = 0.0
                metrics[f"{prefix}_coverage@{k}"] = 0.0
            continue

        max_k = len(groups)
        for k in k_values:
            effective_k = min(k, max_k) if max_k > 0 else 0
            covered: set[str] = set()
            for group in groups[:effective_k]:
                covered.update(group)
            covered_gold = covered & gold
            metrics[f"{prefix}_recall_any@{k}"] = float(bool(covered_gold))
            metrics[f"{prefix}_recall_all@{k}"] = float(gold.issubset(covered))
            metrics[f"{prefix}_coverage@{k}"] = len(covered_gold) / len(gold)

    return metrics


def extract_retrieved_texts_from_trace(
    trace_record: dict[str, Any],
) -> list[str]:
    """Extract text list from a trace record's retrieved_docs.

    Used for text-matching recall where we need the actual text content
    of retrieved documents.
    """
    docs = trace_record.get("retrieved_docs") or []
    return [
        str(doc.get("text", ""))
        for doc in docs
        if isinstance(doc, dict) and doc.get("text")
    ]


# ---------------------------------------------------------------------------
# Text-matching recall for LoCoMo
# (turn-level gold: check if retrieved text contains gold turn content)
# ---------------------------------------------------------------------------


def build_locomo_gold_index(
    conversation_turns: list[dict[str, Any]],
    supporting_doc_ids: list[str],
) -> dict[str, Any]:
    """Build gold index for LoCoMo text-matching recall.

    Unlike LongMemEval (where gold is session-level and all user turns
    from gold sessions are indexed), LoCoMo gold is turn-level: only the
    specific turns whose ``turn_id`` (dia_id) appears in
    ``supporting_doc_ids`` are gold.

    The returned index is compatible with :func:`calculate_text_match_recall`
    so the same scoring pipeline works for both benchmarks.

    Args:
        conversation_turns: Turn records from the LoCoMo loader, each
            with ``turn_id`` (dia_id), ``content``, and ``session_id``.
        supporting_doc_ids: Gold evidence dia_ids (e.g. ``["D1:3"]``).

    Returns:
        Dict with ``gold_turn_ids``, ``gold_session_ids``, and
        ``turn_records`` (only gold turns, not all turns).
    """
    gold_set = set(normalize_source_ids(supporting_doc_ids))

    turn_records: list[dict[str, Any]] = []
    gold_turn_ids: set[str] = set()
    gold_session_ids: set[str] = set()

    for turn in conversation_turns or []:
        turn_id = str(turn.get("turn_id") or turn.get("dia_id") or "")
        if not turn_id or turn_id not in gold_set:
            continue
        normalized_turn = normalize_text(
            turn.get("content") or turn.get("text") or ""
        )
        session_id = str(turn.get("session_id") or "")
        gold_turn_ids.add(turn_id)
        gold_session_ids.add(session_id)
        turn_records.append(
            {
                "turn_corpus_id": turn_id,
                "session_corpus_id": session_id,
                "normalized_text": normalized_turn,
                "anchors": build_text_anchors(normalized_turn),
            }
        )

    return {
        "gold_turn_ids": gold_turn_ids,
        "gold_session_ids": gold_session_ids,
        "turn_records": turn_records,
    }
