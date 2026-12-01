"""Shared text formatting for timestamp-aware conversation loaders."""

from __future__ import annotations


def format_timestamped_turn(
    speaker: object,
    content: str,
    timestamp: object,
) -> str:
    """Format one conversation turn with its source session timestamp.

    The benchmark timestamp is session-level, but the normalized loaders expose
    it on every turn. Repeating it here keeps turn-level RAG documents
    timestamp-aware after indexing and retrieval.
    """

    speaker_text = str(speaker or "").strip()
    content_text = str(content or "").strip()
    turn_text = f"{speaker_text}: {content_text}" if speaker_text else content_text
    timestamp_text = str(timestamp or "").strip()
    if not timestamp_text:
        return turn_text
    return f"[Session time: {timestamp_text}]\n{turn_text}".strip()
