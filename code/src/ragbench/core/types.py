from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Document:
    doc_id: str
    text: str
    title: str | None = None
    score: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Query:
    qid: str
    question: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Sample:
    qid: str
    question: str
    answers: list[str]
    supporting_doc_ids: list[str] = field(default_factory=list)
    context_docs: list[Document] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    sample_id: str | None = None
    qa_items: list[dict[str, Any]] = field(default_factory=list)
    conversation_turns: list[dict[str, Any]] = field(default_factory=list)

    def to_query(self) -> Query:
        return Query(qid=self.qid, question=self.question, metadata=dict(self.metadata))


@dataclass
class Answer:
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Trace:
    retrieved_docs: list[Document] = field(default_factory=list)
    reasoning_steps: list[str] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    prompt: str | None = None
    raw_completion: str | None = None
    token_usage: dict[str, int] = field(default_factory=dict)
    latency_ms: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)
