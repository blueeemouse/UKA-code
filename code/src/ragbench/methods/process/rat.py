"""RAT: Retrieval-Augmented Thoughts for local-evidence QA.

The original RAT pipeline drafts a multi-paragraph answer, generates a search
query for each accumulated thought, retrieves web evidence, and revises the
answer step by step.  This benchmark adaptation keeps that control flow but
binds retrieval to the sample's local context documents for fair comparison.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

from ...core.method import RAGMethod
from ...core.types import Answer, Document, Query, Sample, Trace
from ...llm.base import LLMClient
from ...retrievers.dense import DenseRetriever


DRAFT_SYSTEM = (
    "You are a careful question-answering assistant. Draft a concise, structured "
    "answer plan for the question. Use separate short paragraphs for distinct "
    "facts or reasoning steps. Do not include unsupported details."
)

DRAFT_TEMPLATE = """Question: {question}

Draft a concise answer plan in {num_steps} short paragraphs."""

QUERY_SYSTEM = (
    "You are a retrieval query generator. Given the original question and the "
    "current draft, write one short factual search query that would retrieve "
    "evidence needed to verify or improve the latest part of the draft. "
    "Return only the query."
)

QUERY_TEMPLATE = """Question: {question}

Current draft:
{draft}

Retrieval query:"""

REVISE_SYSTEM = (
    "You revise draft answers using only the provided evidence. Correct errors, "
    "add missing evidence-backed details, and remove unsupported claims. Keep the "
    "draft concise and focused on answering the question."
)

REVISE_TEMPLATE = """Evidence:
{context}

Question: {question}

Current draft:
{draft}

Revised draft:"""

FINAL_SYSTEM = (
    "You are a precise question-answering assistant. Use only the revised draft "
    "and evidence. If the answer is a named entity, date, number, or short phrase, "
    "reply with that span only and no extra words. If a short phrase is not enough, "
    "answer in one concise sentence."
)

FINAL_TEMPLATE = """Evidence:
{context}

Revised draft:
{draft}

Question: {question}
Answer:"""


def _split_draft(text: str, max_steps: int) -> list[str]:
    """Split a draft into thought units without relying on model-specific markup."""
    cleaned = text.strip()
    if not cleaned:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()]
    if len(paragraphs) <= 1:
        lines = [
            re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line).strip()
            for line in cleaned.splitlines()
            if line.strip()
        ]
        paragraphs = [line for line in lines if line]

    if len(paragraphs) <= 1:
        sentences = re.split(r"(?<=[.!?])\s+", cleaned)
        paragraphs = [s.strip() for s in sentences if s.strip()]

    return paragraphs[:max_steps] or [cleaned]


@dataclass
class RATConfig:
    top_k: int = 3
    chunk_mode: str = "paragraph"
    max_steps: int = 4
    draft_tokens: int = 384
    query_tokens: int = 64
    revise_tokens: int = 512
    final_tokens: int = 128
    temperature: float = 0.0
    draft_temperature: float = 0.2
    method_name: str = "rat"
    answer_max_tokens: int | None = None
    final_answer_input_budget_tokens: int | None = None

    def __post_init__(self) -> None:
        if self.answer_max_tokens is not None:
            self.final_tokens = self.answer_max_tokens
        if self.final_answer_input_budget_tokens is not None:
            raise ValueError("main RAT does not support final_answer_input_budget_tokens")


class RAT(RAGMethod):
    """Retrieval-Augmented Thoughts adapted to sample-local evidence."""

    name = "rat"
    requires_corpus_index = False

    def __init__(
        self,
        retriever: DenseRetriever,
        llm: LLMClient,
        config: RATConfig | None = None,
    ):
        self.retriever = retriever
        self.llm = llm
        self.config = config or RATConfig()

    def _chunk(self, docs: list[Document]) -> list[Document]:
        if self.config.chunk_mode == "paragraph":
            return list(docs)
        if self.config.chunk_mode == "sentence":
            chunks: list[Document] = []
            for d in docs:
                sentences = d.metadata.get("sentences") or [d.text]
                for i, sentence in enumerate(sentences):
                    sentence = (sentence or "").strip()
                    if not sentence:
                        continue
                    chunks.append(
                        Document(
                            doc_id=f"{d.doc_id}::{i}",
                            text=sentence,
                            title=d.title,
                            metadata={"parent_doc_id": d.doc_id, "sent_id": i},
                        )
                    )
            return chunks
        raise ValueError(f"Unknown chunk_mode: {self.config.chunk_mode}")

    def prepare_sample(self, sample: Sample) -> None:
        self.retriever.index_documents(self._chunk(sample.context_docs))

    def _format_context(self, docs: list[Document]) -> str:
        parts: list[str] = []
        for i, doc in enumerate(docs, start=1):
            title = doc.title or doc.doc_id
            parts.append(f"[{i}] Title: {title}\n{doc.text}")
        return "\n\n".join(parts)

    def _add_usage(self, usage: dict[str, int], prompt_tokens: int, completion_tokens: int) -> None:
        usage["prompt_tokens"] += int(prompt_tokens or 0)
        usage["completion_tokens"] += int(completion_tokens or 0)

    def answer(self, query: Query) -> tuple[Answer, Trace]:
        t0 = time.perf_counter()
        usage = {"prompt_tokens": 0, "completion_tokens": 0}
        tool_calls: list[dict[str, object]] = []
        reasoning_steps: list[str] = []
        retrieved_by_id: dict[str, Document] = {}

        draft_prompt = DRAFT_TEMPLATE.format(
            question=query.question,
            num_steps=self.config.max_steps,
        )
        draft_resp = self.llm.complete(
            draft_prompt,
            system=DRAFT_SYSTEM,
            max_tokens=self.config.draft_tokens,
            temperature=self.config.draft_temperature,
        )
        self._add_usage(usage, draft_resp.prompt_tokens, draft_resp.completion_tokens)

        draft_parts = _split_draft(draft_resp.text, self.config.max_steps)
        answer_draft = ""
        revise_raw: list[str] = []
        generated_queries: list[str] = []

        for i, part in enumerate(draft_parts, start=1):
            answer_draft = f"{answer_draft}\n\n{part}".strip()

            query_prompt = QUERY_TEMPLATE.format(
                question=query.question,
                draft=answer_draft,
            )
            query_resp = self.llm.complete(
                query_prompt,
                system=QUERY_SYSTEM,
                max_tokens=self.config.query_tokens,
                temperature=self.config.temperature,
            )
            self._add_usage(usage, query_resp.prompt_tokens, query_resp.completion_tokens)
            retrieval_query = query_resp.text.strip().splitlines()[0].strip('" ')
            if not retrieval_query:
                retrieval_query = query.question
            generated_queries.append(retrieval_query)

            docs = self.retriever.search(retrieval_query, top_k=self.config.top_k)
            for doc in docs:
                retrieved_by_id[doc.doc_id] = doc

            context = self._format_context(docs)
            revise_prompt = REVISE_TEMPLATE.format(
                context=context,
                question=query.question,
                draft=answer_draft,
            )
            revise_resp = self.llm.complete(
                revise_prompt,
                system=REVISE_SYSTEM,
                max_tokens=self.config.revise_tokens,
                temperature=self.config.temperature,
            )
            self._add_usage(usage, revise_resp.prompt_tokens, revise_resp.completion_tokens)
            answer_draft = revise_resp.text.strip() or answer_draft
            revise_raw.append(revise_resp.text)
            reasoning_steps.append(
                f"Step {i}: generated query {retrieval_query!r}, retrieved {len(docs)} docs, revised draft."
            )
            tool_calls.append(
                {
                    "step": i,
                    "tool": "local_context_search",
                    "query": retrieval_query,
                    "doc_ids": [doc.doc_id for doc in docs],
                }
            )

        final_docs = list(retrieved_by_id.values())[: max(self.config.top_k, 1) * self.config.max_steps]
        final_context = self._format_context(final_docs)
        final_prompt = FINAL_TEMPLATE.format(
            context=final_context,
            draft=answer_draft,
            question=query.question,
        )
        final_resp = self.llm.complete(
            final_prompt,
            system=FINAL_SYSTEM,
            max_tokens=self.config.final_tokens,
            temperature=self.config.temperature,
        )
        self._add_usage(usage, final_resp.prompt_tokens, final_resp.completion_tokens)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        trace = Trace(
            retrieved_docs=final_docs,
            reasoning_steps=reasoning_steps,
            tool_calls=tool_calls,
            prompt=final_prompt,
            raw_completion=final_resp.text,
            token_usage=usage,
            latency_ms=latency_ms,
            extra={
                "draft": draft_resp.text,
                "draft_parts": draft_parts,
                "generated_queries": generated_queries,
                "revisions": revise_raw,
                "revised_draft": answer_draft,
            },
        )
        return Answer(text=final_resp.text), trace
