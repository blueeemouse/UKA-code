"""SubQuery Decomposition RAG: decompose → retrieve per sub-query → merge → generate.

For multi-hop questions (e.g. HotpotQA), a single query often can't retrieve
all necessary evidence.  This method uses the LLM to decompose the original
question into 2-4 simpler sub-questions, retrieves top-k documents for each,
deduplicates and merges the results, then generates the final answer from the
combined evidence.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass

from ...core.method import RAGMethod
from ...core.types import Answer, Document, Query, Sample, Trace
from ...llm.base import LLMClient
from ...retrievers.dense import DenseRetriever


DECOMPOSE_SYSTEM = (
    "You are a question decomposition assistant. Break a complex question "
    "into 2-4 simple, self-contained sub-questions that together cover all "
    "the information needed to answer the original question. "
    "Return ONLY a JSON array of strings, e.g. [\"sub-q1\", \"sub-q2\"]."
)

DECOMPOSE_TEMPLATE = """Original question: {question}

Decompose the above question into 2-4 simple sub-questions. Return ONLY a JSON array of strings."""

ANSWER_SYSTEM = (
    "You are a precise question-answering assistant. Use ONLY the provided "
    "context to answer. If the answer is a named entity, date, number, or short "
    "phrase, reply with that span only (no extra words, no full sentences). "
    'Do not guess. If the context is insufficient to support an answer, reply only with "unknown".'
)

ANSWER_TEMPLATE = """Context:
{context}

Question: {question}
Answer:"""


def _parse_subqueries(text: str, original: str) -> list[str]:
    """Best-effort extraction of a JSON string-array from LLM output."""
    text = text.strip()
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group())
            if isinstance(parsed, list) and all(isinstance(s, str) for s in parsed):
                return [s.strip() for s in parsed if s.strip()]
        except json.JSONDecodeError:
            pass
    lines = [l.strip().lstrip("0123456789.-) ") for l in text.splitlines() if l.strip()]
    subs = [l for l in lines if l and l != original]
    if subs:
        return subs[:4]
    return [original]


@dataclass
class SubQueryRAGConfig:
    top_k: int = 5
    rerank_top_k: int | None = None
    chunk_mode: str = "paragraph"
    max_tokens: int = 128
    temperature: float = 0.0
    decompose_temperature: float = 0.0
    system_prompt: str = ANSWER_SYSTEM
    prompt_template: str = ANSWER_TEMPLATE
    method_name: str = "subquery_rag"


class SubQueryRAG(RAGMethod):
    name = "subquery_rag"
    requires_corpus_index = False

    def __init__(
        self,
        retriever: DenseRetriever,
        llm: LLMClient,
        config: SubQueryRAGConfig | None = None,
    ):
        self.retriever = retriever
        self.llm = llm
        self.config = config or SubQueryRAGConfig()

    def _chunk(self, docs: list[Document]) -> list[Document]:
        if self.config.chunk_mode == "paragraph":
            return list(docs)
        if self.config.chunk_mode == "sentence":
            chunks: list[Document] = []
            for d in docs:
                sents = d.metadata.get("sentences") or [d.text]
                for i, s in enumerate(sents):
                    s = (s or "").strip()
                    if not s:
                        continue
                    chunks.append(
                        Document(
                            doc_id=f"{d.doc_id}::{i}",
                            text=s,
                            title=d.title,
                            metadata={"parent_doc_id": d.doc_id, "sent_id": i},
                        )
                    )
            return chunks
        raise ValueError(f"Unknown chunk_mode: {self.config.chunk_mode}")

    def prepare_sample(self, sample: Sample) -> None:
        chunks = self._chunk(sample.context_docs)
        self.retriever.index_documents(chunks)

    def _decompose(self, question: str) -> tuple[list[str], str, int, int]:
        """Return sub-queries, raw output, and the decomposition call's usage."""
        prompt = DECOMPOSE_TEMPLATE.format(question=question)
        resp = self.llm.complete(
            prompt,
            system=DECOMPOSE_SYSTEM,
            max_tokens=256,
            temperature=self.config.decompose_temperature,
        )
        subs = _parse_subqueries(resp.text, question)
        return subs, resp.text, resp.prompt_tokens, resp.completion_tokens

    def _merge_docs(self, per_query_results: list[list[Document]], top_k: int) -> list[Document]:
        """Merge results from multiple sub-queries. Deduplicate by doc_id, keep max score."""
        seen: dict[str, Document] = {}
        for docs in per_query_results:
            for d in docs:
                existing = seen.get(d.doc_id)
                if existing is None or (d.score or 0) > (existing.score or 0):
                    seen[d.doc_id] = d
        merged = sorted(seen.values(), key=lambda x: x.score or 0, reverse=True)
        return merged[:top_k]

    def _format_context(self, docs: list[Document]) -> str:
        parts: list[str] = []
        for i, d in enumerate(docs, start=1):
            title = d.title or d.doc_id
            parts.append(f"[{i}] Title: {title}\n{d.text}")
        return "\n\n".join(parts)

    def answer(self, query: Query) -> tuple[Answer, Trace]:
        t0 = time.perf_counter()

        (
            sub_queries,
            decompose_raw,
            decompose_prompt_tokens,
            decompose_completion_tokens,
        ) = self._decompose(query.question)

        per_query_results: list[list[Document]] = []
        for sq in sub_queries:
            docs = self.retriever.search(sq, top_k=self.config.top_k)
            per_query_results.append(docs)

        final_top_k = self.config.rerank_top_k or self.config.top_k
        merged = self._merge_docs(per_query_results, top_k=final_top_k)

        context_str = self._format_context(merged)
        prompt = self.config.prompt_template.format(
            context=context_str, question=query.question
        )

        llm_t0 = time.perf_counter()
        resp = self.llm.complete(
            prompt,
            system=self.config.system_prompt,
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
        )
        llm_ms = (time.perf_counter() - llm_t0) * 1000.0

        total_ms = (time.perf_counter() - t0) * 1000.0
        trace = Trace(
            retrieved_docs=merged,
            reasoning_steps=[
                f"Decomposed into {len(sub_queries)} sub-queries: {sub_queries}",
            ],
            prompt=prompt,
            raw_completion=resp.text,
            token_usage={
                "prompt_tokens": decompose_prompt_tokens + resp.prompt_tokens,
                "completion_tokens": (
                    decompose_completion_tokens + resp.completion_tokens
                ),
            },
            latency_ms=total_ms,
            extra={
                "llm_latency_ms": llm_ms,
                "sub_queries": sub_queries,
                "decompose_raw": decompose_raw,
                "decompose_token_usage": {
                    "prompt_tokens": decompose_prompt_tokens,
                    "completion_tokens": decompose_completion_tokens,
                },
                "answer_token_usage": {
                    "prompt_tokens": resp.prompt_tokens,
                    "completion_tokens": resp.completion_tokens,
                },
                "per_subquery_doc_counts": [len(r) for r in per_query_results],
            },
        )
        return Answer(text=resp.text), trace
