"""MemoryOS variant for per-question document QA.

The conversation-memory implementation remains untouched.  This adapter keeps
MemoryOS's short-term/page/session/long-term-fact hierarchy while treating each
source paragraph as a reference document rather than fabricating a dialogue,
user profile, assistant identity, or temporal conversation chain.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Any

from ...core.types import Answer, Document, Query, Sample, Trace
from .document_qa import (
    DOCUMENT_QA_ANSWER_PROMPT,
    DOCUMENT_QA_SYSTEM_PROMPT,
    format_document_qa_context,
    render_ingest_document,
    truncate_rendered_document,
)
from .memoryos import (
    MemoryOSConfig,
    MemoryOSMemoryMethod,
    _MemoryOSRuntime,
    _PageRecord,
    _dedupe,
    _fallback_keywords,
    _summary,
)


@dataclass
class MemoryOSDocumentQAConfig(MemoryOSConfig):
    """Document-QA-only settings; conversation MemoryOS defaults are unchanged."""

    top_k: int = 5
    ingest_document_token_budget: int | None = None
    ingest_tokenizer_model: str | None = None
    answer_system_prompt: str = DOCUMENT_QA_SYSTEM_PROMPT
    prompt_template: str = DOCUMENT_QA_ANSWER_PROMPT


class _DocumentQAMemoryOSRuntime(_MemoryOSRuntime):
    """MemoryOS state machine with document semantics for its LLM substeps."""

    def _extract_keywords(self, text: str) -> list[str]:
        if not text.strip():
            return []
        prompt = (
            "Extract up to three concise topical keywords or named entities from the "
            "following reference-document text. Return only comma-separated keywords.\n\n"
            + text
        )
        try:
            output = self._chat(
                prompt,
                system="You extract factual document topics for question answering.",
                temperature=0.0,
                max_tokens=64,
            )
            keywords = [item.strip() for item in output.split(",") if item.strip()]
            if keywords:
                return keywords[:3]
        except Exception:
            pass
        return _fallback_keywords(text, min(self.config.keyword_limit, 3))

    def _multi_summary(self, text: str) -> list[dict[str, Any]]:
        prompt = (
            "Analyze the following reference document(s) for factual question answering. "
            "Generate at most two topical summaries. Each item must contain `content` "
            "(a concise factual summary) and `keywords` (up to three entities/topics), "
            "as a JSON array. Output only the JSON array.\n\nReference documents:\n"
            + text
        )
        try:
            output = self._chat(
                prompt,
                system="You summarize reference documents faithfully. Keep only explicitly supported facts.",
                temperature=0.0,
                max_tokens=self.config.memory_llm_max_tokens,
            )
            from .memoryos import _load_json_from_output

            parsed = _load_json_from_output(output)
            if isinstance(parsed, list):
                normalized = []
                for item in parsed[:2]:
                    if not isinstance(item, dict):
                        continue
                    content = _summary(str(item.get("content") or ""), self.config.summary_chars)
                    keywords = item.get("keywords") or []
                    if isinstance(keywords, str):
                        keywords = [part.strip() for part in keywords.split(",") if part.strip()]
                    if content:
                        normalized.append(
                            {
                                "content": content,
                                "keywords": [str(item).strip() for item in keywords if str(item).strip()][:3],
                            }
                        )
                if normalized:
                    return normalized
        except Exception:
            pass
        return [{"content": _summary(text, self.config.summary_chars), "keywords": self._extract_keywords(text)}]

    def _evict_short_term(self) -> None:
        """Create pages without inventing assistant replies or sequential dialogue links."""
        evicted = []
        while len(self.short_term_memory) >= self.config.short_term_capacity:
            evicted.append(self.short_term_memory.pop(0))
            if len(self.short_term_memory) < self.config.short_term_capacity:
                break
        pages = []
        for message in evicted:
            text = message.user_input.strip()
            page = _PageRecord(
                self._next_page_id(),
                text,
                "",
                message.timestamp,
                self._embed(text),
                self._extract_keywords(text),
                list(message.source_ids),
            )
            # Document order is loader order, not an asserted discourse order.
            # Keep pre_page/next_page/meta_info unset; topic sessions remain active.
            pages.append(page)
        if not pages:
            return
        input_text = "\n\n".join(f"Reference document:\n{page.user_input}" for page in pages)
        for item in self._multi_summary(input_text):
            self._insert_pages(str(item.get("content") or ""), list(item.get("keywords") or []), pages)

    def _update_profile(self) -> None:
        """Replace profile/assistant analysis with factual long-term knowledge extraction."""
        if not self.sessions:
            return
        session = max(self.sessions.values(), key=lambda item: item.H_segment)
        if session.H_segment < self.config.heat_threshold:
            return
        pages = [page for page in session.details if not page.analyzed]
        if not pages:
            return
        source_ids = _dedupe([source_id for page in pages for source_id in page.source_ids])
        documents = "\n\n".join(f"Reference document:\n{page.user_input}" for page in pages)
        prompt = (
            "Extract atomic factual statements from the reference documents below for "
            "downstream question answering. Keep only facts explicitly supported by the "
            "documents. Preserve entities, dates, quantities, and relations. Output one "
            "fact per line, with no user profile, assistant identity, interpretation, or commentary.\n\n"
            + documents
        )
        try:
            output = self._chat(
                prompt,
                system="You are a faithful factual knowledge extraction engine.",
                temperature=0.0,
                max_tokens=self.config.memory_llm_max_tokens,
            )
        except Exception:
            output = _summary(documents, self.config.summary_chars)
        for fact in output.splitlines():
            self._add_knowledge(self.knowledge_base, fact.lstrip("-• ").strip(), source_ids)
        for page in pages:
            page.analyzed = True
        session.N_visit = 0
        session.L_interaction = 0
        session.R_recency = 1.0
        session.H_segment = 0.0

    def retrieve(self, query: str, top_k: int | None = None) -> dict[str, Any]:
        """Keep MemoryOS retrieval scoring but render only factual document evidence."""
        top_k = top_k or self.config.top_k
        page_hits = []
        for item in self._search_sessions(query):
            page_hits.extend(item["matched_pages"])
        page_hits.sort(key=lambda item: item[1], reverse=True)
        top_pages = page_hits[: self.config.queue_capacity]
        entries: list[dict[str, Any]] = []
        seen: set[str] = set()
        for item in self._search_knowledge(query):
            text = item.knowledge
            if text and text not in seen:
                entries.append(
                    {
                        "text": text,
                        "block_type": "long-term-factual-knowledge",
                        "source_ids": item.source_ids,
                    }
                )
                seen.add(text)
        retrieval_queue = []
        for page, score in top_pages:
            text = page.user_input
            if text and text not in seen:
                entries.append(
                    {
                        "text": text,
                        "block_type": "reference-document-memory",
                        "source_ids": page.source_ids,
                        "page_id": page.page_id,
                        "score": score,
                    }
                )
                seen.add(text)
            retrieval_queue.append(
                {
                    "page_id": page.page_id,
                    "document_text": page.user_input,
                    "timestamp": page.timestamp,
                    "score": score,
                    "source_ids": page.source_ids,
                }
            )
        return {
            "entries": entries[:top_k],
            "combined_texts": [entry["text"] for entry in entries[:top_k]],
            "retrieval_queue": retrieval_queue,
            # Keep STM separate from factual retrieval. It is direct recent
            # document context and does not consume the QA top_k budget.
            "short_term_context": self._short_term_context(),
            "n_sessions": len(self.sessions),
            "n_knowledge": len(self.knowledge_base),
            "n_profiles": 0,
        }


class MemoryOSDocumentQAMethod(MemoryOSMemoryMethod):
    """MemoryOS over per-question source documents with factual QA semantics."""

    name = "memoryos_docqa"

    def __init__(self, config: MemoryOSDocumentQAConfig, answer_llm):
        if config.method_name == "memoryos":
            config = replace(config, method_name=self.name)
        super().__init__(config, answer_llm)

    def _ingest_tokenizer(self):
        budget = self.config.ingest_document_token_budget
        if budget is None:
            return None
        model = self.config.ingest_tokenizer_model or self.config.memory_llm_model
        if not hasattr(self, "_document_qa_ingest_tokenizer"):
            from transformers import AutoTokenizer

            self._document_qa_ingest_tokenizer = AutoTokenizer.from_pretrained(model)
        return self._document_qa_ingest_tokenizer

    def prepare_sample(self, sample: Sample) -> None:
        t0 = time.perf_counter()
        tokenizer = self._ingest_tokenizer()
        self._runtime = _DocumentQAMemoryOSRuntime(self.config)
        self._current_sample_id = sample.sample_id or sample.qid
        truncations = []
        add_count = 0
        for document in sample.context_docs:
            if not document.text.strip():
                continue
            prepared, truncation = truncate_rendered_document(
                document,
                tokenizer=tokenizer,
                token_budget=self.config.ingest_document_token_budget,
            )
            if truncation is not None:
                truncations.append(truncation)
            self._runtime.add_chunk(
                render_ingest_document(prepared),
                source_ids=[document.doc_id],
            )
            add_count += 1
        memory_prompt_tokens = self._runtime.prompt_tokens
        memory_completion_tokens = self._runtime.completion_tokens
        memory_total_tokens = memory_prompt_tokens + memory_completion_tokens
        self._last_prepare_stats = {
            "input_mode": "document_qa",
            "prepare_latency_ms": (time.perf_counter() - t0) * 1000.0,
            "memory_add_count": add_count,
            "n_memories": self._runtime.memory_count(),
            # Canonical prepare metadata consumed by all benchmark runners.
            "prepare_token_usage_available": self._runtime.token_usage_available,
            "prepare_token_usage_source": "memoryos_runtime_llm",
            "prepare_llm_call_count": self._runtime.llm_call_count,
            "prepare_llm_latency_ms": self._runtime.llm_latency_ms,
            "prepare_llm_prompt_tokens": memory_prompt_tokens,
            "prepare_llm_completion_tokens": memory_completion_tokens,
            "prepare_llm_total_tokens": memory_total_tokens,
            "retention_policy": self.config.retention_policy,
            "mid_term_capacity": self.config.mid_term_capacity,
            "mid_term_eviction_count": len(self._runtime.eviction_events),
            "mid_term_eviction_events": list(self._runtime.eviction_events),
            "ingest_document_token_budget": self.config.ingest_document_token_budget,
            "ingest_truncated_document_count": len(truncations),
            "ingest_truncations": truncations,
        }

    def _docs_from_retrieval(self, retrieval: dict[str, Any]) -> list[Document]:
        docs = super()._docs_from_retrieval(retrieval)
        for document in docs:
            # Page payloads intentionally retain the source heading used at
            # ingestion, so the shared QA formatter must not add it twice.
            document.metadata["document_qa_rendered"] = True
        return docs

    def answer(self, query: Query) -> tuple[Answer, Trace]:
        if self._runtime is None:
            raise RuntimeError("MemoryOSDocumentQAMethod.prepare_sample must be called before answer().")
        t0 = time.perf_counter()
        search_t0 = time.perf_counter()
        retrieval = self._runtime.retrieve(query.question, top_k=self.config.top_k)
        docs = self._docs_from_retrieval(retrieval)
        search_ms = (time.perf_counter() - search_t0) * 1000.0
        context_sections = []
        short_term_context = self._format_short_term_context(retrieval)
        if short_term_context:
            context_sections.append("Recent short-term document context:\n" + short_term_context)
        retrieved_context = format_document_qa_context(docs)
        if retrieved_context:
            context_sections.append("Retrieved document evidence:\n" + retrieved_context)
        context = "\n\n".join(context_sections) or "No memory context."
        prompt = self.config.prompt_template.format(context=context, question=query.question)
        llm_t0 = time.perf_counter()
        response = self.answer_llm.complete(
            prompt,
            system=self.config.answer_system_prompt,
            max_tokens=self.config.answer_max_tokens,
            temperature=self.config.temperature,
        )
        llm_ms = (time.perf_counter() - llm_t0) * 1000.0
        return Answer(text=response.text.strip(), metadata={"method": self.name}), Trace(
            retrieved_docs=docs,
            reasoning_steps=[
                f"MemoryOS returned {len(docs)} retrieved factual evidence blocks and "
                f"{len(retrieval.get('short_term_context') or [])} direct short-term context blocks"
            ],
            prompt=prompt,
            raw_completion=response.text,
            token_usage={
                "prompt_tokens": response.prompt_tokens,
                "completion_tokens": response.completion_tokens,
            },
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            extra={
                **self._last_prepare_stats,
                "search_latency_ms": search_ms,
                "llm_latency_ms": llm_ms,
                "n_retrieved": len(docs),
                "n_short_term_context": len(retrieval.get("short_term_context") or []),
                "retrieved_source_id_groups": [doc.metadata.get("source_ids", []) for doc in docs],
                "short_term_source_id_groups": [
                    item.get("source_ids", [])
                    for item in retrieval.get("short_term_context", [])
                    if item.get("source_ids")
                ],
                "memoryos_n_sessions": retrieval.get("n_sessions"),
                "memoryos_n_knowledge": retrieval.get("n_knowledge"),
                "memoryos_n_profiles": 0,
                "memoryos_document_links_enabled": False,
                "memoryos_profile_enabled": False,
                "memoryos_assistant_knowledge_enabled": False,
            },
        )
