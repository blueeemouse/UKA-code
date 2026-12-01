"""MemoryBank variant for question-specific reference-document QA.

This module is deliberately separate from :mod:`memorybank`.  The original
adapter models conversational pairs and personality; this adapter models each
source document as one memory unit and optionally adds an LLM-generated factual
summary of that same document.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from ...core.types import Answer, Document, Query, Sample, Trace
from .document_qa import (
    DOCUMENT_QA_ANSWER_PROMPT,
    DOCUMENT_QA_SYSTEM_PROMPT,
    format_document_qa_context,
    render_ingest_document,
    truncate_rendered_document,
)
from .memorybank import MemoryBankConfig, MemoryBankMemoryMethod


DOCUMENT_SUMMARY_SYSTEM_PROMPT = (
    "You summarize reference documents for factual question answering. "
    "Do not describe a personal conversation or infer a user's personality."
)

DOCUMENT_SUMMARY_PROMPT = (
    "Summarize the following reference document concisely for later factual "
    "question answering. Preserve named entities, dates, numbers, relations, "
    "and important qualifiers. Include only facts supported by the document.\n\n"
    "Reference document:\n{document}\n\nSummary:"
)


@dataclass
class MemoryBankDocumentQAConfig(MemoryBankConfig):
    """Document-QA settings; defaults do not affect conversation MemoryBank."""

    method_name: str = "memorybank_docqa"
    top_k: int = 5
    answer_system_prompt: str = DOCUMENT_QA_SYSTEM_PROMPT
    answer_prompt: str = DOCUMENT_QA_ANSWER_PROMPT
    summary_prompt_template: str = DOCUMENT_SUMMARY_PROMPT
    # Original MemoryBank's summary call uses max_tokens=400.
    summary_max_tokens: int = 400
    ingest_document_token_budget: int | None = None
    ingest_tokenizer_model: str | None = None


class MemoryBankDocumentQAMethod(MemoryBankMemoryMethod):
    """MemoryBank's summary-and-embedding pipeline over QA documents.

    For each non-empty source document, the candidate pool contains:

    * the rendered original document (exact evidence), and
    * one factual document summary (high-level evidence), if summarization
      succeeds.

    Both candidates carry the same source id and compete within one global
    top-k selection.  This intentionally preserves the method's retrieval
    semantics while making the two evidence forms auditable in the trace.
    """

    name = "memorybank_docqa"

    def __init__(self, config: MemoryBankDocumentQAConfig, answer_llm):
        if config.method_name == "memorybank":
            config = replace(config, method_name=self.name)
        super().__init__(config, answer_llm)
        self._memory_doc_types: list[str] = []

    def _ingest_tokenizer(self):
        budget = self.config.ingest_document_token_budget
        if budget is None:
            return None
        model = self.config.ingest_tokenizer_model or self.config.memory_llm_model
        if not hasattr(self, "_document_qa_ingest_tokenizer"):
            from transformers import AutoTokenizer

            self._document_qa_ingest_tokenizer = AutoTokenizer.from_pretrained(model)
        return self._document_qa_ingest_tokenizer

    def _call_memory_llm(
        self, user_content: str, system: str | None = None
    ) -> str:
        """Use the DocQA config instead of the parent hard-coded 400 tokens."""
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user_content})
        started = time.perf_counter()
        self._prepare_llm_call_count += 1
        try:
            response = self._memory_llm_client.chat.completions.create(
                model=self.config.memory_llm_model,
                messages=messages,
                temperature=self.config.memory_llm_temperature,
                max_tokens=self.config.summary_max_tokens,
                timeout=60,
                extra_body=self.config.memory_llm_extra_body or None,
            )
        except Exception:
            self._prepare_llm_usage_available = False
            raise
        finally:
            self._prepare_llm_latency_ms += (time.perf_counter() - started) * 1000.0
        usage = getattr(response, "usage", None)
        if usage is None:
            self._prepare_llm_usage_available = False
        else:
            self._prepare_llm_prompt_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
            self._prepare_llm_completion_tokens += int(
                getattr(usage, "completion_tokens", 0) or 0
            )
        try:
            return str(response.choices[0].message.content).strip()
        except Exception:
            return str(response).strip()

    def _summarize_document(self, document_text: str) -> str:
        prompt = self.config.summary_prompt_template.format(document=document_text)
        response = self._call_memory_llm(
            prompt,
            system=DOCUMENT_SUMMARY_SYSTEM_PROMPT,
        )
        return str(response or "").strip()

    def prepare_sample(self, sample: Sample) -> None:
        t0 = time.perf_counter()
        self._reset_prepare_llm_usage()
        tokenizer = self._ingest_tokenizer()
        memory_docs: list[str] = []
        source_ids: list[list[str]] = []
        doc_types: list[str] = []
        truncations: list[dict[str, Any]] = []
        summary_attempts = 0
        summary_successes = 0
        summary_failures: list[dict[str, str]] = []

        for source_rank, document in enumerate(sample.context_docs):
            if not document.text.strip():
                continue
            prepared, truncation = truncate_rendered_document(
                document,
                tokenizer=tokenizer,
                token_budget=self.config.ingest_document_token_budget,
            )
            if truncation is not None:
                truncations.append({**truncation, "source_rank": source_rank})
            rendered = render_ingest_document(prepared)
            doc_source_ids = [document.doc_id]

            memory_docs.append(rendered)
            source_ids.append(doc_source_ids)
            doc_types.append("document")

            summary_attempts += 1
            try:
                summary = self._summarize_document(rendered)
            except Exception as exc:
                summary = ""
                summary_failures.append(
                    {"source_id": document.doc_id, "error": repr(exc)}
                )
            if summary:
                memory_docs.append(f"Document {document.doc_id} Summary:\n{summary}")
                source_ids.append(doc_source_ids)
                doc_types.append("summary")
                summary_successes += 1

        if memory_docs:
            embeddings = self._embedder.encode(memory_docs, show_progress_bar=False)
            self._doc_embeddings = np.asarray(embeddings, dtype=np.float32)
        else:
            self._doc_embeddings = None

        self._current_sample_id = sample.sample_id or sample.qid
        self._memory_docs = memory_docs
        self._memory_doc_source_ids = source_ids
        self._memory_doc_session_dates = [None] * len(memory_docs)
        self._memory_doc_strengths = [1.0] * len(memory_docs)
        self._latest_session_date = None
        self._session_analyses = []
        self._memory_doc_types = doc_types
        self._last_prepare_stats = {
            "prepare_latency_ms": (time.perf_counter() - t0) * 1000.0,
            "input_mode": "document_qa",
            "n_source_documents": sum(
                1 for document in sample.context_docs if document.text.strip()
            ),
            "n_memory_docs": len(memory_docs),
            "n_original_document_memories": doc_types.count("document"),
            "n_summary_memories": doc_types.count("summary"),
            "summary_call_count": summary_attempts,
            "summary_success_count": summary_successes,
            "summary_failure_count": len(summary_failures),
            "summary_failures": summary_failures,
            "memory_candidate_policy": "original_document_and_factual_summary_compete_in_top_k",
            **self._prepare_llm_usage_metadata(),
            "ingest_document_token_budget": self.config.ingest_document_token_budget,
            "ingest_truncated_document_count": len(truncations),
            "ingest_truncations": truncations,
        }

    def answer(self, query: Query) -> tuple[Answer, Trace]:
        t0 = time.perf_counter()
        sample_id = str(query.metadata.get("sample_id") or self._current_sample_id or "sample")
        if self._doc_embeddings is None or not self._memory_docs:
            prompt = self.config.answer_prompt.format(
                context="No retrieved documents.", question=query.question
            )
            response = self.answer_llm.complete(
                prompt,
                system=self.config.answer_system_prompt,
                max_tokens=self.config.answer_max_tokens,
                temperature=self.config.temperature,
            )
            return Answer(text=response.text.strip()), Trace(
                retrieved_docs=[],
                prompt=prompt,
                raw_completion=response.text,
                token_usage={
                    "prompt_tokens": response.prompt_tokens,
                    "completion_tokens": response.completion_tokens,
                },
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                extra={"memory_empty": True, **self._last_prepare_stats},
            )

        search_t0 = time.perf_counter()
        query_embedding = np.asarray(
            self._embedder.encode([query.question], show_progress_bar=False)[0],
            dtype=np.float32,
        )
        doc_matrix = self._doc_embeddings
        denominator = np.maximum(
            np.linalg.norm(doc_matrix, axis=1) * max(np.linalg.norm(query_embedding), 1e-12),
            1e-12,
        )
        similarities = np.dot(doc_matrix, query_embedding) / denominator
        actual_top_k = min(max(int(self.config.top_k), 1), len(self._memory_docs))
        top_indices = np.argsort(-similarities)[:actual_top_k]
        search_ms = (time.perf_counter() - search_t0) * 1000.0

        docs: list[Document] = []
        for rank, index in enumerate(top_indices):
            index = int(index)
            docs.append(
                Document(
                    doc_id=f"memorybank_docqa:{sample_id}:{index}",
                    text=self._memory_docs[index],
                    score=float(similarities[index]),
                    metadata={
                        "source": "memorybank_docqa",
                        "memory_type": self._memory_doc_types[index],
                        "retrieval_rank": rank,
                        "doc_index": index,
                        "source_ids": self._memory_doc_source_ids[index],
                        "input_mode": "document_qa",
                    },
                )
            )
        context = format_document_qa_context(docs) or "No retrieved documents."
        prompt = self.config.answer_prompt.format(context=context, question=query.question)
        llm_t0 = time.perf_counter()
        response = self.answer_llm.complete(
            prompt,
            system=self.config.answer_system_prompt,
            max_tokens=self.config.answer_max_tokens,
            temperature=self.config.temperature,
        )
        llm_ms = (time.perf_counter() - llm_t0) * 1000.0
        return Answer(text=response.text.strip()), Trace(
            retrieved_docs=docs,
            prompt=prompt,
            raw_completion=response.text,
            token_usage={
                "prompt_tokens": response.prompt_tokens,
                "completion_tokens": response.completion_tokens,
            },
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            extra={
                "input_mode": "document_qa",
                "n_retrieved": len(docs),
                "n_retrieved_original_documents": sum(
                    doc.metadata.get("memory_type") == "document" for doc in docs
                ),
                "n_retrieved_summaries": sum(
                    doc.metadata.get("memory_type") == "summary" for doc in docs
                ),
                "memory_search_latency_ms": search_ms,
                "llm_latency_ms": llm_ms,
                **self._last_prepare_stats,
            },
        )
