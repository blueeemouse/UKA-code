"""A-MEM variant for per-question document QA.

The conversation A-MEM adapter remains unchanged.  This variant converts each
source document into one neutral A-MEM note and uses a QA-specific answer
prompt.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Any

from ...core.types import Answer, Document, Query, Sample, Trace
from .amem import AMemConfig, AMemMemoryMethod
from .document_qa import (
    DOCUMENT_QA_ANSWER_PROMPT,
    DOCUMENT_QA_SYSTEM_PROMPT,
    document_turns,
    fit_document_qa_answer_prompt,
    render_ingest_document,
    truncate_rendered_document,
)


@dataclass
class AMemDocumentQAConfig(AMemConfig):
    """A-MEM document-QA-only ingestion guard.

    The budget is a conservative estimate for the visible rendered document;
    it intentionally does not claim to count A-MEM's private prompts.
    """

    top_k: int = 5
    ingest_document_token_budget: int | None = None
    ingest_tokenizer_model: str | None = None
    answer_system_prompt: str = DOCUMENT_QA_SYSTEM_PROMPT
    prompt_template: str = DOCUMENT_QA_ANSWER_PROMPT
    answer_input_budget_tokens: int | None = None
    answer_tokenizer_model: str | None = None


class AMemDocumentQAMethod(AMemMemoryMethod):
    """A-MEM over ``Sample.context_docs`` with no fabricated speakers/times."""

    name = "amem_docqa"

    def __init__(self, config: AMemDocumentQAConfig, answer_llm):
        if config.method_name == "amem":
            config = replace(config, method_name=self.name)
        super().__init__(config, answer_llm)

    def _format_turn(self, turn: dict[str, Any]) -> str:
        metadata = turn.get("metadata") if isinstance(turn.get("metadata"), dict) else {}
        return render_ingest_document(
            Document(
                doc_id=str(turn.get("turn_id") or "document"),
                title=str(metadata.get("title") or ""),
                text=str(turn.get("content") or ""),
                metadata=dict(metadata),
            )
        )

    def _ingest_tokenizer(self):
        budget = getattr(self.config, "ingest_document_token_budget", None)
        if budget is None:
            return None
        model = getattr(self.config, "ingest_tokenizer_model", None) or self.config.memory_llm_model
        if not hasattr(self, "_document_qa_ingest_tokenizer"):
            from transformers import AutoTokenizer

            self._document_qa_ingest_tokenizer = AutoTokenizer.from_pretrained(model)
        return self._document_qa_ingest_tokenizer

    def _answer_tokenizer(self):
        budget = getattr(self.config, "answer_input_budget_tokens", None)
        if budget is None:
            return None
        model = getattr(self.config, "answer_tokenizer_model", None) or self.config.memory_llm_model
        if not hasattr(self, "_document_qa_answer_tokenizer"):
            from transformers import AutoTokenizer

            self._document_qa_answer_tokenizer = AutoTokenizer.from_pretrained(
                model, local_files_only=True
            )
        return self._document_qa_answer_tokenizer

    def prepare_sample(self, sample: Sample) -> None:
        # Snapshots are keyed by the caller-visible document-QA sample, not by
        # the internal turn-adapted copy below.  Keeping this lifecycle here
        # lets the normal baseline class load/save document-QA snapshots while
        # preserving its existing ingestion semantics when mode is ``off``.
        snapshot_mode = self.config.memory_snapshot_mode
        if snapshot_mode == "load":
            self._load_memory_snapshot(sample)
            return
        if snapshot_mode not in {"off", "save"}:
            raise ValueError(f"Unsupported memory_snapshot_mode: {snapshot_mode!r}")
        tokenizer = self._ingest_tokenizer()
        prepared_docs = []
        truncations = []
        for document in sample.context_docs:
            prepared, truncation = truncate_rendered_document(
                document,
                tokenizer=tokenizer,
                token_budget=getattr(self.config, "ingest_document_token_budget", None),
            )
            prepared_docs.append(prepared)
            if truncation is not None:
                truncations.append(truncation)

        adapted = Sample(
            qid=sample.qid,
            question=sample.question,
            answers=list(sample.answers),
            supporting_doc_ids=list(sample.supporting_doc_ids),
            context_docs=prepared_docs,
            metadata={**sample.metadata, "input_mode": "document_qa"},
            sample_id=sample.qid,
            conversation_turns=document_turns(
                replace(sample, context_docs=prepared_docs),
            ),
        )

        # Reuse the mature A-MEM ingestion path exactly.  The upstream API
        # treats time as optional; the parent's empty-string representation is
        # harmless and avoids duplicating its bookkeeping/output handling.
        self._prepare_sample_without_snapshot(adapted)
        self._last_prepare_stats.update(
            {
                "input_mode": "document_qa",
                "ingest_document_token_budget": getattr(self.config, "ingest_document_token_budget", None),
                "ingest_truncated_document_count": len(truncations),
                "ingest_truncations": truncations,
            }
        )
        if snapshot_mode == "save":
            self._save_memory_snapshot(sample)

    def answer(self, query: Query) -> tuple[Answer, Trace]:
        """Answer with main's QA prompt while retaining A-MEM retrieval semantics."""
        t0 = time.perf_counter()
        root_memories, context_memories, docs, _context, source_id_groups, search_ms = self._retrieve_context(
            query.question
        )
        prompt, sent_docs, answer_budget_audit = fit_document_qa_answer_prompt(
            docs,
            question=query.question,
            system_prompt=self.config.answer_system_prompt,
            prompt_template=self.config.prompt_template,
            tokenizer=self._answer_tokenizer(),
            input_budget_tokens=getattr(self.config, "answer_input_budget_tokens", None),
        )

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
            reasoning_steps=[
                f"A-MEM dense root search returned {len(root_memories)} notes",
                f"A-MEM context contains {len(context_memories)} notes",
                f"A-MEM answer sends {len(sent_docs)} context documents",
            ],
            prompt=prompt,
            raw_completion=response.text,
            token_usage={
                "prompt_tokens": response.prompt_tokens,
                "completion_tokens": response.completion_tokens,
            },
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            extra={
                "retriever_type": self.config.retriever_type,
                "expand_linked_neighbors": self.config.expand_linked_neighbors,
                "n_retrieved": len(root_memories),
                "n_context_memories": len(context_memories),
                "n_context_docs_sent": len(sent_docs),
                "retrieved_source_id_groups": source_id_groups,
                "search_latency_ms": search_ms,
                "llm_latency_ms": llm_ms,
                **answer_budget_audit,
                **self._last_prepare_stats,
            },
        )
