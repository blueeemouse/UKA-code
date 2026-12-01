"""Letta workflow adapter for per-question reference-document QA.

The conversation Letta adapter remains untouched.  This variant uses one
sample-local Letta agent and stores each non-empty source document as one
archival passage, preserving source provenance without inventing speakers or
conversation sessions.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Any

from ...core.types import Answer, Document, Sample, Trace
from .document_qa import DOCUMENT_QA_SYSTEM_PROMPT, format_document_qa_context
from .letta import MEMGPT_PAPER_MODES, MemGPTLettaConfig, MemGPTLettaMemoryMethod

DOCUMENT_QA_ANSWER_PROMPT = """Context:
{memories}

Question: {question}
Answer:"""

DOCUMENT_WORKFLOW_DECISION_PROMPT = """You are selecting a memory source for a document question-answering task.

Question: {question}

The current sample contains a question-specific reference-document corpus. Prefer search_archival so the answer is grounded in those documents. Respond with ONE of: search_archival / search_recall / direct."""


@dataclass
class LettaDocumentQAConfig(MemGPTLettaConfig):
    """Letta Document-QA settings; conversation defaults remain unchanged."""

    method_name: str = "letta_docqa"
    top_k: int = 5
    answer_mode: str = "workflow"
    answer_prompt: str = DOCUMENT_QA_ANSWER_PROMPT
    answer_system_prompt: str = DOCUMENT_QA_SYSTEM_PROMPT
    # Conversation-oriented Letta preserves the historical first-sentence
    # post-processing. Long-form document-QA profiles can explicitly disable
    # it without changing existing benchmarks.
    answer_postprocess: str = "first_sentence"
    workflow_recall_enabled: bool = False
    workflow_curator_enabled: bool = False
    max_archival_tokens: int = 8192


class LettaDocumentQAMethod(MemGPTLettaMemoryMethod):
    """Letta workflow over one question's local reference-document corpus."""

    name = "letta_docqa"

    def __init__(self, config: LettaDocumentQAConfig, answer_llm):
        config = replace(
            config,
            method_name=self.name if config.method_name == "memgpt_letta" else config.method_name,
            # Parent Letta helpers use the ``memories`` placeholder.  Keep the
            # shared QA prompt body while adapting only this interface name.
            prompt_template=config.answer_prompt,
        )
        super().__init__(config, answer_llm)
        self._document_source_map: dict[str, list[str]] = {}

    def _answer_request_token_count(self, prompt: str) -> int:
        """Count the actual QA system+user chat request for the budget helper."""
        tokenizer = self._answer_tokenizer_or_raise()
        input_ids = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": self.config.answer_system_prompt},
                {"role": "user", "content": prompt},
            ],
            tokenize=True,
            add_generation_prompt=True,
        )
        if hasattr(input_ids, "keys") and "input_ids" in input_ids:
            input_ids = input_ids["input_ids"]
        if hasattr(input_ids, "tolist"):
            input_ids = input_ids.tolist()
        if input_ids and isinstance(input_ids[0], list):
            input_ids = input_ids[0]
        return len(input_ids)

    @staticmethod
    def _format_workflow_memory_blocks(blocks: list[tuple[int, Document, str]]) -> str:
        """Use the shared DocQA rank/title context layout."""
        formatted: list[Document] = []
        for _, document, text in blocks:
            source_ids = document.metadata.get("source_ids") or []
            title = str(source_ids[0]) if source_ids else (document.title or document.doc_id)
            formatted.append(
                Document(
                    doc_id=document.doc_id,
                    title=title,
                    text=text,
                    score=document.score,
                    metadata={**document.metadata, "source_ids": source_ids},
                )
            )
        return format_document_qa_context(formatted) or "No retrieved documents."

    def _workflow_decision(self, question: str):
        prompt = DOCUMENT_WORKFLOW_DECISION_PROMPT.format(question=question)
        text, tokens, latency = self._call_llm(prompt, max_tokens=16)
        lowered = text.lower()
        if "search_archival" in lowered:
            return "search_archival", tokens, latency
        if "search_recall" in lowered:
            return "search_recall", tokens, latency
        return "direct", tokens, latency

    @staticmethod
    def _postprocess_answer(text: str, mode: str) -> str:
        if mode == "full":
            return str(text or "").strip()
        if mode == "first_sentence":
            return MemGPTLettaMemoryMethod._first_sentence(text)
        raise ValueError(f"Unsupported Letta document-QA answer_postprocess: {mode!r}")

    def _result_to_doc(self, result: dict[str, Any]):
        document = super()._result_to_doc(result)
        tags = document.metadata.get("tags") or []
        for tag in tags:
            tag_text = str(tag)
            if tag_text in self._document_source_map:
                document.metadata["source_ids"] = self._document_source_map[tag_text]
                document.metadata["input_mode"] = "document_qa"
                break
        return document

    def prepare_sample(self, sample: Sample) -> None:
        sample_id = sample.sample_id or sample.qid
        t0 = time.perf_counter()
        agent_id, agent_name = self._create_agent(sample_id)

        insert_count = 0
        skipped_empty = 0
        truncation_warnings: list[dict[str, Any]] = []
        self._document_source_map = {}
        # Document QA inserts document-level units, not conversation chunks.
        self._chunk_source_map = {}
        insert_t0 = time.perf_counter()
        for source_rank, document in enumerate(sample.context_docs):
            content = str(document.text or "").strip()
            if not content:
                skipped_empty += 1
                continue
            source_tag = f"document:{document.doc_id}"
            tags = [self.config.method_name, str(sample_id), source_tag]
            memory_text = content
            actual_tokens = self._approx_token_count(memory_text)
            if actual_tokens > self.config.max_archival_tokens:
                target_bytes = self.config.max_archival_tokens * 4
                encoded = memory_text.encode("utf-8")
                memory_text = encoded[:target_bytes].decode("utf-8", errors="ignore")
                truncation_warnings.append(
                    {
                        "source_id": document.doc_id,
                        "source_rank": source_rank,
                        "original_approx_tokens": actual_tokens,
                        "sent_approx_tokens": self._approx_token_count(memory_text),
                    }
                )
            self._document_source_map[source_tag] = [document.doc_id]
            self._request(
                "POST",
                f"/v1/agents/{agent_id}/archival-memory",
                json={"text": memory_text, "tags": tags},
            )
            insert_count += 1

        if self.config.archival_insert_sleep_s > 0:
            time.sleep(self.config.archival_insert_sleep_s)

        # This method owns its prepare_sample implementation, so it cannot
        # inherit the parent's agent-loop QA isolation call automatically.
        # Keep archival search attached, but remove conversation/history and
        # memory-mutation tools before answering independent benchmark queries.
        if self.config.answer_mode in MEMGPT_PAPER_MODES:
            self._configure_isolated_qa(agent_id)

        self._current_sample_id = sample_id
        self._current_agent_id = agent_id
        self._current_agent_name = agent_name
        self._current_recall_memories = []
        # Parent _result_to_doc checks this map before the document-specific
        # provenance map. Keep it populated for compatibility with the trace.
        self._session_turn_ids_map = dict(self._document_source_map)
        self._last_prepare_stats = {
            "prepare_latency_ms": (time.perf_counter() - t0) * 1000.0,
            "archival_insert_call_count": insert_count,
            "archival_insert_latency_ms": (time.perf_counter() - insert_t0) * 1000.0,
            "n_source_documents": len(sample.context_docs),
            "n_empty_documents_skipped": skipped_empty,
            "input_mode": "document_qa",
            "archival_memory_unit": "one_nonempty_source_document_per_passage",
            "prepare_token_usage_available": False,
            "max_archival_tokens": self.config.max_archival_tokens,
            "archival_truncations": truncation_warnings,
        }

    def _answer_with_workflow(self, query) -> tuple[Answer, Trace]:
        """Run Letta's workflow while giving only the answer call QA semantics."""
        t_start = time.perf_counter()
        accumulated_tokens: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0}

        def add_tokens(tokens: dict[str, int]) -> None:
            accumulated_tokens["prompt_tokens"] += tokens.get("prompt", 0)
            accumulated_tokens["completion_tokens"] += tokens.get("completion", 0)

        decision, decision_tokens, decision_latency = self._workflow_decision(query.question)
        add_tokens(decision_tokens)
        retrieved_docs: list[Any] = []
        search_source = decision
        search_latency = 0.0
        if decision == "search_archival":
            results, search_latency = self._search_passages(query.question)
            retrieved_docs = self._results_to_docs(results)
        elif decision == "search_recall" and self.config.workflow_recall_enabled:
            retrieved_docs, search_latency = self._workflow_search_recall(query.question)
        elif decision == "search_recall":
            search_source = "recall_disabled"

        def answer_once(docs: list[Any]) -> tuple[str, dict[str, int], float, str, dict[str, Any]]:
            context, audit = self._build_answer_memory_context(
                docs,
                query.question,
                format_blocks=self._format_workflow_memory_blocks,
            )
            prompt = self.config.answer_prompt.format(
                memories=context,
                question=query.question,
            )
            t0 = time.perf_counter()
            response = self.answer_llm.complete(
                prompt,
                system=self.config.answer_system_prompt,
                max_tokens=self.config.answer_max_tokens,
                temperature=self.config.temperature,
            )
            return (
                response.text.strip(),
                {"prompt": response.prompt_tokens, "completion": response.completion_tokens},
                (time.perf_counter() - t0) * 1000.0,
                prompt,
                audit,
            )

        answer_text, answer_tokens, answer_latency, answer_prompt, answer_audit = answer_once(retrieved_docs)
        add_tokens(answer_tokens)
        fallback_triggered = False
        fallback_latency = 0.0
        if (
            self._is_bad_answer(answer_text)
            and self.config.workflow_fallback_enabled
            and decision != "search_archival"
        ):
            fallback_triggered = True
            results, fallback_search_ms = self._search_passages(query.question)
            retrieved_docs = self._results_to_docs(results)
            search_latency += fallback_search_ms
            answer_text, fallback_tokens, fallback_answer_ms, answer_prompt, fallback_audit = answer_once(retrieved_docs)
            add_tokens(fallback_tokens)
            fallback_latency = fallback_search_ms + fallback_answer_ms
            answer_audit = {**fallback_audit, "initial_answer_context": answer_audit}

        output_text = self._postprocess_answer(answer_text, self.config.answer_postprocess)
        total_latency = (time.perf_counter() - t_start) * 1000.0
        total_tokens = accumulated_tokens["prompt_tokens"] + accumulated_tokens["completion_tokens"]
        return Answer(text=output_text), Trace(
            retrieved_docs=retrieved_docs,
            reasoning_steps=[
                f"decision: {decision}",
                f"search: {search_source} ({len(retrieved_docs)} results)",
                f"fallback: {fallback_triggered}",
                "curator: disabled for document QA",
            ],
            prompt=answer_prompt,
            raw_completion=answer_text,
            token_usage={
                "prompt_tokens": accumulated_tokens["prompt_tokens"],
                "completion_tokens": accumulated_tokens["completion_tokens"],
                "total_tokens": total_tokens,
            },
            latency_ms=total_latency,
            extra={
                "answer_mode": "workflow",
                "input_mode": "document_qa",
                "decision": decision,
                "fallback_triggered": fallback_triggered,
                "bad_answer_detected": self._is_bad_answer(answer_text),
                "decision_latency_ms": decision_latency,
                "answer_llm_latency_ms": answer_latency,
                "search_latency_ms": search_latency,
                "fallback_latency_ms": fallback_latency,
                "answer_postprocess": self.config.answer_postprocess,
                "letta_base_url": self._base_url(self.config.letta_base_url),
                "agent_id": self._current_agent_id,
                "agent_name": self._current_agent_name,
                "n_archival_memories": len(retrieved_docs),
                "retrieval_score_mode": self.config.retrieval_score_mode,
                "workflow_curator_enabled": False,
                **self._last_prepare_stats,
                **answer_audit,
                **self._identity_trace_fields(),
            },
        )
