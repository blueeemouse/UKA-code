"""MemoChat variant for per-question reference-document QA.

The conversation adapter is intentionally left untouched.  This variant keeps
MemoChat's topic-memory and topic-selection mechanisms, but replaces its
conversation-specific prompts and evidence formatting with document-QA
semantics.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, replace
from typing import Any

from ...core.types import Answer, Document, Query, Sample, Trace
from .document_qa import (
    DOCUMENT_QA_ANSWER_PROMPT,
    DOCUMENT_QA_SYSTEM_PROMPT,
    document_turns,
    fit_document_qa_answer_prompt,
    format_document_qa_context,
    render_document,
    truncate_rendered_document,
)
from .memochat import (
    MemoChatConfig,
    MemoChatMemoryMethod,
    _TopicMemory,
    _build_summary,
    _dedupe,
    _extract_keywords,
    _normalize_model_outputs,
)


DOCUMENT_SUMMARY_SYSTEM = (
    "You will be shown a collection of reference documents for factual question "
    "answering. Read them carefully and organize their content into concise, "
    "retrievable factual topics. Do not invent speakers, conversations, or user "
    "preferences."
)

DOCUMENT_SUMMARY_INSTRUCTION = """

```
Task Introduction:
1 - Identify coherent factual topics covered by the reference documents.
2 - Assign each topic a non-overlapping, sequential range of document lines.
3 - Summarize each topic faithfully, preserving named entities, dates, numbers,
    relations, and important qualifiers.
4 - Report JSON only with keys 'topic', 'summary', 'start', and 'end'.
The values of 'start' and 'end' must be within 1..LINE and start must not exceed end.
Do not describe the documents as a personal conversation or attribute facts to a user.
```

Task Result:"""

DOCUMENT_RETRIEVAL_SYSTEM = (
    "You will be shown a question and topic options derived from reference documents. "
    "Select the topic options relevant to answering the question."
)

DOCUMENT_RETRIEVAL_INSTRUCTION = """

```
Task Introduction:
Select one or more relevant topic options. Select NOTO if none are relevant.
Return only selected option numbers separated by '#'; do not return the option text.
```

Task Result:"""


@dataclass
class MemoChatDocumentQAConfig(MemoChatConfig):
    """Document-QA-only settings; conversation MemoChat defaults are unchanged."""

    method_name: str = "memochat_docqa"
    top_k: int = 5
    answer_system_prompt: str = DOCUMENT_QA_SYSTEM_PROMPT
    prompt_template: str = DOCUMENT_QA_ANSWER_PROMPT
    memory_llm_model: str = "/raid5/zhiyangli/model/Qwen2.5-7B-Instruct"
    ingest_document_token_budget: int | None = None
    ingest_tokenizer_model: str | None = None
    # ``None`` preserves the historical conversation/DocQA behavior.  The
    # DocQA YAML enables this with the target answer model's tokenizer.
    answer_input_budget_tokens: int | None = None
    answer_tokenizer_model: str | None = None


class MemoChatDocumentQAMethod(MemoChatMemoryMethod):
    """MemoChat topic memory over one question's reference documents."""

    name = "memochat_docqa"

    def __init__(self, config: MemoChatDocumentQAConfig, answer_llm):
        if config.method_name == "memochat":
            config = replace(config, method_name=self.name)
        super().__init__(config, answer_llm)

    def _source_ids_for_turn(self, sample: Sample, turn: dict[str, Any], turn_index: int) -> list[str]:
        metadata = turn.get("metadata") if isinstance(turn.get("metadata"), dict) else {}
        source_ids = metadata.get("source_ids") or [turn.get("turn_id") or f"document_{turn_index + 1}"]
        return _dedupe([str(source_id) for source_id in source_ids])

    def _format_turn(self, turn: dict[str, Any], source_ids: list[str]) -> str:
        metadata = turn.get("metadata") if isinstance(turn.get("metadata"), dict) else {}
        document = Document(
            doc_id=str(turn.get("turn_id") or (source_ids[0] if source_ids else "document")),
            title=str(metadata.get("title") or ""),
            text=str(turn.get("content") or ""),
            metadata=dict(metadata),
        )
        return render_document(document)

    def _ingest_tokenizer(self):
        budget = self.config.ingest_document_token_budget
        if budget is None:
            return None
        model = self.config.ingest_tokenizer_model or self.config.memory_llm_model
        if not hasattr(self, "_document_qa_ingest_tokenizer"):
            from transformers import AutoTokenizer

            self._document_qa_ingest_tokenizer = AutoTokenizer.from_pretrained(model)
        return self._document_qa_ingest_tokenizer

    def _answer_tokenizer(self):
        budget = self.config.answer_input_budget_tokens
        if budget is None:
            return None
        model = self.config.answer_tokenizer_model or self.config.memory_llm_model
        if not hasattr(self, "_document_qa_answer_tokenizer"):
            from transformers import AutoTokenizer

            self._document_qa_answer_tokenizer = AutoTokenizer.from_pretrained(
                model, local_files_only=True
            )
        return self._document_qa_answer_tokenizer

    def prepare_sample(self, sample: Sample) -> None:
        tokenizer = self._ingest_tokenizer()
        prepared_docs: list[Document] = []
        truncations: list[dict[str, Any]] = []
        for document in sample.context_docs:
            prepared, truncation = truncate_rendered_document(
                document,
                tokenizer=tokenizer,
                token_budget=self.config.ingest_document_token_budget,
            )
            prepared_docs.append(prepared)
            if truncation is not None:
                truncations.append(truncation)

        adapted = replace(
            sample,
            context_docs=prepared_docs,
            metadata={**sample.metadata, "input_mode": "document_qa"},
            sample_id=sample.sample_id or sample.qid,
            conversation_turns=document_turns(replace(sample, context_docs=prepared_docs)),
        )
        super().prepare_sample(adapted)
        self._last_prepare_stats.update(
            {
                "input_mode": "document_qa",
                "ingest_document_token_budget": self.config.ingest_document_token_budget,
                "ingest_truncated_document_count": len(truncations),
                "ingest_truncations": truncations,
            }
        )

    def _run_summary(self) -> None:
        if not self._recent_dialogs:
            return
        summary_items: list[dict[str, Any]] = []
        if self.config.use_llm_topic_segmentation:
            history_log = "\n\n```\nReference Documents:\n" + "\n".join(
                f"(line {index + 1}) {dialog.text.replace(chr(10), ' ')}"
                for index, dialog in enumerate(self._recent_dialogs)
            )
            prompt = (
                DOCUMENT_SUMMARY_SYSTEM.replace("LINE", str(len(self._recent_dialogs)))
                + history_log
                + "\n```\nLINE="
                + str(len(self._recent_dialogs))
                + DOCUMENT_SUMMARY_INSTRUCTION.replace("LINE", str(len(self._recent_dialogs)))
            )
            try:
                summary_items = _normalize_model_outputs(
                    self._complete_memory_llm(
                        self._fit_memory_prompt(prompt, reserved_tokens=self.config.summary_max_tokens),
                        max_tokens=self.config.summary_max_tokens,
                    )
                )
            except Exception:
                summary_items = []

        if not summary_items:
            summary_items = self._fallback_summary_outputs()
        if self.config.max_topics_per_window is not None:
            summary_items = summary_items[: self.config.max_topics_per_window]

        added = False
        for item in summary_items:
            start = max(1, int(item.get("start", 1)))
            end = min(len(self._recent_dialogs), int(item.get("end", len(self._recent_dialogs))))
            if start > end:
                continue
            dialogs = self._recent_dialogs[start - 1 : end]
            source_ids = _dedupe([source_id for dialog in dialogs for source_id in dialog.source_ids])
            summary = " ".join(str(item.get("summary") or "").split())
            if not summary:
                summary = _build_summary(" ".join(dialog.text for dialog in dialogs), self.config.fallback_summary_chars)
            self._topic_memories.append(
                _TopicMemory(
                    topic_id=f"topic_{self._next_topic_index:06d}",
                    topic=" ".join(str(item.get("topic") or "reference facts").split()),
                    summary=summary,
                    dialogs=dialogs,
                    start_order=dialogs[0].order,
                    end_order=dialogs[-1].order,
                    source_ids=source_ids,
                )
            )
            self._next_topic_index += 1
            added = True

        if not added:
            for item in self._fallback_summary_outputs():
                dialogs = list(self._recent_dialogs)
                self._topic_memories.append(
                    _TopicMemory(
                        topic_id=f"topic_{self._next_topic_index:06d}",
                        topic=str(item["topic"]),
                        summary=str(item["summary"]),
                        dialogs=dialogs,
                        start_order=dialogs[0].order,
                        end_order=dialogs[-1].order,
                        source_ids=_dedupe([sid for dialog in dialogs for sid in dialog.source_ids]),
                    )
                )
                self._next_topic_index += 1
        self._recent_dialogs = self._recent_dialogs[-self.config.keep_recent_chunks :]

    def _fallback_summary_outputs(self) -> list[dict[str, Any]]:
        if not self._recent_dialogs:
            return []
        text = " ".join(dialog.text for dialog in self._recent_dialogs)
        return [
            {
                "topic": ", ".join(_extract_keywords(text, 3)) or "reference facts",
                "summary": _build_summary(text, self.config.fallback_summary_chars),
                "start": 1,
                "end": len(self._recent_dialogs),
            }
        ]

    def _llm_retrieve(self, question: str) -> list[_TopicMemory]:
        if not self.config.use_llm_topic_selection or not self._topic_memories:
            return []
        topics = [("NOTO", "None of the others.", None), *[(m.topic, m.summary, m) for m in self._topic_memories]]
        task_case = (
            "\n```\nQuery:\n" + question + "\nTopic Options:\n"
            + "\n".join(f"({index + 1}) {topic}. {summary}" for index, (topic, summary, _) in enumerate(topics))
            + "\n```"
        )
        prompt = DOCUMENT_RETRIEVAL_SYSTEM + task_case + DOCUMENT_RETRIEVAL_INSTRUCTION
        try:
            output = self._complete_memory_llm(
                self._fit_memory_prompt(prompt, reserved_tokens=self.config.retrieval_max_tokens),
                max_tokens=self.config.retrieval_max_tokens,
            )
        except Exception:
            return []
        chosen: list[_TopicMemory] = []
        seen: set[str] = set()
        for value in str(output or "").split("#"):
            try:
                topic_index = int(re.sub(r"\D", "", value)) - 1
            except Exception:
                continue
            if 0 <= topic_index < len(topics):
                _, _, memory = topics[topic_index]
                if memory is not None and memory.topic_id not in seen:
                    chosen.append(memory)
                    seen.add(memory.topic_id)
        return chosen

    def _retrieve_context(self, question: str):
        selected, docs, context, source_id_groups, search_ms, retrieval_mode = super()._retrieve_context(question)
        for document in docs:
            document.text = document.text.replace("[topic-dialogs]", "[topic-documents]")
            document.text = document.text.replace("Recent dialog:", "Recent document:")
            if document.metadata.get("block_type") == "topic-dialogs":
                document.metadata["block_type"] = "topic-documents"
            if document.metadata.get("source") == "memochat_recent":
                document.metadata["source"] = "memochat_recent_document"
                document.metadata["block_type"] = "recent-document"
        context = "\n\n".join(f"[{index + 1}]\n{doc.text}" for index, doc in enumerate(docs))
        return selected, docs, context, source_id_groups, search_ms, retrieval_mode

    def answer(self, query: Query) -> tuple[Answer, Trace]:
        t0 = time.perf_counter()
        memory_prompt_tokens_before = self._memory_prompt_tokens
        memory_completion_tokens_before = self._memory_completion_tokens
        selected, docs, _context, source_id_groups, search_ms, retrieval_mode = self._retrieve_context(query.question)
        selection_prompt_tokens = self._memory_prompt_tokens - memory_prompt_tokens_before
        selection_completion_tokens = self._memory_completion_tokens - memory_completion_tokens_before
        prompt, sent_docs, answer_budget_audit = fit_document_qa_answer_prompt(
            docs,
            question=query.question,
            system_prompt=self.config.answer_system_prompt,
            prompt_template=self.config.prompt_template,
            tokenizer=self._answer_tokenizer(),
            input_budget_tokens=self.config.answer_input_budget_tokens,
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
                f"MemoChat DocQA selected {len(selected)} topic memories via {retrieval_mode}",
                f"MemoChat DocQA context contains {len(docs)} evidence blocks",
            ],
            prompt=prompt,
            raw_completion=response.text,
            token_usage={
                "prompt_tokens": response.prompt_tokens + selection_prompt_tokens,
                "completion_tokens": response.completion_tokens + selection_completion_tokens,
            },
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            extra={
                "input_mode": "document_qa",
                "retrieval_mode": retrieval_mode,
                "topic_selection_prompt_tokens": selection_prompt_tokens,
                "topic_selection_completion_tokens": selection_completion_tokens,
                "n_retrieved": len(selected),
                "n_context_docs": len(docs),
                "n_context_docs_sent": len(sent_docs),
                "retrieved_source_id_groups": source_id_groups,
                "memochat_related_topics": [memory.topic for memory in selected],
                "memochat_related_summaries": [memory.summary for memory in selected],
                "search_latency_ms": search_ms,
                "llm_latency_ms": llm_ms,
                **answer_budget_audit,
                **self._last_prepare_stats,
            },
        )
