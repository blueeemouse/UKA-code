from __future__ import annotations

import time

from ...core.types import Document
from .memochat import MemoChatConfig, MemoChatMemoryMethod, _TopicMemory


class MemoChatMemoryInStyleMethod(MemoChatMemoryMethod):
    """MemoChat variant that keeps Memory-in style topic evidence blocks.

    The base ``memochat`` method follows MemoryData's returned evidence block
    order: all topic summaries, then topic dialogs, then recent dialogs, capped
    by top_k. This variant keeps each selected topic as one block containing
    topic, summary, and dialogs, closer to Memory-in-the-LLM-Era's answer
    context construction while still capping selected topics by top_k.
    """

    name = "memochat_memoryin"

    def _format_memoryin_topic(self, memory: _TopicMemory) -> str:
        return (
            f"Related Topic: {memory.topic}\n"
            f"Related Summary: {memory.summary}\n"
            f"Related Dialogs:\n{self._format_topic_dialogs(memory)}"
        )

    def _retrieve_context(self, question: str):
        search_t0 = time.perf_counter()
        selected = self._llm_retrieve(question)
        retrieval_mode = "llm_topic_selection"
        if not selected:
            selected = self._fallback_retrieve(question)
            retrieval_mode = "fallback_hash_keyword"
        selected = selected[: self.config.top_k]

        docs = []
        source_id_groups = []
        for memory in selected:
            source_id_groups.append(list(memory.source_ids))
            docs.append(
                Document(
                    doc_id=memory.topic_id,
                    text=self._format_memoryin_topic(memory),
                    title=memory.topic,
                    metadata={
                        "source": "memochat_memoryin",
                        "block_type": "topic-memory",
                        "sample_id": self._current_sample_id,
                        "topic_id": memory.topic_id,
                        "topic": memory.topic,
                        "summary": memory.summary,
                        "source_ids": list(memory.source_ids),
                        "start_order": memory.start_order,
                        "end_order": memory.end_order,
                    },
                )
            )

        context = "\n\n".join(f"[{index + 1}]\n{doc.text}" for index, doc in enumerate(docs))
        search_ms = (time.perf_counter() - search_t0) * 1000.0
        return selected, docs, context, source_id_groups, search_ms, retrieval_mode


__all__ = ["MemoChatConfig", "MemoChatMemoryInStyleMethod"]
