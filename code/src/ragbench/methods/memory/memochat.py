from __future__ import annotations

import re
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import numpy as np

import tiktoken

from ...core.method import RAGMethod
from ...core.types import Answer, Document, Query, Sample, Trace
from ...llm.base import LLMClient


CHATTING_SYSTEM_PROMPT = (
    "You are an intelligent dialog bot. You will be shown Related Evidences "
    "supporting for User Input, and Recent Dialogs between two speakers. "
    "Each dialog contains timestamp and ID information in the format "
    "[Time: session_time, ID: dia_id]. Please read, memorize, and understand "
    "given materials, then generate one concise, coherent and helpful response. "
    "Pay special attention to temporal information when answering "
    "time-related questions.\n\n"
)

DEFAULT_ANSWER_PROMPT = """Based on the context: {memories}, write an answer in the form of a short phrase for the following question. Answer with exact words from the context whenever possible.
Question: {question}
Short answer:"""

WRITING_DIALOGSUM_SYSTEM = (
    "You will be shown a LINE-line Task Conversation between user and bot. "
    "Please read, memorize, and understand Task Conversation, then complete "
    "the task under the guidance of Task Introduction."
)

WRITING_DIALOGSUM_INSTRUCTION = """

```
Task Introduction:
Based on the Task Conversation, perform the following actions:
1 - Conclude all possible topics in the conversation with concise spans.
2 - Determine the chat range of each topic. These ranges should be a set of non-intersecting, sequentially connected end-to-end intervals.
3 - Conclude a summary of each chat with brief sentences.
4 - Report topic, summary and range results in JSON format only with the assigned keys: 'topic', 'summary', 'start', 'end'. For example, assuming an M-line conversation talks about 'banana' from line 1 to line N, then turns to talk about 'mango' from line N+1 to line M. Thus, its task result could be: [{'topic': 'banana', 'summary': 'user talks banana with bot.', 'start': 1, 'end': N}, {'topic': 'mango', 'summary': 'bot brings mango for user.', 'start': N+1, 'end': M}].
Besides, following notations are provided:
1 - For each element of Task Conversation's JSON result, 'start' and 'end' should be within 1..LINE, and start should not exceed end.
2 - Intersecting intervals are illegal.
```

Task Result:"""

RETRIEVAL_SYSTEM = (
    "You will be shown 1 Query Sentence and OPTION Topic Options. Please read, "
    "memorize, and understand given materials, then complete the task under the "
    "guidance of Task Introduction.\n\n"
)

RETRIEVAL_INSTRUCTION = """

```
Task Introduction:
Select one or more topics from Topic Options that relevant with Query Sentence. Note that there is a NOTO option, select it if all other topic options are not related to Query Sentence. Do not report the option content, but only report selected option numbers in a string separated with '#'. For example, if topic option N and M are chosen, then the output is: N#M. For Query Sentence in the task, any chosen option numbers should be larger than 0 but not exceed the total num of Topic Options OPTION.
```

Task Result:"""

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "for", "from", "had",
    "has", "have", "he", "her", "hers", "him", "his", "if", "in", "into", "is", "it", "its",
    "of", "on", "or", "our", "ours", "she", "that", "the", "their", "them", "there", "they",
    "this", "to", "was", "were", "will", "with", "you", "your", "yours",
}


@dataclass
class MemoChatConfig:
    memory_dir: str = ""
    method_name: str = "memochat"
    top_k: int = 10
    summary_trigger_chunks: int = 10
    summary_word_threshold: int = 1024
    keep_recent_chunks: int = 2
    max_topics_per_window: int | None = 3
    fallback_summary_chars: int = 320
    fallback_keyword_limit: int = 16
    fallback_topic_top_k: int = 4
    recent_top_k: int = 2
    dialogs_per_topic: int | None = 2
    memory_context_window: int = 32768
    tokenizer_encoding: str = "cl100k_base"
    memory_llm_temperature: float = 0.2
    summary_max_tokens: int = 512
    retrieval_max_tokens: int = 32
    use_llm_topic_segmentation: bool = True
    use_llm_topic_selection: bool = True
    answer_max_tokens: int = 128
    temperature: float = 0.0
    prompt_template: str = DEFAULT_ANSWER_PROMPT
    show_ingest_progress: bool = True


@dataclass
class _DialogRecord:
    text: str
    source_ids: list[str]
    session_id: str
    turn_id: str
    order: int


@dataclass
class _TopicMemory:
    topic_id: str
    topic: str
    summary: str
    dialogs: list[_DialogRecord]
    start_order: int
    end_order: int
    source_ids: list[str] = field(default_factory=list)


def _dedupe(items: list[str]) -> list[str]:
    seen = set()
    result = []
    for item in items:
        if item and item not in seen:
            result.append(item)
            seen.add(item)
    return result


def _tokens(text: str) -> list[str]:
    return [token for token in re.findall(r"[A-Za-z0-9_]{3,}", text.lower()) if token not in STOPWORDS]


def _extract_keywords(text: str, limit: int) -> list[str]:
    return [token for token, _count in Counter(_tokens(text)).most_common(limit)]


def _keyword_overlap(query_keywords: set[str], candidate_keywords: list[str]) -> float:
    if not query_keywords or not candidate_keywords:
        return 0.0
    candidate_set = set(candidate_keywords)
    return len(query_keywords & candidate_set) / max(len(query_keywords), len(candidate_set), 1)


def _hash_embedding(text: str, dimensions: int = 1024) -> np.ndarray:
    tokens = re.findall(r"[A-Za-z0-9_]+", text.lower())
    vector = np.zeros(dimensions, dtype=np.float32)
    if not tokens:
        return vector
    for token in tokens:
        vector[hash(token) % dimensions] += 1.0
    for left, right in zip(tokens, tokens[1:]):
        vector[hash(f"{left}::{right}") % dimensions] += 0.5
    norm = float(np.linalg.norm(vector))
    if norm <= 0.0:
        return vector
    return vector / norm


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    if left.size == 0 or right.size == 0:
        return 0.0
    return float(np.dot(left, right))


def _build_summary(text: str, max_chars: int) -> str:
    normalized = " ".join(text.split())
    if len(normalized) <= max_chars:
        return normalized
    sentence_break = normalized.rfind(". ", 0, max_chars)
    if sentence_break >= max_chars // 2:
        return normalized[: sentence_break + 1].strip()
    return normalized[:max_chars].rstrip() + "..."


def _normalize_model_outputs(model_text: str) -> list[dict[str, Any]]:
    extracted_elements = [
        re.sub(r"\s+", " ", match.replace('"', "").replace("'", ""))
        for match in re.findall(r"'[^']*'|\"[^\"]*\"|\d+", model_text or "")
    ]
    model_outputs = []
    index = 0
    while index + 7 < len(extracted_elements):
        if (
            extracted_elements[index] == "topic"
            and extracted_elements[index + 2] == "summary"
            and extracted_elements[index + 4] == "start"
            and extracted_elements[index + 6] == "end"
        ):
            try:
                model_outputs.append(
                    {
                        "topic": extracted_elements[index + 1],
                        "summary": extracted_elements[index + 3],
                        "start": int(extracted_elements[index + 5]),
                        "end": int(extracted_elements[index + 7]),
                    }
                )
            except Exception:
                pass
        index += 1
    return model_outputs


class MemoChatMemoryMethod(RAGMethod):
    name = "memochat"
    requires_corpus_index = False

    def __init__(self, config: MemoChatConfig, answer_llm: LLMClient, memory_llm: LLMClient | None = None):
        self.config = config
        self.answer_llm = answer_llm
        self.memory_llm = memory_llm or answer_llm
        self._current_sample_id: str | None = None
        self._recent_dialogs: list[_DialogRecord] = []
        self._topic_memories: list[_TopicMemory] = []
        self._next_topic_index = 1
        self._next_dialog_order = 1
        self._last_prepare_stats: dict[str, Any] = {}
        self._memory_prompt_tokens = 0
        self._memory_completion_tokens = 0
        self._tokenizer = tiktoken.get_encoding(config.tokenizer_encoding)

    def _source_ids_for_turn(self, sample: Sample, turn: dict[str, Any], turn_index: int) -> list[str]:
        dataset = str(sample.metadata.get("dataset") or "")
        session_id = str(turn.get("session_id") or "session")
        turn_id = str(turn.get("turn_id") or f"{session_id}:{turn_index}")
        metadata = turn.get("metadata") if isinstance(turn.get("metadata"), dict) else {}

        source_ids = []
        for key in ("source_ids", "supporting_doc_ids", "evidence"):
            value = metadata.get(key) or turn.get(key)
            if isinstance(value, list):
                source_ids.extend(str(item) for item in value)
            elif value:
                source_ids.append(str(value))

        if dataset == "longmemeval":
            source_ids.append(session_id)
        else:
            source_ids.append(turn_id)
        return _dedupe(source_ids)

    def _format_turn(self, turn: dict[str, Any], source_ids: list[str]) -> str:
        speaker = str(turn.get("speaker") or turn.get("role") or "Unknown")
        timestamp = str(turn.get("timestamp") or "unknown time")
        content = str(turn.get("content") or "").strip()
        turn_id = str(turn.get("turn_id") or "")
        return f"{speaker}: {content} [Time: {timestamp}, ID: {turn_id}]"

    def _complete_memory_llm(self, prompt: str, *, max_tokens: int) -> str:
        response = self.memory_llm.complete(
            prompt,
            max_tokens=max_tokens,
            temperature=self.config.memory_llm_temperature,
        )
        self._memory_prompt_tokens += int(response.prompt_tokens or 0)
        self._memory_completion_tokens += int(response.completion_tokens or 0)
        return response.text or ""

    def _fit_memory_prompt(self, prompt: str, reserved_tokens: int = 512) -> str:
        if not prompt:
            return ""
        reserve = max(64, reserved_tokens)
        max_prompt_tokens = max(256, self.config.memory_context_window - reserve - 32)
        tokens = self._tokenizer.encode(prompt, disallowed_special=())
        if len(tokens) <= max_prompt_tokens:
            return prompt
        head = max_prompt_tokens // 2
        tail = max_prompt_tokens - head
        fitted_tokens = tokens[:head] + tokens[-tail:]
        return self._tokenizer.decode(fitted_tokens)

    def _should_summarize(self) -> bool:
        if len(self._recent_dialogs) >= self.config.summary_trigger_chunks:
            return True
        recent_word_count = len(" ### ".join(dialog.text for dialog in self._recent_dialogs).split())
        return recent_word_count > self.config.summary_word_threshold

    def _fallback_summary_outputs(self) -> list[dict[str, Any]]:
        if not self._recent_dialogs:
            return []
        text = " ".join(dialog.text for dialog in self._recent_dialogs)
        topic = ", ".join(_extract_keywords(text, 3)) or "conversation memory"
        return [
            {
                "topic": topic,
                "summary": _build_summary(text, self.config.fallback_summary_chars),
                "start": 1,
                "end": len(self._recent_dialogs),
            }
        ]

    def _run_summary(self) -> None:
        if not self._recent_dialogs:
            return

        summary_items: list[dict[str, Any]] = []
        if self.config.use_llm_topic_segmentation:
            history_log = "\n\n```\nTask Conversation:\n" + "\n".join(
                f"(line {index + 1}) {dialog.text.replace(chr(10), ' ')}"
                for index, dialog in enumerate(self._recent_dialogs)
            )
            prompt = (
                WRITING_DIALOGSUM_SYSTEM.replace("LINE", str(len(self._recent_dialogs)))
                + history_log
                + "\n```"
                + WRITING_DIALOGSUM_INSTRUCTION.replace("LINE", str(len(self._recent_dialogs)))
            )
            try:
                summary_items = _normalize_model_outputs(
                    self._complete_memory_llm(
                        self._fit_memory_prompt(prompt, reserved_tokens=self.config.summary_max_tokens), max_tokens=self.config.summary_max_tokens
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
            topic = " ".join(str(item.get("topic") or "conversation memory").split())
            summary = " ".join(str(item.get("summary") or "").split())
            if not summary:
                summary = _build_summary(" ".join(dialog.text for dialog in dialogs), self.config.fallback_summary_chars)
            topic_memory = _TopicMemory(
                topic_id=f"topic_{self._next_topic_index:06d}",
                topic=topic,
                summary=summary,
                dialogs=dialogs,
                start_order=dialogs[0].order,
                end_order=dialogs[-1].order,
                source_ids=source_ids,
            )
            self._next_topic_index += 1
            self._topic_memories.append(topic_memory)
            added = True

        if not added:
            for item in self._fallback_summary_outputs():
                dialogs = list(self._recent_dialogs)
                source_ids = _dedupe([source_id for dialog in dialogs for source_id in dialog.source_ids])
                self._topic_memories.append(
                    _TopicMemory(
                        topic_id=f"topic_{self._next_topic_index:06d}",
                        topic=str(item["topic"]),
                        summary=str(item["summary"]),
                        dialogs=dialogs,
                        start_order=dialogs[0].order,
                        end_order=dialogs[-1].order,
                        source_ids=source_ids,
                    )
                )
                self._next_topic_index += 1

        self._recent_dialogs = self._recent_dialogs[-self.config.keep_recent_chunks :]

    def prepare_sample(self, sample: Sample) -> None:
        t0 = time.perf_counter()
        self._current_sample_id = sample.sample_id or sample.qid
        self._recent_dialogs = []
        self._topic_memories = []
        self._next_topic_index = 1
        self._next_dialog_order = 1
        self._memory_prompt_tokens = 0
        self._memory_completion_tokens = 0

        turns = list(enumerate(sample.conversation_turns))
        iterator = turns
        if self.config.show_ingest_progress:
            from tqdm import tqdm

            iterator = tqdm(turns, desc=f"Ingest {self._current_sample_id}", unit="turn", leave=False)

        add_count = 0
        for turn_index, turn in iterator:
            content = str(turn.get("content") or "").strip()
            if not content:
                continue
            source_ids = self._source_ids_for_turn(sample, turn, turn_index)
            session_id = str(turn.get("session_id") or "session")
            turn_id = str(turn.get("turn_id") or f"{session_id}:{turn_index}")
            self._recent_dialogs.append(
                _DialogRecord(
                    text=self._format_turn(turn, source_ids),
                    source_ids=source_ids,
                    session_id=session_id,
                    turn_id=turn_id,
                    order=self._next_dialog_order,
                )
            )
            self._next_dialog_order += 1
            add_count += 1
            if self._should_summarize():
                self._run_summary()

        if self._recent_dialogs:
            self._run_summary()

        prepare_ms = (time.perf_counter() - t0) * 1000.0
        self._last_prepare_stats = {
            "prepare_latency_ms": prepare_ms,
            "memory_add_count": add_count,
            "n_memories": len(self._topic_memories),
            "prepare_token_usage_available": True,
            "memory_llm_prompt_tokens": self._memory_prompt_tokens,
            "memory_llm_completion_tokens": self._memory_completion_tokens,
            "memory_llm_total_tokens": self._memory_prompt_tokens + self._memory_completion_tokens,
        }

    def _fallback_retrieve(self, question: str) -> list[_TopicMemory]:
        query_embedding = _hash_embedding(question)
        query_keywords = set(_extract_keywords(question, self.config.fallback_keyword_limit))
        scored = []
        for memory in self._topic_memories:
            combined = f"{memory.topic}. {memory.summary}"
            score = 0.8 * _cosine(query_embedding, _hash_embedding(combined))
            score += 0.2 * _keyword_overlap(
                query_keywords, _extract_keywords(combined, self.config.fallback_keyword_limit)
            )
            scored.append((score, memory))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [memory for score, memory in scored[: max(1, self.config.fallback_topic_top_k)] if score > 0.0]

    def _llm_retrieve(self, question: str) -> list[_TopicMemory]:
        if not self.config.use_llm_topic_selection or not self._topic_memories:
            return []
        topics = [("NOTO", "None of the others.", None), *[(m.topic, m.summary, m) for m in self._topic_memories]]
        task_case = (
            "```\nQuery Sentence:\n"
            + question
            + "\nTopic Options:\n"
            + "\n".join(
                f"({index + 1}) {topic}. {summary}" for index, (topic, summary, _memory) in enumerate(topics)
            )
            + "\n```"
        )
        prompt = (
            RETRIEVAL_SYSTEM.replace("OPTION", str(len(topics)))
            + task_case
            + RETRIEVAL_INSTRUCTION.replace("OPTION", str(len(topics)))
        )
        try:
            output = self._complete_memory_llm(
                self._fit_memory_prompt(prompt, reserved_tokens=self.config.retrieval_max_tokens), max_tokens=self.config.retrieval_max_tokens
            )
        except Exception:
            return []
        chosen = []
        seen = set()
        for value in str(output or "").split("#"):
            try:
                topic_index = int(re.sub(r"\D", "", value)) - 1
            except Exception:
                continue
            if 0 <= topic_index < len(topics):
                topic, _summary, memory = topics[topic_index]
                if topic == "NOTO" or memory is None or memory.topic_id in seen:
                    continue
                chosen.append(memory)
                seen.add(memory.topic_id)
        return chosen

    def _format_topic_dialogs(self, memory: _TopicMemory) -> str:
        dialogs = memory.dialogs
        if self.config.dialogs_per_topic is not None:
            dialogs = dialogs[-self.config.dialogs_per_topic :]
        return "\n".join(f"- {dialog.text}" for dialog in dialogs)

    def _retrieve_context(self, question: str) -> tuple[list[_TopicMemory], list[Document], str, list[list[str]], float, str]:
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
                    doc_id=f"{memory.topic_id}_summary",
                    text=f"[topic-summary] {memory.topic}: {memory.summary}",
                    title=memory.topic,
                    metadata={
                        "source": "memochat",
                        "block_type": "topic-summary",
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

        for memory in selected:
            source_id_groups.append(list(memory.source_ids))
            docs.append(
                Document(
                    doc_id=f"{memory.topic_id}_dialogs",
                    text=f"[topic-dialogs] {self._format_topic_dialogs(memory)}",
                    title=memory.topic,
                    metadata={
                        "source": "memochat",
                        "block_type": "topic-dialogs",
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

        recent_docs = []
        if self.config.recent_top_k > 0:
            for dialog in self._recent_dialogs[-self.config.recent_top_k :]:
                source_id_groups.append(list(dialog.source_ids))
                recent_docs.append(
                    Document(
                        doc_id=f"recent_{dialog.order}",
                        text=f"Recent dialog: {dialog.text}",
                        title="recent_dialog",
                        metadata={
                            "source": "memochat_recent",
                            "block_type": "recent-dialog",
                            "sample_id": self._current_sample_id,
                            "source_ids": list(dialog.source_ids),
                            "session_id": dialog.session_id,
                            "turn_id": dialog.turn_id,
                        },
                    )
                )
        docs.extend(recent_docs)
        docs = docs[: self.config.top_k]
        source_id_groups = source_id_groups[: self.config.top_k]
        context = "\n\n".join(f"[{index + 1}]\n{doc.text}" for index, doc in enumerate(docs))
        search_ms = (time.perf_counter() - search_t0) * 1000.0
        return selected, docs, context, source_id_groups, search_ms, retrieval_mode

    def answer(self, query: Query) -> tuple[Answer, Trace]:
        t0 = time.perf_counter()
        memory_prompt_tokens_before = self._memory_prompt_tokens
        memory_completion_tokens_before = self._memory_completion_tokens
        selected, docs, context, source_id_groups, search_ms, retrieval_mode = self._retrieve_context(query.question)
        selection_prompt_tokens = self._memory_prompt_tokens - memory_prompt_tokens_before
        selection_completion_tokens = self._memory_completion_tokens - memory_completion_tokens_before

        evidence_blocks = ""
        for index, doc in enumerate(docs, 1):
            evidence_blocks += f"({index}) {doc.text}\n\n"

        user_message = (
            "```\n"
            "Related Evidences (with temporal information):\n"
            + evidence_blocks
            + "\nQuestion:\n"
            + query.question
            + "\n\nNote: Pay special attention to timestamps [Time: ...] and dialog IDs [ID: ...] in the dialogs to provide accurate answers.\n"
            "```"
            "\n# Note:\nThe answer must be brief (under 5-6 words) and direct, with no extra description."
        )

        llm_t0 = time.perf_counter()
        response = self.answer_llm.complete(
            user_message,
            system=CHATTING_SYSTEM_PROMPT,
            max_tokens=self.config.answer_max_tokens,
            temperature=self.config.temperature,
        )
        llm_ms = (time.perf_counter() - llm_t0) * 1000.0
        total_ms = (time.perf_counter() - t0) * 1000.0

        trace = Trace(
            retrieved_docs=docs,
            reasoning_steps=[
                f"MemoChat selected {len(selected)} topic memories via {retrieval_mode}",
                f"MemoChat context contains {len(docs)} evidence blocks",
            ],
            prompt=user_message,
            raw_completion=response.text,
            token_usage={
                "prompt_tokens": response.prompt_tokens + selection_prompt_tokens,
                "completion_tokens": response.completion_tokens + selection_completion_tokens,
            },
            latency_ms=total_ms,
            extra={
                "retrieval_mode": retrieval_mode,
                "topic_selection_prompt_tokens": selection_prompt_tokens,
                "topic_selection_completion_tokens": selection_completion_tokens,
                "n_retrieved": len(selected),
                "n_context_docs": len(docs),
                "retrieved_source_id_groups": source_id_groups,
                "memochat_related_topics": [memory.topic for memory in selected],
                "memochat_related_summaries": [memory.summary for memory in selected],
                "search_latency_ms": search_ms,
                "llm_latency_ms": llm_ms,
                **self._last_prepare_stats,
            },
        )
        return Answer(text=response.text.strip()), trace
