from __future__ import annotations

import json
import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

import numpy as np

from ...core.method import RAGMethod
from ...core.types import Answer, Document, Query, Sample, Trace
from ...llm.base import LLMClient


# MemoryData MEMORY_ANSWER_TEMPLATES for locomo_qa / longmemeval (identical text):
# /home/lhz/code/all_mem/MemoryData/benchmark/memoryagentbench/prompts/benchmark_templates.py:92-101
DEFAULT_ANSWER_PROMPT = (
    "The retrieved memories below are chat history between you and a user. "
    "Based on that history, answer the question as concisely as you can, "
    "using a single phrase if possible.\n\n"
    "Retrieved memories:\n{memories}\n\n"
    "{question}\n\nAnswer:"
)

# MemoryData SYSTEM_MESSAGE used for all benchmark answer calls:
# /home/lhz/code/all_mem/MemoryData/benchmark/memoryagentbench/prompts/benchmark_templates.py:2
DEFAULT_ANSWER_SYSTEM = (
    "You are a helpful assistant that can read the context and memorize it "
    "for future retrieval."
)

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "for", "from",
    "had", "has", "have", "he", "her", "hers", "him", "his", "if", "in", "into", "is",
    "it", "its", "of", "on", "or", "our", "ours", "she", "that", "the", "their", "them",
    "there", "they", "this", "to", "was", "were", "will", "with", "you", "your", "yours",
}


@dataclass
class MemoryOSConfig:
    memory_dir: str = ""
    method_name: str = "memoryos"
    top_k: int = 10
    short_term_capacity: int = 1
    mid_term_capacity: int = 2000
    # Keep the native MemoryOS selector for the baseline. I10 changes only
    # this selector to retain the most recently written session.
    retention_policy: str = "lfu"
    queue_capacity: int = 10
    # Memory-in searches up to five mid-term sessions before collecting pages.
    session_top_k: int = 5
    topic_similarity_threshold: float = 0.6
    heat_threshold: float = 5.0
    summary_chars: int = 384
    keyword_limit: int = 16
    segment_threshold: float = 0.1
    page_threshold: float = 0.1
    knowledge_threshold: float = 0.1
    memory_llm_model: str = "/raid5/zhiyangli/model/Qwen2.5-7B-Instruct"
    memory_llm_api_key: str = "EMPTY"
    memory_llm_base_url: str = "http://localhost:8000/v1"
    memory_llm_extra_body: dict[str, Any] | None = None
    memory_llm_max_tokens: int = 512
    memory_embedding_model: str = "/raid5/zhiyangli/model/all-MiniLM-L6-v2"
    answer_max_tokens: int = 128
    temperature: float = 0.0
    prompt_template: str = DEFAULT_ANSWER_PROMPT
    answer_system_prompt: str = DEFAULT_ANSWER_SYSTEM
    # MemoryData appends "\n\nCurrent Time: {now}" to the memory_answer user
    # message (utils/agent.py::_generate_answer_from_memories).
    append_current_time: bool = False
    show_ingest_progress: bool = True


@dataclass
class _ShortTermMessage:
    message_id: str
    user_input: str
    agent_response: str
    timestamp: str
    source_ids: list[str] = field(default_factory=list)


@dataclass
class _PageRecord:
    page_id: str
    user_input: str
    agent_response: str
    timestamp: str
    page_embedding: list[float]
    page_keywords: list[str]
    source_ids: list[str] = field(default_factory=list)
    preloaded: bool = False
    analyzed: bool = False
    pre_page: str | None = None
    next_page: str | None = None
    meta_info: str | None = None


@dataclass
class _SessionRecord:
    id: str
    summary: str
    summary_keywords: list[str]
    summary_embedding: list[float]
    details: list[_PageRecord] = field(default_factory=list)
    L_interaction: int = 0
    R_recency: float = 1.0
    N_visit: int = 0
    H_segment: float = 0.0
    timestamp: str = ""
    # Monotonic write order, distinct from query access time/heat.
    last_write_sequence: int = 0
    access_count: int = 0
    last_visit_time: str = ""


@dataclass
class _KnowledgeEntry:
    knowledge: str
    timestamp: str
    knowledge_embedding: list[float]
    source_ids: list[str] = field(default_factory=list)


@dataclass
class _UserProfileRecord:
    data: str
    last_updated: str
    source_ids: list[str] = field(default_factory=list)


def _dedupe(items: list[str]) -> list[str]:
    seen = set()
    output = []
    for item in items:
        if item and item not in seen:
            output.append(item)
            seen.add(item)
    return output


def _cosine(left: list[float], right: list[float]) -> float:
    return float(sum(a * b for a, b in zip(left, right)))


def _normalize(vec: Any) -> list[float]:
    arr = np.array(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        return arr.tolist()
    return (arr / norm).tolist()


def _fallback_keywords(text: str, limit: int) -> list[str]:
    tokens = re.findall(r"[A-Za-z0-9_]{3,}", text.lower())
    filtered = [token for token in tokens if token not in STOPWORDS]
    if not filtered:
        return []
    counts = Counter(filtered)
    return [token for token, _count in counts.most_common(limit)]


def _summary(text: str, chars: int) -> str:
    normalized = " ".join(text.split())
    if len(normalized) <= chars:
        return normalized
    sentence_break = normalized.rfind(". ", 0, chars)
    if sentence_break >= chars // 2:
        return normalized[: sentence_break + 1].strip()
    return normalized[:chars].rstrip() + "..."


def _compute_time_decay(session_timestamp: str, current_timestamp: str, tau: float = 3600.0) -> float:
    left = datetime.strptime(session_timestamp, "%Y-%m-%d %H:%M:%S")
    right = datetime.strptime(current_timestamp, "%Y-%m-%d %H:%M:%S")
    delta = (right - left).total_seconds()
    return math.exp(-delta / tau)


def _load_json_from_output(text: str) -> Any:
    if not text:
        return None
    candidates = [text.strip()]
    fence_matches = re.findall(
        r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE
    )
    candidates.extend(match.strip() for match in fence_matches if match.strip())
    bracket_match = re.search(r"(\[[\s\S]*\]|\{[\s\S]*\})", text)
    if bracket_match:
        candidates.append(bracket_match.group(1).strip())
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    return None


def _segment_heat(session: _SessionRecord) -> float:
    return 0.8 * session.N_visit + 0.8 * session.L_interaction + 0.0001 * session.R_recency


def _refresh_session_heat(session: _SessionRecord, now: str) -> None:
    anchor = session.last_visit_time or session.timestamp or now
    session.R_recency = _compute_time_decay(anchor, now)
    session.H_segment = _segment_heat(session)


def _clean_answer_memory_text(text: str, block_type: str) -> str:
    if block_type == "user-profile":
        return re.sub(r"^\[user-profile\s*\|\s*updated=[^\]]+\]\s*", "", text, count=1)
    if block_type in {"assistant-knowledge", "long-term-knowledge"}:
        return re.sub(
            r"^\[(?:assistant-knowledge|long-term-knowledge)\s*\|\s*ts=[^\]]+\]\s*",
            "",
            text,
            count=1,
        )
    return text


class _MemoryOSRuntime:
    def __init__(self, config: MemoryOSConfig):
        from openai import OpenAI
        from sentence_transformers import SentenceTransformer

        self.config = config
        self.chat = OpenAI(api_key=config.memory_llm_api_key, base_url=config.memory_llm_base_url.rstrip("/"), timeout=120.0)
        self.embedder = SentenceTransformer(config.memory_embedding_model)
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.llm_call_count = 0
        self.llm_latency_ms = 0.0
        self.token_usage_available = True
        self.base_timestamp = datetime(2024, 1, 1, 0, 0, 0)
        self.next_message_index = 1
        self.next_page_index = 1
        self.next_session_index = 1
        self.next_write_sequence = 1
        self.short_term_memory: list[_ShortTermMessage] = []
        self.sessions: dict[str, _SessionRecord] = {}
        self.access_frequency: dict[str, int] = {}
        self.user_profiles: dict[str, _UserProfileRecord] = {}
        # Memory-in keeps long-term knowledge in unbounded lists. Retrieval is
        # still bounded per layer; storage itself must not evict old facts.
        self.knowledge_base: list[_KnowledgeEntry] = []
        self.assistant_knowledge: list[_KnowledgeEntry] = []
        self.last_evicted_page_id: str | None = None
        self.eviction_events: list[dict[str, Any]] = []
        if self.config.retention_policy not in {"lfu", "recency"}:
            raise ValueError(
                "MemoryOS retention_policy must be 'lfu' or 'recency', "
                f"got {self.config.retention_policy!r}"
            )

    def _timestamp_now(self) -> str:
        return datetime.utcnow().replace(microsecond=0).strftime("%Y-%m-%d %H:%M:%S")

    def _next_timestamp(self, order: int) -> str:
        return (self.base_timestamp + timedelta(seconds=order)).strftime("%Y-%m-%d %H:%M:%S")

    def _next_message_id(self) -> str:
        value = f"message_{self.next_message_index:06d}"
        self.next_message_index += 1
        return value

    def _next_page_id(self) -> str:
        value = f"page_{self.next_page_index:06d}"
        self.next_page_index += 1
        return value

    def _next_session_id(self) -> str:
        value = f"session_{self.next_session_index:06d}"
        self.next_session_index += 1
        return value

    def _next_write_sequence(self) -> int:
        value = self.next_write_sequence
        self.next_write_sequence += 1
        return value

    def _embed(self, text: str) -> list[float]:
        return _normalize(self.embedder.encode([text], convert_to_numpy=True)[0])

    def _chat(self, prompt: str, *, system: str, temperature: float, max_tokens: int) -> str:
        started = time.perf_counter()
        response = self.chat.chat.completions.create(
            model=self.config.memory_llm_model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
            extra_body=self.config.memory_llm_extra_body or None,
        )
        self.llm_call_count += 1
        self.llm_latency_ms += (time.perf_counter() - started) * 1000.0
        usage = getattr(response, "usage", None)
        if usage is None:
            self.token_usage_available = False
        else:
            self.prompt_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
            self.completion_tokens += int(getattr(usage, "completion_tokens", 0) or 0)
        return str(response.choices[0].message.content or "").strip()

    def _extract_keywords(self, text: str) -> list[str]:
        if not text.strip():
            return []
        prompt = "Please extract the keywords of the conversation topic from the following dialogue, separated by commas, and do not exceed three:\n" + text
        try:
            output = self._chat(prompt, system="You are a keyword extraction expert. Please extract the keywords of the conversation topic.", temperature=0.0, max_tokens=64)
            keywords = [item.strip() for item in output.split(",") if item.strip()]
            if keywords:
                return keywords[:3]
        except Exception:
            pass
        return _fallback_keywords(text, min(self.config.keyword_limit, 3))

    def _multi_summary(self, text: str) -> list[dict[str, Any]]:
        prompt = (
            "Please analyze the following dialogue and generate multiple subtopic summaries (if applicable), with a maximum of two themes.\n"
            "Each summary should include the subtopic name, keywords (separated by commas), and the summary text, formatted as a JSON array.\n"
            "Please directly output the JSON array, without adding any other content.\nConversation content:\n" + text
        )
        try:
            output = self._chat(prompt, system="You are an expert in analyzing dialogue topics. No more than two topics.", temperature=0.0, max_tokens=self.config.memory_llm_max_tokens)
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
                        normalized.append({"content": content, "keywords": [str(k).strip() for k in keywords if str(k).strip()][:3]})
                if normalized:
                    return normalized
        except Exception:
            pass
        return [{"content": _summary(text, self.config.summary_chars), "keywords": _fallback_keywords(text, 3)}]

    def _get_page(self, page_id: str | None) -> _PageRecord | None:
        if not page_id:
            return None
        for session in self.sessions.values():
            for page in session.details:
                if page.page_id == page_id:
                    return page
        return None

    def _is_continuing(self, previous: _PageRecord | None, current: _PageRecord) -> bool:
        if previous is None:
            return False
        prompt = (
            'Determine if these two conversation pages are continuous (true continuation without topic shift).\nReturn ONLY "true" or "false".\n\n'
            f"Previous Page:\nUser: {previous.user_input}\nAssistant: {previous.agent_response}\n\n"
            f"Current Page:\nUser: {current.user_input}\nAssistant: {current.agent_response}\n\nContinuous?"
        )
        try:
            output = self._chat(prompt, system="You are a conversation continuity detector. Return ONLY 'true' or 'false'.", temperature=0.0, max_tokens=10)
            return output.lower().strip() == "true"
        except Exception:
            return bool(set(previous.page_keywords) & set(current.page_keywords))

    def _meta_info(self, previous_meta: str | None, page: _PageRecord) -> str:
        prompt = (
            "Update the conversation meta-summary by incorporating the new dialogue while maintaining continuity.\n\n"
            f"Previous Meta-summary: {previous_meta or 'None'}\nNew Dialogue:\nUser: {page.user_input}\nAssistant: {page.agent_response}\n\nUpdated Meta-summary:"
        )
        try:
            return self._chat(prompt, system="You are a conversation meta-summary updater. Preserve relevant context and integrate the new dialogue in 1-2 sentences.", temperature=0.3, max_tokens=128) or _summary(page.user_input, self.config.summary_chars)
        except Exception:
            return _summary(page.user_input, self.config.summary_chars)

    def _update_connected_pages(self, page_id: str, new_meta_info: str) -> None:
        current = self._get_page(page_id)
        if current is None:
            return
        connected: list[_PageRecord] = []
        prev_id = current.pre_page
        while prev_id:
            prev_page = self._get_page(prev_id)
            if prev_page is None:
                break
            connected.insert(0, prev_page)
            prev_id = prev_page.pre_page
        next_id = current.next_page
        while next_id:
            next_page = self._get_page(next_id)
            if next_page is None:
                break
            connected.append(next_page)
            next_id = next_page.next_page
        for page in connected:
            page.meta_info = new_meta_info

    def _insert_pages(self, summary: str, keywords: list[str], pages: list[_PageRecord]) -> None:
        embedding = self._embed(summary)
        write_sequence = self._next_write_sequence()
        best_id = None
        best_similarity = -1.0
        for session_id, session in self.sessions.items():
            similarity = _cosine(session.summary_embedding, embedding)
            if similarity > best_similarity:
                best_similarity = similarity
                best_id = session_id
        if best_id is not None:
            session = self.sessions[best_id]
            overlap = set(session.summary_keywords) & set(keywords)
            topic_overlap = 0.0
            if session.summary_keywords and keywords:
                topic_overlap = 0.5 * (len(overlap) / len(session.summary_keywords) + len(overlap) / len(keywords))
            if best_similarity + topic_overlap >= self.config.topic_similarity_threshold:
                session.details.extend(pages)
                session.L_interaction += len(pages)
                session.last_write_sequence = write_sequence
                now = self._timestamp_now()
                session.timestamp = now
                session.last_visit_time = now
                _refresh_session_heat(session, now)
                return
        session_id = self._next_session_id()
        session = _SessionRecord(
            id=session_id,
            summary=summary,
            summary_keywords=self._extract_keywords(summary),
            summary_embedding=embedding,
            details=list(pages),
            L_interaction=len(pages),
            timestamp=self._timestamp_now(),
            last_write_sequence=write_sequence,
            last_visit_time=self._timestamp_now(),
        )
        session.H_segment = _segment_heat(session)
        self.sessions[session_id] = session
        self.access_frequency[session_id] = 0
        if len(self.sessions) > self.config.mid_term_capacity:
            if self.config.retention_policy == "recency":
                victim_id = min(
                    self.sessions.values(),
                    key=lambda item: (item.last_write_sequence, item.id),
                ).id
            else:
                # Preserve the native baseline exactly: Python's stable dict
                # order resolves equal LFU counts by insertion order.
                victim_id = min(self.access_frequency, key=self.access_frequency.get)
            victim = self.sessions[victim_id]
            self.eviction_events.append(
                {
                    "retention_policy": self.config.retention_policy,
                    "capacity": self.config.mid_term_capacity,
                    "victim_session_id": victim.id,
                    "victim_last_write_sequence": victim.last_write_sequence,
                    "victim_timestamp": victim.timestamp,
                    "victim_access_count": self.access_frequency.get(victim_id, 0),
                    "victim_heat": victim.H_segment,
                    "victim_source_ids": _dedupe(
                        [source_id for page in victim.details for source_id in page.source_ids]
                    ),
                    "surviving_session_ids": [
                        session_id for session_id in self.sessions if session_id != victim_id
                    ],
                }
            )
            self.sessions.pop(victim_id, None)
            self.access_frequency.pop(victim_id, None)

    def _add_knowledge(self, collection: list[_KnowledgeEntry], text: str, source_ids: list[str]) -> None:
        cleaned = text.strip()
        if not cleaned or cleaned in {"None", "- None", "- None."}:
            return
        collection.append(_KnowledgeEntry(cleaned, self._timestamp_now(), self._embed(cleaned), _dedupe(source_ids)))

    def _merge_profiles(self, old_profile: str, new_profile: str) -> str:
        if not old_profile.strip():
            return new_profile.strip()
        if not new_profile.strip():
            return old_profile.strip()
        prompt = (
            "# Profile Merge Task\n"
            "Consolidate these profiles while preserving valid observations, resolving conflicts, "
            "and adding new dimensions.\n\n"
            "## Current Profile\n"
            f"{old_profile}\n\n"
            "## New Data\n"
            f"{new_profile}\n\n"
            "Output ONLY the merged profile (no commentary)."
        )
        try:
            output = self._chat(
                prompt,
                system=(
                    "You are a profile integration system. Never discard verified information. "
                    "Resolve conflicts conservatively and keep the structure concise."
                ),
                temperature=0.0,
                max_tokens=self.config.memory_llm_max_tokens,
            )
            return output.strip() or new_profile.strip()
        except Exception:
            return f"{old_profile.strip()}\n\n--- Updated ---\n{new_profile.strip()}".strip()

    def _analyze_assistant_knowledge(self, pages: list[_PageRecord]) -> str:
        if not pages:
            return "None"
        conversation = "\n".join(
            f"User: {page.user_input}\nAI: {page.agent_response}\nTime: {page.timestamp}\n"
            for page in pages
        )
        prompt = (
            "# Assistant Knowledge Extraction Task\n"
            "Analyze the conversation and extract any fact or identity traits about the assistant.\n"
            'If no traits can be extracted, reply with "None".\n\n'
            "Conversation:\n"
            + conversation
        )
        try:
            output = self._chat(
                prompt,
                system=(
                    "You are an assistant knowledge extraction engine. Extract only explicit "
                    "statements about the assistant's identity or knowledge. Use concise and "
                    "factual statements in the first person."
                ),
                temperature=0.0,
                max_tokens=256,
            )
            cleaned = output.replace("【Assistant Knowledge】", "").strip()
            return cleaned or "None"
        except Exception:
            return "None"

    def _update_profile(self) -> None:
        if not self.sessions:
            return
        now = self._timestamp_now()
        for session in self.sessions.values():
            _refresh_session_heat(session, now)
        session = max(self.sessions.values(), key=lambda item: item.H_segment)
        if session.H_segment < self.config.heat_threshold:
            return
        pages = [page for page in session.details if not page.analyzed]
        if not pages:
            return
        source_ids = _dedupe([sid for page in pages for sid in page.source_ids])
        conversation = "\n".join(f"User: {p.user_input}\nAssistant: {p.agent_response}\nTime:{p.timestamp}" for p in pages)
        prompt = (
            "# Personality and User Data Analysis Task\nAnalyze the conversation and output in EXACTLY this format:\n\n"
            "【User Profile】\n1. Core Psychological Traits:\n2. Content Preferences:\n3. Interaction Style:\n4. Value Alignment:\n\n"
            "【User Data】\n[Fact 1]: [Details]\n(Include events, dates, locations, preferences, or other information explicitly mentioned. If none, write \"None\".)\n\nConversation:\n" + conversation
        )
        try:
            output = self._chat(prompt, system="You are a personality and user data analysis engine. Extract only observable traits and data with direct evidence.", temperature=0.0, max_tokens=self.config.memory_llm_max_tokens)
        except Exception:
            output = "【User Profile】\n" + _summary(conversation, self.config.summary_chars) + "\n【User Data】\nNone"
        profile, data = (output.split("【User Data】", 1) + ["None"])[:2] if "【User Data】" in output else (output, "None")
        profile = profile.replace("【User Profile】", "").strip()
        old = self.user_profiles.get("global_profile")
        if old is not None:
            merged = self._merge_profiles(old.data, profile)
        else:
            merged = profile
        self.user_profiles["global_profile"] = _UserProfileRecord(merged, self._timestamp_now(), _dedupe((old.source_ids if old else []) + source_ids))
        for fact in data.split("\n"):
            self._add_knowledge(self.knowledge_base, fact, source_ids)
        assistant_knowledge = self._analyze_assistant_knowledge(pages)
        if assistant_knowledge != "None":
            self._add_knowledge(self.assistant_knowledge, assistant_knowledge, source_ids)
        for page in pages:
            page.analyzed = True
        session.N_visit = 0
        session.L_interaction = 0
        session.R_recency = 1.0
        session.H_segment = 0.0
        session.last_visit_time = self._timestamp_now()

    def _evict_short_term(self) -> None:
        evicted = []
        while len(self.short_term_memory) >= self.config.short_term_capacity:
            evicted.append(self.short_term_memory.pop(0))
            if len(self.short_term_memory) < self.config.short_term_capacity:
                break
        pages = []
        for message in evicted:
            text = f"User: {message.user_input}\nAssistant: {message.agent_response}".strip()
            page = _PageRecord(self._next_page_id(), message.user_input, message.agent_response, message.timestamp, self._embed(text), self._extract_keywords(text), list(message.source_ids))
            previous = self._get_page(self.last_evicted_page_id)
            if self._is_continuing(previous, page) and previous is not None:
                page.pre_page = previous.page_id
                previous.next_page = page.page_id
                page.meta_info = self._meta_info(previous.meta_info, page)
                self._update_connected_pages(page.pre_page, page.meta_info)
            else:
                page.meta_info = self._meta_info(None, page)
            pages.append(page)
            self.last_evicted_page_id = page.page_id
        if not pages:
            return
        input_text = "\n".join(f"User: {page.user_input}\nAssistant: {page.agent_response}" for page in pages)
        for item in self._multi_summary(input_text):
            self._insert_pages(str(item.get("content") or ""), list(item.get("keywords") or []), pages)

    def add_chunk(self, content: str, *, timestamp: str | None = None, source_ids: list[str] | None = None) -> str:
        order = self.next_message_index - 1
        message = _ShortTermMessage(self._next_message_id(), content, "", timestamp or self._next_timestamp(order), list(source_ids or []))
        # Official MemoryOS migrates a full STM before appending the new item.
        # This keeps the newest item as direct recent context instead of
        # silently evicting it immediately (important when capacity=1).
        if len(self.short_term_memory) >= self.config.short_term_capacity:
            self._evict_short_term()
            self._update_profile()
        self.short_term_memory.append(message)
        return message.message_id

    def _short_term_context(self) -> list[dict[str, Any]]:
        """Return STM as direct context, separate from retrieved evidence."""
        context = []
        for message in self.short_term_memory:
            text = f"User: {message.user_input}\nAssistant: {message.agent_response}".strip()
            if message.timestamp:
                text += f"\nTime: {message.timestamp}"
            context.append(
                {
                    "text": text,
                    "source_ids": list(message.source_ids),
                    "message_id": message.message_id,
                }
            )
        return context

    def _search_knowledge(self, query: str, top_k: int | None = None) -> list[_KnowledgeEntry]:
        if not self.knowledge_base:
            return []
        knowledge_top_k = top_k or self.config.top_k
        query_embedding = self._embed(query)
        scored = [( _cosine(query_embedding, item.knowledge_embedding), item) for item in self.knowledge_base]
        return [item for score, item in sorted(scored, key=lambda x: x[0], reverse=True) if score >= self.config.knowledge_threshold][:knowledge_top_k]

    def _search_sessions(self, query: str) -> list[dict[str, Any]]:
        query_embedding = self._embed(query)
        query_keywords = set(self._extract_keywords(query))
        matched = []
        for session_id, session in self.sessions.items():
            similarity = _cosine(query_embedding, session.summary_embedding)
            overlap = query_keywords & set(session.summary_keywords)
            topic_overlap = 0.0
            if query_keywords and session.summary_keywords:
                topic_overlap = 0.5 * (len(overlap) / len(query_keywords) + len(overlap) / len(session.summary_keywords))
            score = similarity + topic_overlap
            if score < self.config.segment_threshold:
                continue
            pages = []
            for page in session.details:
                page_score = _cosine(query_embedding, page.page_embedding)
                if page_score >= self.config.page_threshold:
                    pages.append((page, page_score))
            if pages:
                now = self._timestamp_now()
                session.N_visit += 1
                session.access_count += 1
                session.last_visit_time = now
                _refresh_session_heat(session, now)
                self.access_frequency[session_id] = self.access_frequency.get(session_id, 0) + 1
                matched.append({"session": session, "matched_pages": pages, "session_similarity": score})
        matched.sort(key=lambda item: item["session_similarity"], reverse=True)
        return matched[: max(1, int(self.config.session_top_k))]

    def retrieve(self, query: str, top_k: int | None = None) -> dict[str, Any]:
        # `top_k` remains the per-layer user-knowledge retrieval size for
        # compatibility with the benchmark config. Memory-in does not apply
        # one global block budget after assembling all memory levels.
        page_hits = []
        for item in self._search_sessions(query):
            page_hits.extend(item["matched_pages"])
        page_hits.sort(key=lambda x: x[1], reverse=True)
        top_pages = page_hits[: self.config.queue_capacity]
        long_items = self._search_knowledge(query, top_k=top_k)
        entries = []
        seen = set()
        for profile in self.user_profiles.values():
            text = f"[user-profile | updated={profile.last_updated}] {profile.data}"
            if text not in seen:
                entries.append({"text": text, "block_type": "user-profile", "source_ids": profile.source_ids})
                seen.add(text)
        for item in self.assistant_knowledge:
            text = f"[assistant-knowledge | ts={item.timestamp}] {item.knowledge}"
            if text not in seen:
                entries.append({"text": text, "block_type": "assistant-knowledge", "source_ids": item.source_ids})
                seen.add(text)
        for item in long_items:
            text = f"[long-term-knowledge | ts={item.timestamp}] {item.knowledge}"
            if text not in seen:
                entries.append({"text": text, "block_type": "long-term-knowledge", "source_ids": item.source_ids})
                seen.add(text)
        retrieval_queue = []
        for page, score in top_pages:
            parts = [f"[historical-memory | score={score:.3f}]", f"User: {page.user_input}", f"Time: {page.timestamp}"]
            if page.meta_info:
                parts.append(f"Conversation chain overview: {page.meta_info}")
            text = "\n".join(parts)
            if text not in seen:
                entries.append({"text": text, "block_type": "historical-memory", "source_ids": page.source_ids, "page_id": page.page_id, "score": score})
                seen.add(text)
            retrieval_queue.append({"page_id": page.page_id, "user_input": page.user_input, "agent_response": page.agent_response, "timestamp": page.timestamp, "meta_info": page.meta_info, "score": score, "source_ids": page.source_ids})
        return {
            # Memory-in-style layered assembly: each retrieval layer is
            # bounded independently, then all layers are exposed to answer.
            "entries": entries,
            "combined_texts": [entry["text"] for entry in entries],
            "retrieval_queue": retrieval_queue,
            # STM is direct recent context, not a retrieval result and does
            # not consume the top_k budget above.
            "short_term_context": self._short_term_context(),
            "n_sessions": len(self.sessions),
            "n_knowledge": len(self.knowledge_base),
            "n_profiles": len(self.user_profiles),
        }

    def memory_count(self) -> int:
        return len(self.short_term_memory) + sum(len(s.details) for s in self.sessions.values()) + len(self.knowledge_base) + len(self.assistant_knowledge) + len(self.user_profiles)


class MemoryOSMemoryMethod(RAGMethod):
    name = "memoryos"
    requires_corpus_index = False

    def __init__(self, config: MemoryOSConfig, answer_llm: LLMClient):
        self.config = config
        self.answer_llm = answer_llm
        self._runtime: _MemoryOSRuntime | None = None
        self._current_sample_id: str | None = None
        self._last_prepare_stats: dict[str, Any] = {}

    def _source_ids_for_turn(self, sample: Sample, turn: dict[str, Any], turn_index: int) -> list[str]:
        dataset = str(sample.metadata.get("dataset") or "")
        session_id = str(turn.get("session_id") or "session")
        turn_id = str(turn.get("turn_id") or f"{session_id}:{turn_index}")
        source_ids = []
        metadata = turn.get("metadata") if isinstance(turn.get("metadata"), dict) else {}
        for key in ("source_ids", "supporting_doc_ids", "evidence"):
            value = metadata.get(key) or turn.get(key)
            if isinstance(value, list):
                source_ids.extend(str(item) for item in value)
            elif value:
                source_ids.append(str(value))
        source_ids.append(session_id if dataset == "longmemeval" else turn_id)
        return _dedupe(source_ids)

    def _format_turn(self, turn: dict[str, Any]) -> str:
        speaker = str(turn.get("speaker") or turn.get("role") or "Unknown")
        content = str(turn.get("content") or "").strip()
        timestamp = str(turn.get("timestamp") or "").strip()
        turn_id = str(turn.get("turn_id") or "").strip()
        suffix = []
        if timestamp:
            suffix.append(f"Time: {timestamp}")
        if turn_id:
            suffix.append(f"ID: {turn_id}")
        return f"{speaker}: {content}" + (f" [{', '.join(suffix)}]" if suffix else "")

    def prepare_sample(self, sample: Sample) -> None:
        from tqdm import tqdm

        t0 = time.perf_counter()
        self._runtime = _MemoryOSRuntime(self.config)
        self._current_sample_id = sample.sample_id or sample.qid
        add_count = 0
        iterator = enumerate(sample.conversation_turns)
        if self.config.show_ingest_progress:
            iterator = tqdm(list(iterator), desc=f"Ingest {self._current_sample_id}", unit="turn", leave=False)
        for turn_index, turn in iterator:
            if not str(turn.get("content") or "").strip():
                continue
            self._runtime.add_chunk(self._format_turn(turn), timestamp=str(turn.get("timestamp") or "") or None, source_ids=self._source_ids_for_turn(sample, turn, turn_index))
            add_count += 1
        memory_prompt_tokens = self._runtime.prompt_tokens
        memory_completion_tokens = self._runtime.completion_tokens
        memory_total_tokens = memory_prompt_tokens + memory_completion_tokens
        self._last_prepare_stats = {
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
        }

    def _docs_from_retrieval(self, retrieval: dict[str, Any]) -> list[Document]:
        docs = []
        for index, entry in enumerate(retrieval.get("entries") or []):
            block_type = str(entry.get("block_type") or "memoryos")
            source_ids = _dedupe([str(item) for item in entry.get("source_ids", [])])
            docs.append(
                Document(
                    doc_id=str(entry.get("page_id") or f"memoryos_{index}"),
                    text=_clean_answer_memory_text(str(entry.get("text") or ""), block_type),
                    title=block_type,
                    score=entry.get("score"),
                    metadata={
                        "source": "memoryos",
                        "block_type": block_type,
                        "sample_id": self._current_sample_id,
                        "source_ids": source_ids,
                    },
                )
            )
        return docs

    def _format_short_term_context(self, retrieval: dict[str, Any]) -> str:
        items = retrieval.get("short_term_context") or []
        return "\n\n".join(str(item.get("text") or "") for item in items if item.get("text"))

    def answer(self, query: Query) -> tuple[Answer, Trace]:
        if self._runtime is None:
            raise RuntimeError("MemoryOSMemoryMethod.prepare_sample must be called before answer().")
        t0 = time.perf_counter()
        search_t0 = time.perf_counter()
        retrieval = self._runtime.retrieve(query.question, top_k=self.config.top_k)
        docs = self._docs_from_retrieval(retrieval)
        search_ms = (time.perf_counter() - search_t0) * 1000.0
        context_sections = []
        short_term_context = self._format_short_term_context(retrieval)
        if short_term_context:
            context_sections.append("[Recent short-term context]\n" + short_term_context)
        if docs:
            context_sections.append(
                "[Retrieved memories]\n" + "\n\n".join(f"[{i + 1}]\n{doc.text}" for i, doc in enumerate(docs))
            )
        context = "\n\n".join(context_sections) or "(No memory context found.)"
        prompt = self.config.prompt_template.format(memories=context, question=query.question)
        if self.config.append_current_time:
            prompt += "\n\nCurrent Time: " + time.strftime("%Y-%m-%d %H:%M:%S")
        llm_t0 = time.perf_counter()
        response = self.answer_llm.complete(
            prompt,
            system=self.config.answer_system_prompt or None,
            max_tokens=self.config.answer_max_tokens,
            temperature=self.config.temperature,
        )
        llm_ms = (time.perf_counter() - llm_t0) * 1000.0
        source_groups = [doc.metadata.get("source_ids", []) for doc in docs if doc.metadata.get("source_ids")]
        memorydata_historical_source_groups = [
            item.get("source_ids", [])
            for item in retrieval.get("retrieval_queue", [])
            if item.get("source_ids")
        ]
        total_ms = (time.perf_counter() - t0) * 1000.0
        trace = Trace(
            retrieved_docs=docs,
            reasoning_steps=[
                f"MemoryOS returned {len(docs)} retrieved evidence blocks and "
                f"{len(retrieval.get('short_term_context') or [])} direct short-term context blocks"
            ],
            prompt=prompt,
            raw_completion=response.text,
            token_usage={
                "prompt_tokens": response.prompt_tokens,
                "completion_tokens": response.completion_tokens,
            },
            latency_ms=total_ms,
            extra={
                **self._last_prepare_stats,
                "search_latency_ms": search_ms,
                "llm_latency_ms": llm_ms,
                "n_retrieved": len(docs),
                "n_short_term_context": len(retrieval.get("short_term_context") or []),
                "retrieved_source_id_groups": source_groups,
                "short_term_source_id_groups": [
                    item.get("source_ids", [])
                    for item in retrieval.get("short_term_context", [])
                    if item.get("source_ids")
                ],
                "memorydata_historical_source_id_groups": memorydata_historical_source_groups,
                "memoryos_n_sessions": retrieval.get("n_sessions"),
                "memoryos_n_knowledge": retrieval.get("n_knowledge"),
                "memoryos_n_profiles": retrieval.get("n_profiles"),
            },
        )
        return Answer(text=response.text, metadata={"method": self.name}), trace
