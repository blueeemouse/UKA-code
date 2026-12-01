from __future__ import annotations

import datetime as dt
import math
import random
import re
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np

from ...core.method import RAGMethod
from ...core.types import Answer, Document, Query, Sample, Trace
from ...llm.base import LLMClient


_MONTH_NAMES = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)


ANSWER_PROMPT = (
    "Based on the following context from previous conversations, answer the question"
    "(give concise and direct answer in 1-5 words, do not give thinking process).\n\n"
    "Relevant Context:\n"
    "---------------------\n"
    "{context_str}\n"
    "---------------------\n"
    "Question: {query_str}\n\n"
    "Answer:"
)

SUMMARY_PROMPT_TEMPLATE = (
    "Please summarize the following dialogue as concisely as possible, extracting the "
    "main themes and key information. If there are multiple key events, you may "
    "summarize them separately. Dialogue content:\n\n"
    "{dialogue}\n\n"
    "Summarization:"
)

PERSONALITY_PROMPT_TEMPLATE = (
    "Based on the following dialogue, please summarize {speaker_a}'s personality "
    "traits and emotions, and devise response strategies based on your speculation. "
    "Dialogue content:\n\n"
    "{dialogue}\n\n"
    "{speaker_a}'s personality traits, emotions, and AI's response strategy are:"
)

MEMORY_SUMMARY_SYSTEM_PROMPT = "You are an expert at summarizing conversations."

MEMORY_PERSONALITY_SYSTEM_PROMPT = "You are an expert in psychological analysis."


SC_SUMMARY_PROMPT_TEMPLATE = (
    "Please summarize the following dialogue as concisely as possible, extracting the "
    "main themes and key information. If there are multiple key events, you may "
    "summarize them separately.\n\n"
    "IMPORTANT REQUIREMENTS for making every summarized statement self-contained "
    "and independently interpretable:\n"
    "1. Resolve all pronouns and references (e.g., \"it\", \"they\", \"he\", \"she\", "
    "\"that\") to explicit entities or names. Never leave a pronoun unresolved.\n"
    "2. Convert relative time expressions (e.g., \"yesterday\", \"last week\", \"next "
    "month\", \"last year\") into concrete dates or time references, using the "
    "session timestamp below as the anchor.\n"
    "3. Include the key entities, their roles, and necessary context so the statement "
    "can be understood WITHOUT reading the original dialogue.\n"
    "4. Keep facts faithful to the dialogue; do not invent information.\n\n"
    "Session timestamp: {session_timestamp}\n\n"
    "Dialogue content:\n\n"
    "{dialogue}\n\n"
    "Summarization:"
)

SC_PERSONALITY_PROMPT_TEMPLATE = (
    "Based on the following dialogue, please summarize {speaker_a}'s personality "
    "traits and emotions, and devise response strategies based on your speculation. "
    "\n\n"
    "IMPORTANT REQUIREMENTS for making every statement self-contained and "
    "independently interpretable:\n"
    "1. Always refer to {speaker_a} by name (or \"the speaker {speaker_a}\"); never use "
    "unresolved pronouns, so the analysis can be read standalone.\n"
    "2. Convert relative time expressions to concrete dates using the session "
    "timestamp below as the anchor.\n"
    "3. Distinguish the speaker's own traits from the other speaker's traits.\n"
    "4. Keep statements faithful to the dialogue; do not invent information.\n\n"
    "Session timestamp: {session_timestamp}\n\n"
    "Dialogue content:\n\n"
    "{dialogue}\n\n"
    "{speaker_a}'s personality traits, emotions, and AI's response strategy are:"
)



@dataclass
class MemoryBankConfig:
    top_k: int = 10
    method_name: str = "memorybank"
    memory_dir: str = ""
    memory_llm_provider: str = "vllm"
    memory_llm_model: str = "/raid5/zhiyangli/model/Qwen2.5-7B-Instruct"
    memory_llm_api_key: str = "EMPTY"
    memory_llm_base_url: str = "http://localhost:8000/v1"
    memory_embedding_model: str = "/raid5/zhiyangli/model/all-MiniLM-L6-v2"
    memory_embedding_dim: int = 384
    answer_max_tokens: int = 128
    temperature: float = 0.0
    memory_llm_temperature: float = 0.7
    enable_forgetting: bool = False
    answer_prompt: str = ANSWER_PROMPT
    summary_prompt_template: str = SC_SUMMARY_PROMPT_TEMPLATE
    personality_prompt_template: str = SC_PERSONALITY_PROMPT_TEMPLATE


class MemoryBankSCMemoryMethod(RAGMethod):
    name = "memorybank_sc"
    requires_corpus_index = False

    def __init__(self, config: MemoryBankConfig, answer_llm: LLMClient):
        self.config = config
        self.answer_llm = answer_llm
        self._embedder = self._create_embedder(config)
        self._memory_llm_client = self._create_memory_llm_client(config)
        self._current_sample_id: str | None = None
        self._memory_docs: list[str] = []
        self._memory_doc_source_ids: list[list[str]] = []
        self._doc_embeddings: np.ndarray | None = None
        self._last_prepare_stats: dict[str, Any] = {}
        self._session_analyses: list[dict[str, Any]] = []
        self._memory_doc_session_dates: list[dt.date] = []
        self._memory_doc_strengths: list[float] = []
        self._latest_session_date: dt.date | None = None

    @staticmethod
    def _embedding_device() -> str | None:
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
        except ImportError:
            pass
        return None

    def _create_embedder(self, config: MemoryBankConfig):
        from sentence_transformers import SentenceTransformer

        device = self._embedding_device()
        if device:
            return SentenceTransformer(config.memory_embedding_model, device=device)
        return SentenceTransformer(config.memory_embedding_model)

    def _create_memory_llm_client(self, config: MemoryBankConfig):
        from openai import OpenAI

        return OpenAI(
            api_key=config.memory_llm_api_key,
            base_url=config.memory_llm_base_url,
            timeout=120.0,
        )

    def _call_memory_llm(
        self, user_content: str, system: str | None = None
    ) -> str:
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user_content})
        response = self._memory_llm_client.chat.completions.create(
            model=self.config.memory_llm_model,
            messages=messages,
            temperature=self.config.memory_llm_temperature,
            max_tokens=400,
            timeout=60,
        )
        try:
            return str(response.choices[0].message.content).strip()
        except Exception:
            return str(response).strip()

    def _build_session_pairs(
        self,
        session_turns: list[dict[str, Any]],
        speaker_a: str,
        speaker_b: str,
    ) -> tuple[list[dict[str, str]], list[list[str]]]:
        pairs: list[dict[str, str]] = []
        pair_turn_ids: list[list[str]] = []
        index = 0
        while index < len(session_turns) - 1:
            current = session_turns[index]
            next_turn = session_turns[index + 1]
            cur_speaker = str(current.get("speaker") or "")
            next_speaker = str(next_turn.get("speaker") or "")
            if (
                cur_speaker in {speaker_a, speaker_b}
                and next_speaker in {speaker_a, speaker_b}
                and cur_speaker != next_speaker
            ):
                pairs.append(
                    {
                        "query": f"{cur_speaker}: {current.get('content', '')}",
                        "response": f"{next_speaker}: {next_turn.get('content', '')}",
                    }
                )
                pair_turn_ids.append(
                    [
                        str(current.get("turn_id") or ""),
                        str(next_turn.get("turn_id") or ""),
                    ]
                )
                index += 2
            else:
                index += 1
        return pairs, pair_turn_ids

    def _generate_session_summary(
        self, pairs: list[dict[str, str]], session_timestamp: str | None = None
    ) -> str:
        dialogue_text = "\n".join(f"{p['query']}\n{p['response']}" for p in pairs)
        user_prompt = self.config.summary_prompt_template.format(
            dialogue=dialogue_text,
            session_timestamp=session_timestamp or "",
        )
        return self._call_memory_llm(user_prompt, system=MEMORY_SUMMARY_SYSTEM_PROMPT)

    def _generate_personality_analysis(
        self,
        pairs: list[dict[str, str]],
        speaker_a: str,
        session_timestamp: str | None = None,
    ) -> str:
        dialogue_text = "\n".join(f"{p['query']}\n{p['response']}" for p in pairs)
        user_prompt = self.config.personality_prompt_template.format(
            speaker_a=speaker_a,
            dialogue=dialogue_text,
            session_timestamp=session_timestamp or "",
        )
        return self._call_memory_llm(user_prompt, system=MEMORY_PERSONALITY_SYSTEM_PROMPT)

    @staticmethod
    def _parse_date(timestamp: str) -> dt.date | None:
        """Parse a variety of timestamp formats to a date."""
        text = str(timestamp).strip()
        # "10:31 am on 13 October, 2023"
        match = re.match(
            r".*?(\d{1,2})\s+(January|February|March|April|May|June|July|"
            r"August|September|October|November|December),\s*(\d{4})",
            text,
            re.IGNORECASE,
        )
        if match:
            day = int(match[1])
            month_str = match[2].capitalize()
            year = int(match[3])
            try:
                return dt.date(year, _MONTH_NAMES.index(month_str) + 1, day)
            except ValueError:
                pass
        for pattern in (
            r"(\d{4})/(\d{1,2})/(\d{1,2})",
            r"(\d{4})-(\d{1,2})-(\d{1,2})",
        ):
            match = re.search(pattern, text)
            if match:
                try:
                    return dt.date(int(match[1]), int(match[2]), int(match[3]))
                except ValueError:
                    continue
        return None

    @staticmethod
    def _forgetting_retrievability(days_elapsed: float, strength: float) -> float:
        """Ebbinghaus forgetting curve: R = exp(-t / (5 * S))."""
        if strength <= 0:
            return 0.0
        return math.exp(-days_elapsed / (5.0 * strength))

    def _format_memories(self, docs: list[str]) -> str:
        if not docs:
            return "No relevant memory found."
        return "\n".join(docs)

    def prepare_sample(self, sample: Sample) -> None:
        t0 = time.perf_counter()
        sample_id = sample.sample_id or sample.qid
        speaker_a = str(sample.metadata.get("speaker_a") or "speaker_a")
        speaker_b = str(sample.metadata.get("speaker_b") or "speaker_b")

        turns_by_session: dict[str, list[dict[str, Any]]] = defaultdict(list)
        session_timestamps: dict[str, str] = {}
        for turn in sample.conversation_turns:
            sid = str(turn.get("session_id") or "")
            turns_by_session[sid].append(turn)
            timestamp = turn.get("timestamp")
            if timestamp and sid not in session_timestamps:
                session_timestamps[sid] = str(timestamp)

        session_dates: dict[str, dt.date | None] = {}
        for sid, ts in session_timestamps.items():
            session_dates[sid] = self._parse_date(ts)

        valid_dates = [d for d in session_dates.values() if d is not None]
        latest_date = max(valid_dates) if valid_dates else None

        memory_docs: list[str] = []
        doc_source_ids: list[list[str]] = []
        doc_session_dates: list[dt.date] = []
        session_analyses: list[dict[str, Any]] = []
        summary_call_count = 0

        for session_id in sorted(turns_by_session.keys()):
            session_turns = turns_by_session[session_id]
            timestamp = session_timestamps.get(session_id, session_id)
            pairs, pair_turn_ids = self._build_session_pairs(session_turns, speaker_a, speaker_b)
            if not pairs:
                continue

            session_date = session_dates.get(session_id)
            session_turn_ids = [str(turn.get("turn_id") or "") for turn in session_turns]

            for pair in pairs:
                memory_docs.append(
                    f"Session {timestamp}: {pair['query']} -> {pair['response']}"
                )
                doc_session_dates.append(session_date)

            doc_source_ids.extend(pair_turn_ids)

            summary = self._generate_session_summary(pairs, session_timestamp=timestamp)
            summary_call_count += 1
            memory_docs.append(f"Session {timestamp} Summary: {summary}")
            doc_session_dates.append(session_date)
            doc_source_ids.append(session_turn_ids)

            personality = self._generate_personality_analysis(pairs, speaker_a, session_timestamp=timestamp)
            summary_call_count += 1
            memory_docs.append(f"Session {timestamp} Personality: {personality}")
            doc_session_dates.append(session_date)
            doc_source_ids.append(session_turn_ids)

            session_analyses.append(
                {
                    "sample_id": sample_id,
                    "session_id": session_id,
                    "timestamp": timestamp,
                    "summary": summary,
                    "personality": personality,
                }
            )

        if memory_docs:
            embeddings = self._embedder.encode(memory_docs, show_progress_bar=False)
            self._doc_embeddings = np.asarray(embeddings, dtype=np.float32)
        else:
            self._doc_embeddings = None

        self._current_sample_id = sample_id
        self._memory_docs = memory_docs
        self._memory_doc_source_ids = doc_source_ids
        self._memory_doc_session_dates = doc_session_dates
        self._memory_doc_strengths = [1.0] * len(memory_docs)
        self._latest_session_date = latest_date
        self._session_analyses = session_analyses
        self._last_prepare_stats = {
            "prepare_latency_ms": (time.perf_counter() - t0) * 1000.0,
            "n_sessions": len(turns_by_session),
            "n_sessions_with_pairs": sum(1 for _ in session_analyses),
            "n_memory_docs": len(memory_docs),
            "summary_call_count": summary_call_count,
            "prepare_token_usage_available": False,
        }

    def answer(self, query: Query) -> tuple[Answer, Trace]:
        t0 = time.perf_counter()
        sample_id = str(query.metadata.get("sample_id") or self._current_sample_id or "sample")
        top_k = self.config.top_k

        if self._doc_embeddings is None or not self._memory_docs:
            answer = Answer(text="No information available in memory.")
            trace = Trace(
                retrieved_docs=[],
                prompt=None,
                raw_completion=None,
                token_usage={},
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                extra={"memory_empty": True, **self._last_prepare_stats},
            )
            return answer, trace

        search_t0 = time.perf_counter()
        query_embedding = np.asarray(
            self._embedder.encode([query.question], show_progress_bar=False)[0],
            dtype=np.float32,
        )
        doc_matrix = self._doc_embeddings
        doc_norms = np.linalg.norm(doc_matrix, axis=1)
        query_norm = np.linalg.norm(query_embedding)
        denominator = np.maximum(doc_norms * max(query_norm, 1e-12), 1e-12)
        similarities = np.dot(doc_matrix, query_embedding) / denominator

        n_docs = len(self._memory_docs)
        forgotten_count = 0
        if self.config.enable_forgetting and self._latest_session_date is not None:
            candidate_mask = np.ones(n_docs, dtype=bool)
            for idx in range(n_docs):
                doc_date = self._memory_doc_session_dates[idx]
                if doc_date is None:
                    continue
                days_elapsed = max(
                    (self._latest_session_date - doc_date).days, 0
                )
                retrievability = self._forgetting_retrievability(
                    days_elapsed, self._memory_doc_strengths[idx]
                )
                if random.random() >= retrievability:
                    candidate_mask[idx] = False
                    forgotten_count += 1
            similarities = np.where(candidate_mask, similarities, -np.inf)

        actual_top_k = min(max(int(top_k), 1), len(self._memory_docs))
        top_indices = np.argsort(-similarities)[:actual_top_k]
        search_ms = (time.perf_counter() - search_t0) * 1000.0

        retrieved_docs: list[Document] = []
        retrieved_texts: list[str] = []
        for rank, idx in enumerate(top_indices):
            score = float(similarities[int(idx)])
            if score == float("-inf"):
                continue
            text = self._memory_docs[int(idx)]
            retrieved_docs.append(
                Document(
                    doc_id=f"memorybank:{sample_id}:{int(idx)}",
                    text=text,
                    score=score,
                    metadata={
                        "source": "memorybank",
                        "similarity": score,
                        "doc_index": int(idx),
                        "retrieval_rank": rank,
                        "source_ids": self._memory_doc_source_ids[int(idx)]
                        if int(idx) < len(self._memory_doc_source_ids)
                        else [],
                    },
                )
            )
            retrieved_texts.append(text)

        if self.config.enable_forgetting:
            for doc in retrieved_docs:
                doc_idx = doc.metadata["doc_index"]
                self._memory_doc_strengths[doc_idx] += 1.0

        prompt = self.config.answer_prompt.format(
            context_str=self._format_memories(retrieved_texts),
            query_str=query.question,
        )

        llm_t0 = time.perf_counter()
        response = self.answer_llm.complete(
            prompt,
            max_tokens=self.config.answer_max_tokens,
            temperature=self.config.temperature,
        )
        llm_ms = (time.perf_counter() - llm_t0) * 1000.0
        total_ms = (time.perf_counter() - t0) * 1000.0

        trace = Trace(
            retrieved_docs=retrieved_docs,
            prompt=prompt,
            raw_completion=response.text,
            token_usage={
                "prompt_tokens": response.prompt_tokens,
                "completion_tokens": response.completion_tokens,
            },
            latency_ms=total_ms,
            extra={
                "llm_latency_ms": llm_ms,
                "memory_search_latency_ms": search_ms,
                "n_retrieved_memories": len(retrieved_docs),
                "n_total_memory_docs": len(self._memory_docs),
                "forgetting_enabled": self.config.enable_forgetting,
                "n_forgotten_docs": forgotten_count,
                **self._last_prepare_stats,
            },
        )
        return Answer(text=response.text), trace
