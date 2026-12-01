"""Adaptive-RAG: Dynamic retrieval strategy selection based on question complexity.

Core idea from Jeong et al. (NAACL 2024): Use a classifier to determine whether
a question needs no retrieval, single-step retrieval, or multi-step retrieval.

This implementation:
1. Uses an LLM-based complexity classifier (simplified from the original T5 classifier)
2. Routes to three strategies:
   - No-Retrieval: For simple/factoid questions answerable from parametric knowledge
   - Single-step: For moderate complexity questions requiring one retrieval round
   - Multi-step: For complex multi-hop questions requiring iterative retrieval
3. Outputs results in the same format as other RAG methods for fair comparison
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from enum import Enum

from ...core.method import RAGMethod
from ...core.types import Answer, Document, Query, Sample, Trace
from ...llm.base import LLMClient
from ...retrievers.dense import DenseRetriever


class ComplexityLevel(Enum):
    """Question complexity levels."""
    SIMPLE = "simple"      # No retrieval needed
    MODERATE = "moderate"  # Single-step retrieval
    COMPLEX = "complex"    # Multi-step retrieval


CLASSIFY_SYSTEM = (
    "You are a question complexity classifier for retrieval-augmented QA. "
    "Analyze the question's reasoning requirements, not just the topic familiarity.\n\n"
    "Classification rules:\n"
    "- simple: Extremely basic facts (e.g., 'What is 2+2?', 'What color is the sky?', "
    "'How many days in a week?'). Questions that require NO external information.\n\n"
    "- moderate: Single-step lookup questions. Ask about ONE specific entity, fact, or relationship. "
    "Can be answered by retrieving ONE relevant document. Examples:\n"
    "  * 'Who directed the movie Inception?'\n"
    "  * 'When was Barack Obama born?'\n"
    "  * 'What is the capital of France?'\n\n"
    "- complex: Multi-hop reasoning questions. Require TWO or MORE retrieval steps or reasoning operations. "
    "Look for these patterns:\n"
    "  * Comparison: 'Were X and Y the same nationality?', 'Which is older: A or B?'\n"
    "  * Relationships: 'Who is the mother of X's daughter?', 'What team did X's coach play for?'\n"
    "  * Multiple entities: 'List all movies directed by X AND starring Y'\n"
    "  * Inference: 'If X happened in year Y, what was the Z during that time?'\n"
    "  * Bridge entities: Questions connecting A to B through intermediate C\n\n"
    "IMPORTANT: Most questions in multi-hop datasets are COMPLEX, not moderate. "
    "If you see comparison, relationship chains, or multiple entities → classify as COMPLEX.\n"
    "Return ONLY one word: simple, moderate, or complex"
)

CLASSIFY_TEMPLATE = """Question: {question}

Step 1: Identify if this requires external info (if no → simple)
Step 2: Count distinct entities/facts needed (1 → moderate, 2+ → likely complex)
Step 3: Check for multi-hop patterns (comparison, relationships, inference → complex)

Classification (simple/moderate/complex):"""

NO_RETRIEVAL_SYSTEM = (
    "You are a precise question-answering assistant. "
    "Answer the question directly with a short, factual answer. "
    "If the answer is a named entity, date, number, or short phrase, "
    "reply with that span only. "
    'Do not guess. If you do not know the answer, reply only with "unknown".'
)

NO_RETRIEVAL_TEMPLATE = """Question: {question}
Answer:"""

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

NEXT_QUERY_SYSTEM = (
    "You are a retrieval query planner for multi-hop question answering. "
    "Given the original question and evidence collected so far, produce the "
    "next short factual search query needed to answer the question. "
    "If the evidence is already sufficient, return ONLY: [DONE]"
)

NEXT_QUERY_TEMPLATE = """Question: {question}

Evidence collected so far:
{evidence}

Next retrieval query or [DONE]:"""

EVIDENCE_SYSTEM = (
    "You are a precise evidence extraction assistant. Use only the provided "
    "context and produce one short factual sentence that helps answer the "
    "question. If the context is insufficient, return ONLY: [DONE]"
)

EVIDENCE_TEMPLATE = """Context:
{context}

Question: {question}
Evidence sentence:"""


def _parse_classification(text: str) -> ComplexityLevel:
    """Parse classification from LLM output with balanced bias."""
    text = text.strip().lower()

    # Check for clear, unambiguous classification
    if text == "simple":
        return ComplexityLevel.SIMPLE
    elif text == "moderate":
        return ComplexityLevel.MODERATE
    elif text == "complex":
        return ComplexityLevel.COMPLEX

    # More robust keyword matching with priority for complex detection
    # Prioritize complex detection for multi-hop questions
    if re.search(r'\bcomplex\b', text):
        return ComplexityLevel.COMPLEX
    elif "simple" in text and "moderate" not in text:
        return ComplexityLevel.SIMPLE
    elif "moderate" in text:
        return ComplexityLevel.MODERATE
    else:
        # Default to MODERATE only when truly uncertain
        return ComplexityLevel.MODERATE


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


def _is_done(text: str) -> bool:
    """Return True when a planner/extractor says no more retrieval is needed."""
    normalized = text.strip().lower()
    return normalized in {"[done]", "done", "[stop]", "stop", "[eoq]"}


def _clean_query(text: str) -> str:
    """Normalize an LLM-produced retrieval query into a single usable line."""
    text = text.strip().strip('"').strip("'")
    text = re.sub(r"^(next retrieval query|query)\s*:\s*", "", text, flags=re.I)
    return text.splitlines()[0].strip() if text else ""


@dataclass
class AdaptiveRAGConfig:
    """Configuration for Adaptive-RAG."""
    # Retrieval parameters
    top_k: int = 5
    chunk_mode: str = "paragraph"
    max_tokens: int = 128
    multi_step_max_steps: int = 2

    # LLM parameters
    temperature: float = 0.0
    classify_temperature: float = 0.0
    decompose_temperature: float = 0.0

    # System prompts
    answer_system: str = ANSWER_SYSTEM
    answer_template: str = ANSWER_TEMPLATE
    classify_system: str = CLASSIFY_SYSTEM
    classify_template: str = CLASSIFY_TEMPLATE
    method_name: str = "adaptive_rag"


class AdaptiveRAG(RAGMethod):
    """Adaptive-RAG: Dynamic retrieval strategy based on question complexity."""

    name = "adaptive_rag"
    requires_corpus_index = False

    def __init__(
        self,
        retriever: DenseRetriever,
        llm: LLMClient,
        config: AdaptiveRAGConfig | None = None,
    ):
        self.retriever = retriever
        self.llm = llm
        self.config = config or AdaptiveRAGConfig()

    def _chunk(self, docs: list[Document]) -> list[Document]:
        """Chunk documents for indexing."""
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
        """Prepare sample by indexing context documents."""
        chunks = self._chunk(sample.context_docs)
        self.retriever.index_documents(chunks)

    def _classify_complexity(self, question: str) -> tuple[ComplexityLevel, str]:
        """Classify question complexity using LLM."""
        prompt = self.config.classify_template.format(question=question)
        resp = self.llm.complete(
            prompt,
            system=self.config.classify_system,
            max_tokens=10,
            temperature=self.config.classify_temperature,
        )
        level = _parse_classification(resp.text)
        return level, resp.text

    def _answer_no_retrieval(self, question: str) -> tuple[str, Trace]:
        """Answer without retrieval (for simple questions)."""
        t0 = time.perf_counter()
        prompt = NO_RETRIEVAL_TEMPLATE.format(question=question)
        resp = self.llm.complete(
            prompt,
            system=NO_RETRIEVAL_SYSTEM,
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        trace = Trace(
            retrieved_docs=[],
            reasoning_steps=["Classified as SIMPLE: no retrieval needed"],
            prompt=prompt,
            raw_completion=resp.text,
            token_usage={
                "prompt_tokens": resp.prompt_tokens,
                "completion_tokens": resp.completion_tokens,
            },
            latency_ms=latency_ms,
            extra={"strategy": "no_retrieval", "complexity": "simple"},
        )
        return resp.text, trace

    def _answer_single_step(self, question: str) -> tuple[str, Trace]:
        """Answer with single-step retrieval (for moderate complexity)."""
        t0 = time.perf_counter()

        # Retrieve documents
        docs = self.retriever.search(question, top_k=self.config.top_k)

        # Format context
        context_parts = []
        for i, d in enumerate(docs, start=1):
            title = d.title or d.doc_id
            context_parts.append(f"[{i}] Title: {title}\n{d.text}")
        context_str = "\n\n".join(context_parts)

        # Generate answer
        llm_t0 = time.perf_counter()
        prompt = self.config.answer_template.format(
            context=context_str, question=question
        )
        resp = self.llm.complete(
            prompt,
            system=self.config.answer_system,
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
        )
        llm_ms = (time.perf_counter() - llm_t0) * 1000.0
        latency_ms = (time.perf_counter() - t0) * 1000.0

        trace = Trace(
            retrieved_docs=docs,
            reasoning_steps=["Classified as MODERATE: single-step retrieval"],
            prompt=prompt,
            raw_completion=resp.text,
            token_usage={
                "prompt_tokens": resp.prompt_tokens,
                "completion_tokens": resp.completion_tokens,
            },
            latency_ms=latency_ms,
            extra={
                "strategy": "single_step",
                "complexity": "moderate",
                "llm_latency_ms": llm_ms,
            },
        )
        return resp.text, trace

    def _merge_iterative_docs(
        self,
        per_step_results: list[list[Document]],
    ) -> list[Document]:
        """Merge iterative retrieval results in step order, deduplicating docs."""
        limit = self.config.top_k + self.config.multi_step_max_steps
        merged: list[Document] = []
        seen: set[str] = set()

        for docs in per_step_results:
            for d in docs:
                if d.doc_id in seen:
                    continue
                merged.append(d)
                seen.add(d.doc_id)
                if len(merged) >= limit:
                    return merged

        return merged

    def _answer_multi_step(self, question: str) -> tuple[str, Trace]:
        """Answer with iterative multi-step retrieval for complex questions.

        This follows the reference Adaptive-RAG/IRCoT style more closely than
        parallel sub-query retrieval: retrieve with the original question first,
        generate one evidence sentence, then use that sentence as the next
        retrieval query while accumulating retrieved paragraphs.
        """
        t0 = time.perf_counter()
        reasoning_steps: list[str] = []
        per_step_results: list[list[Document]] = []
        retrieval_queries: list[str] = []
        evidence_sentences: list[str] = []
        prompt_tokens_total = 0
        completion_tokens_total = 0

        next_query = question
        for step_idx in range(self.config.multi_step_max_steps):
            docs = self.retriever.search(next_query, top_k=self.config.top_k)
            per_step_results.append(docs)
            retrieval_queries.append(next_query)
            reasoning_steps.append(
                f"Step {step_idx + 1}: retrieved {len(docs)} docs for query: {next_query}"
            )

            step_docs = self._merge_iterative_docs(per_step_results)
            step_context = "\n\n".join(
                f"[{i}] Title: {d.title or d.doc_id}\n{d.text}"
                for i, d in enumerate(step_docs, start=1)
            )

            evidence_prompt = EVIDENCE_TEMPLATE.format(
                context=step_context, question=question
            )
            evidence_resp = self.llm.complete(
                evidence_prompt,
                system=EVIDENCE_SYSTEM,
                max_tokens=64,
                temperature=self.config.temperature,
            )
            prompt_tokens_total += evidence_resp.prompt_tokens
            completion_tokens_total += evidence_resp.completion_tokens

            evidence = evidence_resp.text.strip()
            if _is_done(evidence):
                reasoning_steps.append(f"Step {step_idx + 1}: evidence extraction stopped")
                break

            evidence_sentences.append(evidence)
            reasoning_steps.append(f"Step {step_idx + 1}: evidence: {evidence}")

            if step_idx + 1 >= self.config.multi_step_max_steps:
                break

            planner_prompt = NEXT_QUERY_TEMPLATE.format(
                question=question,
                evidence="\n".join(evidence_sentences) or "(none)",
            )
            planner_resp = self.llm.complete(
                planner_prompt,
                system=NEXT_QUERY_SYSTEM,
                max_tokens=64,
                temperature=self.config.decompose_temperature,
            )
            prompt_tokens_total += planner_resp.prompt_tokens
            completion_tokens_total += planner_resp.completion_tokens

            planned_query = _clean_query(planner_resp.text)
            if _is_done(planned_query) or not planned_query:
                reasoning_steps.append(f"Step {step_idx + 1}: planner stopped")
                break
            next_query = planned_query

        final_docs = self._merge_iterative_docs(per_step_results)
        reasoning_steps.append(
            f"Retrieved {len(final_docs)} unique documents over {len(per_step_results)} iterative steps"
        )

        # Format context
        context_parts = []
        for i, d in enumerate(final_docs, start=1):
            title = d.title or d.doc_id
            context_parts.append(f"[{i}] Title: {title}\n{d.text}")
        context_str = "\n\n".join(context_parts)

        # Generate answer
        llm_t0 = time.perf_counter()
        prompt = self.config.answer_template.format(
            context=context_str, question=question
        )
        resp = self.llm.complete(
            prompt,
            system=self.config.answer_system,
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
        )
        llm_ms = (time.perf_counter() - llm_t0) * 1000.0
        latency_ms = (time.perf_counter() - t0) * 1000.0

        trace = Trace(
            retrieved_docs=final_docs,
            reasoning_steps=reasoning_steps,
            prompt=prompt,
            raw_completion=resp.text,
            token_usage={
                "prompt_tokens": prompt_tokens_total + resp.prompt_tokens,
                "completion_tokens": completion_tokens_total + resp.completion_tokens,
            },
            latency_ms=latency_ms,
            extra={
                "strategy": "multi_step",
                "complexity": "complex",
                "llm_latency_ms": llm_ms,
                "retrieval_queries": retrieval_queries,
                "evidence_sentences": evidence_sentences,
                "per_step_doc_counts": [len(r) for r in per_step_results],
            },
        )
        return resp.text, trace

    def answer(self, query: Query) -> tuple[Answer, Trace]:
        """Answer a query using adaptive strategy selection."""
        # Classify question complexity
        complexity, classify_raw = self._classify_complexity(query.question)

        # Route to appropriate strategy
        if complexity == ComplexityLevel.SIMPLE:
            answer_text, trace = self._answer_no_retrieval(query.question)
        elif complexity == ComplexityLevel.MODERATE:
            answer_text, trace = self._answer_single_step(query.question)
        else:  # COMPLEX
            answer_text, trace = self._answer_multi_step(query.question)

        # Add classification info to trace
        trace.extra = trace.extra or {}
        trace.extra["classify_raw"] = classify_raw
        trace.extra["classified_complexity"] = complexity.value

        return Answer(text=answer_text), trace
