"""Graph-Memory SubQuery RAG.

This method composes three design components:

1. LLM query decomposition.
2. Dense retrieval for each sub-query.
3. Lightweight graph expansion over the local evidence pool.

The graph is not a persistent external database.  It is a per-corpus or
per-sample evidence graph built from titles, capitalized mentions, acronyms,
and content keywords.  Retrieved seed documents are expanded through graph
neighbors, and the final answer prompt includes a compact "graph memory" that
records sub-queries, seed documents, expanded documents, and linking entities.
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from ...core.method import RAGMethod
from ...core.types import Answer, Document, Query, Sample, Trace
from ...llm.base import LLMClient
from ...retrievers.dense import DenseRetriever
from .subquery_rag import DECOMPOSE_SYSTEM, DECOMPOSE_TEMPLATE, _parse_subqueries


ANSWER_SYSTEM = (
    "You are a precise graph-memory question-answering assistant. Use the "
    "provided evidence and graph memory. Return only the final short answer "
    "span for entity/date/number questions; for summary questions, return one "
    "concise sentence."
)

ANSWER_TEMPLATE = """Graph memory:
{memory}

Evidence:
{context}

Question: {question}
Answer:"""

STOPWORDS = {
    "about",
    "after",
    "also",
    "among",
    "because",
    "before",
    "between",
    "could",
    "during",
    "first",
    "from",
    "have",
    "into",
    "only",
    "other",
    "over",
    "same",
    "some",
    "such",
    "than",
    "that",
    "their",
    "then",
    "there",
    "these",
    "this",
    "those",
    "through",
    "under",
    "when",
    "where",
    "which",
    "while",
    "with",
    "would",
}


@dataclass
class GraphMemorySubQueryConfig:
    top_k: int = 5
    graph_expand_k: int = 2
    max_context_docs: int = 12
    max_entity_docs: int = 40
    chunk_mode: str = "paragraph"
    max_tokens: int = 128
    decompose_max_tokens: int = 256
    temperature: float = 0.0
    decompose_temperature: float = 0.0
    system_prompt: str = ANSWER_SYSTEM
    prompt_template: str = ANSWER_TEMPLATE


@dataclass
class _GraphMemory:
    docs: dict[str, Document] = field(default_factory=dict)
    doc_entities: dict[str, set[str]] = field(default_factory=dict)
    neighbors: dict[str, Counter[str]] = field(default_factory=lambda: defaultdict(Counter))


def _normalize_entity(text: str) -> str:
    text = re.sub(r"[^A-Za-z0-9\s_-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text


def _entities_from_text(title: str | None, text: str) -> set[str]:
    entities: set[str] = set()
    if title:
        norm_title = _normalize_entity(title)
        if len(norm_title) >= 3:
            entities.add(norm_title)

    # Capitalized multi-word mentions and acronyms catch many entity names in
    # Wikipedia-style evidence without requiring a heavy NLP dependency.
    for match in re.finditer(r"\b(?:[A-Z][A-Za-z0-9_-]+(?:\s+|$)){1,5}", text):
        ent = _normalize_entity(match.group())
        if len(ent) >= 3 and ent not in STOPWORDS:
            entities.add(ent)
    for match in re.finditer(r"\b[A-Z]{2,}\b", text):
        ent = _normalize_entity(match.group())
        if len(ent) >= 2:
            entities.add(ent)

    # Add a small keyword layer so graph expansion still works for medical or
    # lower-case technical text.
    words = re.findall(r"\b[A-Za-z][A-Za-z0-9_-]{4,}\b", text.lower())
    for word, _count in Counter(w for w in words if w not in STOPWORDS).most_common(24):
        entities.add(word)
    return entities


class GraphMemorySubQueryRAG(RAGMethod):
    name = "graph_memory_subquery"
    requires_corpus_index = False

    def __init__(
        self,
        retriever: DenseRetriever,
        llm: LLMClient,
        config: GraphMemorySubQueryConfig | None = None,
    ):
        self.retriever = retriever
        self.llm = llm
        self.config = config or GraphMemorySubQueryConfig()
        self.graph = _GraphMemory()

    def _chunk(self, docs: list[Document]) -> list[Document]:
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

    def build_graph(self, docs: list[Document]) -> None:
        graph = _GraphMemory()
        entity_to_docs: dict[str, list[str]] = defaultdict(list)
        for doc in docs:
            graph.docs[doc.doc_id] = doc
            ents = _entities_from_text(doc.title, doc.text)
            graph.doc_entities[doc.doc_id] = ents
            for ent in ents:
                entity_to_docs[ent].append(doc.doc_id)

        for ent, doc_ids in entity_to_docs.items():
            if len(doc_ids) < 2 or len(doc_ids) > self.config.max_entity_docs:
                continue
            for src in doc_ids:
                for dst in doc_ids:
                    if src != dst:
                        graph.neighbors[src][dst] += 1
        self.graph = graph

    def prepare_sample(self, sample: Sample) -> None:
        chunks = self._chunk(sample.context_docs)
        self.retriever.index_documents(chunks)
        self.build_graph(chunks)

    def _decompose(self, question: str) -> tuple[list[str], str, int, int]:
        prompt = DECOMPOSE_TEMPLATE.format(question=question)
        resp = self.llm.complete(
            prompt,
            system=DECOMPOSE_SYSTEM,
            max_tokens=self.config.decompose_max_tokens,
            temperature=self.config.decompose_temperature,
        )
        sub_queries = _parse_subqueries(resp.text, question)
        if question not in sub_queries:
            sub_queries = [question] + sub_queries
        return sub_queries[:4], resp.text, resp.prompt_tokens, resp.completion_tokens

    def _expand_docs(self, seeds: list[Document]) -> tuple[list[Document], list[dict]]:
        expanded: list[Document] = []
        links: list[dict] = []
        seed_ids = {d.doc_id for d in seeds}
        seen = set(seed_ids)
        for seed in seeds:
            neighbor_ids = [
                doc_id
                for doc_id, _weight in self.graph.neighbors.get(seed.doc_id, Counter()).most_common(
                    self.config.graph_expand_k
                )
                if doc_id not in seen
            ]
            for doc_id in neighbor_ids:
                doc = self.graph.docs.get(doc_id)
                if doc is None:
                    continue
                seed_entities = self.graph.doc_entities.get(seed.doc_id, set())
                neighbor_entities = self.graph.doc_entities.get(doc_id, set())
                shared = sorted(seed_entities & neighbor_entities)[:5]
                expanded_doc = Document(
                    doc_id=doc.doc_id,
                    text=doc.text,
                    title=doc.title,
                    score=0.0,
                    metadata={**doc.metadata, "graph_seed_doc_id": seed.doc_id, "graph_shared_entities": shared},
                )
                expanded.append(expanded_doc)
                links.append(
                    {
                        "seed_doc_id": seed.doc_id,
                        "expanded_doc_id": doc_id,
                        "shared_entities": shared,
                    }
                )
                seen.add(doc_id)
        return expanded, links

    def _merge_docs(self, docs: list[Document]) -> list[Document]:
        seen: dict[str, Document] = {}
        for doc in docs:
            if doc.doc_id not in seen:
                seen[doc.doc_id] = doc
        return list(seen.values())[: self.config.max_context_docs]

    def _format_context(self, docs: list[Document]) -> str:
        parts: list[str] = []
        for i, d in enumerate(docs, start=1):
            title = d.title or d.doc_id
            parts.append(f"[{i}] Title: {title}\n{d.text}")
        return "\n\n".join(parts)

    def _format_memory(self, subquery_records: list[dict], graph_links: list[dict]) -> str:
        lines: list[str] = []
        for i, rec in enumerate(subquery_records, start=1):
            lines.append(f"Sub-query {i}: {rec['sub_query']}")
            lines.append(f"  Seed docs: {', '.join(rec['seed_doc_ids']) or '(none)'}")
            if rec["expanded_doc_ids"]:
                lines.append(f"  Graph-expanded docs: {', '.join(rec['expanded_doc_ids'])}")
        if graph_links:
            lines.append("Graph links:")
            for link in graph_links[:12]:
                ents = ", ".join(link.get("shared_entities") or [])
                lines.append(
                    f"  {link['seed_doc_id']} -> {link['expanded_doc_id']}"
                    + (f" via {ents}" if ents else "")
                )
        return "\n".join(lines) if lines else "(none)"

    def answer(self, query: Query) -> tuple[Answer, Trace]:
        t0 = time.perf_counter()
        sub_queries, decompose_raw, prompt_tokens, completion_tokens = self._decompose(query.question)

        all_docs: list[Document] = []
        subquery_records: list[dict] = []
        graph_links: list[dict] = []
        for sub_query in sub_queries:
            seeds = self.retriever.search(sub_query, top_k=self.config.top_k)
            expanded, links = self._expand_docs(seeds)
            all_docs.extend(seeds)
            all_docs.extend(expanded)
            graph_links.extend(links)
            subquery_records.append(
                {
                    "sub_query": sub_query,
                    "seed_doc_ids": [d.doc_id for d in seeds],
                    "expanded_doc_ids": [d.doc_id for d in expanded],
                }
            )

        merged = self._merge_docs(all_docs)
        memory = self._format_memory(subquery_records, graph_links)
        context = self._format_context(merged)
        prompt = self.config.prompt_template.format(
            memory=memory,
            context=context,
            question=query.question,
        )
        resp = self.llm.complete(
            prompt,
            system=self.config.system_prompt,
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
        )
        prompt_tokens += resp.prompt_tokens
        completion_tokens += resp.completion_tokens

        total_ms = (time.perf_counter() - t0) * 1000.0
        trace = Trace(
            retrieved_docs=merged,
            reasoning_steps=[f"Sub-queries: {sub_queries}", f"Graph links: {len(graph_links)}"],
            prompt=prompt,
            raw_completion=f"DECOMPOSE: {decompose_raw}\n\nFINAL: {resp.text}",
            token_usage={
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
            },
            latency_ms=total_ms,
            extra={
                "sub_queries": sub_queries,
                "subquery_records": subquery_records,
                "graph_links": graph_links,
                "top_k": self.config.top_k,
                "graph_expand_k": self.config.graph_expand_k,
                "max_context_docs": self.config.max_context_docs,
            },
        )
        return Answer(text=resp.text.strip()), trace
