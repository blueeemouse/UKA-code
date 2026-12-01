import pytest

from ragbench.core.types import Document, Query, Sample
from ragbench.llm.base import LLMClient, LLMResponse
from ragbench.methods.process.ircot import IRCoTConfig, IRCoTRAG
from ragbench.retrievers.bm25 import BM25Retriever


class _FakeRetriever:
    def __init__(self) -> None:
        self.queries: list[str] = []
        self.docs: list[Document] = []

    def index_documents(self, docs: list[Document]) -> None:
        self.docs = docs

    def search(self, query: str, top_k: int = 5) -> list[Document]:
        self.queries.append(query)
        return [
            Document(
                doc_id=f"doc-{len(self.queries)}",
                title="Conversation",
                text=f"Evidence retrieved for: {query}",
                score=1.0,
            )
        ]


class _FakeLLM(LLMClient):
    def __init__(self, responses: list[str]) -> None:
        self.responses = responses
        self.calls: list[dict[str, object]] = []

    def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        max_tokens: int = 256,
        temperature: float = 0.0,
        stop: list[str] | None = None,
    ) -> LLMResponse:
        self.calls.append(
            {
                "prompt": prompt,
                "system": system,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "stop": stop,
            }
        )
        return LLMResponse(self.responses.pop(0), prompt_tokens=3, completion_tokens=2)


def _method(llm: _FakeLLM, max_steps: int = 10) -> tuple[IRCoTRAG, _FakeRetriever]:
    retriever = _FakeRetriever()
    method = IRCoTRAG(
        retriever,
        llm,
        IRCoTConfig(max_steps=max_steps, top_k=1),
    )
    return method, retriever


def test_answer_marker_stops_without_sufficiency_call() -> None:
    llm = _FakeLLM(["The context identifies the relevant event.", "So the answer is: event.", "final answer"])
    method, retriever = _method(llm)

    answer, trace = method.answer(Query("q1", "What happened?"))

    assert answer.text == "final answer"
    assert retriever.queries == ["happened?", "The context identifies the relevant event."]
    assert len(llm.calls) == 3
    assert trace.extra["stop_reason"] == "answer_marker"
    assert trace.token_usage == {"prompt_tokens": 9, "completion_tokens": 6}
    assert all(call["stop"] == ["\n"] for call in llm.calls)


def test_retrieval_uses_latest_valid_cot_sentence() -> None:
    llm = _FakeLLM(["The first fact is available.", "The second fact completes the chain.", "final answer"])
    method, retriever = _method(llm, max_steps=2)

    method.answer(Query("q1", "What happened?"))

    assert retriever.queries == ["happened?", "The first fact available."]


def test_reasoning_only_sentence_is_filtered_from_next_query() -> None:
    llm = _FakeLLM(["The first fact is available.", "Thus, the conclusion follows.", "final answer"])
    method, retriever = _method(llm, max_steps=2)

    _, trace = method.answer(Query("q1", "What happened?"))

    assert retriever.queries == ["happened?", "The first fact available."]
    assert trace.extra["stop_reason"] == "max_steps"


def test_empty_generation_is_a_defensive_stop() -> None:
    llm = _FakeLLM(["", "final answer"])
    method, retriever = _method(llm)

    _, trace = method.answer(Query("q1", "What happened?"))

    assert len(retriever.queries) == 1
    assert trace.extra["stop_reason"] == "empty_generation"


def test_prepare_records_bm25_indexing_metadata_without_llm_tokens() -> None:
    llm = _FakeLLM([])
    method, retriever = _method(llm)
    sample = Sample(
        qid="s1",
        question="question",
        answers=["answer"],
        context_docs=[Document(doc_id="d1", text="one")],
    )

    method.prepare_sample(sample)
    metadata = method.get_prepare_metadata()

    assert len(retriever.docs) == 1
    assert metadata["prepare_document_count"] == 1
    assert metadata["prepare_chunk_count"] == 1
    assert metadata["prepare_token_usage_available"] is True
    assert metadata["prepare_token_usage_source"] == "not_applicable"
    assert metadata["prepare_llm_call_count"] == 0
    assert metadata["prepare_llm_prompt_tokens"] == 0
    assert metadata["prepare_llm_completion_tokens"] == 0
    assert metadata["prepare_llm_total_tokens"] == 0


def test_source_alignment_defaults_and_memory_prompt_are_retained() -> None:
    llm = _FakeLLM(["So the answer is: fact.", "final answer"])
    method, _ = _method(llm)

    assert method.config.max_steps == 10
    assert method.config.max_context_docs == 15
    assert method.config.max_tokens_per_step == 300
    assert method.config.answer_max_tokens == 128

    method.answer(Query("q1", "What happened?"))
    assert "Conversation history context:" in llm.calls[0]["prompt"]
    assert "Generate exactly one next factual reasoning sentence" in llm.calls[0]["prompt"]
    assert "Reasoning:" not in llm.calls[-1]["prompt"]
    assert llm.calls[0]["system"] == method.config.cot_system_prompt


def test_final_reader_receives_evidence_without_intermediate_reasoning() -> None:
    llm = _FakeLLM(["The relevant fact is available.", "final answer"])
    method, _ = _method(llm, max_steps=1)

    method.answer(Query("q1", "What happened?"))

    final_prompt = llm.calls[-1]["prompt"]
    assert "Evidence retrieved for: happened?" in final_prompt
    assert "The relevant fact is available." not in final_prompt


def test_merge_docs_filters_long_and_near_duplicate_paragraphs() -> None:
    llm = _FakeLLM([])
    method, _ = _method(llm)
    current = [Document(doc_id="d1", title="session_1", text="A useful memory.")]
    new_docs = [
        Document(doc_id="d2", title="session_1", text="A useful memory."),
        Document(doc_id="d3", title="session_1", text="A different memory."),
        Document(doc_id="d4", title="session_1", text="word " * 601),
    ]

    merged = method._merge_docs(current, new_docs)

    assert [doc.doc_id for doc in merged] == ["d1", "d3"]


def test_bm25_is_query_sensitive_and_does_not_pad_zero_score_hits() -> None:
    retriever = BM25Retriever()
    retriever.index_documents(
        [
            Document("a", "alpha alpha", "first"),
            Document("b", "omega omega", "second"),
            Document("c", "unrelated", "third"),
        ]
    )

    assert [doc.doc_id for doc in retriever.search("alpha", top_k=6)] == ["a"]
    assert [doc.doc_id for doc in retriever.search("omega", top_k=6)] == ["b"]
    assert retriever.search("absent", top_k=6) == []


def test_bm25_cache_signature_includes_title() -> None:
    retriever = BM25Retriever()
    retriever.index_documents([Document("a", "body", "alpha")])
    retriever.index_documents([Document("a", "body", "omega")])

    assert retriever.search("alpha") == []
    assert retriever.search("omega")[0].doc_id == "a"


def test_context_budget_guard_rejects_over_budget_prompt() -> None:
    method, _ = _method(_FakeLLM([]))
    method._prompt_token_counter = lambda system, prompt: 9
    method.config.model_context_tokens = 10

    with pytest.raises(ValueError, match="prompt exceeds model_context_tokens"):
        method._check_context_budget("system", "prompt", reserve=2, stage="CoT")


def test_prompt_fit_clips_only_model_facing_context() -> None:
    method, _ = _method(_FakeLLM([]))
    method._prompt_token_counter = lambda system, prompt: len(prompt)
    method.config.model_context_tokens = 120

    full_context = "word " * 200
    prompt, truncated = method._fit_prompt_to_context(
        system="system",
        template="Context:\n{context}\nQuestion: {question}\nReasoning: {reasoning}",
        context=full_context,
        question="question",
        reasoning="(none)",
        reserve=10,
        stage="CoT",
    )

    assert truncated is True
    assert "Evidence truncated to fit" in prompt
    assert len(prompt) + 10 <= 120


def test_answer_extraction_does_not_strip_quotes() -> None:
    llm = _FakeLLM(["So the answer is: fact.", '"Paris"'])
    method, _ = _method(llm, max_steps=1)

    answer, _ = method.answer(Query("q1", "What happened?"))

    assert answer.text == '"Paris"'
