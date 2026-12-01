from __future__ import annotations

import pytest

from ragbench.core.types import Document, Query, Sample
from ragbench.llm.base import LLMClient, LLMResponse
from ragbench.methods.agentic.reasonrag import (
    ReasonRAGConfig,
    ReasonRAG,
    extract_answer,
    extract_evidence,
    extract_query,
)


class _Retriever:
    def __init__(self):
        self.docs: list[Document] = []
        self.queries: list[str] = []

    def index_documents(self, docs):
        self.docs = list(docs)

    def search(self, query: str, top_k: int = 3):
        self.queries.append(query)
        return self.docs[:top_k]


class _LLM(LLMClient):
    model = "mock-reasonrag"

    def __init__(self, responses: list[str]):
        self.responses = list(responses)
        self.calls: list[dict] = []

    def complete(self, prompt, *, system=None, max_tokens=256, temperature=0.0, stop=None):
        self.calls.append({
            "prompt": prompt,
            "system": system,
            "max_tokens": max_tokens,
            "stop": stop,
        })
        text = self.responses.pop(0)
        return LLMResponse(
            text=text,
            prompt_tokens=len(prompt.split()),
            completion_tokens=len(text.split()),
        )


class _Tokenizer:
    def __init__(self):
        self.tokens: list[str] = []

    def encode(self, text, add_special_tokens=False):
        self.tokens = text.split()
        return list(range(len(self.tokens)))

    def decode(self, token_ids, skip_special_tokens=False):
        return " ".join(self.tokens[: len(token_ids)])


class _IndexedTokenizer:
    def encode(self, text, add_special_tokens=False):
        return list(range(len(text.split())))

    def decode(self, token_ids, skip_special_tokens=False):
        return " ".join(f"t{token_id}" for token_id in token_ids)


def _sample() -> Sample:
    return Sample(
        qid="s1",
        question="Which city is mentioned?",
        answers=["Paris"],
        context_docs=[
            Document(doc_id="d1", title="France", text="Paris is the capital of France.")
        ],
    )


def test_reasonrag_parsers_accept_native_directives_and_tags():
    assert extract_query("So the next query is <query>capital city</query>") == "capital city"
    assert extract_query("So the next query is capital city") == "capital city"
    assert extract_evidence("Based on the query, <evidence>Paris</evidence>.") == "Paris"
    assert extract_answer("So the answer is <answer>Paris</answer>") == "Paris"
    assert extract_answer(
        "So the answer is <answer>First sentence. Second sentence.</answer>",
        truncate_at_period=False,
    ) == "First sentence. Second sentence."


def test_reasonrag_preserves_state_machine_and_logs_retrieval():
    retriever = _Retriever()
    llm = _LLM([
        "So the next query is <query>capital city</query>",
        "Based on the query, the relevant evidence is <evidence>Paris is the capital.</evidence>",
        "So the answer is <answer>Paris</answer>",
    ])
    method = ReasonRAG(
        retriever=retriever,
        llm=llm,
        tokenizer=_Tokenizer(),
        config=ReasonRAGConfig(dataset_name="hotpotqa"),
    )
    method.prepare_sample(_sample())
    answer, trace = method.answer(Query(qid="q1", question="Which city is mentioned?"))

    assert answer.text == "Paris"
    assert retriever.queries == ["capital city"]
    assert "<reference>" in llm.calls[1]["prompt"]
    assert trace.extra["num_searches"] == 1
    assert trace.extra["training_qa_size"] == 4603
    assert trace.extra["evaluation_dataset_seen_in_training"] is True
    assert trace.extra["trajectory"][1]["type"] == "search"
    assert "[1] Wikipedia Title" not in llm.calls[1]["prompt"]
    assert llm.calls[0]["max_tokens"] == 256
    # The normal path extracts the final answer from the reasoning stage;
    # the dedicated 128-token answer stage is only a fallback at the limit.
    assert llm.calls[-1]["max_tokens"] == 256


def test_reasonrag_invalid_initial_action_falls_back_to_answer_generation():
    retriever = _Retriever()
    llm = _LLM(["I am unsure.", "So the answer is <answer>Paris</answer>"])
    method = ReasonRAG(
        retriever=retriever,
        llm=llm,
        tokenizer=_Tokenizer(),
        config=ReasonRAGConfig(max_iterations=3),
    )
    method.prepare_sample(_sample())
    answer, trace = method.answer(Query(qid="q1", question="Which city is mentioned?"))

    assert answer.text == "Paris"
    assert trace.extra["parse_failures"] == 1
    assert llm.calls[1]["system"].startswith("You are a reasoning assistant")
    assert llm.calls[0]["max_tokens"] == 256
    assert llm.calls[1]["max_tokens"] == 128


def test_reasonrag_document_analysis_query_triggers_another_retrieval():
    retriever = _Retriever()
    llm = _LLM([
        "So the next query is <query>first query</query>",
        "So the next query is <query>refined query</query>",
        "Based on the query, the relevant evidence is <evidence>Paris.</evidence>",
        "So the answer is <answer>Paris</answer>",
    ])
    method = ReasonRAG(
        retriever=retriever,
        llm=llm,
        tokenizer=_Tokenizer(),
        config=ReasonRAGConfig(),
    )
    method.prepare_sample(_sample())
    answer, trace = method.answer(Query(qid="q1", question="Which city is mentioned?"))

    assert answer.text == "Paris"
    assert retriever.queries == ["first query", "refined query"]
    assert trace.extra["num_searches"] == 2
    assert trace.extra["parse_failures"] == 0
    assert "<reference>" in llm.calls[2]["prompt"]


def test_reasonrag_prompt_fit_preserves_head_and_tail():
    method = ReasonRAG(
        retriever=_Retriever(),
        llm=_LLM([]),
        tokenizer=_IndexedTokenizer(),
        config=ReasonRAGConfig(max_context_tokens=10),
    )

    fitted, truncated = method._fit_prompt("t0 t1 t2 t3 t4 t5 t6 t7 t8 t9 t10 t11")

    assert truncated is True
    assert fitted == "t0t11"


def test_reasonrag_memory_mode_uses_conversation_turn_prompt_and_full_answers():
    method = ReasonRAG(
        retriever=_Retriever(),
        llm=_LLM([]),
        tokenizer=_Tokenizer(),
        config=ReasonRAGConfig(
            memory_mode=True,
            reference_item_label="Session",
            truncate_answer_at_period=False,
        ),
    )
    reference = method._format_reference(_sample().context_docs)

    assert "[1] Session: France" in reference
    assert "Wikipedia Title" not in reference
    assert "conversational-memory" in method._system_prompt("begin_reasoning")
    assert "conversation turns" in method._system_prompt("document_analysis")
    assert "conversation turns" in method._system_prompt("reasoning")
    assert "conversation history" in method._system_prompt("answer_generation")
    assert "return only the answer span" in method._system_prompt("answer_generation")
    assert "Wikipedia" not in method._system_prompt("answer_generation")
    assert method._question_prompt("Who?", []) == "Question: Who?"
    assert extract_answer(
        "<answer>First sentence. Second sentence.</answer>",
        truncate_at_period=method.config.truncate_answer_at_period,
    ) == "First sentence. Second sentence."


def test_reasonrag_memory_loop_uses_shared_user_protocol_and_preserves_long_answer():
    llm = _LLM([
        "So the next query is <query>mentioned city</query>",
        "Based on the query, the relevant evidence is <evidence>Paris is mentioned.</evidence>",
        "So the answer is <answer>Paris is mentioned. It is the capital of France.</answer>",
    ])
    method = ReasonRAG(
        retriever=_Retriever(),
        llm=llm,
        tokenizer=_Tokenizer(),
        config=ReasonRAGConfig(
            memory_mode=True,
            reference_item_label="Session",
            truncate_answer_at_period=False,
        ),
    )
    method.prepare_sample(_sample())
    answer, _ = method.answer(Query(qid="q1", question="Which city is mentioned?"))

    assert answer.text == "Paris is mentioned. It is the capital of France."
    assert llm.calls[0]["prompt"] == "Question: Which city is mentioned?"
    assert "Question: Which city is mentioned?" in llm.calls[1]["prompt"]
    assert ". Reference: <reference>" in llm.calls[1]["prompt"]
    assert "Retrieved conversation turns" not in llm.calls[1]["prompt"]


def test_reasonrag_qa_keeps_original_wikipedia_protocol_prompts():
    method = ReasonRAG(
        retriever=_Retriever(),
        llm=_LLM([]),
        tokenizer=_Tokenizer(),
        config=ReasonRAGConfig(),
    )

    assert "provided documents" in method._system_prompt("document_analysis")
    assert "Wikipedia documents" not in method._system_prompt("document_analysis")
    assert "conversation history" not in method._system_prompt("begin_reasoning")
    assert "So the next query is <query>query</query>" in method._system_prompt("reasoning")
    assert method._question_prompt("Who?", []) == "Question: Who?"
    assert method._question_prompt("Who?", ["A thought."]) == "Question: Who?\nPrevious Thoughts: A thought."


def test_reasonrag_validates_all_generation_limits():
    for field in ("max_context_tokens", "answer_max_tokens"):
        config = ReasonRAGConfig(**{field: 0})
        with pytest.raises(ValueError, match=field):
            ReasonRAG(
                retriever=_Retriever(),
                llm=_LLM([]),
                tokenizer=_Tokenizer(),
                config=config,
            )


def test_reasonrag_long_form_answer_profile_uses_long_form_prompt():
    method = ReasonRAG(
        retriever=_Retriever(),
        llm=_LLM([]),
        tokenizer=_Tokenizer(),
        config=ReasonRAGConfig(
            answer_max_tokens=1024,
            answer_prompt_profile="long_form",
        ),
    )

    prompt = method._system_prompt("answer_generation")

    assert "multi-part or long-form" in prompt
    assert method.config.answer_max_tokens == 1024

    begin_prompt = method._system_prompt("begin_reasoning")
    reasoning_prompt = method._system_prompt("reasoning")
    assert "both queries and answers are concise" not in begin_prompt
    assert "both queries and answers are concise" not in reasoning_prompt
    assert "Query Conciseness" in begin_prompt
    assert "Query Conciseness" in reasoning_prompt


def test_reasonrag_memory_long_form_profile_is_separate_from_short_profile():
    method = ReasonRAG(
        retriever=_Retriever(),
        llm=_LLM([]),
        tokenizer=_Tokenizer(),
        config=ReasonRAGConfig(
            memory_mode=True,
            answer_prompt_profile="long_form",
        ),
    )

    prompt = method._system_prompt("answer_generation")

    assert "covers every requested part" in prompt
    assert "return only the answer span" not in prompt
