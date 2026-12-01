from __future__ import annotations

from ragbench.core.types import Document, Query, Sample
from ragbench.llm.base import LLMClient, LLMResponse
from ragbench.methods.agentic.search_r1 import (
    SearchR1Config,
    SearchR1RAG,
    extract_answer,
    extract_reasoning,
    extract_search_query,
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
    model = "mock-search-r1"

    def __init__(self, responses: list[str]):
        self.responses = list(responses)
        self.calls: list[dict] = []

    def complete(self, prompt: str, *, system=None, max_tokens=256, temperature=0.0, stop=None):
        self.calls.append({"prompt": prompt, "stop": stop})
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


def _sample() -> Sample:
    return Sample(
        qid="s1",
        question="Which city is mentioned?",
        answers=["Paris"],
        context_docs=[Document(doc_id="d1", title="France", text="Paris is the capital of France.")],
    )


def test_search_r1_parsers_accept_complete_and_stop_truncated_tags():
    text = "<think>Need evidence.</think><search> capital city </search>"
    assert extract_reasoning(text) == "Need evidence."
    assert extract_search_query(text) == "capital city"
    assert extract_search_query("<think>Need evidence.</think><search> capital city") == "capital city"
    assert extract_answer("<answer> Paris </answer>") == "Paris"


def test_search_r1_preserves_protocol_and_logs_trajectory():
    retriever = _Retriever()
    llm = _LLM([
        "<think>I need evidence.</think><search>capital city",
        "<think>The evidence is sufficient.</think><answer>Paris</answer>",
    ])
    method = SearchR1RAG(
        retriever=retriever,
        llm=llm,
        tokenizer=_Tokenizer(),
        config=SearchR1Config(max_search_turns=3, temperature=0.0),
    )
    method.prepare_sample(_sample())
    answer, trace = method.answer(Query(qid="q1", question="Which city is mentioned?"))

    assert answer.text == "Paris"
    assert retriever.queries == ["capital city"]
    assert trace.raw_completion is not None
    assert trace.extra["num_searches"] == 1
    assert trace.extra["stop_reason"] == "answer_tag"
    assert trace.extra["trajectory"][2]["type"] == "retrieval"
    assert "<information>" in llm.calls[1]["prompt"]
    assert llm.calls[0]["stop"] == ["</search>"]


def test_search_r1_does_not_silently_drop_malformed_output():
    retriever = _Retriever()
    llm = _LLM(["I do not follow the Search-R1 protocol."] * 3)
    method = SearchR1RAG(
        retriever=retriever,
        llm=llm,
        tokenizer=_Tokenizer(),
        config=SearchR1Config(max_search_turns=2),
    )
    method.prepare_sample(_sample())
    answer, trace = method.answer(Query(qid="q1", question="Which city is mentioned?"))

    assert answer.text == "I do not follow the Search-R1 protocol."
    assert trace.extra["parse_failures"] == 3
    assert trace.extra["stop_reason"] == "unparsed_final_generation"
    assert len(llm.calls) == 3
    assert "My previous action is invalid" in llm.calls[1]["prompt"]


def test_search_r1_rejects_local_base_checkpoint(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text('{"_name_or_path": "Qwen/Qwen2.5-7B"}', encoding="utf-8")
    try:
        SearchR1RAG._validate_instruct_checkpoint(str(tmp_path))
    except ValueError as exc:
        assert "Qwen2.5-7B-Instruct" in str(exc)
    else:
        raise AssertionError("base Search-R1 checkpoint was not rejected")


def test_search_r1_uses_token_cap_for_observation():
    tokenizer = _Tokenizer()
    method = SearchR1RAG(
        retriever=_Retriever(),
        llm=_LLM(["<answer>one two three four</answer>"]),
        tokenizer=tokenizer,
        config=SearchR1Config(
            max_observation_tokens=3,
        ),
    )

    information, truncated = method._format_information([
        Document(doc_id="d1", title="Title", text="one two three four"),
    ])
    assert information == "Doc 1(Title: Title)"
    assert truncated is True


def test_search_r1_prompt_fit_reserves_generation_budget():
    tokenizer = _Tokenizer()
    method = SearchR1RAG(
        retriever=_Retriever(),
        llm=_LLM(["<answer>ok</answer>"]),
        tokenizer=tokenizer,
        config=SearchR1Config(
            max_context_tokens=10,
            max_generation_tokens=4,
        ),
    )

    fitted, truncated = method._fit_prompt("zero one two three four five six")

    assert truncated is True
    assert len(fitted.split()) == 6
