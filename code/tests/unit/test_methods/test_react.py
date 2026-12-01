import pytest

from ragbench.core.types import Document, Query, Sample, Trace
from ragbench.llm.base import LLMClient, LLMResponse
from ragbench.methods.agentic.react import (
    LocalEvidenceEnv,
    ReActConfig,
    ReActRAG,
    _preview,
    _sentences,
    _tokens,
)


class _MockLLM(LLMClient):
    def __init__(self, responses: list[str]):
        self.responses = responses
        self.calls: list[dict] = []
        self._idx = 0

    def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        max_tokens: int = 256,
        temperature: float = 0.0,
        stop: list[str] | None = None,
    ) -> LLMResponse:
        self.calls.append({
            "prompt": prompt,
            "system": system,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stop": stop,
        })
        if self._idx < len(self.responses):
            text = self.responses[self._idx]
            self._idx += 1
        else:
            text = "Thought 1: I cannot determine the answer.\nAction 1: Finish[unknown]"
        return LLMResponse(
            text=text,
            prompt_tokens=len(prompt) // 4,
            completion_tokens=len(text) // 4,
        )


def _make_docs(count: int = 3) -> list[Document]:
    return [
        Document(
            doc_id=f"d{i}",
            title=f"Document {i}",
            text=f"This is the full text of document {i}. It contains multiple sentences. There is more information here.",
        )
        for i in range(count)
    ]


def _make_query(qid: str = "q1", question: str = "What is document 1 about?") -> Query:
    return Query(qid=qid, question=question)


def _make_sample(docs: list[Document] | None = None) -> Sample:
    return Sample(
        qid="s1",
        question="What is the first document about?",
        answers=["document 1"],
        context_docs=docs or _make_docs(),
        sample_id="s1",
        qa_items=[{"qid": "q1", "question": "What is the first document about?", "answers": ["document 1"]}],
    )


class TestLocalEvidenceEnv:
    def test_reset_episode_clears_state(self):
        env = LocalEvidenceEnv()
        env.reset(_make_docs())
        env.current_doc = _make_docs()[0]
        env.lookup_keyword = "test"
        env.tool_calls = [{"tool": "Search"}]
        env.retrieved = {"d0": _make_docs()[0]}
        env.reset_episode()
        assert env.current_doc is None
        assert env.lookup_keyword is None
        assert env.lookup_matches == []
        assert env.lookup_idx == 0
        assert env.tool_calls == []
        assert env.retrieved == {}

    def test_reset_calls_reset_episode_and_loads_docs(self):
        env = LocalEvidenceEnv()
        docs = _make_docs()
        env.current_doc = docs[0]
        env.tool_calls = [{"tool": "Search"}]
        env.reset(docs)
        assert env.docs == docs
        assert env.current_doc is None
        assert env.tool_calls == []

    def test_search_returns_best_match(self):
        env = LocalEvidenceEnv()
        docs = _make_docs()
        env.reset(docs)
        result = env.search("document 1")
        assert "Document 1" in result
        assert env.current_doc is not None
        assert env.current_doc.doc_id == "d1"
        assert len(env.tool_calls) == 1
        assert env.tool_calls[0]["tool"] == "Search"
        assert "d1" in env.retrieved

    def test_search_no_match_returns_similar(self):
        env = LocalEvidenceEnv()
        env.reset(_make_docs())
        result = env.search("zzzznotfound")
        assert "Could not find" in result

    def test_search_no_docs(self):
        env = LocalEvidenceEnv()
        env.reset([])
        result = env.search("anything")
        assert result == "No evidence documents are available."

    def test_lookup_without_current_doc(self):
        env = LocalEvidenceEnv()
        env.reset(_make_docs())
        result = env.lookup("test")
        assert result == "No current document. Use Search first."

    def test_lookup_finds_matching_sentences(self):
        env = LocalEvidenceEnv()
        docs = [
            Document(
                doc_id="d0",
                title="Doc 0",
                text="The first document sentence. The second document detail. A third irrelevant line.",
            )
        ]
        env.reset(docs)
        env.search("document 0")
        result = env.lookup("document")
        assert "Result 1 /" in result
        second = env.lookup("document")
        assert "Result 2 /" in second

    def test_lookup_no_more_results(self):
        env = LocalEvidenceEnv()
        env.reset(_make_docs())
        env.search("document 0")
        while True:
            result = env.lookup("nonsensekeyword")
            if "No more results" in result:
                break
            if "Result" not in result:
                break

    def test_step_finish_returns_answer(self):
        env = LocalEvidenceEnv()
        env.reset(_make_docs())
        observation, done, answer = env.step("Finish", "the answer")
        assert done
        assert answer == "the answer"
        assert env.tool_calls[-1]["tool"] == "Finish"

    def test_step_invalid_action(self):
        env = LocalEvidenceEnv()
        env.reset(_make_docs())
        obs, done, answer = env.step("InvalidAction", "arg")
        assert "Invalid action" in obs
        assert not done
        assert answer is None

    def test_retrieved_docs_tracks_searched_docs(self):
        env = LocalEvidenceEnv()
        docs = _make_docs()
        env.reset(docs)
        env.search("document 0")
        env.search("document 1")
        env.search("document 2")
        retrieved = env.retrieved_docs()
        assert len(retrieved) == 3
        ids = {d.doc_id for d in retrieved}
        assert ids == {"d0", "d1", "d2"}


class TestReActRAG:
    def test_search_then_finish_normal_flow(self):
        llm = _MockLLM([
            "I need to search for document 1.\nAction 1: Search[document 1]",
            "I found the answer.\nAction 2: Finish[document 1 content]",
        ])
        method = ReActRAG(llm=llm, config=ReActConfig(max_steps=6))
        sample = _make_sample()
        method.prepare_sample(sample)
        query = _make_query()
        answer, trace = method.answer(query)

        assert answer.text == "document 1 content"
        assert len(trace.tool_calls) == 2
        assert trace.tool_calls[0]["tool"] == "Search"
        assert trace.tool_calls[1]["tool"] == "Finish"
        assert trace.prompt is not None
        assert "Question:" in trace.prompt
        assert trace.token_usage["prompt_tokens"] > 0

    def test_episode_state_isolated_between_queries(self):
        llm = _MockLLM([
            "Thought 1: Search for doc 0.\nAction 1: Search[document 0]",
            "Finish now.\nAction 2: Finish[answer for q1]",
            "Thought 1: Search for doc 1.\nAction 1: Search[document 1]",
            "Done.\nAction 2: Finish[answer for q2]",
        ])
        method = ReActRAG(llm=llm, config=ReActConfig(max_steps=6))
        sample = _make_sample()
        method.prepare_sample(sample)

        query1 = _make_query("q1", "Question one?")
        answer1, trace1 = method.answer(query1)
        query2 = _make_query("q2", "Question two?")
        answer2, trace2 = method.answer(query2)

        assert answer1.text == "answer for q1"
        assert answer2.text == "answer for q2"
        assert len(trace1.tool_calls) == 2
        assert len(trace2.tool_calls) == 2
        assert trace1.tool_calls[0]["query"] == "document 0"
        assert trace2.tool_calls[0]["query"] == "document 1"
        assert trace1.prompt is not trace2.prompt
        assert "Question one?" in trace1.prompt
        assert "Question two?" in trace2.prompt

    def test_tool_calls_not_shared_between_traces(self):
        llm = _MockLLM([
            "Thought 1: Search for 0.\nAction 1: Search[document 0]",
            "Action 2: Finish[answer 1]",
            "Thought 1: Search for 1.\nAction 1: Search[document 1]",
            "Action 2: Finish[answer 2]",
        ])
        method = ReActRAG(llm=llm, config=ReActConfig(max_steps=6))
        method.prepare_sample(_make_sample())

        _, trace1 = method.answer(_make_query("q1"))
        _, trace2 = method.answer(_make_query("q2"))

        assert len(trace1.tool_calls) == 2
        assert len(trace2.tool_calls) == 2
        assert trace1.tool_calls[0]["query"] == "document 0"
        assert trace2.tool_calls[0]["query"] == "document 1"

    def test_retrieved_docs_not_shared_between_queries(self):
        llm = _MockLLM([
            "Thought 1: Search for 0.\nAction 1: Search[document 0]",
            "Action 2: Finish[answer 1]",
            "Thought 1: Search for 1.\nAction 1: Search[document 1]",
            "Action 2: Finish[answer 2]",
        ])
        method = ReActRAG(llm=llm, config=ReActConfig(max_steps=6))
        method.prepare_sample(_make_sample())

        _, trace1 = method.answer(_make_query("q1"))
        _, trace2 = method.answer(_make_query("q2"))

        ids1 = {d.doc_id for d in trace1.retrieved_docs}
        ids2 = {d.doc_id for d in trace2.retrieved_docs}
        assert ids1 == {"d0"}
        assert ids2 == {"d1"}

    def test_parse_failure_triggers_repair(self):
        llm = _MockLLM([
            "This has no valid action at all.",
            "Search[repaired query]",
            "Action 2: Finish[repaired answer]",
        ])
        method = ReActRAG(llm=llm, config=ReActConfig(max_steps=6))
        method.prepare_sample(_make_sample())

        answer, trace = method.answer(_make_query())
        assert answer.text == "repaired answer"
        assert trace.extra.get("parse_failures") == 1

    def test_parse_failure_then_still_invalid_gives_error_observation(self):
        llm = _MockLLM([
            "No action here.",
            "Still no valid action.",
            "Action 3: Finish[fallback answer]",
        ])
        method = ReActRAG(llm=llm, config=ReActConfig(max_steps=6))
        method.prepare_sample(_make_sample())

        answer, trace = method.answer(_make_query())
        assert answer.text == "fallback answer"
        assert trace.extra.get("parse_failures") == 1

    def test_max_steps_exhausted_fallback(self):
        llm = _MockLLM([
            "Thought 1: Searching.\nAction 1: Search[nothing meaningful]",
            "Thought 2: Still searching.\nAction 2: Search[still nothing]",
        ])
        method = ReActRAG(llm=llm, config=ReActConfig(max_steps=2))
        method.prepare_sample(_make_sample())

        answer, trace = method.answer(_make_query())
        assert answer.text != ""
        assert "Final fallback:" in trace.raw_completion or trace.prompt.endswith("short answer.")
        assert trace.prompt is not None
        assert "Based on the observations above" in trace.prompt

    def test_fallback_uses_answer_max_tokens(self):
        llm = _MockLLM([
            "Thought 1: Search.\nAction 1: Search[x]",
        ])
        method = ReActRAG(llm=llm, config=ReActConfig(max_steps=1, answer_max_tokens=42))
        method.prepare_sample(_make_sample())

        method.answer(_make_query())
        fallback_call = llm.calls[-1]
        assert fallback_call["max_tokens"] == 42

    def test_agent_finish_early(self):
        llm = _MockLLM([
            "Action 1: Finish[quick answer]",
        ])
        method = ReActRAG(llm=llm, config=ReActConfig(max_steps=6))
        method.prepare_sample(_make_sample())

        answer, trace = method.answer(_make_query())
        assert answer.text == "quick answer"
        assert len(trace.tool_calls) == 1
        assert trace.tool_calls[0]["tool"] == "Finish"

    def test_requires_corpus_index_is_false(self):
        assert ReActRAG.requires_corpus_index is False

    def test_config_defaults(self):
        cfg = ReActConfig()
        assert cfg.method_name == "react"
        assert cfg.max_steps == 6
        assert cfg.max_tokens_per_step == 128
        assert cfg.answer_max_tokens == 128
        assert cfg.temperature == 0.0
        assert cfg.observation_chars == 900


class TestUtilities:
    def test_tokens(self):
        assert _tokens("Hello, World!") == ["hello", "world"]
        assert _tokens("") == []

    def test_sentences(self):
        result = _sentences("First sentence. Second sentence! Third one?")
        assert len(result) == 3
        assert result[0] == "First sentence."
        assert result[1] == "Second sentence!"

    def test_preview_short(self):
        assert _preview("short", 100) == "short"

    def test_preview_truncated(self):
        result = _preview("a" * 100, 10)
        assert len(result) <= 10
        assert result.endswith("...")

    def test_preview_strips_whitespace(self):
        assert _preview("  hello   world  ", 100) == "hello world"
