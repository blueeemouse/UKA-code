from __future__ import annotations

from ragbench.core.types import Document, Query, Sample
from ragbench.llm.base import LLMClient, LLMResponse
from ragbench.methods.agentic.stepsearch import (
    STEPSEARCH_INVALID_ACTION_WARNING,
    STEPSEARCH_QA_PROMPT,
    StepSearchConfig,
    StepSearchRAG,
    canonicalize_response,
    extract_action,
    extract_answer,
    extract_observation,
    extract_plan,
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
    model = "mock-stepsearch"
    endpoint = "completions"

    def __init__(self, responses: list[str]):
        self.responses = list(responses)
        self.calls: list[dict] = []

    def complete(self, prompt: str, *, system=None, max_tokens=256, temperature=0.0, stop=None):
        self.calls.append({"prompt": prompt, "max_tokens": max_tokens, "stop": stop})
        text = self.responses.pop(0)
        return LLMResponse(
            text=text,
            prompt_tokens=len(prompt.split()),
            completion_tokens=len(text.split()),
        )


class _Tokenizer:
    chat_template = None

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
        context_docs=[
            Document(doc_id="d1", title="France", text="Paris is the capital of France.")
        ],
    )


def test_stepsearch_parsers_accept_protocol_and_stop_truncated_tags():
    text = (
        "<plan>Find the capital.</plan><search> capital city </search>"
        "<observation>Paris is the capital.</observation>"
    )
    assert extract_action(text) == ("search", "capital city")
    assert extract_search_query(text) == "capital city"
    assert extract_plan(text) == "Find the capital."
    assert extract_observation(text) == "Paris is the capital."
    assert extract_action("<search>capital city") == ("search", "capital city")
    assert extract_answer("<answer> Paris </answer>") == "Paris"


def test_stepsearch_preserves_steps_and_observation():
    retriever = _Retriever()
    llm = _LLM([
        "<plan>Find evidence.</plan><search>capital city",
        "<plan>Use the evidence.</plan><answer>Paris</answer>",
    ])
    method = StepSearchRAG(
        retriever=retriever,
        llm=llm,
        tokenizer=_Tokenizer(),
        config=StepSearchConfig(max_turns=5),
    )
    method.prepare_sample(_sample())
    answer, trace = method.answer(Query(qid="q1", question="Which city is mentioned?"))

    assert answer.text == "Paris"
    assert retriever.queries == ["capital city"]
    assert trace.extra["num_searches"] == 1
    assert trace.extra["stop_reason"] == "answer_tag"
    assert trace.extra["retrieval_records"][0]["step"] == 1
    assert trace.extra["retrieval_records"][0]["new_doc_ids"] == ["d1"]
    assert "<information>" in llm.calls[1]["prompt"]
    assert llm.calls[0]["stop"] == ["</search>", "</answer>"]


def test_stepsearch_postprocess_clips_after_first_protocol_action():
    assert canonicalize_response(
        "<plan>p</plan><search>capital</search>unrelated continuation"
    ) == "<plan>p</plan><search>capital</search>"

    retriever = _Retriever()
    llm = _LLM([
        "<plan>Find evidence.</plan><search>capital</search>unrelated continuation",
        "<answer>Paris</answer>",
    ])
    method = StepSearchRAG(
        retriever=retriever,
        llm=llm,
        tokenizer=_Tokenizer(),
        config=StepSearchConfig(max_turns=5),
    )
    method.prepare_sample(_sample())
    method.answer(Query(qid="q1", question="Which city is mentioned?"))
    assert "unrelated continuation" not in llm.calls[1]["prompt"]


def test_stepsearch_invalid_action_warning_matches_official_text():
    assert STEPSEARCH_INVALID_ACTION_WARNING == (
        "\n<warning> My previous action is invalid. If I want to search, I should put the "
        "query between <search> and </search>. If I want to give the final answer, I "
        "should put the answer between <answer> and </answer>. Let me try again. </warning>\n"
    )


def test_stepsearch_qa_prompt_preserves_upstream_whitespace():
    assert "what to search for next. \n\n## Response format" in STEPSEARCH_QA_PROMPT
    assert (
        "plan ... until the you can answer original question."
        in STEPSEARCH_QA_PROMPT
    )


def test_stepsearch_forces_separate_final_generation_at_turn_limit():
    retriever = _Retriever()
    llm = _LLM([
        "<plan>Find evidence.</plan><search>capital city</search>",
        "<answer>Paris</answer>",
    ])
    method = StepSearchRAG(
        retriever=retriever,
        llm=llm,
        tokenizer=_Tokenizer(),
        config=StepSearchConfig(max_turns=1),
    )
    method.prepare_sample(_sample())
    answer, trace = method.answer(Query(qid="q1", question="Which city is mentioned?"))

    assert answer.text == "Paris"
    assert len(llm.calls) == 2
    assert "<information>" in llm.calls[1]["prompt"]
    assert "Now, I can no longer call <search></search> for external information." in llm.calls[1]["prompt"]
    generations = [item for item in trace.extra["trajectory"] if item["type"] == "generation"]
    assert generations[-1]["phase"] == "forced_final"
    assert generations[-1]["search_allowed"] is False
    assert trace.extra["forced_final_generation"] is True
    assert trace.extra["stop_reason"] == "forced_final_answer_tag"


def test_stepsearch_answers_early_without_forced_final_generation():
    llm = _LLM(["<plan>Answer directly.</plan><answer>Paris</answer>"])
    method = StepSearchRAG(
        retriever=_Retriever(),
        llm=llm,
        tokenizer=_Tokenizer(),
        config=StepSearchConfig(max_turns=2),
    )
    method.prepare_sample(_sample())
    answer, trace = method.answer(Query(qid="q1", question="Which city is mentioned?"))

    assert answer.text == "Paris"
    assert len(llm.calls) == 1
    assert trace.extra["forced_final_generation"] is False
    assert trace.extra["stop_reason"] == "answer_tag"


def test_stepsearch_empty_answer_tag_is_a_valid_terminal_action():
    llm = _LLM(["<answer></answer>"])
    method = StepSearchRAG(
        retriever=_Retriever(),
        llm=llm,
        tokenizer=_Tokenizer(),
        config=StepSearchConfig(max_turns=2),
    )
    method.prepare_sample(_sample())
    answer, trace = method.answer(Query(qid="q1", question="Which city is mentioned?"))

    assert answer.text == ""
    assert len(llm.calls) == 1
    assert trace.extra["stop_reason"] == "answer_tag"
    assert trace.extra["forced_final_generation"] is False


def test_stepsearch_empty_search_tag_is_a_valid_search_action():
    retriever = _Retriever()
    llm = _LLM(["<search></search>", "<answer>Paris</answer>"])
    method = StepSearchRAG(
        retriever=retriever,
        llm=llm,
        tokenizer=_Tokenizer(),
        config=StepSearchConfig(max_turns=2),
    )
    method.prepare_sample(_sample())
    answer, trace = method.answer(Query(qid="q1", question="Which city is mentioned?"))

    assert answer.text == "Paris"
    assert retriever.queries == [""]
    assert trace.extra["num_searches"] == 1


def test_stepsearch_forced_final_unparsed_response_is_not_answer_text():
    llm = _LLM(["<search>capital</search>", "<search>another query</search>"])
    method = StepSearchRAG(
        retriever=_Retriever(),
        llm=llm,
        tokenizer=_Tokenizer(),
        config=StepSearchConfig(max_turns=1),
    )
    method.prepare_sample(_sample())
    answer, trace = method.answer(Query(qid="q1", question="Which city is mentioned?"))

    assert answer.text == ""
    assert trace.extra["stop_reason"] == "forced_final_unparsed"
    assert trace.extra["forced_final_search_attempt"] is True


def test_stepsearch_retrieved_token_usage_uses_checkpoint_tokenizer():
    method = StepSearchRAG(
        retriever=_Retriever(),
        llm=_LLM(["<answer>Paris</answer>"]),
        tokenizer=_Tokenizer(),
    )
    observation = "Doc 1<## Title: France ##> Paris is the capital."
    assert method._count_tokens(observation) == len(observation.split())


def test_stepsearch_missing_checkpoint_metadata_fails_fast(tmp_path):
    try:
        StepSearchRAG._validate_instruct_checkpoint(str(tmp_path))
    except FileNotFoundError as exc:
        assert "config.json" in str(exc)
    else:
        raise AssertionError("checkpoint without config.json was not rejected")


def test_stepsearch_memory_prompt_is_not_wikipedia_prompt():
    method = StepSearchRAG(
        retriever=_Retriever(),
        llm=_LLM(["<answer>Paris</answer>"]),
        tokenizer=_Tokenizer(),
        config=StepSearchConfig(memory_mode=True),
    )
    prompt = method._initial_prompt("Who went to Paris?")
    assert "conversation memory" in prompt
    assert "Wikipedia" not in prompt


def test_stepsearch_long_form_prompt_is_available_for_msrs_story():
    method = StepSearchRAG(
        retriever=_Retriever(),
        llm=_LLM(["<answer>Paris</answer>"]),
        tokenizer=_Tokenizer(),
        config=StepSearchConfig(answer_style="long_form"),
    )
    prompt = method._initial_prompt("What happened, and why?")
    assert "complete answer" in prompt
    assert "do not omit important context" in prompt
    assert "without detailed illustrations" not in prompt


def test_stepsearch_fit_prompt_reserves_generation_budget():
    method = StepSearchRAG(
        retriever=_Retriever(),
        llm=_LLM(["<answer>Paris</answer>"]),
        tokenizer=_Tokenizer(),
        config=StepSearchConfig(
            max_context_tokens=10,
            max_generation_tokens=4,
        ),
    )
    fitted, truncated = method._fit_prompt("one two three four five six seven eight")
    assert truncated is True
    assert len(fitted.split()) == 6


def test_stepsearch_rejects_local_base_checkpoint(tmp_path):
    (tmp_path / "config.json").write_text(
        '{"_name_or_path": "Qwen/Qwen2.5-7B"}', encoding="utf-8"
    )
    try:
        StepSearchRAG._validate_instruct_checkpoint(str(tmp_path))
    except ValueError as exc:
        assert "Qwen2.5-7B-Instruct" in str(exc)
    else:
        raise AssertionError("base StepSearch checkpoint was not rejected")
