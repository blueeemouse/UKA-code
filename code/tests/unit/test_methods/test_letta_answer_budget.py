from __future__ import annotations

from collections import UserDict

from ragbench.core.types import Document, Query
from ragbench.llm.base import LLMResponse
from ragbench.methods.memory.letta import MemGPTLettaConfig, MemGPTLettaMemoryMethod


class _CharacterTokenizer:
    """Deterministic tokenizer stand-in; chat-template count includes a prefix."""

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert tokenize is True
        assert add_generation_prompt is True
        return list(range(len("<chat>" + messages[0]["content"] + "<assistant>")))

    def encode(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        return list(range(len(text)))

    def decode(self, token_ids, *, skip_special_tokens):
        assert skip_special_tokens is False
        return "x" * len(token_ids)


class _AnswerLLM:
    model = "/local/test-model"

    def __init__(self):
        self.prompts: list[str] = []

    def complete(self, prompt, *, max_tokens, temperature):
        self.prompts.append(prompt)
        return LLMResponse(text="answer", prompt_tokens=len(prompt), completion_tokens=1)


class _BatchEncodingTokenizer(_CharacterTokenizer):
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        ids = super().apply_chat_template(
            messages,
            tokenize=tokenize,
            add_generation_prompt=add_generation_prompt,
        )
        return UserDict({"input_ids": [ids]})


def _method(*, budget: int | None) -> MemGPTLettaMemoryMethod:
    method = MemGPTLettaMemoryMethod(
        MemGPTLettaConfig(answer_request_input_budget_tokens=budget),
        _AnswerLLM(),
    )
    method._answer_tokenizer = _CharacterTokenizer()
    method._current_agent_id = "agent-1"
    return method


def test_budgeted_retrieval_keeps_full_retrieval_trace_but_limits_answer_prompt():
    docs = [
        Document(doc_id="first", text="a" * 200, metadata={}),
        Document(doc_id="second", text="b" * 200, metadata={}),
        Document(doc_id="third", text="c" * 200, metadata={}),
    ]
    method = _method(budget=None)
    question = "Which memory applies?"
    candidate_context = method._format_memory_blocks(
        [
            (1, docs[0], docs[0].text),
            (2, docs[1], "b" * 5),
        ]
    )
    candidate_prompt = method.config.prompt_template.format(memories=candidate_context, question=question)
    method.config.answer_request_input_budget_tokens = method._answer_request_token_count(candidate_prompt)

    method._search_passages = lambda _: ([{"index": 0}, {"index": 1}, {"index": 2}], 0.0)  # type: ignore[method-assign]
    method._result_to_doc = lambda result: docs[result["index"]]  # type: ignore[method-assign]

    _, trace = method._answer_with_retrieval_prompt(Query(qid="q", question=question))

    assert trace.retrieved_docs == docs  # Semantic top-k remains intact for retrieval metrics.
    assert trace.extra["answer_request_input_tokens_sent"] <= trace.extra["answer_request_input_budget_tokens"]
    assert trace.extra["answer_request_input_tokens_before_budget"] > trace.extra["answer_request_input_tokens_sent"]
    assert trace.extra["answer_context_doc_ranks_sent"] == [1, 2]
    assert trace.extra["answer_context_partially_used_doc"]["rank"] == 2
    assert trace.extra["answer_context_partially_used_doc"]["used_tokens"] == 5
    assert trace.extra["answer_context_dropped_doc_ranks"] == [3]
    assert "[passage truncated to fit answer input budget]" not in trace.prompt
    assert "b" * 200 not in trace.prompt


def test_null_budget_preserves_full_memory_context_without_audit_fields():
    docs = [Document(doc_id="first", text="memory", metadata={})]
    method = _method(budget=None)

    context, audit = method._build_answer_memory_context(
        docs,
        "question",
        format_blocks=method._format_memory_blocks,
    )

    assert context == method._format_memory_blocks([(1, docs[0], docs[0].text)])
    assert audit == {}


def test_chat_request_token_count_extracts_batched_input_ids():
    method = _method(budget=100)
    method._answer_tokenizer = _BatchEncodingTokenizer()

    assert method._answer_request_token_count("abc") == len("<chat>abc<assistant>")
