from __future__ import annotations

from types import SimpleNamespace

from ragbench.core.types import Document
from ragbench.methods.process.rat import FINAL_SYSTEM, RAT, RATConfig


class _CharacterTokenizer:
    """Deterministic tokenizer stand-in with a two-message chat template."""

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert tokenize is True
        assert add_generation_prompt is True
        text = "<chat>" + "".join(message["content"] for message in messages) + "<assistant>"
        return list(range(len(text)))

    def encode(self, text, *, add_special_tokens=False):
        assert add_special_tokens is False
        return [ord(char) for char in text]

    def decode(self, token_ids, *, skip_special_tokens=False):
        assert skip_special_tokens is False
        return "".join(chr(token_id) for token_id in token_ids)


class _BatchEncodingCharacterTokenizer(_CharacterTokenizer):
    """Mirrors the BatchEncoding shape returned by current transformers."""

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        token_ids = super().apply_chat_template(
            messages, tokenize=tokenize, add_generation_prompt=add_generation_prompt
        )
        return {"input_ids": token_ids, "attention_mask": [1] * len(token_ids)}


def _method(budget: int | None) -> RAT:
    method = RAT.__new__(RAT)
    method.config = RATConfig(final_answer_input_budget_tokens=budget)
    method.llm = SimpleNamespace(model="unused-in-test")
    method._answer_tokenizer = _CharacterTokenizer()
    return method


def test_final_budget_uses_complete_chat_request_and_audits_sent_docs():
    method = _method(budget=1)
    docs = [
        Document(doc_id="first", text="A" * 140),
        Document(doc_id="second", text="B" * 140),
        Document(doc_id="third", text="C" * 140),
    ]
    draft = "draft"
    question = "question"
    candidate = [(1, docs[0], docs[0].text), (2, docs[1], docs[1].text)]
    method.config.final_answer_input_budget_tokens = method._final_request_token_count(
        method._final_prompt(candidate, draft, question)
    )

    context, audit = method._build_final_context(docs, draft, question)

    assert method._final_request_token_count(
        method._final_prompt(
            [(1, docs[0], docs[0].text), (2, docs[1], docs[1].text)], draft, question
        )
    ) <= audit["final_answer_input_budget_tokens"]
    assert audit["final_answer_request_input_tokens_before_budget"] > audit[
        "final_answer_request_input_tokens_sent"
    ]
    assert audit["final_answer_context_doc_ranks_sent"] == [1, 2]
    assert audit["final_answer_context_dropped_doc_ranks"] == [3]
    assert audit["final_answer_context_truncation_applied"] is True
    assert "A" * 20 in context
    assert "B" * 20 in context
    assert "C" * 20 not in context


def test_final_budget_null_preserves_full_context_without_tokenizer_work():
    method = _method(budget=None)
    method._answer_tokenizer = None
    docs = [Document(doc_id="first", text="evidence")]

    context, audit = method._build_final_context(docs, "draft", "question")

    assert context.endswith("evidence")
    assert audit == {}


def test_final_request_count_reads_input_ids_from_batch_encoding():
    method = _method(budget=1)
    method._answer_tokenizer = _BatchEncodingCharacterTokenizer()

    assert method._final_request_token_count("abc") == len(
        "<chat>" + FINAL_SYSTEM + "abc" + "<assistant>"
    )
