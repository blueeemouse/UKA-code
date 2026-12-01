from ragbench.core.types import Document
from ragbench.methods.memory.document_qa import fit_document_qa_answer_prompt


class _WhitespaceTokenizer:
    """Small deterministic tokenizer fixture with a chat-template boundary."""

    def encode(self, text, add_special_tokens=False):
        return text.split()

    def decode(self, token_ids, **kwargs):
        return " ".join(token_ids)

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True):
        rendered = " ".join(message["content"] for message in messages)
        # Account for system/user role markers and generation prompt.
        return [*self.encode("system user generation"), *self.encode(rendered)]


def test_docqa_answer_budget_counts_full_chat_and_preserves_rank_order():
    documents = [
        Document(doc_id="d1", title="first", text="alpha beta gamma"),
        Document(doc_id="d2", title="second", text="delta epsilon zeta eta theta"),
        Document(doc_id="d3", title="third", text="iota kappa lambda"),
    ]

    prompt, sent, audit = fit_document_qa_answer_prompt(
        documents,
        question="What is the answer?",
        system_prompt="Answer from context.",
        prompt_template="Context:\n{context}\nQuestion: {question}\nAnswer:",
        tokenizer=_WhitespaceTokenizer(),
        input_budget_tokens=23,
    )

    assert audit["answer_request_input_tokens_before_budget"] > 23
    assert audit["answer_request_input_tokens_sent"] <= 23
    assert [document.doc_id for document in sent] == ["d1", "d2"]
    assert audit["answer_context_partially_used_doc"] == {
        "rank": 2,
        "doc_id": "d2",
        "original_tokens": 5,
        "used_tokens": 1,
    }
    assert audit["answer_context_dropped_doc_ranks"] == [3]
    assert "iota" not in prompt


def test_docqa_answer_budget_keeps_legacy_path_disabled_by_default():
    documents = [Document(doc_id="d1", text="a b c")]

    prompt, sent, audit = fit_document_qa_answer_prompt(
        documents,
        question="q",
        system_prompt="s",
        prompt_template="{context}\n{question}",
        tokenizer=None,
        input_budget_tokens=None,
    )

    assert sent == documents
    assert "a b c" in prompt
    assert audit["answer_input_budget_tokens"] is None
    assert audit["answer_request_input_tokens_before_budget"] is None


def test_docqa_answer_budget_audits_fully_dropped_overflow_document():
    documents = [
        Document(doc_id="d1", text="alpha beta gamma"),
        Document(doc_id="d2", text="delta epsilon"),
    ]

    _prompt, sent, audit = fit_document_qa_answer_prompt(
        documents,
        question="What is the answer?",
        system_prompt="Answer from context.",
        prompt_template="Context:\n{context}\nQuestion: {question}\nAnswer:",
        tokenizer=_WhitespaceTokenizer(),
        input_budget_tokens=10,
    )

    assert sent == []
    assert audit["answer_context_dropped_doc_ranks"] == [1, 2]
