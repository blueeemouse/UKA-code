from __future__ import annotations

from ragbench.core.types import Document
from ragbench.methods.memory.amem import fit_amem_answer_prompt


class CharacterTokenizer:
    """Small deterministic chat tokenizer for budget-policy tests."""

    def encode(self, text: str, *, add_special_tokens: bool = False):
        return [ord(char) for char in text]

    def decode(self, token_ids, **kwargs):
        return "".join(chr(token_id) for token_id in token_ids)

    def apply_chat_template(self, messages, *, tokenize: bool, add_generation_prompt: bool):
        assert tokenize is True
        text = "".join(str(message["content"]) for message in messages)
        return self.encode(text) + ([0] if add_generation_prompt else [])


PROMPT = "Memories: {memories}\nQuestion: {question}\nAnswer:"


def test_amem_answer_budget_preserves_full_retrieval_and_limits_sent_notes():
    documents = [
        Document("note-1", "AAAA"),
        Document("note-2", "BBBBBBBB"),
    ]
    tokenizer = CharacterTokenizer()
    full_prompt, _, _ = fit_amem_answer_prompt(
        documents,
        question="Q",
        prompt_template=PROMPT,
        tokenizer=tokenizer,
        input_budget_tokens=None,
    )

    prompt, sent, audit = fit_amem_answer_prompt(
        documents,
        question="Q",
        prompt_template=PROMPT,
        tokenizer=tokenizer,
        input_budget_tokens=len(full_prompt) - 4,
    )

    assert [document.doc_id for document in documents] == ["note-1", "note-2"]
    assert [document.doc_id for document in sent] == ["note-1", "note-2"]
    assert sent[-1].text != "BBBBBBBB"
    assert audit["answer_context_note_ids_sent"] == ["note-1", "note-2"]
    assert audit["answer_context_partially_used_note"] == {
        "rank": 2,
        "note_id": "note-2",
        "original_tokens": 8,
        "used_tokens": 3,
    }
    assert audit["answer_context_dropped_note_ranks"] == []
    assert audit["answer_request_input_tokens_sent"] <= len(full_prompt) - 4
    assert "BBB" in prompt


def test_amem_answer_budget_disabled_preserves_all_evidence():
    documents = [Document("note-1", "A"), Document("note-2", "B")]

    _, sent, audit = fit_amem_answer_prompt(
        documents,
        question="Q",
        prompt_template=PROMPT,
        tokenizer=None,
        input_budget_tokens=None,
    )

    assert sent == documents
    assert audit["answer_input_budget_tokens"] is None
    assert audit["answer_context_note_ids_sent"] == ["note-1", "note-2"]
