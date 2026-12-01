from types import SimpleNamespace

import numpy as np

from ragbench.core.types import Query, Sample
from ragbench.methods.memory.memory_r2 import MemoryR2Config, MemoryR2MemoryMethod


class _Manager:
    def __init__(self):
        self.calls = 0

    def complete(self, prompt, **kwargs):
        del prompt, kwargs
        self.calls += 1
        if self.calls == 1:
            return SimpleNamespace(text='{"facts":[{"speaker":"John","dia_id":"s1:0","fact":"John likes chess"}]}', prompt_tokens=3, completion_tokens=2)
        return SimpleNamespace(text='{"operations":[{"operation":"INSERT","speaker":"John","content":"John likes chess","dia_id":"s1:0"}]}', prompt_tokens=4, completion_tokens=3)


class _Answer:
    def complete(self, prompt, **kwargs):
        del kwargs
        assert "John likes chess" in prompt
        return SimpleNamespace(text="chess", prompt_tokens=2, completion_tokens=1)


class _Embedder:
    def encode(self, texts, **kwargs):
        del kwargs
        return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32)


def test_memory_r2_ingests_manager_operations_and_answers_from_memory():
    method = MemoryR2MemoryMethod(MemoryR2Config(chunk_turns=8, context_window_tokens=None), _Answer(), _Manager(), _Embedder())
    method.prepare_sample(Sample(qid="s", question="", answers=[], conversation_turns=[{"speaker": "John", "content": "I like chess", "session_id": "s1", "turn_id": "s1:0"}]))

    answer, trace = method.answer(Query(qid="q", question="What does John like?"))

    assert answer.text == "chess"
    assert trace.retrieved_docs[0].text == "John likes chess"
    assert trace.extra["memory_operations_applied"] == 1


class _Tokenizer:
    chat_template = "test"

    def apply_chat_template(self, messages, **kwargs):
        del kwargs
        # Deterministic stand-in: each character acts as a token for boundary tests.
        return list("".join(message["content"] for message in messages))

    def encode(self, text, **kwargs):
        del kwargs
        return list(text)

    def decode(self, token_ids, **kwargs):
        del kwargs
        return "".join(token_ids)


class _FakeBatchEncoding:
    def __init__(self):
        self.data = {"input_ids": [11, 12, 13, 14], "attention_mask": [1, 1, 1, 1]}

    def __getitem__(self, key):
        return self.data[key]

    def __len__(self):
        return len(self.data)


class _BatchEncodingTokenizer(_Tokenizer):
    def apply_chat_template(self, messages, **kwargs):
        del messages, kwargs
        # Like BatchEncoding, len() returns field count, not token count.
        return _FakeBatchEncoding()


def test_memory_r2_counts_input_ids_in_transformers_batch_encoding():
    method = MemoryR2MemoryMethod(
        MemoryR2Config(context_window_tokens=32768), _Answer(), _Manager(), _Embedder()
    )
    method._context_tokenizer = _BatchEncodingTokenizer()

    assert method._request_tokens("payload", "system") == 4


def test_memory_r2_preflights_generation_budget_and_splits_oversized_chunks():
    method = MemoryR2MemoryMethod(
        MemoryR2Config(
            chunk_turns=10,
            context_window_tokens=1700,
            extraction_max_tokens=50,
            answer_prompt_profile="document_qa",
        ),
        _Answer(),
        _Manager(),
        _Embedder(),
    )
    method._context_tokenizer = _Tokenizer()
    turns = [
        {"speaker": "A", "text": "x" * 700, "dia_id": "1", "session_id": "s", "session_time": ""},
        {"speaker": "B", "text": "y" * 1800, "dia_id": "2", "session_id": "s", "session_time": ""},
    ]

    chunks = method._chunks(turns)
    assert len(chunks) >= 3
    for chunk in chunks:
        prompt = __import__("json").dumps(chunk, ensure_ascii=False)
        assert method._fits_context(prompt, "system", method.config.extraction_max_tokens)

    try:
        method._assert_fits_context("x" * 2000, "system", 50, "test")
    except ValueError as exc:
        assert "input=" in str(exc) and "max_tokens=50" in str(exc)
    else:
        raise AssertionError("over-budget request should be rejected before sending")


def test_memory_r2_context_budget_has_no_extra_margin():
    method = MemoryR2MemoryMethod(
        MemoryR2Config(context_window_tokens=100, answer_prompt_profile="document_qa"),
        _Answer(),
        _Manager(),
        _Embedder(),
    )
    method._context_tokenizer = _Tokenizer()

    assert method._fits_context("x" * 90, "y" * 10, max_tokens=0)
    assert not method._fits_context("x" * 91, "y" * 10, max_tokens=0)


def test_memory_r2_defaults_to_one_turn_or_document_per_extraction_call():
    turns = [
        {"speaker": "A", "text": "one", "dia_id": "1", "session_id": "s", "session_time": ""},
        {"speaker": "B", "text": "two", "dia_id": "2", "session_id": "s", "session_time": ""},
        {"speaker": "C", "text": "three", "dia_id": "3", "session_id": "s", "session_time": ""},
    ]
    for profile in ("memory_benchmark", "document_qa"):
        method = MemoryR2MemoryMethod(
            MemoryR2Config(answer_prompt_profile=profile, context_window_tokens=None),
            _Answer(),
            _Manager(),
            _Embedder(),
        )
        assert [[turn["dia_id"] for turn in chunk] for chunk in method._chunks(turns)] == [["1"], ["2"], ["3"]]


def test_memory_r2_operation_candidates_match_speaker_scope():
    method = MemoryR2MemoryMethod(
        MemoryR2Config(
            context_window_tokens=None,
            operation_candidate_scope="same_speaker",
            candidate_per_fact_top_k=5,
            candidate_top_k=20,
        ),
        _Answer(),
        _Manager(),
        _Embedder(),
    )
    method._memories = [
        {"memory_id": "alice", "speaker": "Alice", "content": "Alice likes chess", "dia_ids": [], "session_time": "", "session_times": []},
        {"memory_id": "bob", "speaker": "Bob", "content": "Bob likes chess", "dia_ids": [], "session_time": "", "session_times": []},
    ]
    method._memory_embeddings = {"alice": np.asarray([1.0, 0.0]), "bob": np.asarray([1.0, 0.0])}

    candidates = method._annotate_operation_candidates([
        {"speaker": "Alice", "dia_id": "s:1", "fact": "Alice plays chess"},
    ])

    assert candidates[0]["related_memory_ids"] == ["alice"]


def test_memory_r2_explicit_snapshot_load_skips_manager_calls(tmp_path):
    save_config = MemoryR2Config(
        context_window_tokens=None,
        memory_dir=str(tmp_path),
        memory_snapshot_mode="save",
    )
    sample = Sample(qid="s", question="", answers=[], conversation_turns=[
        {"speaker": "John", "content": "I like chess", "session_id": "s1", "turn_id": "s1:0"},
    ])
    first_manager = _Manager()
    built = MemoryR2MemoryMethod(save_config, _Answer(), first_manager, _Embedder())
    built.prepare_sample(sample)
    assert first_manager.calls == 2

    class _NoCallManager:
        def complete(self, *_args, **_kwargs):
            raise AssertionError("matching snapshot must not call the manager")

    load_config = MemoryR2Config(
        context_window_tokens=None,
        memory_dir=str(tmp_path),
        memory_snapshot_mode="load",
    )
    loaded = MemoryR2MemoryMethod(load_config, _Answer(), _NoCallManager(), _Embedder())
    loaded.prepare_sample(sample)
    assert loaded.get_prepare_metadata()["memory_snapshot_mode"] == "load"
    assert loaded._memories[0]["content"] == "John likes chess"
