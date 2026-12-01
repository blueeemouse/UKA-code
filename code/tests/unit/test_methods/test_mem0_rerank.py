from __future__ import annotations

from pathlib import Path

from ragbench.core.types import Query, Sample
from ragbench.llm.base import LLMResponse
from ragbench.methods.memory.mem0_rerank import Mem0RerankConfig, Mem0RerankMemoryMethod


class _AnswerLLM:
    def complete(self, *_args, **_kwargs):
        return LLMResponse(text="answer", prompt_tokens=80, completion_tokens=2)


class _Memory:
    def __init__(self):
        self.search_calls = []

    def add(self, **_kwargs):
        return {"results": []}

    def search(self, **kwargs):
        self.search_calls.append(kwargs)
        speaker = "a" if kwargs["filters"]["user_id"].endswith("speaker_a") else "b"
        return {
            "results": [
                {
                    "id": f"{speaker}-{index}",
                    "memory": f"{speaker} memory {index}",
                    "score": 1.0 - index / 20,
                    "metadata": {"speaker": speaker, "timestamp": "2024-01-01"},
                }
                for index in range(10)
            ]
        }

    def reset(self):
        pass

    def close(self):
        pass


class _Reranker:
    def __init__(self):
        self.calls = []

    def rerank(self, question, documents, top_k):
        self.calls.append((question, documents, top_k))
        return list(reversed(documents[:top_k]))


def _sample() -> Sample:
    return Sample(
        qid="sample-1",
        question="Question",
        answers=["answer"],
        sample_id="sample-1",
        metadata={"speaker_a": "Alice", "speaker_b": "Bob"},
        conversation_turns=[
            {"turn_id": "1", "speaker": "Alice", "timestamp": "2024-01-01", "content": "A", "session_id": "s"},
            {"turn_id": "2", "speaker": "Bob", "timestamp": "2024-01-01", "content": "B", "session_id": "s"},
        ],
    )


def test_mem0_rerank_keeps_six_from_each_speakers_dense_top_ten(tmp_path: Path):
    reranker = _Reranker()
    method = Mem0RerankMemoryMethod(
        Mem0RerankConfig(memory_dir=str(tmp_path)), _AnswerLLM(), reranker=reranker
    )
    memory = _Memory()
    method._create_memory_runtime = lambda _config: memory  # type: ignore[method-assign]

    method.prepare_sample(_sample())
    _, trace = method.answer(
        Query(
            qid="q1",
            question="Which memories matter?",
            metadata={"sample_id": "sample-1", "speaker_a": "Alice", "speaker_b": "Bob"},
        )
    )

    assert [call["top_k"] for call in memory.search_calls] == [10, 10]
    assert [call[2] for call in reranker.calls] == [6, 6]
    assert [len(call[1]) for call in reranker.calls] == [10, 10]
    assert len(trace.retrieved_docs) == 12
    assert trace.extra["n_speaker_a_memories"] == 6
    assert trace.extra["n_speaker_b_memories"] == 6
    assert trace.extra["rerank_latency_ms"] >= 0
    assert "a at 2024-01-01: a memory 5" in trace.prompt
    assert "b at 2024-01-01: b memory 5" in trace.prompt
