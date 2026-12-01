from __future__ import annotations

from pathlib import Path

from ragbench.core.types import Document, Query, Sample
from ragbench.llm.base import LLMResponse
from ragbench.methods.memory.mem0_rerank_document_qa import (
    Mem0RerankDocumentQAConfig,
    Mem0RerankDocumentQAMethod,
)


class _AnswerLLM:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def complete(self, prompt, **_kwargs):
        self.prompts.append(prompt)
        return LLMResponse(text="answer", prompt_tokens=91, completion_tokens=3)


class _Memory:
    def __init__(self) -> None:
        self.search_calls = []

    def add(self, *_args, **_kwargs):
        return {"results": []}

    def search(self, **kwargs):
        self.search_calls.append(kwargs)
        return {
            "results": [
                {"id": f"m{i}", "memory": f"memory {i}", "score": 1.0 - i / 10}
                for i in range(5)
            ]
        }

    def reset(self):
        pass

    def close(self):
        pass


class _Reranker:
    def __init__(self) -> None:
        self.calls = []

    def rerank(self, question, documents, top_k):
        self.calls.append((question, documents, top_k))
        return [
            Document(
                doc_id=document.doc_id,
                text=document.text,
                title=document.title,
                score=100.0 - index,
                metadata={**document.metadata, "dense_score": document.score},
            )
            for index, document in enumerate(reversed(documents[:top_k]))
        ]


def _sample() -> Sample:
    return Sample(
        qid="q1",
        sample_id="sample-1",
        question="Which memory is relevant?",
        answers=["answer"],
        context_docs=[Document(doc_id="source-1", text="source text")],
    )


def test_rerank_docqa_retrieves_five_and_answers_from_three(tmp_path: Path):
    answer_llm = _AnswerLLM()
    reranker = _Reranker()
    method = Mem0RerankDocumentQAMethod(
        Mem0RerankDocumentQAConfig(memory_dir=str(tmp_path)),
        answer_llm,
        reranker=reranker,
    )
    memory = _Memory()
    method._create_memory_runtime = lambda _config: memory  # type: ignore[method-assign]

    method.prepare_sample(_sample())
    answer, trace = method.answer(Query(qid="q1", question="Which memory is relevant?"))

    assert answer.text == "answer"
    assert memory.search_calls[0]["top_k"] == 5
    assert reranker.calls[0][2] == 3
    assert len(reranker.calls[0][1]) == 5
    assert len(trace.retrieved_docs) == 3
    assert trace.token_usage == {"prompt_tokens": 91, "completion_tokens": 3}
    assert trace.extra["n_candidates_before_rerank"] == 5
    assert trace.extra["n_retrieved"] == 3
    assert trace.extra["rerank_latency_ms"] >= 0
    assert "memory 3" not in answer_llm.prompts[0]
    assert "memory 2" in answer_llm.prompts[0]


def test_rerank_docqa_keeps_mem0_docqa_storage_name_when_method_is_renamed(tmp_path: Path):
    method = Mem0RerankDocumentQAMethod(
        Mem0RerankDocumentQAConfig(memory_dir=str(tmp_path)),
        _AnswerLLM(),
        reranker=_Reranker(),
    )

    assert method.config.method_name == "mem0_docqa_rerank"
    assert method._storage_method_name() == "mem0_docqa"
