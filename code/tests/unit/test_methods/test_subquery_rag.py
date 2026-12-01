from ragbench.core.types import Document, Query
from ragbench.llm.base import LLMResponse
from ragbench.methods.process.subquery_rag import SubQueryRAG


class FakeLLM:
    def __init__(self):
        self.responses = iter(
            [
                LLMResponse('["first", "second"]', 11, 7),
                LLMResponse("answer", 101, 3),
            ]
        )

    def complete(self, *args, **kwargs):
        return next(self.responses)


class FakeRetriever:
    def search(self, query, top_k=5):
        return [Document(doc_id=query, title=query, text=query, score=1.0)]


def test_subquery_trace_sums_decomposition_and_answer_usage():
    method = SubQueryRAG(FakeRetriever(), FakeLLM())

    answer, trace = method.answer(Query(qid="q1", question="complex question"))

    assert answer.text == "answer"
    assert trace.token_usage == {"prompt_tokens": 112, "completion_tokens": 10}
    assert trace.extra["decompose_token_usage"] == {
        "prompt_tokens": 11,
        "completion_tokens": 7,
    }
    assert trace.extra["answer_token_usage"] == {
        "prompt_tokens": 101,
        "completion_tokens": 3,
    }
