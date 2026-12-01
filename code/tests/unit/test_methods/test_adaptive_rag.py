from ragbench.core.types import Document
from ragbench.methods.process.adaptive_rag import AdaptiveRAG, AdaptiveRAGConfig


def test_iterative_merge_preserves_step_order():
    method = AdaptiveRAG.__new__(AdaptiveRAG)
    method.config = AdaptiveRAGConfig(top_k=2, multi_step_max_steps=2)

    per_step_docs = [
        [
            Document(doc_id="step1-1", text="a", score=0.2),
            Document(doc_id="step1-2", text="b", score=0.1),
        ],
        [
            Document(doc_id="step2-high", text="c", score=0.99),
            Document(doc_id="step1-1", text="a duplicate", score=1.0),
        ],
    ]

    merged = method._merge_iterative_docs(per_step_docs)

    assert [doc.doc_id for doc in merged] == [
        "step1-1",
        "step1-2",
        "step2-high",
    ]
