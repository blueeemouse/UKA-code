import math

import numpy as np

from ragbench.core.types import Document
from ragbench.retrievers.dense import DenseRetriever


class FakeModel:
    def __init__(self):
        self.calls = 0

    def encode(self, texts, **kwargs):
        self.calls += 1
        if self.calls == 1:
            return np.array(
                [
                    [1.0, 0.0, 0.0],
                    [np.nan, np.inf, -np.inf],
                    [1.0e38, 1.0e38, 1.0e38],
                ],
                dtype=np.float32,
            )
        return np.array([[1.0, 0.0, 0.0]], dtype=np.float32)

    def get_sentence_embedding_dimension(self):
        return 3


def test_dense_retriever_scores_stay_finite_cosine_values():
    retriever = DenseRetriever.__new__(DenseRetriever)
    retriever.model = FakeModel()
    retriever.batch_size = 32
    retriever.normalize = True
    retriever._corpus = []
    retriever._embeddings = None

    retriever.index_documents(
        [
            Document(doc_id="a", text="a"),
            Document(doc_id="bad", text="bad"),
            Document(doc_id="huge", text="huge"),
        ]
    )

    results = retriever.search("query", top_k=3)

    assert len(results) == 3
    for doc in results:
        assert doc.score is not None
        assert math.isfinite(doc.score)
        assert -1.0 <= doc.score <= 1.0
