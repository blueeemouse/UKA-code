"""Cross-encoder reranker using a local model (e.g. BGE-reranker-v2-m3).

Given a query and a list of candidate Documents (already retrieved by a first-
stage retriever), scores each (query, document) pair via a cross-encoder and
returns them sorted by descending relevance score.
"""

from __future__ import annotations

from pathlib import Path

from ..core.types import Document


class CrossEncoderReranker:
    """Thin wrapper around a HuggingFace CrossEncoder (sentence-transformers)."""

    def __init__(
        self,
        model_name_or_path: str | Path,
        device: str | None = None,
        batch_size: int = 32,
        max_length: int = 512,
    ):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(
            str(model_name_or_path),
            device=device,
            max_length=max_length,
        )
        self.batch_size = batch_size

    def rerank(
        self,
        query: str,
        documents: list[Document],
        top_k: int | None = None,
    ) -> list[Document]:
        """Score and reorder *documents* by cross-encoder relevance to *query*.

        Returns at most *top_k* documents (all if *top_k* is ``None``).
        """
        if not documents:
            return []

        pairs = [(query, d.text) for d in documents]
        scores = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )

        scored = list(zip(documents, scores))
        scored.sort(key=lambda x: float(x[1]), reverse=True)

        k = top_k if top_k is not None else len(scored)
        result: list[Document] = []
        for doc, score in scored[:k]:
            result.append(
                Document(
                    doc_id=doc.doc_id,
                    text=doc.text,
                    title=doc.title,
                    score=float(score),
                    metadata={**doc.metadata, "dense_score": doc.score},
                )
            )
        return result
