"""Shared retrievers: BM25, dense (FAISS/Chroma), hybrid, reranker, web search."""

from .dense import DenseRetriever
from .reranker import CrossEncoderReranker

__all__ = ["DenseRetriever", "CrossEncoderReranker"]
