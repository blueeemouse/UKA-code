"""Knowledge base management for external document indexing.

This module provides utilities for loading and managing document collections
that can be used as external knowledge bases for RAG methods.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import pandas as pd

from ragbench.core.types import Document


class KnowledgeBase:
    """External knowledge base for RAG retrieval.

    A knowledge base contains a collection of documents that can be indexed
    and searched by RAG methods. Unlike per-sample context docs, a knowledge
    base is shared across all samples.
    """

    def __init__(self, documents: List[Document]):
        self.documents = documents
        self._doc_map = {doc.doc_id: doc for doc in documents}

    @classmethod
    def from_parquet(cls, parquet_path: str | Path) -> "KnowledgeBase":
        """Load knowledge base from a parquet file.

        Args:
            parquet_path: Path to parquet file with columns: doc_id, title, text
        """
        df = pd.read_parquet(str(parquet_path))

        documents = [
            Document(
                doc_id=row["doc_id"],
                text=row["text"],
                title=row.get("title", ""),
            )
            for _, row in df.iterrows()
        ]

        return cls(documents)

    def __len__(self) -> int:
        return len(self.documents)

    def __getitem__(self, doc_id: str) -> Document | None:
        return self._doc_map.get(doc_id)

    def get_documents(self) -> List[Document]:
        return self.documents
