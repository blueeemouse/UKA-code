"""OpenAI-compatible embedding client for remote local embedding servers."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
from tenacity import retry, stop_after_attempt, wait_exponential


class OpenAIEmbeddingClient:
    """Expose an OpenAI-compatible embeddings endpoint as ``encode``."""

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str | None = None,
        timeout: float = 120.0,
    ) -> None:
        from openai import OpenAI

        self.model = model
        self.base_url = base_url
        self._client = OpenAI(
            api_key=api_key or os.environ.get("OPENAI_API_KEY", "EMPTY"),
            base_url=base_url.rstrip("/"),
            timeout=timeout,
        )

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8))
    def encode(self, texts: list[str]) -> np.ndarray:
        response = self._client.embeddings.create(model=self.model, input=texts)
        ordered = sorted(response.data, key=lambda item: int(item.index))
        return np.asarray([item.embedding for item in ordered], dtype=np.float32)
