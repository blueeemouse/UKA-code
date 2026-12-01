"""OpenAI-compatible client for a local vLLM server."""

from __future__ import annotations

import os
from typing import Any

from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from .base import LLMClient, LLMResponse


class LocalVLLMClient(LLMClient):
    name = "local_vllm"

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:8000/v1",
        api_key: str | None = None,
        timeout: float = 120.0,
        endpoint: str = "chat",
        extra_body: dict[str, Any] | None = None,
    ):
        from openai import OpenAI

        self.model = model
        self.base_url = base_url
        if endpoint not in {"chat", "completions"}:
            raise ValueError("endpoint must be 'chat' or 'completions'")
        self.endpoint = endpoint
        self.extra_body = extra_body or {}
        self._client = OpenAI(
            api_key=api_key or os.environ.get("OPENAI_API_KEY", "EMPTY"),
            base_url=base_url,
            timeout=timeout,
        )

    @staticmethod
    def _is_retryable(exc: BaseException) -> bool:
        """Retry transient transport/server failures, never permanent HTTP 4xx errors."""
        status = getattr(exc, "status_code", None)
        return status is None or int(status) >= 500

    @retry(
        retry=retry_if_exception(_is_retryable),
        stop=stop_after_attempt(3),
        wait=wait_exponential(min=1, max=8),
    )
    def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        max_tokens: int = 256,
        temperature: float = 0.0,
        stop: list[str] | None = None,
    ) -> LLMResponse:
        if self.endpoint == "completions":
            resp = self._client.completions.create(
                model=self.model,
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                stop=stop,
                extra_body=self.extra_body or None,
            )
        else:
            messages: list[dict[str, Any]] = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                stop=stop,
                extra_body=self.extra_body or None,
            )
        choice = resp.choices[0]
        text = (
            choice.text if self.endpoint == "completions" else choice.message.content
        ) or ""
        text = text.strip()
        usage = resp.usage
        return LLMResponse(
            text=text,
            prompt_tokens=getattr(usage, "prompt_tokens", 0) if usage else 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) if usage else 0,
            raw=resp,
            metadata={"finish_reason": choice.finish_reason},
        )
