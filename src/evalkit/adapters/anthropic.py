"""Anthropic Messages API adapter."""

from __future__ import annotations

import os
import time
from typing import Any

import httpx

from evalkit.adapters.base import (
    ModelAdapter,
    NonRetryableAdapterError,
    RetryableAdapterError,
)
from evalkit.models.results import AdapterParams, ModelResponse, TokenUsage

DEFAULT_MODEL = "claude-haiku-4-5"


def _extract_usage(usage: object) -> TokenUsage | None:
    if not isinstance(usage, dict):
        return None
    prompt = usage.get("input_tokens")
    completion = usage.get("output_tokens")
    if not isinstance(prompt, int) or not isinstance(completion, int):
        return None
    for key in ("cache_creation_input_tokens", "cache_read_input_tokens"):
        count = usage.get(key, 0)
        if isinstance(count, int):
            prompt += count
    return TokenUsage(
        prompt_tokens=prompt, completion_tokens=completion, total_tokens=prompt + completion
    )


class AnthropicAdapter(ModelAdapter):
    """Generate text using Anthropic's non-streaming Messages API."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        params: AdapterParams | None = None,
        timeout: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        if not self._key:
            raise NonRetryableAdapterError("ANTHROPIC_API_KEY is not set or empty")
        self._model = model
        self._model_version: str | None = None
        self._params = AdapterParams(
            temperature=params.temperature if params else None,
            max_tokens=params.max_tokens if params and params.max_tokens else 1024,
        )
        self._owns_client = client is None
        self._client = client if client is not None else httpx.AsyncClient(timeout=timeout)

    @property
    def name(self) -> str:
        return f"anthropic:{self._model}"

    @property
    def model_version(self) -> str | None:
        return self._model_version

    @property
    def params(self) -> AdapterParams:
        return self._params

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def generate(self, prompt: str) -> ModelResponse:
        started = time.perf_counter()
        try:
            response = await self._client.post(
                "https://api.anthropic.com/v1/messages",
                headers={"x-api-key": self._key, "anthropic-version": "2023-06-01"},
                json={
                    "model": self._model,
                    "messages": [{"role": "user", "content": prompt}],
                    **self._params.to_non_null_dict(),
                },
            )
        except httpx.TransportError as exc:
            raise RetryableAdapterError(f"Anthropic transport error: {exc}") from exc
        latency_ms = (time.perf_counter() - started) * 1000.0

        status = response.status_code
        if status == 429 or 500 <= status < 600:
            raise RetryableAdapterError(f"Anthropic returned HTTP {status}")
        if not response.is_success:
            raise NonRetryableAdapterError(f"Anthropic returned HTTP {status}")
        try:
            payload: Any = response.json()
        except ValueError as exc:
            raise NonRetryableAdapterError("Invalid JSON from Anthropic") from exc
        if not isinstance(payload, dict) or not isinstance(payload.get("content"), list):
            raise NonRetryableAdapterError("Anthropic response missing content blocks")
        texts: list[str] = []
        for block in payload["content"]:
            if isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text")
                if not isinstance(text, str):
                    raise NonRetryableAdapterError("Invalid Anthropic text block")
                texts.append(text)
        if not texts:
            raise NonRetryableAdapterError("Anthropic response missing text")
        model = payload.get("model")
        self._model_version = model if isinstance(model, str) else None
        return ModelResponse(
            text="".join(texts),
            model=self._model,
            model_version=self._model_version,
            latency_ms=latency_ms,
            usage=_extract_usage(payload.get("usage")),
            raw=payload,
        )
