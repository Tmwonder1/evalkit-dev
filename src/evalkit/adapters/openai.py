"""OpenAI-compatible HTTP model adapter powered by httpx."""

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

DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-4o-mini"


def _extract_usage(payload: dict[str, Any]) -> TokenUsage | None:
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        return None
    return TokenUsage(
        prompt_tokens=usage.get("prompt_tokens"),
        completion_tokens=usage.get("completion_tokens"),
        total_tokens=usage.get("total_tokens"),
    )


def _extract_text(payload: dict[str, Any]) -> str:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise NonRetryableAdapterError("OpenAI response missing non-empty 'choices' list")
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str):
        raise NonRetryableAdapterError(
            "OpenAI response missing string 'choices[0].message.content'"
        )
    return content


class OpenAIAdapter(ModelAdapter):
    """Calls an OpenAI-compatible /chat/completions endpoint using env credentials."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        base_url: str | None = None,
        timeout: float = 30.0,
        params: AdapterParams | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise NonRetryableAdapterError(
                "OPENAI_API_KEY environment variable is not set or empty"
            )

        self._api_key = api_key
        self._model = model
        self._model_version: str | None = None
        self._params = params if params is not None else AdapterParams()
        resolved_base = base_url or os.environ.get("OPENAI_BASE_URL") or DEFAULT_BASE_URL
        self._base_url = resolved_base.rstrip("/")
        self._owns_client = client is None
        self._client = client if client is not None else httpx.AsyncClient(timeout=timeout)

    @property
    def name(self) -> str:
        return f"openai:{self._model}"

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
        url = f"{self._base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        body: dict[str, Any] = {
            "model": self._model,
            "messages": [{"role": "user", "content": prompt}],
            **self._params.to_non_null_dict(),
        }

        started = time.perf_counter()
        try:
            response = await self._client.post(url, headers=headers, json=body)
        except httpx.TimeoutException as exc:
            raise RetryableAdapterError(f"Request timed out: {exc}") from exc
        except httpx.TransportError as exc:
            raise RetryableAdapterError(f"Transport error: {exc}") from exc
        latency_ms = (time.perf_counter() - started) * 1000.0

        self._check_status(response)

        try:
            payload: Any = response.json()
        except ValueError as exc:
            raise NonRetryableAdapterError(f"Invalid JSON in response: {exc}") from exc

        if not isinstance(payload, dict):
            raise NonRetryableAdapterError("Expected JSON object from OpenAI endpoint")

        reported_model = payload.get("model")
        if isinstance(reported_model, str) and reported_model:
            self._model_version = reported_model

        return ModelResponse(
            text=_extract_text(payload),
            model=self._model,
            model_version=self._model_version,
            latency_ms=latency_ms,
            usage=_extract_usage(payload),
            raw=payload,
        )

    @staticmethod
    def _check_status(response: httpx.Response) -> None:
        status = response.status_code
        if 200 <= status < 300:
            return
        detail = response.text.strip()[:300]
        if status == 429 or status >= 500:
            raise RetryableAdapterError(f"Provider returned HTTP {status}: {detail}")
        raise NonRetryableAdapterError(f"Provider returned HTTP {status}: {detail}")
