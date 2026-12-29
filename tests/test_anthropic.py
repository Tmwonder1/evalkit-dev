from __future__ import annotations

import json

import httpx
import pytest

from evalkit.adapters import (
    AnthropicAdapter,
    NonRetryableAdapterError,
    RetryableAdapterError,
    create_adapter,
)
from evalkit.models.results import AdapterParams, TokenUsage


async def test_anthropic_messages(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-only")
    prompt = "  Evaluate 你好 👋\n"

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert str(request.url) == "https://api.anthropic.com/v1/messages"
        assert request.headers["x-api-key"] == "test-only"
        assert request.headers["anthropic-version"] == "2023-06-01"
        assert json.loads(request.content) == {
            "model": "claude-test",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 128,
            "temperature": 0,
        }
        return httpx.Response(
            200,
            json={
                "model": "claude-test-01",
                "content": [
                    {"type": "thinking", "thinking": "ignored"},
                    {"type": "text", "text": "hello "},
                    {"type": "text", "text": "world"},
                ],
                "usage": {
                    "input_tokens": 5,
                    "cache_creation_input_tokens": 1,
                    "cache_read_input_tokens": 3,
                    "output_tokens": 2,
                },
            },
        )

    params = AdapterParams(temperature=0, max_tokens=128, seed=7)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        async with AnthropicAdapter("claude-test", params=params, client=client) as adapter:
            result = await adapter.generate(prompt)
        assert not client.is_closed
    assert result.text == "hello world"
    assert result.model == "claude-test"
    assert result.model_version == adapter.model_version == "claude-test-01"
    assert result.usage == TokenUsage(prompt_tokens=9, completion_tokens=2, total_tokens=11)
    assert result.latency_ms >= 0


@pytest.mark.parametrize("status", [429, 529, 500, 503, 400, 401, 403, 404])
async def test_anthropic_errors(monkeypatch: pytest.MonkeyPatch, status: int) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-only")

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["max_tokens"] == 1024
        assert "temperature" not in body
        return httpx.Response(status, text="request failed")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = AnthropicAdapter(client=client)
        error = (
            RetryableAdapterError if status in {429, 529, 500, 503} else NonRetryableAdapterError
        )
        with pytest.raises(error, match=f"HTTP {status}"):
            await adapter.generate("test")


async def test_anthropic_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-only")

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(RetryableAdapterError):
            await AnthropicAdapter(client=client).generate("test")


@pytest.mark.parametrize(
    "body", ["bad json", "[]", "{}", '{"content":[]}', '{"content":[{"type":"text"}]}']
)
async def test_anthropic_invalid_response(monkeypatch: pytest.MonkeyPatch, body: str) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-only")
    transport = httpx.MockTransport(lambda _: httpx.Response(200, text=body))
    async with httpx.AsyncClient(transport=transport) as client:
        with pytest.raises(NonRetryableAdapterError):
            await AnthropicAdapter(client=client).generate("test")


async def test_anthropic_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(NonRetryableAdapterError, match="ANTHROPIC_API_KEY"):
        create_adapter("anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-only")
    async with create_adapter("anthropic") as default:
        assert default.name == "anthropic:claude-haiku-4-5"
    async with create_adapter("anthropic:custom", params=AdapterParams(max_tokens=64)) as custom:
        assert custom.name == "anthropic:custom"
        assert custom.params.max_tokens == 64
    with pytest.raises(NonRetryableAdapterError, match="empty"):
        create_adapter("anthropic:  ")
