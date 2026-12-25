from __future__ import annotations

import json

import httpx
import pytest

from evalkit.adapters import (
    MockAdapter,
    NonRetryableAdapterError,
    OpenAIAdapter,
    RetryableAdapterError,
    create_adapter,
)


async def test_mock_adapter_responses_default_and_echo() -> None:
    adapter = MockAdapter(responses={"ping": "pong"})
    r1 = await adapter.generate("ping")
    r2 = await adapter.generate("Echo: hello world ")
    assert r1.text == "pong"
    assert r2.text == "hello world"
    assert adapter.call_counts == {"ping": 1, "Echo: hello world ": 1}

    default_adapter = MockAdapter(default_response="fixed")
    assert (await default_adapter.generate("anything")).text == "fixed"


async def test_mock_adapter_side_effect_receives_attempt_number() -> None:
    def effect(prompt: str, attempt: int) -> str:
        return f"{prompt}#{attempt}"

    adapter = MockAdapter(side_effect=effect)
    assert (await adapter.generate("x")).text == "x#1"
    assert (await adapter.generate("x")).text == "x#2"


def test_openai_adapter_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(NonRetryableAdapterError, match="OPENAI_API_KEY"):
        OpenAIAdapter()


async def test_openai_adapter_success_and_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.test/v1")

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://example.test/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer test-key"
        body = json.loads(request.content.decode("utf-8"))
        assert body["model"] == "gpt-test"
        assert body["messages"] == [{"role": "user", "content": "Hello"}]
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Hi there"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
            },
        )

    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client,
        OpenAIAdapter(model="gpt-test", client=client) as adapter,
    ):
        response = await adapter.generate("Hello")

    assert response.text == "Hi there"
    assert response.model == "gpt-test"
    assert response.usage is not None
    assert response.usage.total_tokens == 7
    assert response.latency_ms >= 0.0


@pytest.mark.parametrize("status_code", [429, 500, 503])
async def test_openai_adapter_classifies_retryable_status(
    monkeypatch: pytest.MonkeyPatch, status_code: int
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, text="temporary failure")

    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client,
        OpenAIAdapter(client=client) as adapter,
    ):
        with pytest.raises(RetryableAdapterError, match=f"HTTP {status_code}"):
            await adapter.generate("Hello")


async def test_openai_adapter_classifies_401_non_retryable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "bad-key")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text="unauthorized")

    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client,
        OpenAIAdapter(client=client) as adapter,
    ):
        with pytest.raises(NonRetryableAdapterError, match="HTTP 401"):
            await adapter.generate("Hello")


async def test_openai_adapter_classifies_timeout_retryable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client,
        OpenAIAdapter(client=client) as adapter,
    ):
        with pytest.raises(RetryableAdapterError, match="timed out"):
            await adapter.generate("Hello")


def test_create_adapter_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    assert isinstance(create_adapter("mock"), MockAdapter)

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    adapter = create_adapter("openai:gpt-4o-mini")
    assert isinstance(adapter, OpenAIAdapter)
    assert adapter.name == "openai:gpt-4o-mini"

    with pytest.raises(NonRetryableAdapterError, match="Unknown model spec"):
        create_adapter("unknown-provider")
