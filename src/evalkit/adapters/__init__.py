"""Model adapters and adapter factory."""

from __future__ import annotations

from evalkit.adapters.anthropic import AnthropicAdapter
from evalkit.adapters.base import (
    AdapterError,
    ModelAdapter,
    NonRetryableAdapterError,
    RetryableAdapterError,
)
from evalkit.adapters.mock import MockAdapter
from evalkit.adapters.openai import DEFAULT_MODEL, OpenAIAdapter
from evalkit.models.results import AdapterParams


def create_adapter(
    model_spec: str,
    *,
    params: AdapterParams | None = None,
) -> ModelAdapter:
    """Instantiate a ModelAdapter from a CLI specification string.

    Supported formats:
      - ``"mock"``
      - ``"openai"`` (uses default model)
      - ``"openai:<model>"``
      - ``"anthropic"`` or ``"anthropic:<model>"``
    """
    if model_spec == "mock":
        return MockAdapter(params=params)
    if model_spec == "anthropic":
        return AnthropicAdapter(params=params)
    if model_spec.startswith("anthropic:"):
        model_name = model_spec.removeprefix("anthropic:").strip()
        if not model_name:
            raise NonRetryableAdapterError("Model name after 'anthropic:' cannot be empty")
        return AnthropicAdapter(model=model_name, params=params)
    if model_spec == "openai":
        return OpenAIAdapter(model=DEFAULT_MODEL, params=params)
    if model_spec.startswith("openai:"):
        model_name = model_spec.removeprefix("openai:").strip()
        if not model_name:
            raise NonRetryableAdapterError("Model name after 'openai:' cannot be empty")
        return OpenAIAdapter(model=model_name, params=params)
    raise NonRetryableAdapterError(
        f"Unknown model spec '{model_spec}'. Expected mock, openai[:model], or anthropic[:model]."
    )


__all__ = [
    "AdapterError",
    "AnthropicAdapter",
    "MockAdapter",
    "ModelAdapter",
    "NonRetryableAdapterError",
    "OpenAIAdapter",
    "RetryableAdapterError",
    "create_adapter",
]
