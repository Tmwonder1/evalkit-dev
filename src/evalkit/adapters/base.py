"""Abstract model adapter interface and error hierarchy."""

from __future__ import annotations

from abc import ABC, abstractmethod
from types import TracebackType
from typing import Self

from evalkit.models.results import AdapterParams, ModelResponse


class AdapterError(Exception):
    """Base error raised by model adapters."""


class RetryableAdapterError(AdapterError):
    """Transient failure (e.g. rate limit, timeout, 5xx) safe to retry."""


class NonRetryableAdapterError(AdapterError):
    """Permanent failure (e.g. auth error, invalid request) that should not be retried."""


class ModelAdapter(ABC):
    """Common async interface implemented by every LLM provider adapter."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable identifier for this adapter/model pair."""

    @property
    def model_version(self) -> str | None:
        """Provider-reported model snapshot/version, if known."""
        return None

    @property
    def params(self) -> AdapterParams:
        """Generation parameters configured on this adapter."""
        return AdapterParams()

    @abstractmethod
    async def generate(self, prompt: str) -> ModelResponse:
        """Generate a completion for the given prompt."""

    async def aclose(self) -> None:  # noqa: B027
        """Release any underlying resources (optional override for stateful adapters)."""

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()
