"""Deterministic mock adapter for local runs and automated tests."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable

from evalkit.adapters.base import ModelAdapter
from evalkit.models.results import AdapterParams, ModelResponse


class MockAdapter(ModelAdapter):
    """Deterministic adapter that never makes network calls."""

    def __init__(
        self,
        responses: dict[str, str] | None = None,
        default_response: str | None = None,
        latency_ms: float = 0.0,
        side_effect: Callable[[str, int], str] | None = None,
        responses_sequence: dict[str, list[str]] | None = None,
        name: str = "mock",
        model_version: str | None = "mock-1.0",
        params: AdapterParams | None = None,
    ) -> None:
        self._responses = dict(responses) if responses is not None else {}
        self._responses_sequence = (
            {key: list(values) for key, values in responses_sequence.items()}
            if responses_sequence is not None
            else {}
        )
        self._default_response = default_response
        self._latency_ms = latency_ms
        self._side_effect = side_effect
        self._name = name
        self._model_version = model_version
        self._params = params if params is not None else AdapterParams()
        self._call_counts: dict[str, int] = defaultdict(int)

    @property
    def name(self) -> str:
        return self._name

    @property
    def model_version(self) -> str | None:
        return self._model_version

    @property
    def params(self) -> AdapterParams:
        return self._params

    @property
    def call_counts(self) -> dict[str, int]:
        """Number of times each prompt has been sent to this adapter."""
        return dict(self._call_counts)

    async def generate(self, prompt: str) -> ModelResponse:
        self._call_counts[prompt] += 1
        attempt = self._call_counts[prompt]

        if self._side_effect is not None:
            text = self._side_effect(prompt, attempt)
        elif seq := self._responses_sequence.get(prompt):
            text = seq[min(attempt - 1, len(seq) - 1)]
        elif prompt in self._responses:
            text = self._responses[prompt]
        elif self._default_response is not None:
            text = self._default_response
        else:
            text = prompt.removeprefix("Echo: ").strip()

        return ModelResponse(
            text=text,
            model=self._name,
            model_version=self._model_version,
            latency_ms=self._latency_ms,
        )
