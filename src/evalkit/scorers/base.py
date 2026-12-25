"""Abstract scorer interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

from evalkit.models.results import ModelResponse, ScoreResult
from evalkit.models.suite import TestCase


class Scorer(ABC):
    """Evaluates a ModelResponse against a TestCase.

    The interface is async and receives the full TestCase and ModelResponse so
    future scorers (e.g. LLM-as-judge, code execution) fit without breaking
    existing scorer contracts.
    """

    name: str

    @abstractmethod
    async def score(self, case: TestCase, response: ModelResponse) -> ScoreResult:
        """Score a model response for the given test case."""
