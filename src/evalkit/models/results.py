"""Pydantic models for model responses, scores, and evaluation run results."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class TokenUsage(BaseModel):
    """Token counts reported by a model provider."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


class ModelResponse(BaseModel):
    """Normalized response returned by a ModelAdapter."""

    text: str
    model: str
    latency_ms: float
    usage: TokenUsage | None = None
    raw: dict[str, Any] = Field(default_factory=dict)


class ScoreResult(BaseModel):
    """Outcome produced by a scorer for a single test case."""

    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    scorer: str
    reason: str = ""


class CaseResult(BaseModel):
    """Execution and scoring record for a single test case."""

    case_id: str
    prompt: str
    expected: str | None
    output: str | None
    score_result: ScoreResult | None
    latency_ms: float | None = None
    attempts: int = 1
    error: str | None = None

    @property
    def passed(self) -> bool:
        """Return True only when execution succeeded and the scorer passed."""
        return self.error is None and self.score_result is not None and self.score_result.passed


class RunResult(BaseModel):
    """Aggregated outcome of running a suite against a model."""

    suite_name: str
    model: str
    started_at: datetime
    finished_at: datetime
    results: list[CaseResult]

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def passed_count(self) -> int:
        return sum(1 for result in self.results if result.passed)

    @property
    def failed_count(self) -> int:
        return self.total - self.passed_count

    @property
    def pass_rate(self) -> float:
        if self.total == 0:
            return 0.0
        return self.passed_count / self.total
