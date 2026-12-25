"""Pydantic models for model responses, scores, and evaluation run results."""

from __future__ import annotations

from datetime import datetime
from statistics import pvariance
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

ScoreStatus = Literal[
    "pass",
    "fail",
    "scoring_error",
    "no_code_found",
    "timeout",
    "oom",
    "sandbox_error",
]
RunStatus = Literal[
    "queued",
    "running",
    "succeeded",
    "completed",
    "failed",
    "partial_error",
    "cancelled",
]


class AdapterParams(BaseModel):
    """Generation parameters passed to a model adapter."""

    model_config = ConfigDict(extra="forbid")

    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1)
    seed: int | None = None

    def to_non_null_dict(self) -> dict[str, Any]:
        """Return a dict containing only explicitly configured parameters."""
        return self.model_dump(exclude_none=True)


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
    model_version: str | None = None
    usage: TokenUsage | None = None
    raw: dict[str, Any] = Field(default_factory=dict)


class ScoreResult(BaseModel):
    """Structured outcome produced by a scorer for a single test case."""

    passed: bool
    score: float | None = Field(default=None, ge=0.0, le=1.0)
    scorer: str
    status: ScoreStatus = "fail"
    reason: str = ""
    details: dict[str, Any] = Field(default_factory=dict)
    judge_model: str | None = None
    judge_prompt_version: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _infer_status(cls, value: Any) -> Any:
        if isinstance(value, dict) and "status" not in value:
            updated = dict(value)
            updated["status"] = "pass" if updated.get("passed") else "fail"
            return updated
        return value


class CaseResult(BaseModel):
    """Execution and scoring record for a single test case attempt."""

    case_id: str
    prompt: str
    expected: str | None
    output: str | None
    score_result: ScoreResult | None
    tags: list[str] = Field(default_factory=list)
    repeat_index: int = 0
    latency_ms: float | None = None
    usage: TokenUsage | None = None
    attempts: int = 1
    error: str | None = None

    @property
    def passed(self) -> bool:
        """Return True only when execution succeeded and the scorer passed."""
        return self.error is None and self.score_result is not None and self.score_result.passed

    @property
    def is_scoring_error(self) -> bool:
        """Return True when the scorer recorded an infrastructure/scoring error."""
        return self.score_result is not None and self.score_result.status in {
            "scoring_error",
            "sandbox_error",
        }


class CaseSummary(BaseModel):
    """Aggregated statistics for a single case across 1 or more repeats."""

    case_id: str
    repeats: int
    passed_count: int
    failed_count: int
    error_count: int
    scoring_error_count: int
    pass_rate: float
    mean_score: float | None
    score_variance: float | None
    is_flaky: bool


class RunResult(BaseModel):
    """Aggregated outcome of running a suite against a model."""

    run_id: UUID | None = None
    suite_name: str
    suite_content_hash: str = ""
    model: str
    model_version: str | None = None
    adapter_params: dict[str, Any] = Field(default_factory=dict)
    repeat_count: int = 1
    git_commit: str | None = None
    status: RunStatus = "completed"
    status_reason: str | None = None
    started_at: datetime
    finished_at: datetime | None = None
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

    def case_summaries(self) -> list[CaseSummary]:
        """Aggregate per-case pass rate, score mean/variance, and flakiness."""
        grouped: dict[str, list[CaseResult]] = {}
        for result in self.results:
            grouped.setdefault(result.case_id, []).append(result)

        summaries: list[CaseSummary] = []
        for case_id, items in grouped.items():
            repeats = len(items)
            passed_count = sum(1 for item in items if item.passed)
            error_count = sum(1 for item in items if item.error is not None)
            scoring_error_count = sum(1 for item in items if item.is_scoring_error)
            failed_count = repeats - passed_count
            pass_rate = passed_count / repeats if repeats > 0 else 0.0

            numeric_scores = [
                item.score_result.score
                for item in items
                if item.score_result is not None and item.score_result.score is not None
            ]
            mean_score = (
                sum(numeric_scores) / len(numeric_scores) if numeric_scores else None
            )
            score_variance = (
                pvariance(numeric_scores)
                if len(numeric_scores) >= 2
                else (0.0 if len(numeric_scores) == 1 else None)
            )
            is_flaky = repeats > 1 and 0.0 < pass_rate < 1.0

            summaries.append(
                CaseSummary(
                    case_id=case_id,
                    repeats=repeats,
                    passed_count=passed_count,
                    failed_count=failed_count,
                    error_count=error_count,
                    scoring_error_count=scoring_error_count,
                    pass_rate=pass_rate,
                    mean_score=mean_score,
                    score_variance=score_variance,
                    is_flaky=is_flaky,
                )
            )
        return summaries

    @property
    def flaky_cases(self) -> list[str]:
        """Case IDs whose pass rate across repeats is strictly between 0 and 1."""
        return [summary.case_id for summary in self.case_summaries() if summary.is_flaky]
