"""Pydantic request and response models for the FastAPI /v1 service."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from evalkit.db.repository import RunSummary
from evalkit.models.results import AdapterParams, CaseResult, RunResult, RunStatus
from evalkit.models.suite import Suite


class ErrorDetail(BaseModel):
    """Structured error body returned on all HTTP error responses."""

    code: str
    message: str
    request_id: str


class ErrorResponse(BaseModel):
    """Consistent top-level JSON error envelope."""

    error: ErrorDetail


class HealthResponse(BaseModel):
    """Liveness check response."""

    status: str = "ok"
    version: str


class ReadyResponse(BaseModel):
    """Readiness check response."""

    status: str = "ready"


class CreateRunRequest(BaseModel):
    """Request body for POST /v1/runs."""

    model_config = ConfigDict(extra="forbid")

    suite: Suite | None = None
    suite_yaml: str | None = None
    suite_name: str | None = None
    model: str = Field(min_length=1)
    judge_model: str | None = None
    repeat: int = Field(default=1, ge=1, le=50)
    concurrency: int = Field(default=5, ge=1, le=64)
    max_retries: int = Field(default=3, ge=0, le=10)
    adapter_params: AdapterParams = Field(default_factory=AdapterParams)

    @model_validator(mode="after")
    def _exactly_one_suite_source(self) -> CreateRunRequest:
        provided = sum(
            item is not None for item in (self.suite, self.suite_yaml, self.suite_name)
        )
        if provided != 1:
            raise ValueError("provide exactly one of 'suite', 'suite_yaml', or 'suite_name'")
        return self


class CreateRunResponse(BaseModel):
    """202 Accepted response for POST /v1/runs."""

    run_id: UUID
    status: RunStatus
    suite_name: str
    model: str
    started_at: datetime


class RunDetailResponse(BaseModel):
    """Response body for GET /v1/runs/{id}."""

    run_id: UUID
    suite_name: str
    suite_content_hash: str
    model: str
    model_version: str | None
    adapter_params: dict[str, Any]
    repeat_count: int
    git_commit: str | None
    status: RunStatus
    status_reason: str | None
    started_at: datetime
    finished_at: datetime | None
    total: int
    passed_count: int
    failed_count: int
    pass_rate: float
    flaky_cases: list[str]

    @classmethod
    def from_run_result(cls, run: RunResult) -> RunDetailResponse:
        assert run.run_id is not None
        return cls(
            run_id=run.run_id,
            suite_name=run.suite_name,
            suite_content_hash=run.suite_content_hash,
            model=run.model,
            model_version=run.model_version,
            adapter_params=run.adapter_params,
            repeat_count=run.repeat_count,
            git_commit=run.git_commit,
            status=run.status,
            status_reason=run.status_reason,
            started_at=run.started_at,
            finished_at=run.finished_at,
            total=run.total,
            passed_count=run.passed_count,
            failed_count=run.failed_count,
            pass_rate=run.pass_rate,
            flaky_cases=run.flaky_cases,
        )


class PaginatedRunsResponse(BaseModel):
    """Paginated list of evaluation run summaries."""

    items: list[RunSummary]
    total: int
    limit: int
    offset: int
    next_cursor: str | None = None


class PaginatedResultsResponse(BaseModel):
    """Paginated list of per-case results for a run."""

    items: list[CaseResult]
    total: int
    limit: int
    offset: int
    next_cursor: str | None = None


class CancelRunResponse(BaseModel):
    """Response body for POST /v1/runs/{id}/cancel."""

    run_id: UUID
    status: RunStatus
