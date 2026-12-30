"""FastAPI v1 application factory and HTTP endpoints."""

import logging
import os
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Annotated, Any, Protocol
from uuid import UUID

import yaml
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from evalkit import __version__
from evalkit.adapters import create_adapter
from evalkit.api.cursors import ResultCursor, RunCursor
from evalkit.api.logging import configure_json_logging
from evalkit.api.rate_limit import TokenBucketLimiter
from evalkit.api.schemas import (
    CancelRunResponse,
    CreateRunRequest,
    CreateRunResponse,
    ErrorDetail,
    ErrorResponse,
    HealthResponse,
    PaginatedResultsResponse,
    PaginatedRunsResponse,
    ReadyResponse,
    RunDetailResponse,
)
from evalkit.api.worker import AdapterFactory, RunWorker, SandboxFactory
from evalkit.db import (
    ApiKeyInfo,
    ApiKeyRepository,
    RunRepository,
    RunSummary,
    create_db_engine,
    create_session_factory,
)
from evalkit.diff import DEFAULT_PASS_RATE_THRESHOLD, DEFAULT_SCORE_THRESHOLD, RunDiff, diff_runs
from evalkit.models.results import CaseResult, RunResult, RunStatus
from evalkit.models.suite import Suite
from evalkit.reports import render_html_report, render_markdown_report
from evalkit.runner import RetryPolicy, RunnerConfig
from evalkit.sandbox import DockerSandboxRunner

logger = logging.getLogger("evalkit.api")
_TERMINAL_STATUSES = frozenset({"succeeded", "completed", "failed", "partial_error", "cancelled"})


class RunStore(Protocol):
    """Repository protocol used by the API layer (implemented by RunRepository)."""

    def check_connection(self) -> bool: ...
    def mark_stale_runs_failed(self) -> int: ...

    def create_queued_run(
        self,
        suite: Suite,
        *,
        model: str,
        adapter_params: dict[str, Any],
        repeat_count: int,
        git_commit: str | None = None,
    ) -> RunResult: ...

    def update_run_status(
        self,
        run_id: UUID,
        status: RunStatus,
        *,
        reason: str | None = None,
        finished_at: datetime | None = None,
    ) -> bool: ...

    def complete_run(
        self,
        run_id: UUID,
        run_result: RunResult,
        *,
        final_status: RunStatus = "succeeded",
        status_reason: str | None = None,
    ) -> RunResult: ...

    def list_runs_paginated(
        self,
        *,
        limit: int = 20,
        offset: int = 0,
        suite_name: str | None = None,
        model: str | None = None,
        status: str | None = None,
        started_after: datetime | None = None,
        started_before: datetime | None = None,
        after: tuple[datetime, UUID] | None = None,
    ) -> tuple[list[RunSummary], int]: ...

    def list_positioned_results(
        self,
        run_id: UUID,
        *,
        limit: int = 50,
        offset: int = 0,
        after: tuple[int, int] | None = None,
    ) -> tuple[list[tuple[int, CaseResult]], int] | None: ...

    def get_latest_suite_by_name(self, name: str) -> Suite | None: ...
    def get_run(self, run_id: UUID) -> RunResult | None: ...

    def get_runs_pair(
        self,
        run_a_id: UUID,
        run_b_id: UUID,
    ) -> tuple[RunResult | None, RunResult | None]: ...


class ApiKeyStore(Protocol):
    """API key repository protocol (implemented by ApiKeyRepository)."""

    def verify_key(self, raw_key: str) -> ApiKeyInfo | None: ...


def _request_id(request: Request) -> str:
    return str(getattr(request.state, "request_id", ""))


def _error_json(request: Request, status_code: int, code: str, message: str) -> JSONResponse:
    rid = _request_id(request)
    body = ErrorResponse(error=ErrorDetail(code=code, message=message, request_id=rid))
    return JSONResponse(
        status_code=status_code,
        content=body.model_dump(),
        headers={"X-Request-ID": rid} if rid else None,
    )


def _resolve_suite_from_request(payload: CreateRunRequest, run_repo: RunStore) -> Suite:
    if payload.suite is not None:
        return payload.suite

    if payload.suite_yaml is not None:
        try:
            raw: Any = yaml.safe_load(payload.suite_yaml)
        except yaml.YAMLError as exc:
            raise HTTPException(status_code=422, detail=f"Invalid suite YAML: {exc}") from exc
        if not isinstance(raw, dict):
            raise HTTPException(
                status_code=422, detail="suite_yaml must define a YAML mapping at the root"
            )
        try:
            return Suite.model_validate(raw)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    assert payload.suite_name is not None
    stored = run_repo.get_latest_suite_by_name(payload.suite_name)
    if stored is None:
        raise HTTPException(
            status_code=404, detail=f"Suite '{payload.suite_name}' not found in database"
        )
    return stored


def create_app(
    *,
    run_repo: RunStore,
    api_key_repo: ApiKeyStore,
    adapter_factory: AdapterFactory = create_adapter,
    sandbox_factory: SandboxFactory = DockerSandboxRunner,
    rate_limiter: TokenBucketLimiter | None = None,
    on_shutdown: Callable[[], None] | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    configure_json_logging()
    limiter = rate_limiter if rate_limiter is not None else TokenBucketLimiter()
    worker = RunWorker(
        run_repo=run_repo,
        adapter_factory=adapter_factory,
        sandbox_factory=sandbox_factory,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        recovered = await run_in_threadpool(run_repo.mark_stale_runs_failed)
        if recovered:
            logger.warning("Marked stale runs failed on startup", extra={"status_code": recovered})
        try:
            yield
        finally:
            await worker.shutdown()
            if on_shutdown is not None:
                on_shutdown()

    app = FastAPI(
        title="evalkit API",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.worker = worker

    @app.middleware("http")
    async def request_context_middleware(
        request: Request,
        call_next: Callable[[Request], Any],
    ) -> Response:
        rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        request.state.request_id = rid
        started = time.perf_counter()
        response: Response = await call_next(request)
        duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
        response.headers["X-Request-ID"] = rid
        logger.info(
            "HTTP request",
            extra={
                "request_id": rid,
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": duration_ms,
            },
        )
        return response

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
        code_map = {
            400: "bad_request",
            401: "unauthorized",
            403: "forbidden",
            404: "not_found",
            409: "conflict",
            422: "validation_error",
            429: "rate_limited",
            503: "service_unavailable",
        }
        code = code_map.get(exc.status_code, "http_error")
        resp = _error_json(request, exc.status_code, code, str(exc.detail))
        if exc.headers:
            for key, value in exc.headers.items():
                resp.headers[key] = value
        return resp

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return _error_json(request, 422, "validation_error", str(exc.errors()))

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled exception", extra={"request_id": _request_id(request)})
        return _error_json(request, 500, "internal_error", "Internal server error")

    async def require_api_key(request: Request) -> ApiKeyInfo:
        auth_header = request.headers.get("Authorization", "")
        scheme, _, token = auth_header.partition(" ")
        if scheme.casefold() != "bearer" or not token.strip():
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing or invalid Authorization Bearer header",
                headers={"WWW-Authenticate": "Bearer"},
            )
        key_info = await run_in_threadpool(api_key_repo.verify_key, token.strip())
        if key_info is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or revoked API key",
                headers={"WWW-Authenticate": "Bearer"},
            )
        allowed, retry_after = limiter.allow(key_info.id)
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded for API key",
                headers={"Retry-After": f"{retry_after:.2f}"},
            )
        return key_info

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    async def health() -> HealthResponse:
        return HealthResponse(status="ok", version=__version__)

    @app.get("/ready", response_model=ReadyResponse, tags=["system"])
    async def ready() -> ReadyResponse:
        ok = await run_in_threadpool(run_repo.check_connection)
        if not ok:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Database is not reachable",
            )
        return ReadyResponse(status="ready")

    @app.post(
        "/v1/runs",
        response_model=CreateRunResponse,
        status_code=status.HTTP_202_ACCEPTED,
        tags=["runs"],
    )
    async def create_run(
        payload: CreateRunRequest,
        _key: Annotated[ApiKeyInfo, Depends(require_api_key)],
    ) -> CreateRunResponse:
        suite = await run_in_threadpool(_resolve_suite_from_request, payload, run_repo)
        queued = await run_in_threadpool(
            run_repo.create_queued_run,
            suite,
            model=payload.model,
            adapter_params=payload.adapter_params.to_non_null_dict(),
            repeat_count=payload.repeat,
        )
        assert queued.run_id is not None
        runner_config = RunnerConfig(
            concurrency=payload.concurrency,
            repeat=payload.repeat,
            retry_policy=RetryPolicy(max_attempts=payload.max_retries + 1),
        )
        worker.submit(
            run_id=queued.run_id,
            suite=suite,
            model_spec=payload.model,
            runner_config=runner_config,
            adapter_params=payload.adapter_params,
            judge_model=payload.judge_model,
        )
        return CreateRunResponse(
            run_id=queued.run_id,
            status=queued.status,
            suite_name=queued.suite_name,
            model=queued.model,
            started_at=queued.started_at,
        )

    @app.get("/v1/runs", response_model=PaginatedRunsResponse, tags=["runs"])
    async def list_runs(
        _key: Annotated[ApiKeyInfo, Depends(require_api_key)],
        limit: Annotated[int, Query(ge=1, le=200)] = 20,
        offset: Annotated[int, Query(ge=0)] = 0,
        cursor: Annotated[str | None, Query(max_length=256)] = None,
        suite: str | None = None,
        model: str | None = None,
        run_status: Annotated[str | None, Query(alias="status")] = None,
        started_after: datetime | None = None,
        started_before: datetime | None = None,
    ) -> PaginatedRunsResponse:
        boundary = RunCursor.decode(cursor, offset) if cursor is not None else None
        items, total = await run_in_threadpool(
            run_repo.list_runs_paginated,
            after=(boundary.started_at, boundary.run_id) if boundary else None,
            limit=limit + 1,
            offset=offset,
            suite_name=suite,
            model=model,
            status=run_status,
            started_after=started_after,
            started_before=started_before,
        )
        next_cursor = None
        if len(items) > limit:
            last = items[limit - 1]
            next_cursor = RunCursor(started_at=last.started_at, run_id=last.run_id).encode()
        return PaginatedRunsResponse(
            items=items[:limit], total=total, limit=limit, offset=offset, next_cursor=next_cursor
        )

    @app.get("/v1/runs/{run_id}", response_model=RunDetailResponse, tags=["runs"])
    async def get_run(
        run_id: UUID,
        _key: Annotated[ApiKeyInfo, Depends(require_api_key)],
    ) -> RunDetailResponse:
        run_result = await run_in_threadpool(run_repo.get_run, run_id)
        if run_result is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
        return RunDetailResponse.from_run_result(run_result)

    @app.get("/v1/runs/{run_id}/results", response_model=PaginatedResultsResponse, tags=["runs"])
    async def get_run_results(
        run_id: UUID,
        _key: Annotated[ApiKeyInfo, Depends(require_api_key)],
        limit: Annotated[int, Query(ge=1, le=500)] = 50,
        offset: Annotated[int, Query(ge=0)] = 0,
        cursor: Annotated[str | None, Query(max_length=256)] = None,
    ) -> PaginatedResultsResponse:
        boundary = ResultCursor.decode(cursor, offset) if cursor is not None else None
        if boundary and boundary.run_id != run_id:
            raise HTTPException(422, "Cursor belongs to a different run")
        result = await run_in_threadpool(
            run_repo.list_positioned_results,
            run_id,
            after=(boundary.position, boundary.repeat_index) if boundary else None,
            limit=limit + 1,
            offset=offset,
        )
        if result is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
        rows, total = result
        next_cursor = None
        if len(rows) > limit:
            position, last = rows[limit - 1]
            next_cursor = ResultCursor(
                run_id=run_id, position=position, repeat_index=last.repeat_index
            ).encode()
        return PaginatedResultsResponse(
            items=[item for _, item in rows[:limit]],
            total=total,
            limit=limit,
            offset=offset,
            next_cursor=next_cursor,
        )

    @app.post("/v1/runs/{run_id}/cancel", response_model=CancelRunResponse, tags=["runs"])
    async def cancel_run(
        run_id: UUID,
        _key: Annotated[ApiKeyInfo, Depends(require_api_key)],
    ) -> CancelRunResponse:
        run_result = await run_in_threadpool(run_repo.get_run, run_id)
        if run_result is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
        if run_result.status in _TERMINAL_STATUSES:
            raise HTTPException(
                status_code=409,
                detail=f"Run '{run_id}' is already in terminal state '{run_result.status}'",
            )
        worker.cancel(run_id)
        await run_in_threadpool(
            run_repo.update_run_status,
            run_id,
            "cancelled",
            reason="Cancelled by request",
            finished_at=datetime.now(UTC),
        )
        return CancelRunResponse(run_id=run_id, status="cancelled")

    @app.get("/v1/diff", response_model=RunDiff, tags=["diff"])
    async def get_diff(
        base: UUID,
        head: UUID,
        _key: Annotated[ApiKeyInfo, Depends(require_api_key)],
        score_threshold: Annotated[float, Query(ge=0.0, le=1.0)] = DEFAULT_SCORE_THRESHOLD,
        pass_rate_threshold: Annotated[
            float, Query(ge=0.0, le=1.0)
        ] = DEFAULT_PASS_RATE_THRESHOLD,
    ) -> RunDiff:
        base_run, head_run = await run_in_threadpool(run_repo.get_runs_pair, base, head)
        if base_run is None:
            raise HTTPException(status_code=404, detail=f"Base run '{base}' not found")
        if head_run is None:
            raise HTTPException(status_code=404, detail=f"Head run '{head}' not found")
        return diff_runs(
            base_run,
            head_run,
            score_threshold=score_threshold,
            pass_rate_threshold=pass_rate_threshold,
        )

    @app.get("/v1/runs/{run_id}/report", tags=["reports"])
    async def get_report(
        run_id: UUID,
        _key: Annotated[ApiKeyInfo, Depends(require_api_key)],
        output_format: Annotated[str, Query(alias="format")] = "html",
        base: UUID | None = None,
    ) -> Response:
        if output_format not in {"html", "md"}:
            raise HTTPException(
                status_code=422, detail=f"Invalid format '{output_format}'. Expected 'html' or 'md'"
            )
        if base is not None:
            base_run, target_run = await run_in_threadpool(run_repo.get_runs_pair, base, run_id)
            if base_run is None:
                raise HTTPException(status_code=404, detail=f"Base run '{base}' not found")
        else:
            base_run = None
            target_run = await run_in_threadpool(run_repo.get_run, run_id)
        if target_run is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")

        run_diff = diff_runs(base_run, target_run) if base_run is not None else None
        if output_format == "html":
            return HTMLResponse(content=render_html_report(target_run, diff=run_diff))
        return PlainTextResponse(
            content=render_markdown_report(target_run, diff=run_diff),
            media_type="text/markdown; charset=utf-8",
        )

    return app


def create_app_from_env() -> FastAPI:
    """ASGI factory reading DATABASE_URL from the environment."""
    database_url = os.environ.get("DATABASE_URL", "").strip()
    if not database_url:
        raise RuntimeError("DATABASE_URL environment variable is required to start the API")
    engine = create_db_engine(database_url)
    session_factory = create_session_factory(engine)
    rate = float(os.environ.get("EVALKIT_RATE_LIMIT_PER_SEC", "5.0"))
    burst = float(os.environ.get("EVALKIT_RATE_LIMIT_BURST", "20.0"))
    return create_app(
        run_repo=RunRepository(session_factory),
        api_key_repo=ApiKeyRepository(session_factory),
        rate_limiter=TokenBucketLimiter(rate_per_sec=rate, burst=burst),
        on_shutdown=engine.dispose,
    )
