"""Repository / data-access layer keeping persistence decoupled from SuiteRunner."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any, cast
from uuid import UUID

from pydantic import BaseModel
from sqlalchemy import func, select, text, tuple_, update
from sqlalchemy.orm import Session, selectinload, sessionmaker

from evalkit.db.models import CaseRecord, ResultRecord, RunRecord, ScoreRecord, SuiteRecord
from evalkit.models.results import (
    CaseResult,
    RunResult,
    RunStatus,
    ScoreResult,
    ScoreStatus,
    TokenUsage,
)
from evalkit.models.suite import Suite

STALE_RUN_REASON = "Marked failed on startup: worker process exited before completion"


class RunSummary(BaseModel):
    """Lightweight summary row returned by RunRepository.list_runs."""

    run_id: UUID
    suite_name: str
    suite_content_hash: str
    model: str
    model_version: str | None
    repeat_count: int
    status: RunStatus
    status_reason: str | None = None
    total: int
    passed_count: int
    failed_count: int
    pass_rate: float
    flaky_count: int
    started_at: datetime
    finished_at: datetime | None


def _build_token_usage(record: ResultRecord) -> TokenUsage | None:
    if (
        record.prompt_tokens is None
        and record.completion_tokens is None
        and record.total_tokens is None
    ):
        return None
    return TokenUsage(
        prompt_tokens=record.prompt_tokens,
        completion_tokens=record.completion_tokens,
        total_tokens=record.total_tokens,
    )


def _to_score_result(record: ScoreRecord) -> ScoreResult:
    status = cast(ScoreStatus, record.status)
    return ScoreResult(
        passed=record.passed,
        score=record.score,
        scorer=record.scorer_name,
        status=status,
        reason=record.reason,
        details=dict(record.details),
        judge_model=record.judge_model,
        judge_prompt_version=record.judge_prompt_version,
    )


def _to_case_result(record: ResultRecord) -> CaseResult:
    score_result = _to_score_result(record.scores[0]) if record.scores else None
    return CaseResult(
        case_id=record.case_key,
        prompt=record.raw_prompt,
        expected=record.case.expected,
        output=record.raw_output,
        score_result=score_result,
        tags=list(record.case.tags),
        repeat_index=record.repeat_index,
        latency_ms=record.latency_ms,
        usage=_build_token_usage(record),
        attempts=record.attempts,
        error=record.error,
    )


def _to_run_result(record: RunRecord) -> RunResult:
    ordered_results = sorted(
        record.results,
        key=lambda item: (item.case.position, item.repeat_index),
    )
    return RunResult(
        run_id=record.id,
        suite_name=record.suite_name,
        suite_content_hash=record.suite_content_hash,
        model=record.model_name,
        model_version=record.model_version,
        adapter_params=dict(record.adapter_params),
        repeat_count=record.repeat_count,
        git_commit=record.git_commit,
        status=cast(RunStatus, record.status),
        status_reason=record.status_reason,
        started_at=record.started_at,
        finished_at=record.finished_at,
        results=[_to_case_result(item) for item in ordered_results],
    )


def _to_run_summary(record: RunRecord) -> RunSummary:
    run_result = _to_run_result(record)
    return RunSummary(
        run_id=record.id,
        suite_name=record.suite_name,
        suite_content_hash=record.suite_content_hash,
        model=record.model_name,
        model_version=record.model_version,
        repeat_count=record.repeat_count,
        status=cast(RunStatus, record.status),
        status_reason=record.status_reason,
        total=run_result.total,
        passed_count=run_result.passed_count,
        failed_count=run_result.failed_count,
        pass_rate=run_result.pass_rate,
        flaky_count=len(run_result.flaky_cases),
        started_at=record.started_at,
        finished_at=record.finished_at,
    )


def _persist_case_results(
    session: Session,
    run_id: UUID,
    cases_by_key: dict[str, CaseRecord],
    results: list[CaseResult],
) -> None:
    for case_result in results:
        case_record = cases_by_key[case_result.case_id]
        usage = case_result.usage
        result_record = ResultRecord(
            run_id=run_id,
            case_id=case_record.id,
            case_key=case_result.case_id,
            repeat_index=case_result.repeat_index,
            raw_prompt=case_result.prompt,
            raw_output=case_result.output,
            latency_ms=case_result.latency_ms,
            prompt_tokens=usage.prompt_tokens if usage is not None else None,
            completion_tokens=usage.completion_tokens if usage is not None else None,
            total_tokens=usage.total_tokens if usage is not None else None,
            attempts=case_result.attempts,
            error=case_result.error,
        )
        session.add(result_record)
        session.flush()

        if case_result.score_result is not None:
            sr = case_result.score_result
            session.add(
                ScoreRecord(
                    result_id=result_record.id,
                    scorer_name=sr.scorer,
                    status=sr.status,
                    passed=sr.passed,
                    score=sr.score,
                    reason=sr.reason,
                    details=dict(sr.details),
                    judge_model=sr.judge_model,
                    judge_prompt_version=sr.judge_prompt_version,
                )
            )


class RunRepository:
    """Persists and retrieves evaluation runs in PostgreSQL."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    def check_connection(self) -> bool:
        """Return True if PostgreSQL answers a lightweight ping query."""
        try:
            with self._session_factory() as session:
                session.execute(text("SELECT 1"))
            return True
        except Exception:
            return False

    def save_run(self, suite: Suite, run_result: RunResult) -> UUID:
        """Persist a suite snapshot (deduplicated by content hash) and its run results."""
        content_hash = run_result.suite_content_hash or suite.content_hash()
        run_id = run_result.run_id or uuid.uuid4()

        with self._session_factory() as session, session.begin():
            suite_record = self._get_or_create_suite(session, suite, content_hash)
            cases_by_key = {case.case_key: case for case in suite_record.cases}

            run_record = RunRecord(
                id=run_id,
                suite_id=suite_record.id,
                suite_name=suite.name,
                suite_content_hash=content_hash,
                model_name=run_result.model,
                model_version=run_result.model_version,
                adapter_params=dict(run_result.adapter_params),
                repeat_count=run_result.repeat_count,
                git_commit=run_result.git_commit,
                status=run_result.status,
                status_reason=run_result.status_reason,
                started_at=run_result.started_at,
                finished_at=run_result.finished_at,
            )
            session.add(run_record)
            session.flush()
            _persist_case_results(session, run_record.id, cases_by_key, run_result.results)

        return run_id

    def create_queued_run(
        self,
        suite: Suite,
        *,
        model: str,
        adapter_params: dict[str, Any],
        repeat_count: int,
        git_commit: str | None = None,
    ) -> RunResult:
        """Create a queued RunRecord before asynchronous background execution begins."""
        content_hash = suite.content_hash()
        run_id = uuid.uuid4()
        started_at = datetime.now(UTC)

        with self._session_factory() as session, session.begin():
            suite_record = self._get_or_create_suite(session, suite, content_hash)
            run_record = RunRecord(
                id=run_id,
                suite_id=suite_record.id,
                suite_name=suite.name,
                suite_content_hash=content_hash,
                model_name=model,
                model_version=None,
                adapter_params=dict(adapter_params),
                repeat_count=repeat_count,
                git_commit=git_commit,
                status="queued",
                status_reason=None,
                started_at=started_at,
                finished_at=None,
            )
            session.add(run_record)

        return RunResult(
            run_id=run_id,
            suite_name=suite.name,
            suite_content_hash=content_hash,
            model=model,
            adapter_params=dict(adapter_params),
            repeat_count=repeat_count,
            git_commit=git_commit,
            status="queued",
            started_at=started_at,
            finished_at=None,
            results=[],
        )

    def update_run_status(
        self,
        run_id: UUID,
        status: RunStatus,
        *,
        reason: str | None = None,
        finished_at: datetime | None = None,
    ) -> bool:
        """Update lifecycle status for an existing run; returns False if missing."""
        values: dict[str, Any] = {"status": status, "status_reason": reason}
        if finished_at is not None:
            values["finished_at"] = finished_at

        with self._session_factory() as session, session.begin():
            result = session.execute(
                update(RunRecord).where(RunRecord.id == run_id).values(**values)
            )
            return bool(result.rowcount)  # type: ignore[attr-defined]

    def complete_run(
        self,
        run_id: UUID,
        run_result: RunResult,
        *,
        final_status: RunStatus = "succeeded",
        status_reason: str | None = None,
    ) -> RunResult:
        """Persist results/scores for a previously queued run and mark its final status."""
        finished_at = run_result.finished_at or datetime.now(UTC)

        with self._session_factory() as session, session.begin():
            stmt = (
                select(RunRecord)
                .where(RunRecord.id == run_id)
                .options(selectinload(RunRecord.suite).selectinload(SuiteRecord.cases))
            )
            record = session.scalar(stmt)
            if record is None:
                raise LookupError(f"Run '{run_id}' not found")

            cases_by_key = {case.case_key: case for case in record.suite.cases}
            _persist_case_results(session, record.id, cases_by_key, run_result.results)
            record.model_version = run_result.model_version
            record.git_commit = run_result.git_commit
            record.status = final_status
            record.status_reason = status_reason
            record.finished_at = finished_at

        return run_result.model_copy(
            update={
                "run_id": run_id,
                "status": final_status,
                "status_reason": status_reason,
                "finished_at": finished_at,
            }
        )

    def mark_stale_runs_failed(self, reason: str = STALE_RUN_REASON) -> int:
        """Mark runs left in 'running' or 'queued' by a crashed process as 'failed'."""
        now = datetime.now(UTC)
        with self._session_factory() as session, session.begin():
            result = session.execute(
                update(RunRecord)
                .where(RunRecord.status.in_(["running", "queued"]))
                .values(status="failed", status_reason=reason, finished_at=now)
            )
            return int(result.rowcount or 0)  # type: ignore[attr-defined]

    def list_runs(
        self,
        *,
        limit: int = 20,
        suite_name: str | None = None,
    ) -> list[RunSummary]:
        """Return recent runs ordered newest first."""
        items, _ = self.list_runs_paginated(limit=limit, offset=0, suite_name=suite_name)
        return items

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
    ) -> tuple[list[RunSummary], int]:
        """Return filtered, paginated run summaries and total matching count."""
        filters: list[Any] = []
        if suite_name is not None:
            filters.append(RunRecord.suite_name == suite_name)
        if model is not None:
            filters.append(RunRecord.model_name == model)
        if status is not None:
            filters.append(RunRecord.status == status)
        if started_after is not None:
            filters.append(RunRecord.started_at >= started_after)
        if started_before is not None:
            filters.append(RunRecord.started_at <= started_before)

        count_stmt = select(func.count()).select_from(RunRecord).where(*filters)
        if after is not None:
            filters.append(tuple_(RunRecord.started_at, RunRecord.id) < after)
        data_stmt = (
            select(RunRecord)
            .where(*filters)
            .options(
                selectinload(RunRecord.results).selectinload(ResultRecord.scores),
                selectinload(RunRecord.results).selectinload(ResultRecord.case),
            )
            .order_by(RunRecord.started_at.desc(), RunRecord.id.desc())
            .offset(offset or None)
            .limit(limit)
        )

        with self._session_factory() as session:
            total = int(session.scalar(count_stmt) or 0)
            records = list(session.scalars(data_stmt).all())

        return [_to_run_summary(record) for record in records], total

    def list_run_results_paginated(
        self,
        run_id: UUID,
        *,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[CaseResult], int] | None:
        """Return the original offset-based result page without case positions."""
        page = self.list_positioned_results(run_id, limit=limit, offset=offset)
        if page is None:
            return None
        rows, total = page
        return [result for _, result in rows], total

    def list_positioned_results(
        self,
        run_id: UUID,
        *,
        limit: int = 50,
        offset: int = 0,
        after: tuple[int, int] | None = None,
    ) -> tuple[list[tuple[int, CaseResult]], int] | None:
        """Keep the actual suite positions for paging, even if some cases have no results."""
        with self._session_factory() as session:
            exists = session.scalar(select(RunRecord.id).where(RunRecord.id == run_id))
            if exists is None:
                return None

            total = int(
                session.scalar(
                    select(func.count())
                    .select_from(ResultRecord)
                    .where(ResultRecord.run_id == run_id)
                )
                or 0
            )
            stmt = (
                select(ResultRecord)
                .join(CaseRecord, ResultRecord.case_id == CaseRecord.id)
                .where(ResultRecord.run_id == run_id)
                .options(
                    selectinload(ResultRecord.scores),
                    selectinload(ResultRecord.case),
                )
                .order_by(CaseRecord.position, ResultRecord.repeat_index)
                .offset(offset or None)
                .limit(limit)
            )
            if after is not None:
                stmt = stmt.where(tuple_(CaseRecord.position, ResultRecord.repeat_index) > after)
            records = list(session.scalars(stmt).all())

        return [(record.case.position, _to_case_result(record)) for record in records], total

    def get_latest_suite_by_name(self, name: str) -> Suite | None:
        """Load the most recently stored suite snapshot matching ``name``."""
        stmt = (
            select(SuiteRecord)
            .where(SuiteRecord.name == name)
            .order_by(SuiteRecord.created_at.desc())
            .limit(1)
        )
        with self._session_factory() as session:
            record = session.scalar(stmt)
        if record is None:
            return None
        return Suite.model_validate(record.definition)

    def get_run(self, run_id: UUID) -> RunResult | None:
        """Load a full RunResult by ID, or return None if not found."""
        stmt = (
            select(RunRecord)
            .where(RunRecord.id == run_id)
            .options(
                selectinload(RunRecord.results).selectinload(ResultRecord.scores),
                selectinload(RunRecord.results).selectinload(ResultRecord.case),
            )
        )
        with self._session_factory() as session:
            record = session.scalar(stmt)
        if record is None:
            return None
        return _to_run_result(record)

    def get_runs_pair(
        self,
        run_a_id: UUID,
        run_b_id: UUID,
    ) -> tuple[RunResult | None, RunResult | None]:
        """Fetch two runs in a single query for efficient diffing."""
        stmt = (
            select(RunRecord)
            .where(RunRecord.id.in_([run_a_id, run_b_id]))
            .options(
                selectinload(RunRecord.results).selectinload(ResultRecord.scores),
                selectinload(RunRecord.results).selectinload(ResultRecord.case),
            )
        )
        with self._session_factory() as session:
            records = list(session.scalars(stmt).all())
        by_id = {record.id: _to_run_result(record) for record in records}
        return by_id.get(run_a_id), by_id.get(run_b_id)

    @staticmethod
    def _get_or_create_suite(
        session: Session,
        suite: Suite,
        content_hash: str,
    ) -> SuiteRecord:
        stmt = (
            select(SuiteRecord)
            .where(SuiteRecord.name == suite.name, SuiteRecord.content_hash == content_hash)
            .options(selectinload(SuiteRecord.cases))
        )
        existing = session.scalar(stmt)
        if existing is not None:
            return existing

        suite_record = SuiteRecord(
            name=suite.name,
            content_hash=content_hash,
            description=suite.description,
            definition=suite.model_dump(mode="json"),
        )
        for position, case in enumerate(suite.cases):
            rubric_payload: list[dict[str, object]] | str | None
            if isinstance(case.rubric, list):
                rubric_payload = [criterion.model_dump(mode="json") for criterion in case.rubric]
            else:
                rubric_payload = case.rubric

            suite_record.cases.append(
                CaseRecord(
                    case_key=case.id,
                    position=position,
                    prompt=case.prompt,
                    expected=case.expected,
                    rubric=rubric_payload,
                    json_schema=case.json_schema,
                    code_test=(
                        case.code_test.model_dump(mode="json")
                        if case.code_test is not None
                        else None
                    ),
                    tags=list(case.tags),
                    scorer_config=suite.resolve_scorer(case).model_dump(mode="json"),
                )
            )
        session.add(suite_record)
        session.flush()
        return suite_record
