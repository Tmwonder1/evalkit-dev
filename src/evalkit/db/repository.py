"""Repository / data-access layer keeping persistence decoupled from SuiteRunner."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import cast
from uuid import UUID

from pydantic import BaseModel
from sqlalchemy import select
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


class RunSummary(BaseModel):
    """Lightweight summary row returned by RunRepository.list_runs."""

    run_id: UUID
    suite_name: str
    suite_content_hash: str
    model: str
    model_version: str | None
    repeat_count: int
    status: RunStatus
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
        started_at=record.started_at,
        finished_at=record.finished_at,
        results=[_to_case_result(item) for item in ordered_results],
    )


class RunRepository:
    """Persists and retrieves evaluation runs in PostgreSQL."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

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
                started_at=run_result.started_at,
                finished_at=run_result.finished_at,
            )
            session.add(run_record)
            session.flush()

            for case_result in run_result.results:
                case_record = cases_by_key[case_result.case_id]
                usage = case_result.usage
                result_record = ResultRecord(
                    run_id=run_record.id,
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
                    score_record = ScoreRecord(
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
                    session.add(score_record)

        return run_id

    def list_runs(
        self,
        *,
        limit: int = 20,
        suite_name: str | None = None,
    ) -> list[RunSummary]:
        """Return recent runs ordered newest first."""
        stmt = (
            select(RunRecord)
            .options(
                selectinload(RunRecord.results).selectinload(ResultRecord.scores),
                selectinload(RunRecord.results).selectinload(ResultRecord.case),
            )
            .order_by(RunRecord.started_at.desc())
            .limit(limit)
        )
        if suite_name is not None:
            stmt = stmt.where(RunRecord.suite_name == suite_name)

        with self._session_factory() as session:
            records = list(session.scalars(stmt).all())

        summaries: list[RunSummary] = []
        for record in records:
            run_result = _to_run_result(record)
            summaries.append(
                RunSummary(
                    run_id=record.id,
                    suite_name=record.suite_name,
                    suite_content_hash=record.suite_content_hash,
                    model=record.model_name,
                    model_version=record.model_version,
                    repeat_count=record.repeat_count,
                    status=cast(RunStatus, record.status),
                    total=run_result.total,
                    passed_count=run_result.passed_count,
                    failed_count=run_result.failed_count,
                    pass_rate=run_result.pass_rate,
                    flaky_count=len(run_result.flaky_cases),
                    started_at=record.started_at,
                    finished_at=record.finished_at,
                )
            )
        return summaries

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
