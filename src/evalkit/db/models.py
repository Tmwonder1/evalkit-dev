"""SQLAlchemy 2.x ORM models for suites, cases, runs, results, and scores."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    desc,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import UUID as PGUUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _utcnow() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    """Base class for all evalkit SQLAlchemy ORM models."""


class SuiteRecord(Base):
    """Immutable versioned snapshot of an evaluation suite definition."""

    __tablename__ = "suites"
    __table_args__ = (
        UniqueConstraint("name", "content_hash", name="uq_suites_name_content_hash"),
        Index("ix_suites_name", "name"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        PGUUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    name: Mapped[str] = mapped_column(Text, nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    definition: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )

    cases: Mapped[list[CaseRecord]] = relationship(
        back_populates="suite",
        cascade="all, delete-orphan",
        order_by="CaseRecord.position",
    )
    runs: Mapped[list[RunRecord]] = relationship(back_populates="suite")


class CaseRecord(Base):
    """A test case belonging to a specific immutable suite snapshot."""

    __tablename__ = "cases"
    __table_args__ = (
        UniqueConstraint("suite_id", "case_key", name="uq_cases_suite_id_case_key"),
        Index("ix_cases_suite_id", "suite_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        PGUUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    suite_id: Mapped[uuid.UUID] = mapped_column(
        PGUUID(as_uuid=True), ForeignKey("suites.id", ondelete="CASCADE"), nullable=False
    )
    case_key: Mapped[str] = mapped_column(Text, nullable=False)
    position: Mapped[int] = mapped_column(Integer, nullable=False)
    prompt: Mapped[str] = mapped_column(Text, nullable=False)
    expected: Mapped[str | None] = mapped_column(Text, nullable=True)
    rubric: Mapped[list[dict[str, Any]] | str | None] = mapped_column(JSONB, nullable=True)
    json_schema: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    code_test: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    tags: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    scorer_config: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)

    suite: Mapped[SuiteRecord] = relationship(back_populates="cases")


class RunRecord(Base):
    """A single evaluation run of a suite against a model and configuration."""

    __tablename__ = "runs"
    __table_args__ = (
        Index("ix_runs_suite_name_started_at", "suite_name", desc("started_at")),
        Index("ix_runs_model_name", "model_name"),
        Index("ix_runs_started_at", desc("started_at")),
        Index("ix_runs_status", "status"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        PGUUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    suite_id: Mapped[uuid.UUID] = mapped_column(
        PGUUID(as_uuid=True), ForeignKey("suites.id"), nullable=False
    )
    suite_name: Mapped[str] = mapped_column(Text, nullable=False)
    suite_content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    model_name: Mapped[str] = mapped_column(Text, nullable=False)
    model_version: Mapped[str | None] = mapped_column(Text, nullable=True)
    adapter_params: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    repeat_count: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    git_commit: Mapped[str | None] = mapped_column(String(40), nullable=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="completed")
    status_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    suite: Mapped[SuiteRecord] = relationship(back_populates="runs")
    results: Mapped[list[ResultRecord]] = relationship(
        back_populates="run",
        cascade="all, delete-orphan",
    )


class ResultRecord(Base):
    """Raw prompt/output execution record for one (run, case, repeat_index)."""

    __tablename__ = "results"
    __table_args__ = (
        UniqueConstraint(
            "run_id",
            "case_id",
            "repeat_index",
            name="uq_results_run_case_repeat",
        ),
        Index("ix_results_run_id", "run_id"),
        Index("ix_results_run_id_case_key", "run_id", "case_key"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        PGUUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    run_id: Mapped[uuid.UUID] = mapped_column(
        PGUUID(as_uuid=True), ForeignKey("runs.id", ondelete="CASCADE"), nullable=False
    )
    case_id: Mapped[uuid.UUID] = mapped_column(
        PGUUID(as_uuid=True), ForeignKey("cases.id"), nullable=False
    )
    case_key: Mapped[str] = mapped_column(Text, nullable=False)
    repeat_index: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    raw_prompt: Mapped[str] = mapped_column(Text, nullable=False)
    raw_output: Mapped[str | None] = mapped_column(Text, nullable=True)
    latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    prompt_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    completion_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    total_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )

    run: Mapped[RunRecord] = relationship(back_populates="results")
    case: Mapped[CaseRecord] = relationship()
    scores: Mapped[list[ScoreRecord]] = relationship(
        back_populates="result",
        cascade="all, delete-orphan",
    )


class ScoreRecord(Base):
    """Structured score produced for a single ResultRecord."""

    __tablename__ = "scores"
    __table_args__ = (
        Index("ix_scores_result_id", "result_id"),
        Index("ix_scores_scorer_name", "scorer_name"),
        Index("ix_scores_status", "status"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        PGUUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    result_id: Mapped[uuid.UUID] = mapped_column(
        PGUUID(as_uuid=True), ForeignKey("results.id", ondelete="CASCADE"), nullable=False
    )
    scorer_name: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    passed: Mapped[bool] = mapped_column(Boolean, nullable=False)
    score: Mapped[float | None] = mapped_column(Float, nullable=True)
    reason: Mapped[str] = mapped_column(Text, nullable=False, default="")
    details: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    judge_model: Mapped[str | None] = mapped_column(Text, nullable=True)
    judge_prompt_version: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )

    result: Mapped[ResultRecord] = relationship(back_populates="scores")


class ApiKeyRecord(Base):
    """Hashed API key for authenticating HTTP service requests."""

    __tablename__ = "api_keys"
    __table_args__ = (Index("ix_api_keys_revoked_at", "revoked_at"),)

    id: Mapped[uuid.UUID] = mapped_column(
        PGUUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    name: Mapped[str] = mapped_column(Text, nullable=False)
    key_prefix: Mapped[str] = mapped_column(String(16), nullable=False)
    key_hash: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
