"""Create initial evalkit schema (suites, cases, runs, results, scores).

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-25 00:00:00.000000
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0001_initial_schema"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "suites",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("content_hash", sa.String(length=64), nullable=False),
        sa.Column("description", sa.Text(), nullable=False, server_default=""),
        sa.Column("definition", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("name", "content_hash", name="uq_suites_name_content_hash"),
    )
    op.create_index("ix_suites_name", "suites", ["name"])

    op.create_table(
        "cases",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column(
            "suite_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("suites.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("case_key", sa.Text(), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("prompt", sa.Text(), nullable=False),
        sa.Column("expected", sa.Text(), nullable=True),
        sa.Column("rubric", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("json_schema", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("tags", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("scorer_config", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.UniqueConstraint("suite_id", "case_key", name="uq_cases_suite_id_case_key"),
    )
    op.create_index("ix_cases_suite_id", "cases", ["suite_id"])

    op.create_table(
        "runs",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column(
            "suite_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("suites.id"),
            nullable=False,
        ),
        sa.Column("suite_name", sa.Text(), nullable=False),
        sa.Column("suite_content_hash", sa.String(length=64), nullable=False),
        sa.Column("model_name", sa.Text(), nullable=False),
        sa.Column("model_version", sa.Text(), nullable=True),
        sa.Column("adapter_params", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("repeat_count", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("git_commit", sa.String(length=40), nullable=True),
        sa.Column("status", sa.String(length=32), nullable=False, server_default="completed"),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index(
        "ix_runs_suite_name_started_at",
        "runs",
        ["suite_name", sa.text("started_at DESC")],
    )
    op.create_index("ix_runs_model_name", "runs", ["model_name"])
    op.create_index("ix_runs_started_at", "runs", [sa.text("started_at DESC")])

    op.create_table(
        "results",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column(
            "run_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("runs.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "case_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("cases.id"),
            nullable=False,
        ),
        sa.Column("case_key", sa.Text(), nullable=False),
        sa.Column("repeat_index", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("raw_prompt", sa.Text(), nullable=False),
        sa.Column("raw_output", sa.Text(), nullable=True),
        sa.Column("latency_ms", sa.Float(), nullable=True),
        sa.Column("prompt_tokens", sa.Integer(), nullable=True),
        sa.Column("completion_tokens", sa.Integer(), nullable=True),
        sa.Column("total_tokens", sa.Integer(), nullable=True),
        sa.Column("attempts", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint(
            "run_id",
            "case_id",
            "repeat_index",
            name="uq_results_run_case_repeat",
        ),
    )
    op.create_index("ix_results_run_id", "results", ["run_id"])

    op.create_table(
        "scores",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column(
            "result_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("results.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("scorer_name", sa.Text(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("passed", sa.Boolean(), nullable=False),
        sa.Column("score", sa.Float(), nullable=True),
        sa.Column("reason", sa.Text(), nullable=False, server_default=""),
        sa.Column("details", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("judge_model", sa.Text(), nullable=True),
        sa.Column("judge_prompt_version", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_scores_result_id", "scores", ["result_id"])
    op.create_index("ix_scores_scorer_name", "scores", ["scorer_name"])
    op.create_index("ix_scores_status", "scores", ["status"])


def downgrade() -> None:
    op.drop_index("ix_scores_status", table_name="scores")
    op.drop_index("ix_scores_scorer_name", table_name="scores")
    op.drop_index("ix_scores_result_id", table_name="scores")
    op.drop_table("scores")

    op.drop_index("ix_results_run_id", table_name="results")
    op.drop_table("results")

    op.drop_index("ix_runs_started_at", table_name="runs")
    op.drop_index("ix_runs_model_name", table_name="runs")
    op.drop_index("ix_runs_suite_name_started_at", table_name="runs")
    op.drop_table("runs")

    op.drop_index("ix_cases_suite_id", table_name="cases")
    op.drop_table("cases")

    op.drop_index("ix_suites_name", table_name="suites")
    op.drop_table("suites")
