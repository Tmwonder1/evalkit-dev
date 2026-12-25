"""Add api_keys table and run lifecycle columns (status_reason, nullable finished_at).

Revision ID: 0003_api_keys_and_run_lifecycle
Revises: 0002_code_test_and_diff_index
Create Date: 2026-12-25 04:45:00.000000
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0003_api_keys_and_run_lifecycle"
down_revision: str | None = "0002_code_test_and_diff_index"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "api_keys",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("key_prefix", sa.String(length=16), nullable=False),
        sa.Column("key_hash", sa.String(length=64), nullable=False, unique=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_used_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_api_keys_revoked_at", "api_keys", ["revoked_at"])

    op.alter_column(
        "runs",
        "finished_at",
        existing_type=sa.DateTime(timezone=True),
        nullable=True,
    )
    op.add_column("runs", sa.Column("status_reason", sa.Text(), nullable=True))
    op.create_index("ix_runs_status", "runs", ["status"])


def downgrade() -> None:
    op.drop_index("ix_runs_status", table_name="runs")
    op.drop_column("runs", "status_reason")
    op.execute(sa.text("UPDATE runs SET finished_at = started_at WHERE finished_at IS NULL"))
    op.alter_column(
        "runs",
        "finished_at",
        existing_type=sa.DateTime(timezone=True),
        nullable=False,
    )
    op.drop_index("ix_api_keys_revoked_at", table_name="api_keys")
    op.drop_table("api_keys")
