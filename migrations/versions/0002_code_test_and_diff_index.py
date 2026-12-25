"""Add cases.code_test JSONB column and results (run_id, case_key) index.

Revision ID: 0002_code_test_and_diff_index
Revises: 0001_initial_schema
Create Date: 2026-12-25 04:30:00.000000
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0002_code_test_and_diff_index"
down_revision: str | None = "0001_initial_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "cases",
        sa.Column("code_test", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
    )
    op.create_index("ix_results_run_id_case_key", "results", ["run_id", "case_key"])


def downgrade() -> None:
    op.drop_index("ix_results_run_id_case_key", table_name="results")
    op.drop_column("cases", "code_test")
