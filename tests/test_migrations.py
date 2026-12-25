from __future__ import annotations

import os
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import inspect, text

from evalkit.db.session import create_db_engine

EXPECTED_TABLES = {"suites", "cases", "runs", "results", "scores"}
REPO_ROOT = Path(__file__).resolve().parent.parent


def _resolve_test_db_url() -> str | None:
    return os.environ.get("TEST_DATABASE_URL") or os.environ.get("DATABASE_URL")


def _alembic_config(db_url: str) -> Config:
    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(REPO_ROOT / "migrations"))
    cfg.set_main_option("sqlalchemy.url", db_url)
    return cfg


def test_migrations_upgrade_downgrade_roundtrip(monkeypatch: pytest.MonkeyPatch) -> None:
    db_url = _resolve_test_db_url()
    if not db_url:
        pytest.skip("TEST_DATABASE_URL / DATABASE_URL not set; skipping Postgres migration test")

    engine = create_db_engine(db_url)
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:
        engine.dispose()
        pytest.skip(f"PostgreSQL is not reachable ({exc}); skipping migration test")

    monkeypatch.setenv("DATABASE_URL", db_url)
    cfg = _alembic_config(db_url)

    try:
        command.downgrade(cfg, "base")
        assert EXPECTED_TABLES.isdisjoint(inspect(engine).get_table_names())

        command.upgrade(cfg, "head")
        assert EXPECTED_TABLES.issubset(inspect(engine).get_table_names())

        command.downgrade(cfg, "base")
        assert EXPECTED_TABLES.isdisjoint(inspect(engine).get_table_names())

        command.upgrade(cfg, "head")
        assert EXPECTED_TABLES.issubset(inspect(engine).get_table_names())
    finally:
        engine.dispose()
