from __future__ import annotations

import ast
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import func, select, text

from evalkit.db import (
    ApiKeyRepository,
    ResultRecord,
    RunRepository,
    SuiteRecord,
    create_db_engine,
    create_session_factory,
    generate_api_key,
    hash_api_key,
    normalize_database_url,
)
from evalkit.models.results import CaseResult, RunResult, ScoreResult, TokenUsage
from evalkit.models.suite import RubricCriterion, Suite, TestCase

REPO_ROOT = Path(__file__).resolve().parent.parent


def _resolve_test_db_url() -> str | None:
    return os.environ.get("TEST_DATABASE_URL") or os.environ.get("DATABASE_URL")


@pytest.fixture
def pg_repo(monkeypatch: pytest.MonkeyPatch) -> RunRepository:
    db_url = _resolve_test_db_url()
    if not db_url:
        pytest.skip("TEST_DATABASE_URL / DATABASE_URL not set; skipping Postgres repository test")

    engine = create_db_engine(db_url)
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:
        engine.dispose()
        pytest.skip(f"PostgreSQL is not reachable ({exc}); skipping repository test")

    monkeypatch.setenv("DATABASE_URL", db_url)
    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(REPO_ROOT / "migrations"))
    cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(cfg, "head")

    with engine.begin() as conn:
        conn.execute(text("TRUNCATE TABLE scores, results, runs, cases, suites CASCADE"))

    session_factory = create_session_factory(engine)
    yield RunRepository(session_factory)
    engine.dispose()


def test_normalize_database_url() -> None:
    assert (
        normalize_database_url("postgres://u:p@localhost/db")
        == "postgresql+psycopg://u:p@localhost/db"
    )
    assert (
        normalize_database_url("postgresql://u:p@localhost/db")
        == "postgresql+psycopg://u:p@localhost/db"
    )
    assert (
        normalize_database_url("postgresql+psycopg://u:p@localhost/db")
        == "postgresql+psycopg://u:p@localhost/db"
    )


def test_runner_does_not_import_sqlalchemy() -> None:
    runner_dir = REPO_ROOT / "src" / "evalkit" / "runner"
    for path in runner_dir.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("sqlalchemy")
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("sqlalchemy")


def test_repository_save_get_list_and_deduplicate_suite(pg_repo: RunRepository) -> None:
    suite = Suite(
        name="persistence-suite",
        description="Checks round-trip storage",
        cases=[
            TestCase(id="exact-1", prompt="Echo: hi", expected="hi", tags=["smoke"]),
            TestCase(
                id="judge-1",
                prompt="Explain DNS",
                rubric=[RubricCriterion(name="accuracy", description="Accurate", weight=1.0)],
            ),
            TestCase(id="err-1", prompt="Fail", expected="ok"),
        ],
    )
    t0 = datetime.now(UTC)
    run1 = RunResult(
        suite_name=suite.name,
        suite_content_hash=suite.content_hash(),
        model="mock",
        model_version="mock-1.0",
        adapter_params={"temperature": 0.2, "seed": 42},
        repeat_count=2,
        git_commit="a" * 40,
        status="partial_error",
        started_at=t0,
        finished_at=t0 + timedelta(seconds=1),
        results=[
            CaseResult(
                case_id="exact-1",
                prompt="Echo: hi",
                expected="hi",
                output="hi",
                repeat_index=0,
                latency_ms=12.5,
                usage=TokenUsage(prompt_tokens=4, completion_tokens=1, total_tokens=5),
                score_result=ScoreResult(
                    passed=True,
                    score=1.0,
                    scorer="exact_match",
                    status="pass",
                    reason="matched expected output",
                    details={"expected": "hi", "actual": "hi"},
                ),
            ),
            CaseResult(
                case_id="exact-1",
                prompt="Echo: hi",
                expected="hi",
                output="nope",
                repeat_index=1,
                latency_ms=11.0,
                score_result=ScoreResult(
                    passed=False,
                    score=0.0,
                    scorer="exact_match",
                    status="fail",
                    reason="mismatch",
                    details={"expected": "hi", "actual": "nope"},
                ),
            ),
            CaseResult(
                case_id="judge-1",
                prompt="Explain DNS",
                expected=None,
                output="DNS maps names to IPs.",
                repeat_index=0,
                score_result=ScoreResult(
                    passed=False,
                    score=None,
                    scorer="llm_judge",
                    status="scoring_error",
                    reason="malformed judge JSON",
                    details={"raw_judge_output": "not json"},
                    judge_model="openai:gpt-4o-mini",
                    judge_prompt_version="rubric_judge_v1",
                ),
            ),
            CaseResult(
                case_id="err-1",
                prompt="Fail",
                expected="ok",
                output=None,
                repeat_index=0,
                attempts=3,
                error="provider timed out",
                score_result=None,
            ),
        ],
    )
    run2 = run1.model_copy(
        update={
            "run_id": None,
            "started_at": t0 + timedelta(seconds=10),
            "finished_at": t0 + timedelta(seconds=11),
        }
    )

    run1_id = pg_repo.save_run(suite, run1)
    run2_id = pg_repo.save_run(suite, run2)

    loaded = pg_repo.get_run(run1_id)
    assert loaded is not None
    assert loaded.run_id == run1_id
    assert loaded.suite_content_hash == suite.content_hash()
    assert loaded.model_version == "mock-1.0"
    assert loaded.adapter_params == {"temperature": 0.2, "seed": 42}
    assert loaded.git_commit == "a" * 40
    assert loaded.status == "partial_error"
    assert loaded.flaky_cases == ["exact-1"]
    assert loaded.results[0].usage is not None
    assert loaded.results[0].usage.total_tokens == 5
    assert loaded.results[2].score_result is not None
    assert loaded.results[2].score_result.status == "scoring_error"
    assert loaded.results[2].score_result.score is None
    assert loaded.results[2].score_result.judge_model == "openai:gpt-4o-mini"
    assert loaded.results[2].score_result.judge_prompt_version == "rubric_judge_v1"
    assert loaded.results[3].error == "provider timed out"
    assert loaded.results[3].attempts == 3

    listed = pg_repo.list_runs(limit=10, suite_name=suite.name)
    assert [row.run_id for row in listed] == [run2_id, run1_id]
    assert listed[1].flaky_count == 1
    assert pg_repo.list_runs(suite_name="other-suite") == []

    # Same suite content hash should be stored only once.
    with pg_repo._session_factory() as session:
        suite_count = session.scalar(select(func.count()).select_from(SuiteRecord))
    assert suite_count == 1


def test_api_key_generation_and_hashing() -> None:
    raw, prefix, key_hash = generate_api_key()
    assert raw.startswith("ek_")
    assert prefix == raw[:12]
    assert key_hash == hash_api_key(raw)
    assert raw not in key_hash
    assert len(key_hash) == 64


def test_api_key_and_lifecycle_repository_roundtrip(pg_repo: RunRepository) -> None:
    key_repo = ApiKeyRepository(pg_repo._session_factory)
    created = key_repo.create_key("ci-key")
    assert key_repo.verify_key(created.raw_key) is not None
    assert key_repo.verify_key("ek_wrong") is None
    assert len(key_repo.list_keys()) == 1
    assert key_repo.revoke_key(created.info.key_prefix) is not None
    assert key_repo.verify_key(created.raw_key) is None
    assert key_repo.list_keys() == []
    assert len(key_repo.list_keys(include_revoked=True)) == 1

    suite = Suite(
        name="lifecycle-suite",
        cases=[TestCase(id="c1", prompt="Echo: ok", expected="ok", tags=["smoke"])],
    )
    queued = pg_repo.create_queued_run(
        suite,
        model="mock",
        adapter_params={"temperature": 0.0},
        repeat_count=1,
    )
    assert queued.run_id is not None
    assert queued.status == "queued"
    assert pg_repo.get_latest_suite_by_name("lifecycle-suite") is not None

    assert pg_repo.update_run_status(queued.run_id, "running") is True
    assert pg_repo.mark_stale_runs_failed() == 1
    recovered = pg_repo.get_run(queued.run_id)
    assert recovered is not None
    assert recovered.status == "failed"
    assert recovered.status_reason is not None


def test_cursor_pages_preserve_ties_and_sparse_case_positions(pg_repo: RunRepository) -> None:
    suite = Suite(
        name="pagination",
        cases=[TestCase(id=key, prompt=key, expected="ok") for key in ("z", "gap", "a")],
    )
    start = datetime.now(UTC)

    def save(i: int) -> None:
        run = RunResult(
            run_id=UUID(int=i),
            suite_name=suite.name,
            model="mock",
            started_at=start,
            repeat_count=2,
            results=[
                CaseResult(
                    case_id=key,
                    prompt=key,
                    expected="ok",
                    output="ok",
                    repeat_index=repeat,
                    score_result=None,
                )
                for key, repeat in [("a", 0), ("z", 0)]
            ],
        )
        pg_repo.save_run(suite, run)

    save(1)
    save(2)
    page, total = pg_repo.list_runs_paginated(limit=1)
    assert total == 2 and page[0].run_id == UUID(int=2)
    save(3)
    remaining, total = pg_repo.list_runs_paginated(after=(page[0].started_at, page[0].run_id))
    assert total == 3
    assert [r.run_id for r in remaining] == [UUID(int=1)]

    run_id = page[0].run_id
    first = pg_repo.list_positioned_results(run_id, limit=1)
    assert first is not None
    ((position, result),) = first[0]
    assert (position, result.repeat_index) == (0, 0)

    # A repeat inserted after the boundary must appear before the next case.
    with pg_repo._session_factory() as session, session.begin():
        original = session.scalars(
            select(ResultRecord).where(ResultRecord.run_id == run_id, ResultRecord.case_key == "z")
        ).one()
        session.add(
            ResultRecord(
                run_id=run_id,
                case_id=original.case_id,
                case_key="z",
                repeat_index=1,
                raw_prompt="z",
            )
        )

    results = pg_repo.list_positioned_results(run_id, after=(position, result.repeat_index))
    assert results is not None
    rows, total = results
    assert total == 3
    assert [(pos, r.case_id, r.repeat_index) for pos, r in rows] == [(0, "z", 1), (2, "a", 0)]
    assert pg_repo.list_run_results_paginated(run_id, offset=1) == ([r for _, r in rows], 3)
    assert pg_repo.list_positioned_results(run_id, after=(2, 0)) == ([], 3)
    assert pg_repo.list_positioned_results(UUID(int=4)) is None
