from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock
from uuid import UUID, uuid4

import pytest
from typer.testing import CliRunner

import evalkit.cli as cli_module
from evalkit.adapters.mock import MockAdapter
from evalkit.cli import app
from evalkit.db.api_keys import ApiKeyInfo, CreatedApiKey
from evalkit.db.repository import RunSummary
from evalkit.models.results import CaseResult, RunResult, ScoreResult

runner = CliRunner()
EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "suites" / "examples"


def test_cli_run_basic_example_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    result = runner.invoke(app, ["run", str(EXAMPLES_DIR / "basic.yaml"), "--model", "mock"])
    assert result.exit_code == 0
    assert "greeting" in result.output
    assert "capital-of-france" in result.output
    assert "case-insensitive-yes" in result.output
    assert "PASS" in result.output
    assert "1.00" in result.output
    assert "Passed: 3/3 (100.0%)" in result.output


def test_cli_run_regex_and_json_schema_examples_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    regex_res = runner.invoke(
        app,
        ["run", str(EXAMPLES_DIR / "regex_extraction.yaml"), "--model", "mock"],
    )
    assert regex_res.exit_code == 0
    assert "Passed: 3/3 (100.0%)" in regex_res.output

    schema_res = runner.invoke(
        app,
        ["run", str(EXAMPLES_DIR / "json_schema.yaml"), "--model", "mock"],
    )
    assert schema_res.exit_code == 0
    assert "Passed: 2/2 (100.0%)" in schema_res.output


def test_cli_run_failing_suite_exits_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    suite_file = tmp_path / "failing.yaml"
    suite_file.write_text(
        """
name: failing-suite
cases:
  - id: will-fail
    prompt: "Echo: wrong"
    expected: "right"
""",
        encoding="utf-8",
    )
    result = runner.invoke(app, ["run", str(suite_file), "--model", "mock"])
    assert result.exit_code == 1
    assert "will-fail" in result.output
    assert "FAIL" in result.output
    assert "0.00" in result.output
    assert "Passed: 0/1 (0.0%)" in result.output


def test_cli_run_repeat_shows_flaky_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    suite_file = tmp_path / "flaky.yaml"
    suite_file.write_text(
        """
name: flaky-suite
cases:
  - id: flaky-case
    prompt: "q"
    expected: "yes"
""",
        encoding="utf-8",
    )
    flaky_adapter = MockAdapter(responses_sequence={"q": ["yes", "no", "yes"]})
    monkeypatch.setattr(cli_module, "create_adapter", lambda model_spec, params=None: flaky_adapter)

    result = runner.invoke(
        app,
        ["run", str(suite_file), "--model", "mock", "--repeat", "3", "--concurrency", "1"],
    )
    assert result.exit_code == 1
    assert "FLAKY" in result.output
    assert "2/3 (67%)" in result.output
    assert "Flaky cases: 1" in result.output


def test_cli_save_and_no_save_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    missing_db = runner.invoke(
        app,
        ["run", str(EXAMPLES_DIR / "basic.yaml"), "--model", "mock", "--save"],
    )
    assert missing_db.exit_code == 2
    assert "DATABASE_URL" in missing_db.output

    # --no-save skips opening repository even when DATABASE_URL is set.
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://u:p@localhost/db")
    opened = False

    @contextmanager
    def fake_open_repo(url: str) -> Iterator[object]:
        nonlocal opened
        opened = True
        yield MagicMock()

    monkeypatch.setattr(cli_module, "_open_repository", fake_open_repo)
    result = runner.invoke(
        app,
        ["run", str(EXAMPLES_DIR / "basic.yaml"), "--model", "mock", "--no-save"],
    )
    assert result.exit_code == 0
    assert opened is False


def test_cli_runs_list_and_show(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://u:p@localhost/db")
    run_id = uuid4()
    t0 = datetime(2026, 12, 25, 12, 0, 0, tzinfo=UTC)
    sample_summary = RunSummary(
        run_id=run_id,
        suite_name="basic-exact-match",
        suite_content_hash="a" * 64,
        model="mock",
        model_version="mock-1.0",
        repeat_count=3,
        status="completed",
        total=3,
        passed_count=2,
        failed_count=1,
        pass_rate=2 / 3,
        flaky_count=1,
        started_at=t0,
        finished_at=t0 + timedelta(seconds=2),
    )
    sample_run = RunResult(
        run_id=run_id,
        suite_name="basic-exact-match",
        suite_content_hash="a" * 64,
        model="mock",
        model_version="mock-1.0",
        adapter_params={"temperature": 0.0},
        repeat_count=3,
        git_commit="c" * 40,
        status="completed",
        started_at=t0,
        finished_at=t0 + timedelta(seconds=2),
        results=[
            CaseResult(
                case_id="c1",
                prompt="q",
                expected="yes",
                output="yes",
                repeat_index=0,
                score_result=ScoreResult(passed=True, score=1.0, scorer="exact_match"),
            ),
            CaseResult(
                case_id="c1",
                prompt="q",
                expected="yes",
                output="no",
                repeat_index=1,
                score_result=ScoreResult(passed=False, score=0.0, scorer="exact_match"),
            ),
            CaseResult(
                case_id="c1",
                prompt="q",
                expected="yes",
                output="yes",
                repeat_index=2,
                score_result=ScoreResult(passed=True, score=1.0, scorer="exact_match"),
            ),
        ],
    )

    fake_repo = MagicMock()
    fake_repo.list_runs.return_value = [sample_summary]
    fake_repo.get_run.side_effect = lambda rid: sample_run if rid == run_id else None

    @contextmanager
    def fake_open_repo(url: str) -> Iterator[object]:
        yield fake_repo

    monkeypatch.setattr(cli_module, "_open_repository", fake_open_repo)

    list_res = runner.invoke(app, ["runs", "list"])
    assert list_res.exit_code == 0
    assert str(run_id) in list_res.output
    assert "basic-exact-match" in list_res.output

    show_res = runner.invoke(app, ["runs", "show", str(run_id)])
    assert show_res.exit_code == 0
    assert str(run_id) in show_res.output
    assert "FLAKY" in show_res.output

    bad_id = runner.invoke(app, ["runs", "show", "not-a-uuid"])
    assert bad_id.exit_code == 2
    assert "Invalid run ID" in bad_id.output

    missing = runner.invoke(app, ["runs", "show", str(UUID(int=0))])
    assert missing.exit_code == 2
    assert "not found" in missing.output


def test_cli_run_missing_suite_exits_two(tmp_path: Path) -> None:
    result = runner.invoke(app, ["run", str(tmp_path / "missing.yaml"), "--model", "mock"])
    assert result.exit_code == 2
    assert "does not exist" in result.output


def test_cli_run_unknown_model_exits_two(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    result = runner.invoke(app, ["run", str(EXAMPLES_DIR / "basic.yaml"), "--model", "nope"])
    assert result.exit_code == 2
    assert "Unknown model spec" in result.output


def test_cli_diff_table_json_and_fail_on_regression(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://u:p@localhost/db")
    id_a, id_b = uuid4(), uuid4()
    t0 = datetime(2026, 12, 25, 12, 0, 0, tzinfo=UTC)

    run_a = RunResult(
        run_id=id_a,
        suite_name="suite",
        suite_content_hash="a" * 64,
        model="mock",
        started_at=t0,
        finished_at=t0,
        results=[
            CaseResult(
                case_id="c1",
                prompt="p",
                expected="x",
                output="x",
                score_result=ScoreResult(passed=True, score=1.0, scorer="exact_match"),
            )
        ],
    )
    run_b = RunResult(
        run_id=id_b,
        suite_name="suite",
        suite_content_hash="a" * 64,
        model="mock",
        started_at=t0,
        finished_at=t0,
        results=[
            CaseResult(
                case_id="c1",
                prompt="p",
                expected="x",
                output="y",
                score_result=ScoreResult(passed=False, score=0.0, scorer="exact_match"),
            )
        ],
    )

    fake_repo = MagicMock()
    fake_repo.get_runs_pair.side_effect = lambda a, b: (
        run_a if a == id_a else None,
        run_b if b == id_b else None,
    )

    @contextmanager
    def fake_open_repo(url: str) -> Iterator[object]:
        yield fake_repo

    monkeypatch.setattr(cli_module, "_open_repository", fake_open_repo)

    table_res = runner.invoke(app, ["diff", str(id_a), str(id_b)])
    assert table_res.exit_code == 0
    assert "REGRESSION" in table_res.output
    assert "regressions=1" in table_res.output

    gate_res = runner.invoke(app, ["diff", str(id_a), str(id_b), "--fail-on-regression"])
    assert gate_res.exit_code == 1

    json_res = runner.invoke(app, ["diff", str(id_a), str(id_b), "--format", "json"])
    assert json_res.exit_code == 0
    parsed = json.loads(json_res.output)
    assert parsed["summary"]["regressions"] == 1

    # Statistical mode must not flag a one-repeat comparison as significant.
    stat_res = runner.invoke(
        app, ["diff", str(id_a), str(id_b), "--stat-test", "fisher",
              "--format", "json", "--fail-on-regression"]
    )
    assert stat_res.exit_code == 0
    stat_data = json.loads(stat_res.output)
    assert stat_data["stat_test"] == "fisher"
    assert stat_data["cases"][0]["p_value"] is None
    assert stat_data["summary"]["regressions"] == 0
    for args in (["--stat-test", "unknown"], ["--alpha", "1"]):
        assert runner.invoke(app, ["diff", str(id_a), str(id_b), *args]).exit_code == 2

    bad_fmt = runner.invoke(app, ["diff", str(id_a), str(id_b), "--format", "xml"])
    assert bad_fmt.exit_code == 2

    missing = runner.invoke(app, ["diff", str(UUID(int=0)), str(id_b)])
    assert missing.exit_code == 2
    assert "not found" in missing.output


def test_cli_keys_create_list_revoke(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://u:p@localhost/db")
    key_id = uuid4()
    now = datetime(2026, 12, 25, 12, 0, 0, tzinfo=UTC)
    info = ApiKeyInfo(id=key_id, name="ci", key_prefix="ek_abcdef123", created_at=now)
    created = CreatedApiKey(info=info, raw_key="ek_abcdef123_secret_value")

    fake_key_repo = MagicMock()
    fake_key_repo.create_key.return_value = created
    fake_key_repo.list_keys.return_value = [info]
    fake_key_repo.revoke_key.side_effect = lambda ident: (
        info.model_copy(update={"revoked_at": now}) if ident == info.key_prefix else None
    )

    @contextmanager
    def fake_open_keys(url: str) -> Iterator[object]:
        yield fake_key_repo

    monkeypatch.setattr(cli_module, "_open_api_key_repository", fake_open_keys)

    create_res = runner.invoke(app, ["keys", "create", "--name", "ci"])
    assert create_res.exit_code == 0
    assert "ek_abcdef123_secret_value" in create_res.output

    list_res = runner.invoke(app, ["keys", "list"])
    assert list_res.exit_code == 0
    assert str(key_id) in list_res.output
    assert "ek_abcdef123" in list_res.output

    revoke_res = runner.invoke(app, ["keys", "revoke", "ek_abcdef123"])
    assert revoke_res.exit_code == 0
    assert "Revoked API key" in revoke_res.output

    missing_res = runner.invoke(app, ["keys", "revoke", "missing"])
    assert missing_res.exit_code == 2
