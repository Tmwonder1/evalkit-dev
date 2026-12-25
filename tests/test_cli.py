from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from evalkit.cli import app

runner = CliRunner()
EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "suites" / "examples"


def test_cli_run_basic_example_passes() -> None:
    result = runner.invoke(app, ["run", str(EXAMPLES_DIR / "basic.yaml"), "--model", "mock"])
    assert result.exit_code == 0
    assert "greeting" in result.output
    assert "capital-of-france" in result.output
    assert "case-insensitive-yes" in result.output
    assert "PASS" in result.output
    assert "1.00" in result.output
    assert "Passed: 3/3 (100.0%)" in result.output


def test_cli_run_regex_example_passes() -> None:
    result = runner.invoke(
        app,
        ["run", str(EXAMPLES_DIR / "regex_extraction.yaml"), "--model", "mock"],
    )
    assert result.exit_code == 0
    assert "iso-date" in result.output
    assert "email-address" in result.output
    assert "status-code" in result.output
    assert "Passed: 3/3 (100.0%)" in result.output


def test_cli_run_failing_suite_exits_one(tmp_path: Path) -> None:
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


def test_cli_run_missing_suite_exits_two(tmp_path: Path) -> None:
    result = runner.invoke(app, ["run", str(tmp_path / "missing.yaml"), "--model", "mock"])
    assert result.exit_code == 2
    assert "does not exist" in result.output


def test_cli_run_unknown_model_exits_two() -> None:
    result = runner.invoke(app, ["run", str(EXAMPLES_DIR / "basic.yaml"), "--model", "nope"])
    assert result.exit_code == 2
    assert "Unknown model spec" in result.output
