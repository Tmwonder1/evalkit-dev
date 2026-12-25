from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from typer.testing import CliRunner

import evalkit.cli as cli_module
from evalkit.cli import app
from evalkit.diff import diff_runs
from evalkit.models.results import CaseResult, RunResult, ScoreResult
from evalkit.reports import build_report_context, render_html_report, render_markdown_report


def _sample_run(malicious_output: str = "wrong answer") -> RunResult:
    t0 = datetime(2026, 12, 25, 12, 0, 0, tzinfo=UTC)
    return RunResult(
        run_id=uuid4(),
        suite_name="report-suite",
        suite_content_hash="a" * 64,
        model="mock",
        model_version="mock-1.0",
        repeat_count=2,
        git_commit="b" * 40,
        status="succeeded",
        started_at=t0,
        finished_at=t0 + timedelta(seconds=3),
        results=[
            CaseResult(
                case_id="c1",
                prompt="p1",
                expected="ok",
                output="ok",
                tags=["smoke", "fast"],
                repeat_index=0,
                latency_ms=10.0,
                score_result=ScoreResult(passed=True, score=1.0, scorer="exact_match"),
            ),
            CaseResult(
                case_id="c1",
                prompt="p1",
                expected="ok",
                output=malicious_output,
                tags=["smoke", "fast"],
                repeat_index=1,
                latency_ms=250.0,
                score_result=ScoreResult(
                    passed=False, score=0.0, scorer="exact_match", reason="mismatch"
                ),
            ),
            CaseResult(
                case_id="c2",
                prompt="p2",
                expected="x",
                output="A" * 600,
                tags=["long"],
                repeat_index=0,
                latency_ms=500.0,
                score_result=ScoreResult(
                    passed=False, score=0.0, scorer="exact_match", reason="too long"
                ),
            ),
        ],
    )


def test_build_report_context_stats_flaky_slow_and_truncation() -> None:
    run = _sample_run()
    ctx = build_report_context(run, max_output_chars=100)
    tag_map = {t.tag: t for t in ctx.tag_stats}
    assert tag_map["smoke"].pass_rate == pytest.approx(0.5)
    assert tag_map["long"].pass_rate == 0.0
    assert [f.case_id for f in ctx.flaky_cases] == ["c1"]
    assert ctx.slowest_cases[0].case_id == "c2"
    long_failure = next(f for f in ctx.failures if f.case_id == "c2")
    assert long_failure.output_truncated is True
    assert long_failure.output_preview is not None
    assert len(long_failure.output_preview) == 100


def test_html_report_escapes_malicious_model_output() -> None:
    xss = '<script>alert("xss")</script><img src=x onerror=alert(1)>'
    run = _sample_run(malicious_output=xss)
    html = render_html_report(run)

    assert "<script>" not in html
    assert "<img src=x" not in html
    assert "&lt;script&gt;alert(&#34;xss&#34;)&lt;/script&gt;" in html
    assert "evalkit Report" in html
    # Self-contained: no external stylesheets or scripts
    assert "http://" not in html
    assert "https://" not in html


def test_markdown_and_html_reports_include_diff_section() -> None:
    baseline = _sample_run()
    candidate = baseline.model_copy(
        update={
            "run_id": uuid4(),
            "results": [
                baseline.results[0],
                baseline.results[1],
                baseline.results[2].model_copy(
                    update={
                        "score_result": ScoreResult(
                            passed=True, score=1.0, scorer="exact_match", status="pass"
                        )
                    }
                ),
            ],
        }
    )
    run_diff = diff_runs(baseline, candidate)

    md = render_markdown_report(candidate, diff=run_diff)
    assert "## Diff vs Baseline" in md
    assert "improvement" in md

    html = render_html_report(candidate, diff=run_diff)
    assert "Diff vs Baseline" in html
    assert "improvement" in html


def test_cli_report_writes_html_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://u:p@localhost/db")
    run = _sample_run()
    out_file = tmp_path / "report.html"

    fake_repo = MagicMock()
    fake_repo.get_run.return_value = run

    @contextmanager
    def fake_open_repo(url: str) -> Iterator[object]:
        yield fake_repo

    monkeypatch.setattr(cli_module, "_open_repository", fake_open_repo)

    res = CliRunner().invoke(
        app,
        ["report", str(run.run_id), "--format", "html", "--out", str(out_file)],
    )
    assert res.exit_code == 0
    assert out_file.is_file()
    content = out_file.read_text(encoding="utf-8")
    assert "evalkit Report" in content
    assert "report-suite" in content
