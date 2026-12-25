from __future__ import annotations

import json
from datetime import UTC, datetime
from uuid import uuid4

import pytest

from evalkit.diff import diff_runs
from evalkit.models.results import CaseResult, RunResult, ScoreResult, ScoreStatus


def _case_result(
    case_id: str,
    *,
    passed: bool,
    score: float | None,
    status: ScoreStatus | None = None,
    repeat_index: int = 0,
    error: str | None = None,
) -> CaseResult:
    resolved_status: ScoreStatus = status if status is not None else ("pass" if passed else "fail")
    return CaseResult(
        case_id=case_id,
        prompt=f"prompt-{case_id}",
        expected="x",
        output=None if error else "y",
        repeat_index=repeat_index,
        error=error,
        score_result=(
            None
            if error is not None
            else ScoreResult(
                passed=passed,
                score=score,
                scorer="exact_match",
                status=resolved_status,
            )
        ),
    )


def _run(
    results: list[CaseResult],
    *,
    suite_name: str = "suite",
    content_hash: str = "a" * 64,
    repeat_count: int = 1,
) -> RunResult:
    now = datetime(2026, 12, 25, 12, 0, 0, tzinfo=UTC)
    return RunResult(
        run_id=uuid4(),
        suite_name=suite_name,
        suite_content_hash=content_hash,
        model="mock",
        repeat_count=repeat_count,
        started_at=now,
        finished_at=now,
        results=results,
    )


def test_diff_covers_all_classifications() -> None:
    run_a = _run(
        [
            # regression (pass -> fail)
            _case_result("regressed-pass", passed=True, score=1.0),
            # regression (score drop beyond threshold)
            _case_result("regressed-score", passed=True, score=0.90),
            # improvement (fail -> pass)
            _case_result("improved-pass", passed=False, score=0.0),
            # unchanged (sub-threshold score jitter)
            _case_result("jitter-unchanged", passed=True, score=0.80),
            # newly flaky (stable pass -> 2/3 pass)
            _case_result("now-flaky", passed=True, score=1.0, repeat_index=0),
            _case_result("now-flaky", passed=True, score=1.0, repeat_index=1),
            _case_result("now-flaky", passed=True, score=1.0, repeat_index=2),
            # error in one run (clean -> scoring_error)
            _case_result("err-one-run", passed=True, score=1.0),
        ],
        repeat_count=3,
    )
    run_b = _run(
        [
            _case_result("regressed-pass", passed=False, score=0.0),
            _case_result("regressed-score", passed=True, score=0.80),
            _case_result("improved-pass", passed=True, score=1.0),
            _case_result("jitter-unchanged", passed=True, score=0.77),
            _case_result("now-flaky", passed=True, score=1.0, repeat_index=0),
            _case_result("now-flaky", passed=False, score=0.0, repeat_index=1),
            _case_result("now-flaky", passed=True, score=1.0, repeat_index=2),
            _case_result(
                "err-one-run",
                passed=False,
                score=None,
                status="scoring_error",
            ),
        ],
        repeat_count=3,
    )

    diff = diff_runs(run_a, run_b, score_threshold=0.05, pass_rate_threshold=0.05)
    by_id = {case.case_id: case for case in diff.cases}

    assert by_id["regressed-pass"].category == "regression"
    assert by_id["regressed-score"].category == "regression"
    assert by_id["improved-pass"].category == "improvement"
    assert by_id["jitter-unchanged"].category == "unchanged"
    assert by_id["now-flaky"].category == "newly_flaky"
    assert by_id["now-flaky"].flaky_b is True
    assert by_id["err-one-run"].category == "error_in_one_run"

    assert diff.has_regressions is True
    assert diff.summary.regressions == 2
    assert diff.summary.improvements == 1
    assert diff.summary.unchanged == 1
    assert diff.summary.newly_flaky == 1
    assert diff.summary.error_in_one_run == 1

    # JSON output must be valid JSON
    payload = json.loads(diff.model_dump_json())
    assert payload["summary"]["regressions"] == 2


def test_diff_handles_mismatched_suites_and_added_removed_cases() -> None:
    run_a = _run(
        [
            _case_result("shared", passed=True, score=1.0),
            _case_result("only-a", passed=True, score=1.0),
        ],
        suite_name="suite-v1",
        content_hash="1" * 64,
    )
    run_b = _run(
        [
            _case_result("shared", passed=True, score=1.0),
            _case_result("only-b", passed=False, score=0.0),
        ],
        suite_name="suite-v2",
        content_hash="2" * 64,
    )

    diff = diff_runs(run_a, run_b)
    assert diff.suite_mismatch is True
    assert len(diff.warnings) == 2
    assert diff.added_cases == ["only-b"]
    assert diff.removed_cases == ["only-a"]
    assert diff.summary.added_count == 1
    assert diff.summary.removed_count == 1
    assert diff.has_regressions is False


def test_diff_respects_repeat_pass_rates_and_custom_thresholds() -> None:
    # A: 3/4 (0.75), B: 2/4 (0.50) -> delta -0.25
    run_a = _run(
        [_case_result("c1", passed=i < 3, score=1.0 if i < 3 else 0.0, repeat_index=i)
         for i in range(4)],
        repeat_count=4,
    )
    run_b = _run(
        [_case_result("c1", passed=i < 2, score=1.0 if i < 2 else 0.0, repeat_index=i)
         for i in range(4)],
        repeat_count=4,
    )

    strict = diff_runs(run_a, run_b, score_threshold=0.05, pass_rate_threshold=0.05)
    assert strict.cases[0].category == "regression"
    assert strict.cases[0].pass_rate_delta == pytest.approx(-0.25)

    relaxed = diff_runs(run_a, run_b, score_threshold=0.30, pass_rate_threshold=0.30)
    assert relaxed.cases[0].category == "unchanged"
    assert relaxed.has_regressions is False


def test_diff_stabilized_flaky_case_is_improvement() -> None:
    run_a = _run(
        [
            _case_result("c1", passed=True, score=1.0, repeat_index=0),
            _case_result("c1", passed=False, score=0.0, repeat_index=1),
        ],
        repeat_count=2,
    )
    run_b = _run(
        [
            _case_result("c1", passed=True, score=1.0, repeat_index=0),
            _case_result("c1", passed=True, score=1.0, repeat_index=1),
        ],
        repeat_count=2,
    )
    diff = diff_runs(run_a, run_b)
    assert diff.cases[0].category == "improvement"
