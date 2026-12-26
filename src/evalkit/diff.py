"""Repeat-aware run diffing and regression classification."""

from __future__ import annotations

from math import comb, fsum
from random import Random
from statistics import mean
from typing import Literal
from uuid import UUID

from pydantic import BaseModel

from evalkit.models.results import CaseResult, CaseSummary, RunResult

DiffCategory = Literal[
    "regression",
    "improvement",
    "unchanged",
    "newly_flaky",
    "error_in_one_run",
]

StatTest = Literal["fisher", "bootstrap"]

DEFAULT_ALPHA = 0.05
_BOOTSTRAP_SAMPLES = 10_000
DEFAULT_SCORE_THRESHOLD = 0.05
DEFAULT_PASS_RATE_THRESHOLD = 0.05
_EPS = 1e-9


class CaseDiff(BaseModel):
    """Comparison of a single case across two evaluation runs."""

    case_id: str
    category: DiffCategory
    pass_rate_a: float
    pass_rate_b: float
    pass_rate_delta: float
    mean_score_a: float | None
    mean_score_b: float | None
    score_delta: float | None
    variance_a: float | None
    variance_b: float | None
    flaky_a: bool
    flaky_b: bool
    errors_a: int
    errors_b: int
    reason: str
    p_value: float | None = None


class DiffSummary(BaseModel):
    """Aggregate counts and mean score delta across a RunDiff."""

    total_matched: int
    regressions: int
    improvements: int
    unchanged: int
    newly_flaky: int
    error_in_one_run: int
    added_count: int
    removed_count: int
    mean_score_a: float | None
    mean_score_b: float | None
    mean_score_delta: float | None


class RunDiff(BaseModel):
    """Structured diff comparing baseline run A against candidate run B."""

    run_a_id: UUID | None
    run_b_id: UUID | None
    suite_name_a: str
    suite_name_b: str
    suite_hash_a: str
    suite_hash_b: str
    suite_mismatch: bool
    warnings: list[str]
    score_threshold: float
    pass_rate_threshold: float
    added_cases: list[str]
    removed_cases: list[str]
    cases: list[CaseDiff]
    summary: DiffSummary
    stat_test: StatTest | None = None
    alpha: float | None = None

    @property
    def has_regressions(self) -> bool:
        """Return True if one or more cases regressed."""
        return self.summary.regressions > 0


def _classify_case(
    a: CaseSummary,
    b: CaseSummary,
    *,
    score_threshold: float,
    pass_rate_threshold: float,
) -> tuple[DiffCategory, str]:
    errors_a = a.error_count + a.scoring_error_count
    errors_b = b.error_count + b.scoring_error_count
    pass_rate_delta = b.pass_rate - a.pass_rate
    score_delta = (
        b.mean_score - a.mean_score
        if a.mean_score is not None and b.mean_score is not None
        else None
    )

    if (errors_a > 0) != (errors_b > 0):
        side = "run B" if errors_b > 0 else "run A"
        return "error_in_one_run", f"errors present only in {side} (A={errors_a}, B={errors_b})"

    if not a.is_flaky and b.is_flaky:
        return (
            "newly_flaky",
            f"pass rate became flaky ({a.pass_rate:.0%} -> {b.pass_rate:.0%})",
        )

    pass_regressed = pass_rate_delta <= -(pass_rate_threshold - _EPS)
    score_regressed = score_delta is not None and score_delta <= -(score_threshold - _EPS)
    if pass_regressed or score_regressed:
        parts: list[str] = []
        if pass_regressed:
            parts.append(f"pass rate {a.pass_rate:.0%} -> {b.pass_rate:.0%}")
        if score_regressed and score_delta is not None:
            parts.append(f"score {a.mean_score:.2f} -> {b.mean_score:.2f} ({score_delta:+.2f})")
        return "regression", "; ".join(parts)

    pass_improved = pass_rate_delta >= (pass_rate_threshold - _EPS)
    score_improved = score_delta is not None and score_delta >= (score_threshold - _EPS)
    stabilized = a.is_flaky and not b.is_flaky and b.pass_rate == 1.0
    if pass_improved or score_improved or stabilized:
        parts = []
        if pass_improved:
            parts.append(f"pass rate {a.pass_rate:.0%} -> {b.pass_rate:.0%}")
        if score_improved and score_delta is not None:
            parts.append(f"score {a.mean_score:.2f} -> {b.mean_score:.2f} ({score_delta:+.2f})")
        if stabilized and not pass_improved:
            parts.append("stabilized from flaky to 100% pass")
        return "improvement", "; ".join(parts)

    return "unchanged", "within thresholds"


def _fisher_p_value(a: CaseSummary, b: CaseSummary) -> float:
    """Two-sided Fisher exact test, conditional on the observed margins."""
    successes = a.passed_count + b.passed_count
    failures = a.failed_count + b.failed_count
    observed = comb(successes, a.passed_count) * comb(failures, a.failed_count)
    numerator = 0
    for count in range(max(0, a.repeats - failures), min(a.repeats, successes) + 1):
        weight = comb(successes, count) * comb(failures, a.repeats - count)
        if weight <= observed:
            numerator += weight
    return numerator / comb(a.repeats + b.repeats, a.repeats)


def _bootstrap_p_value(a: list[float], b: list[float]) -> float:
    """Two-sided pooled-null bootstrap test of independent sample means."""
    observed = abs(mean(b) - mean(a))
    if observed == 0:
        return 1.0
    pooled = sorted(a + b)
    rng = Random(0)
    extreme = 0
    for _ in range(_BOOTSTRAP_SAMPLES):
        mean_b = fsum(rng.choices(pooled, k=len(b))) / len(b)
        mean_a = fsum(rng.choices(pooled, k=len(a))) / len(a)
        delta = abs(mean_b - mean_a)
        if delta >= observed - _EPS:
            extreme += 1
    return (extreme + 1) / (_BOOTSTRAP_SAMPLES + 1)


def _classify_statistical(
    a: CaseSummary,
    b: CaseSummary,
    items_a: list[CaseResult],
    items_b: list[CaseResult],
    *,
    stat_test: StatTest,
    alpha: float,
) -> tuple[DiffCategory, str, float | None]:
    # Infrastructure errors are not independent model-quality observations.
    errors_a = a.error_count + a.scoring_error_count
    errors_b = b.error_count + b.scoring_error_count
    if (errors_a > 0) != (errors_b > 0):
        side = "run B" if errors_b > 0 else "run A"
        return (
            "error_in_one_run",
            f"errors present only in {side} (A={errors_a}, B={errors_b})",
            None,
        )
    if errors_a or errors_b or min(a.repeats, b.repeats) < 2:
        return "unchanged", "insufficient error-free repeats for statistical comparison", None

    if stat_test == "fisher":
        p_value = _fisher_p_value(a, b)
        delta = b.pass_rate - a.pass_rate
        metric = "pass rate"
    else:
        scores_a = [
            item.score_result.score for item in items_a
            if item.score_result is not None and item.score_result.score is not None
        ]
        scores_b = [
            item.score_result.score for item in items_b
            if item.score_result is not None and item.score_result.score is not None
        ]
        if len(scores_a) == a.repeats and len(scores_b) == b.repeats:
            metric = "mean score"
        else:
            scores_a = [float(item.passed) for item in items_a]
            scores_b = [float(item.passed) for item in items_b]
            metric = "pass rate"
        p_value = _bootstrap_p_value(scores_a, scores_b)
        delta = mean(scores_b) - mean(scores_a)

    reason = f"{metric} delta {delta:+.3f}; {stat_test} p={p_value:.4g}, alpha={alpha:g}"
    if p_value <= alpha and delta < -_EPS:
        return "regression", reason, p_value
    if p_value <= alpha and delta > _EPS:
        return "improvement", reason, p_value
    return "unchanged", reason, p_value


def _mean_or_none(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def diff_runs(
    run_a: RunResult,
    run_b: RunResult,
    *,
    score_threshold: float = DEFAULT_SCORE_THRESHOLD,
    pass_rate_threshold: float = DEFAULT_PASS_RATE_THRESHOLD,
    stat_test: StatTest | None = None,
    alpha: float = DEFAULT_ALPHA,
) -> RunDiff:
    """Compare baseline ``run_a`` against candidate ``run_b`` by stable case ID."""
    if stat_test not in (None, "fisher", "bootstrap"):
        raise ValueError("stat_test must be fisher or bootstrap")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between 0 and 1")
    warnings: list[str] = []
    suite_mismatch = False

    if run_a.suite_name != run_b.suite_name:
        suite_mismatch = True
        warnings.append(
            f"Suite names differ: '{run_a.suite_name}' vs '{run_b.suite_name}'."
        )
    if (
        run_a.suite_content_hash
        and run_b.suite_content_hash
        and run_a.suite_content_hash != run_b.suite_content_hash
    ):
        suite_mismatch = True
        warnings.append(
            f"Suite content hashes differ: {run_a.suite_content_hash[:12]} vs "
            f"{run_b.suite_content_hash[:12]}."
        )

    summaries_a = {s.case_id: s for s in run_a.case_summaries()}
    summaries_b = {s.case_id: s for s in run_b.case_summaries()}

    added_cases = [case_id for case_id in summaries_b if case_id not in summaries_a]
    removed_cases = [case_id for case_id in summaries_a if case_id not in summaries_b]
    matched_ids = [case_id for case_id in summaries_a if case_id in summaries_b]

    grouped_a: dict[str, list[CaseResult]] = {}
    grouped_b: dict[str, list[CaseResult]] = {}
    if stat_test is not None:
        for item in run_a.results:
            grouped_a.setdefault(item.case_id, []).append(item)
        for item in run_b.results:
            grouped_b.setdefault(item.case_id, []).append(item)

    case_diffs: list[CaseDiff] = []
    counts: dict[DiffCategory, int] = {
        "regression": 0,
        "improvement": 0,
        "unchanged": 0,
        "newly_flaky": 0,
        "error_in_one_run": 0,
    }
    scores_a: list[float] = []
    scores_b: list[float] = []

    for case_id in matched_ids:
        a = summaries_a[case_id]
        b = summaries_b[case_id]
        p_value = None
        if stat_test is None:
            category, reason = _classify_case(
                a,
                b,
                score_threshold=score_threshold,
                pass_rate_threshold=pass_rate_threshold,
            )
        else:
            category, reason, p_value = _classify_statistical(
                a, b, grouped_a[case_id], grouped_b[case_id], stat_test=stat_test, alpha=alpha
            )
        counts[category] += 1
        score_delta = (
            b.mean_score - a.mean_score
            if a.mean_score is not None and b.mean_score is not None
            else None
        )
        if a.mean_score is not None:
            scores_a.append(a.mean_score)
        if b.mean_score is not None:
            scores_b.append(b.mean_score)

        case_diffs.append(
            CaseDiff(
                case_id=case_id,
                category=category,
                pass_rate_a=a.pass_rate,
                pass_rate_b=b.pass_rate,
                pass_rate_delta=b.pass_rate - a.pass_rate,
                mean_score_a=a.mean_score,
                mean_score_b=b.mean_score,
                score_delta=score_delta,
                variance_a=a.score_variance,
                variance_b=b.score_variance,
                flaky_a=a.is_flaky,
                flaky_b=b.is_flaky,
                errors_a=a.error_count + a.scoring_error_count,
                errors_b=b.error_count + b.scoring_error_count,
                reason=reason,
                p_value=p_value,
            )
        )

    mean_a = _mean_or_none(scores_a)
    mean_b = _mean_or_none(scores_b)
    mean_delta = mean_b - mean_a if mean_a is not None and mean_b is not None else None

    summary = DiffSummary(
        total_matched=len(matched_ids),
        regressions=counts["regression"],
        improvements=counts["improvement"],
        unchanged=counts["unchanged"],
        newly_flaky=counts["newly_flaky"],
        error_in_one_run=counts["error_in_one_run"],
        added_count=len(added_cases),
        removed_count=len(removed_cases),
        mean_score_a=mean_a,
        mean_score_b=mean_b,
        mean_score_delta=mean_delta,
    )

    return RunDiff(
        run_a_id=run_a.run_id,
        run_b_id=run_b.run_id,
        suite_name_a=run_a.suite_name,
        suite_name_b=run_b.suite_name,
        suite_hash_a=run_a.suite_content_hash,
        suite_hash_b=run_b.suite_content_hash,
        suite_mismatch=suite_mismatch,
        warnings=warnings,
        score_threshold=score_threshold,
        pass_rate_threshold=pass_rate_threshold,
        added_cases=added_cases,
        removed_cases=removed_cases,
        cases=case_diffs,
        summary=summary,
        stat_test=stat_test,
        alpha=alpha if stat_test is not None else None,
    )
