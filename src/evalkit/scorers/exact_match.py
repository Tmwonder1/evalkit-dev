"""Exact-match scorer implementation."""

from __future__ import annotations

from evalkit.models.results import ModelResponse, ScoreResult
from evalkit.models.suite import ScorerConfig, TestCase
from evalkit.scorers.base import Scorer


class ExactMatchScorer(Scorer):
    """Scores 1.0 when the model output equals the expected string."""

    name = "exact_match"

    def __init__(self, config: ScorerConfig | None = None) -> None:
        self._config = config if config is not None else ScorerConfig(type="exact_match")

    async def score(self, case: TestCase, response: ModelResponse) -> ScoreResult:
        if case.expected is None:
            return ScoreResult(
                passed=False,
                score=0.0,
                scorer=self.name,
                status="fail",
                reason="exact_match requires 'expected' to be set on the test case",
                details={"error_type": "missing_expected"},
            )

        expected = case.expected
        actual = response.text

        if self._config.strip:
            expected = expected.strip()
            actual = actual.strip()

        if not self._config.case_sensitive:
            expected = expected.casefold()
            actual = actual.casefold()

        passed = actual == expected
        reason = "matched expected output" if passed else f"expected {expected!r}, got {actual!r}"
        return ScoreResult(
            passed=passed,
            score=1.0 if passed else 0.0,
            scorer=self.name,
            status="pass" if passed else "fail",
            reason=reason,
            details={
                "expected": expected,
                "actual": actual,
                "case_sensitive": self._config.case_sensitive,
                "strip": self._config.strip,
            },
        )
