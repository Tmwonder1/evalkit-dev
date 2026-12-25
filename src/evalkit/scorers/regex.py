"""Regex scorer implementation."""

from __future__ import annotations

import re

from evalkit.models.results import ModelResponse, ScoreResult
from evalkit.models.suite import ScorerConfig, TestCase
from evalkit.scorers.base import Scorer


class RegexScorer(Scorer):
    """Scores 1.0 when the expected regular expression matches the model output."""

    name = "regex"

    def __init__(self, config: ScorerConfig | None = None) -> None:
        self._config = config if config is not None else ScorerConfig(type="regex")

    def _build_flags(self) -> int:
        flags = 0
        if not self._config.case_sensitive:
            flags |= re.IGNORECASE
        if self._config.multiline:
            flags |= re.MULTILINE
        if self._config.dotall:
            flags |= re.DOTALL
        return flags

    async def score(self, case: TestCase, response: ModelResponse) -> ScoreResult:
        if case.expected is None:
            return ScoreResult(
                passed=False,
                score=0.0,
                scorer=self.name,
                status="fail",
                reason="regex requires 'expected' pattern to be set on the test case",
                details={"error_type": "missing_expected"},
            )

        text = response.text.strip() if self._config.strip else response.text

        try:
            pattern = re.compile(case.expected, flags=self._build_flags())
        except re.error as exc:
            return ScoreResult(
                passed=False,
                score=0.0,
                scorer=self.name,
                status="fail",
                reason=f"invalid regex pattern {case.expected!r}: {exc}",
                details={"error_type": "invalid_regex", "pattern": case.expected},
            )

        match = pattern.search(text)
        matched = match is not None
        reason = (
            f"matched pattern {case.expected!r}"
            if matched
            else f"pattern {case.expected!r} did not match {text!r}"
        )
        return ScoreResult(
            passed=matched,
            score=1.0 if matched else 0.0,
            scorer=self.name,
            status="pass" if matched else "fail",
            reason=reason,
            details={
                "pattern": case.expected,
                "matched_text": match.group(0) if match is not None else None,
                "case_sensitive": self._config.case_sensitive,
                "multiline": self._config.multiline,
                "dotall": self._config.dotall,
            },
        )
