"""Versioned rubric-based LLM-as-judge scorer."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from evalkit.adapters.base import AdapterError, ModelAdapter
from evalkit.models.results import ModelResponse, ScoreResult
from evalkit.models.suite import RubricCriterion, ScorerConfig, TestCase
from evalkit.runner.retry import RetryPolicy, retry_async
from evalkit.scorers.base import Scorer
from evalkit.scorers.json_schema import extract_json_text

_PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
_REFUSAL_MARKERS = (
    "i cannot evaluate",
    "i can't evaluate",
    "i am unable to evaluate",
    "i'm sorry, i can't",
    "i'm sorry, but i cannot",
    "i cannot comply",
    "as an ai, i cannot",
)


def _normalize_rubric(rubric: list[RubricCriterion] | str) -> list[RubricCriterion]:
    if isinstance(rubric, str):
        return [RubricCriterion(name="overall", description=rubric, weight=1.0)]
    return rubric


def _load_prompt_template(version: str) -> str:
    template_path = _PROMPTS_DIR / f"rubric_judge_{version}.txt"
    if not template_path.is_file():
        raise FileNotFoundError(f"Unknown judge prompt version '{version}' ({template_path.name})")
    return template_path.read_text(encoding="utf-8")


def _render_judge_prompt(
    template: str,
    prompt: str,
    response_text: str,
    criteria: list[RubricCriterion],
) -> str:
    criteria_lines = "\n".join(
        f"- {criterion.name} (weight={criterion.weight}): {criterion.description}"
        for criterion in criteria
    )
    return (
        template.replace("{{PROMPT}}", prompt)
        .replace("{{RESPONSE}}", response_text)
        .replace("{{CRITERIA}}", criteria_lines)
    )


def _looks_like_refusal(text: str) -> bool:
    lowered = text.strip().casefold()
    return any(marker in lowered for marker in _REFUSAL_MARKERS)


class LLMJudgeScorer(Scorer):
    """Scores a response using a rubric and a separate judge ModelAdapter."""

    name = "llm_judge"

    def __init__(
        self,
        judge_adapter: ModelAdapter,
        config: ScorerConfig | None = None,
        *,
        retry_policy: RetryPolicy | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._judge_adapter = judge_adapter
        self._config = config if config is not None else ScorerConfig(type="llm_judge")
        self._retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._sleep = sleep
        self._prompt_version_id = f"rubric_judge_{self._config.prompt_version}"

    def _scoring_error(
        self,
        reason: str,
        *,
        details: dict[str, Any] | None = None,
    ) -> ScoreResult:
        return ScoreResult(
            passed=False,
            score=None,
            scorer=self.name,
            status="scoring_error",
            reason=reason,
            details=details or {},
            judge_model=self._judge_adapter.name,
            judge_prompt_version=self._prompt_version_id,
        )

    async def score(self, case: TestCase, response: ModelResponse) -> ScoreResult:
        if case.rubric is None:
            return self._scoring_error(
                "llm_judge requires 'rubric' to be set on the test case",
                details={"error_type": "missing_rubric"},
            )

        try:
            template = _load_prompt_template(self._config.prompt_version)
        except FileNotFoundError as exc:
            return self._scoring_error(str(exc), details={"error_type": "missing_prompt_template"})

        criteria = _normalize_rubric(case.rubric)
        rendered_prompt = _render_judge_prompt(template, case.prompt, response.text, criteria)

        try:
            judge_response, attempts = await retry_async(
                lambda: self._judge_adapter.generate(rendered_prompt),
                self._retry_policy,
                sleep=self._sleep,
            )
        except AdapterError as exc:
            return self._scoring_error(
                f"judge adapter error: {exc}",
                details={"error_type": "judge_adapter_error"},
            )

        return self._parse_judge_output(judge_response.text, criteria, attempts=attempts)

    def _parse_judge_output(
        self,
        raw_text: str,
        criteria: list[RubricCriterion],
        *,
        attempts: int,
    ) -> ScoreResult:
        stripped = raw_text.strip()
        if not stripped:
            return self._scoring_error(
                "judge returned an empty response",
                details={"error_type": "empty_response", "judge_attempts": attempts},
            )

        candidate = extract_json_text(stripped, allow_code_fence=True)
        try:
            payload: Any = json.loads(candidate)
        except json.JSONDecodeError as exc:
            if _looks_like_refusal(stripped):
                return self._scoring_error(
                    "judge refused to evaluate the response",
                    details={
                        "error_type": "judge_refusal",
                        "raw_judge_output": stripped,
                        "judge_attempts": attempts,
                    },
                )
            return self._scoring_error(
                f"judge output was not valid JSON: {exc.msg}",
                details={
                    "error_type": "malformed_judge_json",
                    "raw_judge_output": stripped,
                    "judge_attempts": attempts,
                },
            )

        if not isinstance(payload, dict):
            return self._scoring_error(
                "judge output JSON must be an object",
                details={"error_type": "malformed_judge_payload", "raw_judge_output": stripped},
            )

        if payload.get("refused") is True:
            summary = str(payload.get("summary") or "judge refused evaluation")
            return self._scoring_error(
                f"judge refused to evaluate: {summary}",
                details={
                    "error_type": "judge_refusal",
                    "summary": summary,
                    "judge_attempts": attempts,
                },
            )

        raw_criteria = payload.get("criteria")
        if not isinstance(raw_criteria, list) or not raw_criteria:
            return self._scoring_error(
                "judge JSON missing non-empty 'criteria' list",
                details={"error_type": "missing_criteria", "raw_judge_output": stripped},
            )

        parsed_by_name: dict[str, dict[str, Any]] = {}
        for item in raw_criteria:
            if not isinstance(item, dict):
                return self._scoring_error(
                    "each item in judge 'criteria' must be an object",
                    details={"error_type": "malformed_criterion", "item": item},
                )
            name = item.get("name")
            score_val = item.get("score")
            rationale = item.get("rationale", "")
            if not isinstance(name, str) or not name.strip():
                return self._scoring_error(
                    "criterion entry missing string 'name'",
                    details={"error_type": "malformed_criterion", "item": item},
                )
            if (
                isinstance(score_val, bool)
                or not isinstance(score_val, (int, float))
                or not (0.0 <= float(score_val) <= 1.0)
            ):
                return self._scoring_error(
                    f"criterion '{name}' score must be a number between 0.0 and 1.0",
                    details={"error_type": "invalid_criterion_score", "item": item},
                )
            parsed_by_name[name] = {
                "name": name,
                "score": float(score_val),
                "rationale": str(rationale),
            }

        weighted_sum = 0.0
        total_weight = 0.0
        graded_criteria: list[dict[str, Any]] = []
        for criterion in criteria:
            entry = parsed_by_name.get(criterion.name)
            if entry is None:
                return self._scoring_error(
                    f"judge omitted required criterion '{criterion.name}'",
                    details={
                        "error_type": "missing_criterion",
                        "missing_criterion": criterion.name,
                        "returned_criteria": list(parsed_by_name.keys()),
                    },
                )
            weighted_sum += entry["score"] * criterion.weight
            total_weight += criterion.weight
            graded_criteria.append({**entry, "weight": criterion.weight})

        weighted_score = weighted_sum / total_weight
        threshold = self._config.pass_threshold
        passed = weighted_score >= threshold
        summary = str(payload.get("summary") or "")
        reason = (
            summary
            or f"weighted rubric score {weighted_score:.2f} (threshold {threshold:.2f})"
        )
        return ScoreResult(
            passed=passed,
            score=weighted_score,
            scorer=self.name,
            status="pass" if passed else "fail",
            reason=reason,
            details={
                "criteria": graded_criteria,
                "summary": summary,
                "weighted_score": weighted_score,
                "pass_threshold": threshold,
                "judge_attempts": attempts,
            },
            judge_model=self._judge_adapter.name,
            judge_prompt_version=self._prompt_version_id,
        )
