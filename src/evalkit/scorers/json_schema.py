"""JSON Schema validity scorer implementation."""

from __future__ import annotations

import json
import re
from typing import Any

from jsonschema import Draft202012Validator, SchemaError, ValidationError

from evalkit.models.results import ModelResponse, ScoreResult
from evalkit.models.suite import ScorerConfig, TestCase
from evalkit.scorers.base import Scorer

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*\n?(.*?)\n?```", re.DOTALL | re.IGNORECASE)


def extract_json_text(raw_text: str, *, allow_code_fence: bool = True) -> str:
    """Extract JSON payload text, optionally stripping markdown code fences."""
    stripped = raw_text.strip()
    if allow_code_fence and (match := _CODE_FENCE_RE.search(stripped)):
        return match.group(1).strip()
    return stripped


class JsonSchemaScorer(Scorer):
    """Validates model output as JSON against a case's JSON Schema (Draft 2020-12)."""

    name = "json_schema"

    def __init__(self, config: ScorerConfig | None = None) -> None:
        self._config = config if config is not None else ScorerConfig(type="json_schema")

    async def score(self, case: TestCase, response: ModelResponse) -> ScoreResult:
        if case.json_schema is None:
            return ScoreResult(
                passed=False,
                score=0.0,
                scorer=self.name,
                status="fail",
                reason="json_schema requires 'json_schema' to be set on the test case",
                details={"error_type": "missing_schema"},
            )

        try:
            Draft202012Validator.check_schema(case.json_schema)
        except SchemaError as exc:
            return ScoreResult(
                passed=False,
                score=None,
                scorer=self.name,
                status="scoring_error",
                reason=f"invalid JSON schema definition: {exc.message}",
                details={"error_type": "invalid_schema", "message": exc.message},
            )

        candidate = extract_json_text(
            response.text,
            allow_code_fence=self._config.extract_json_block,
        )
        try:
            parsed: Any = json.loads(candidate)
        except json.JSONDecodeError as exc:
            return ScoreResult(
                passed=False,
                score=0.0,
                scorer=self.name,
                status="fail",
                reason=f"output is not valid JSON: {exc.msg}",
                details={
                    "error_type": "json_parse_error",
                    "message": exc.msg,
                    "line": exc.lineno,
                    "column": exc.colno,
                },
            )

        validator = Draft202012Validator(case.json_schema)
        try:
            validator.validate(parsed)
        except ValidationError as exc:
            error_path = ".".join(str(part) for part in exc.absolute_path) or "<root>"
            return ScoreResult(
                passed=False,
                score=0.0,
                scorer=self.name,
                status="fail",
                reason=f"JSON schema validation failed at {error_path}: {exc.message}",
                details={
                    "error_type": "schema_validation_error",
                    "error_path": error_path,
                    "validator": exc.validator,
                    "message": exc.message,
                },
            )

        return ScoreResult(
            passed=True,
            score=1.0,
            scorer=self.name,
            status="pass",
            reason="output matched JSON schema",
            details={"parsed": parsed},
        )
