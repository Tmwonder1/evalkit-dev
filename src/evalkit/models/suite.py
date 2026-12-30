"""Pydantic models for evaluation suites and test cases."""

from __future__ import annotations

import hashlib
import json
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ScorerType = Literal["exact_match", "regex", "json_schema", "llm_judge", "code_exec"]


class RubricCriterion(BaseModel):
    """A single weighted evaluation criterion used by the LLM-as-judge scorer."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    weight: float = Field(default=1.0, gt=0.0)


class CodeTestConfig(BaseModel):
    """Configuration for sandboxed code-execution test cases."""

    model_config = ConfigDict(extra="forbid")

    language: Literal["python"] = "python"
    tests: str = Field(min_length=1)
    timeout_seconds: float = Field(default=5.0, gt=0.0, le=60.0)
    memory_mb: int = Field(default=256, ge=32, le=4096)
    cpus: float = Field(default=1.0, gt=0.0, le=8.0)
    pids_limit: int = Field(default=64, ge=8, le=1024)


class ScorerConfig(BaseModel):
    """Configuration for a scorer attached to a suite or individual case."""

    model_config = ConfigDict(extra="forbid")

    type: ScorerType = "exact_match"
    case_sensitive: bool = True
    strip: bool = True
    multiline: bool = False
    dotall: bool = False
    extract_json_block: bool = True
    pass_threshold: float = Field(default=0.7, ge=0.0, le=1.0)
    judge_model: str | None = None
    prompt_version: str = "v1"

    @model_validator(mode="before")
    @classmethod
    def _coerce_shorthand(cls, value: Any) -> Any:
        if isinstance(value, str):
            return {"type": value}
        return value


class TestCase(BaseModel):
    """A single evaluation prompt with its expected output, rubric, schema, or code test."""

    __test__: ClassVar[bool] = False

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    prompt: str = Field(min_length=1)
    expected: str | None = None
    rubric: list[RubricCriterion] | str | None = None
    json_schema: dict[str, Any] | None = None
    code_test: CodeTestConfig | None = None
    tags: list[str] = Field(default_factory=list)
    scorer: ScorerConfig | None = None

    @model_validator(mode="after")
    def _require_target(self) -> TestCase:
        if (
            self.expected is None
            and self.rubric is None
            and self.json_schema is None
            and self.code_test is None
        ):
            raise ValueError(
                "must provide at least one of 'expected', 'rubric', 'json_schema', or 'code_test'"
            )
        if isinstance(self.rubric, list) and len(self.rubric) == 0:
            raise ValueError("'rubric' list must contain at least one criterion")
        return self


class Suite(BaseModel):
    """A collection of test cases evaluated together against a model."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    description: str = ""
    default_scorer: ScorerConfig = Field(default_factory=ScorerConfig)
    cases: list[TestCase] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_case_ids(self) -> Suite:
        seen: set[str] = set()
        duplicates: list[str] = []
        for case in self.cases:
            if case.id in seen and case.id not in duplicates:
                duplicates.append(case.id)
            seen.add(case.id)
        if duplicates:
            dup_str = ", ".join(duplicates)
            raise ValueError(f"duplicate case id(s): {dup_str}")
        return self

    def resolve_scorer(self, case: TestCase) -> ScorerConfig:
        """Return the effective scorer config for a case."""
        return case.scorer if case.scorer is not None else self.default_scorer

    def content_hash(self) -> str:
        """Return a deterministic SHA-256 hex digest of this suite's canonical content."""
        canonical = json.dumps(
            self.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
