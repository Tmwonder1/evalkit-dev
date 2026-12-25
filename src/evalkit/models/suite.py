"""Pydantic models for evaluation suites and test cases."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ScorerType = Literal["exact_match", "regex"]


class ScorerConfig(BaseModel):
    """Configuration for a scorer attached to a suite or individual case."""

    model_config = ConfigDict(extra="forbid")

    type: ScorerType = "exact_match"
    case_sensitive: bool = True
    strip: bool = True
    multiline: bool = False
    dotall: bool = False

    @model_validator(mode="before")
    @classmethod
    def _coerce_shorthand(cls, value: Any) -> Any:
        if isinstance(value, str):
            return {"type": value}
        return value


class TestCase(BaseModel):
    """A single evaluation prompt with its expected output or rubric."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    prompt: str = Field(min_length=1)
    expected: str | None = None
    rubric: str | None = None
    tags: list[str] = Field(default_factory=list)
    scorer: ScorerConfig | None = None

    @model_validator(mode="after")
    def _require_expected_or_rubric(self) -> TestCase:
        if self.expected is None and self.rubric is None:
            raise ValueError("must provide at least one of 'expected' or 'rubric'")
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
