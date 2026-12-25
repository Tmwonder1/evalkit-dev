"""YAML loader for evaluation suites with structured validation errors."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from evalkit.models.suite import Suite


class SuiteLoadError(Exception):
    """Raised when a suite YAML file cannot be read or fails validation."""

    def __init__(self, path: Path, message: str) -> None:
        self.path = path
        super().__init__(f"Failed to load suite '{path}': {message}")


def _format_yaml_error(exc: yaml.YAMLError) -> str:
    mark = getattr(exc, "problem_mark", None)
    problem = getattr(exc, "problem", None) or str(exc)
    if mark is not None:
        return f"invalid YAML at line {mark.line + 1}, column {mark.column + 1}: {problem}"
    return f"invalid YAML: {problem}"


def _format_validation_error(exc: ValidationError) -> str:
    lines: list[str] = ["validation error(s):"]
    for error in exc.errors():
        loc = ".".join(str(part) for part in error["loc"]) or "<root>"
        lines.append(f"  - {loc}: {error['msg']}")
    return "\n".join(lines)


def load_suite(path: str | Path) -> Suite:
    """Load and validate an evaluation suite from a YAML file."""
    suite_path = Path(path)

    if not suite_path.exists():
        raise SuiteLoadError(suite_path, "file does not exist")
    if not suite_path.is_file():
        raise SuiteLoadError(suite_path, "path is not a file")

    try:
        raw_text = suite_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise SuiteLoadError(suite_path, f"could not read file: {exc}") from exc

    try:
        raw_data: Any = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise SuiteLoadError(suite_path, _format_yaml_error(exc)) from exc

    if not isinstance(raw_data, dict):
        raise SuiteLoadError(
            suite_path,
            f"expected a YAML mapping at the root, got {type(raw_data).__name__}",
        )

    try:
        return Suite.model_validate(raw_data)
    except ValidationError as exc:
        raise SuiteLoadError(suite_path, _format_validation_error(exc)) from exc
