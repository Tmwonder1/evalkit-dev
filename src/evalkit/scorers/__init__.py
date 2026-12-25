"""Scorer interfaces, built-in implementations, and registry."""

from __future__ import annotations

from evalkit.adapters.base import ModelAdapter
from evalkit.models.suite import ScorerConfig
from evalkit.sandbox.base import SandboxRunner
from evalkit.sandbox.docker import DockerSandboxRunner
from evalkit.scorers.base import Scorer
from evalkit.scorers.code_exec import CodeExecScorer
from evalkit.scorers.exact_match import ExactMatchScorer
from evalkit.scorers.json_schema import JsonSchemaScorer
from evalkit.scorers.llm_judge import LLMJudgeScorer
from evalkit.scorers.regex import RegexScorer

_SCORER_NAMES = frozenset(
    {
        ExactMatchScorer.name,
        RegexScorer.name,
        JsonSchemaScorer.name,
        LLMJudgeScorer.name,
        CodeExecScorer.name,
    }
)


def get_scorer(
    config: ScorerConfig,
    *,
    judge_adapter: ModelAdapter | None = None,
    sandbox_runner: SandboxRunner | None = None,
) -> Scorer:
    """Instantiate a scorer for the given ScorerConfig."""
    if config.type not in _SCORER_NAMES:
        raise ValueError(f"Unknown scorer type: {config.type!r}")
    if config.type == ExactMatchScorer.name:
        return ExactMatchScorer(config)
    if config.type == RegexScorer.name:
        return RegexScorer(config)
    if config.type == JsonSchemaScorer.name:
        return JsonSchemaScorer(config)
    if config.type == CodeExecScorer.name:
        runner = sandbox_runner if sandbox_runner is not None else DockerSandboxRunner()
        return CodeExecScorer(sandbox_runner=runner, config=config)
    if judge_adapter is None:
        raise ValueError(
            "llm_judge scorer requires a judge adapter (pass --judge-model on the CLI)"
        )
    return LLMJudgeScorer(judge_adapter=judge_adapter, config=config)


__all__ = [
    "CodeExecScorer",
    "ExactMatchScorer",
    "JsonSchemaScorer",
    "LLMJudgeScorer",
    "RegexScorer",
    "Scorer",
    "get_scorer",
]
