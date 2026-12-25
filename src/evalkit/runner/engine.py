"""Async suite runner with semaphore concurrency limiting, retries, and repeats."""

from __future__ import annotations

import asyncio
import subprocess
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime

from pydantic import BaseModel, Field

from evalkit.adapters.base import AdapterError, ModelAdapter
from evalkit.models.results import CaseResult, RunResult, RunStatus, ScoreResult
from evalkit.models.suite import Suite, TestCase
from evalkit.runner.retry import RetryPolicy, retry_async
from evalkit.sandbox.base import SandboxRunner
from evalkit.scorers import get_scorer


def _detect_git_commit() -> str | None:
    """Return the current git commit SHA if running inside a git repository."""
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    sha = completed.stdout.strip()
    return sha if len(sha) == 40 else None


def _compute_run_status(results: list[CaseResult]) -> RunStatus:
    if not results:
        return "completed"
    error_count = sum(1 for item in results if item.error is not None or item.is_scoring_error)
    if error_count == 0:
        return "completed"
    if error_count == len(results):
        return "failed"
    return "partial_error"


class RunnerConfig(BaseModel):
    """Execution parameters for SuiteRunner."""

    concurrency: int = Field(default=5, ge=1)
    repeat: int = Field(default=1, ge=1)
    retry_policy: RetryPolicy = Field(default_factory=RetryPolicy)


class SuiteRunner:
    """Executes all test cases in a Suite asynchronously against a ModelAdapter."""

    def __init__(
        self,
        adapter: ModelAdapter,
        config: RunnerConfig | None = None,
        *,
        judge_adapter: ModelAdapter | None = None,
        sandbox_runner: SandboxRunner | None = None,
        git_commit: str | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._adapter = adapter
        self._config = config if config is not None else RunnerConfig()
        self._judge_adapter = judge_adapter
        self._sandbox_runner = sandbox_runner
        self._git_commit = git_commit if git_commit is not None else _detect_git_commit()
        self._sleep = sleep

    async def run(self, suite: Suite) -> RunResult:
        """Run every case in ``suite`` ``repeat`` times while preserving order."""
        started_at = datetime.now(UTC)
        semaphore = asyncio.Semaphore(self._config.concurrency)

        tasks = [
            self._run_case(suite, case, repeat_index, semaphore)
            for case in suite.cases
            for repeat_index in range(self._config.repeat)
        ]
        results = list(await asyncio.gather(*tasks))

        finished_at = datetime.now(UTC)
        return RunResult(
            suite_name=suite.name,
            suite_content_hash=suite.content_hash(),
            model=self._adapter.name,
            model_version=self._adapter.model_version,
            adapter_params=self._adapter.params.to_non_null_dict(),
            repeat_count=self._config.repeat,
            git_commit=self._git_commit,
            status=_compute_run_status(results),
            started_at=started_at,
            finished_at=finished_at,
            results=results,
        )

    async def _run_case(
        self,
        suite: Suite,
        case: TestCase,
        repeat_index: int,
        semaphore: asyncio.Semaphore,
    ) -> CaseResult:
        async with semaphore:
            try:
                response, attempts = await retry_async(
                    lambda: self._adapter.generate(case.prompt),
                    self._config.retry_policy,
                    sleep=self._sleep,
                )
            except AdapterError as exc:
                attempts = int(getattr(exc, "_evalkit_attempts", 1))
                return CaseResult(
                    case_id=case.id,
                    prompt=case.prompt,
                    expected=case.expected,
                    output=None,
                    score_result=None,
                    tags=list(case.tags),
                    repeat_index=repeat_index,
                    attempts=attempts,
                    error=str(exc),
                )

            scorer_config = suite.resolve_scorer(case)
            try:
                scorer = get_scorer(
                    scorer_config,
                    judge_adapter=self._judge_adapter,
                    sandbox_runner=self._sandbox_runner,
                )
                score_result = await scorer.score(case, response)
            except ValueError as exc:
                score_result = ScoreResult(
                    passed=False,
                    score=None,
                    scorer=scorer_config.type,
                    status="scoring_error",
                    reason=str(exc),
                    details={"error_type": "scorer_config_error"},
                )

            return CaseResult(
                case_id=case.id,
                prompt=case.prompt,
                expected=case.expected,
                output=response.text,
                score_result=score_result,
                tags=list(case.tags),
                repeat_index=repeat_index,
                latency_ms=response.latency_ms,
                usage=response.usage,
                attempts=attempts,
            )
