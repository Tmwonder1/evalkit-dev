"""Async suite runner with semaphore concurrency limiting and retries."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime

from pydantic import BaseModel, Field

from evalkit.adapters.base import AdapterError, ModelAdapter
from evalkit.models.results import CaseResult, RunResult
from evalkit.models.suite import Suite, TestCase
from evalkit.runner.retry import RetryPolicy, retry_async
from evalkit.scorers import get_scorer


class RunnerConfig(BaseModel):
    """Execution parameters for SuiteRunner."""

    concurrency: int = Field(default=5, ge=1)
    retry_policy: RetryPolicy = Field(default_factory=RetryPolicy)


class SuiteRunner:
    """Executes all test cases in a Suite asynchronously against a ModelAdapter."""

    def __init__(
        self,
        adapter: ModelAdapter,
        config: RunnerConfig | None = None,
        *,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._adapter = adapter
        self._config = config if config is not None else RunnerConfig()
        self._sleep = sleep

    async def run(self, suite: Suite) -> RunResult:
        """Run every case in ``suite`` while preserving original case order."""
        started_at = datetime.now(UTC)
        semaphore = asyncio.Semaphore(self._config.concurrency)

        tasks = [self._run_case(suite, case, semaphore) for case in suite.cases]
        results = list(await asyncio.gather(*tasks))

        finished_at = datetime.now(UTC)
        return RunResult(
            suite_name=suite.name,
            model=self._adapter.name,
            started_at=started_at,
            finished_at=finished_at,
            results=results,
        )

    async def _run_case(
        self,
        suite: Suite,
        case: TestCase,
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
                    attempts=attempts,
                    error=str(exc),
                )

            scorer = get_scorer(suite.resolve_scorer(case))
            score_result = await scorer.score(case, response)
            return CaseResult(
                case_id=case.id,
                prompt=case.prompt,
                expected=case.expected,
                output=response.text,
                score_result=score_result,
                latency_ms=response.latency_ms,
                attempts=attempts,
            )
