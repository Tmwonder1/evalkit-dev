"""In-process asyncio background worker for executing queued evaluation runs.

Known limitations:
  - Single-process only: tasks live in this process's memory and are not shared
    across multiple workers/replicas.
  - Crashed runs cannot be resumed; startup recovery marks any run left in
    ``running`` or ``queued`` as ``failed`` with an explanatory ``status_reason``.
  - Shares CPU/memory with the FastAPI HTTP server.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, Protocol
from uuid import UUID

from starlette.concurrency import run_in_threadpool

from evalkit.adapters.base import ModelAdapter
from evalkit.models.results import AdapterParams, RunResult, RunStatus
from evalkit.models.suite import Suite
from evalkit.runner import RunnerConfig, SuiteRunner
from evalkit.sandbox.base import SandboxRunner

logger = logging.getLogger("evalkit.api.worker")


class WorkerRunStore(Protocol):
    """Minimal persistence contract required by RunWorker."""

    def update_run_status(
        self,
        run_id: UUID,
        status: RunStatus,
        *,
        reason: str | None = None,
        finished_at: datetime | None = None,
    ) -> bool: ...

    def complete_run(
        self,
        run_id: UUID,
        run_result: RunResult,
        *,
        final_status: RunStatus = "succeeded",
        status_reason: str | None = None,
    ) -> RunResult: ...


AdapterFactory = Callable[..., ModelAdapter]
SandboxFactory = Callable[[], SandboxRunner]


class RunWorker:
    """Schedules, tracks, and cancels background SuiteRunner tasks."""

    def __init__(
        self,
        *,
        run_repo: WorkerRunStore,
        adapter_factory: AdapterFactory,
        sandbox_factory: SandboxFactory,
    ) -> None:
        self._run_repo = run_repo
        self._adapter_factory = adapter_factory
        self._sandbox_factory = sandbox_factory
        self._tasks: dict[UUID, asyncio.Task[None]] = {}
        self._cancelled: set[UUID] = set()

    def submit(
        self,
        *,
        run_id: UUID,
        suite: Suite,
        model_spec: str,
        runner_config: RunnerConfig,
        adapter_params: AdapterParams,
        judge_model: str | None = None,
    ) -> None:
        """Start executing ``run_id`` outside the HTTP request cycle."""
        task = asyncio.create_task(
            self._execute(
                run_id=run_id,
                suite=suite,
                model_spec=model_spec,
                runner_config=runner_config,
                adapter_params=adapter_params,
                judge_model=judge_model,
            ),
            name=f"evalkit-run-{run_id}",
        )
        self._tasks[run_id] = task
        task.add_done_callback(lambda _t: self._cleanup(run_id))

    def _cleanup(self, run_id: UUID) -> None:
        self._tasks.pop(run_id, None)
        self._cancelled.discard(run_id)

    def cancel(self, run_id: UUID) -> bool:
        """Request cancellation for an active run task."""
        self._cancelled.add(run_id)
        task = self._tasks.get(run_id)
        if task is None or task.done():
            return False
        task.cancel()
        return True

    async def shutdown(self) -> None:
        """Cancel and await all in-flight tasks during application shutdown."""
        pending = list(self._tasks.values())
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    def _build_adapter(self, model_spec: str, params: AdapterParams | None = None) -> ModelAdapter:
        if params is not None:
            return self._adapter_factory(model_spec, params=params)
        return self._adapter_factory(model_spec)

    async def _execute(
        self,
        *,
        run_id: UUID,
        suite: Suite,
        model_spec: str,
        runner_config: RunnerConfig,
        adapter_params: AdapterParams,
        judge_model: str | None,
    ) -> None:
        try:
            await run_in_threadpool(self._run_repo.update_run_status, run_id, "running")
            adapter = self._build_adapter(model_spec, adapter_params)
            judge_adapter = self._build_adapter(judge_model) if judge_model else None
            sandbox_runner = self._sandbox_factory()

            async with adapter:
                if judge_adapter is not None:
                    async with judge_adapter:
                        runner = SuiteRunner(
                            adapter,
                            runner_config,
                            judge_adapter=judge_adapter,
                            sandbox_runner=sandbox_runner,
                        )
                        run_result = await runner.run(suite)
                else:
                    runner = SuiteRunner(
                        adapter,
                        runner_config,
                        sandbox_runner=sandbox_runner,
                    )
                    run_result = await runner.run(suite)

            if run_id in self._cancelled:
                await run_in_threadpool(
                    self._run_repo.update_run_status,
                    run_id,
                    "cancelled",
                    reason="Cancelled by request",
                    finished_at=datetime.now(UTC),
                )
                return

            final_status: RunStatus = "succeeded"
            status_reason: str | None = None
            if run_result.status == "failed":
                final_status = "failed"
                status_reason = "All cases failed with execution or scoring errors"
            elif run_result.status == "partial_error":
                final_status = "succeeded"
                status_reason = "Completed with some execution or scoring errors"

            await run_in_threadpool(
                self._run_repo.complete_run,
                run_id,
                run_result,
                final_status=final_status,
                status_reason=status_reason,
            )
            logger.info("Run finished", extra={"run_id": run_id})
        except asyncio.CancelledError:
            await run_in_threadpool(
                self._run_repo.update_run_status,
                run_id,
                "cancelled",
                reason="Cancelled by request",
                finished_at=datetime.now(UTC),
            )
            logger.info("Run cancelled", extra={"run_id": run_id})
            raise
        except Exception as exc:
            error_kwargs: dict[str, Any] = {
                "reason": f"{type(exc).__name__}: {exc}",
                "finished_at": datetime.now(UTC),
            }
            await run_in_threadpool(
                self._run_repo.update_run_status,
                run_id,
                "failed",
                **error_kwargs,
            )
            logger.exception("Run failed unexpectedly", extra={"run_id": run_id})
