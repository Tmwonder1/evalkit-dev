"""Deterministic fake sandbox runner for unit tests."""

from __future__ import annotations

from collections.abc import Callable

from evalkit.sandbox.base import SandboxRequest, SandboxResult, SandboxRunner


class FakeSandboxRunner(SandboxRunner):
    """In-memory sandbox double that records requests without invoking Docker."""

    def __init__(
        self,
        handler: Callable[[SandboxRequest], SandboxResult] | None = None,
        default_result: SandboxResult | None = None,
    ) -> None:
        self._handler = handler
        self._default_result = default_result
        self.requests: list[SandboxRequest] = []

    async def execute(self, request: SandboxRequest) -> SandboxResult:
        self.requests.append(request)
        if self._handler is not None:
            return self._handler(request)
        if self._default_result is not None:
            return self._default_result
        return SandboxResult(outcome="ok", exit_code=0, tests_passed=1, tests_failed=0)
