"""Abstract sandbox runner interface and request/result models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Literal

from pydantic import BaseModel, Field

SandboxOutcome = Literal["ok", "test_failure", "timeout", "oom", "sandbox_error"]


class SandboxRequest(BaseModel):
    """Untrusted code and test payload to execute inside a sandbox."""

    code: str
    tests: str
    language: Literal["python"] = "python"
    timeout_seconds: float = Field(default=5.0, gt=0.0, le=60.0)
    memory_mb: int = Field(default=256, ge=32, le=4096)
    cpus: float = Field(default=1.0, gt=0.0, le=8.0)
    pids_limit: int = Field(default=64, ge=8, le=1024)
    max_output_bytes: int = Field(default=65_536, ge=1024)


class SandboxResult(BaseModel):
    """Normalized execution result produced by a SandboxRunner."""

    outcome: SandboxOutcome
    exit_code: int | None = None
    stdout: str = ""
    stderr: str = ""
    stdout_truncated: bool = False
    stderr_truncated: bool = False
    duration_ms: float = 0.0
    tests_passed: int = 0
    tests_failed: int = 0
    error_message: str | None = None


class SandboxRunner(ABC):
    """Common async interface for isolated code-execution backends."""

    @abstractmethod
    async def execute(self, request: SandboxRequest) -> SandboxResult:
        """Execute untrusted code and tests in isolation and return the result."""
