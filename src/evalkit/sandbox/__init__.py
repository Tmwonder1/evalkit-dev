"""Sandboxed code-execution interfaces and implementations."""

from evalkit.sandbox.base import SandboxOutcome, SandboxRequest, SandboxResult, SandboxRunner
from evalkit.sandbox.docker import DEFAULT_PYTHON_IMAGE, DockerSandboxRunner, is_docker_available
from evalkit.sandbox.fake import FakeSandboxRunner

__all__ = [
    "DEFAULT_PYTHON_IMAGE",
    "DockerSandboxRunner",
    "FakeSandboxRunner",
    "SandboxOutcome",
    "SandboxRequest",
    "SandboxResult",
    "SandboxRunner",
    "is_docker_available",
]
