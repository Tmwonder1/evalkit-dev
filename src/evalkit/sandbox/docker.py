"""Hardened Docker-based sandbox runner for untrusted Python code."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

from evalkit.sandbox.base import SandboxOutcome, SandboxRequest, SandboxResult, SandboxRunner

DEFAULT_PYTHON_IMAGE = "python:3.12-slim"
_SUMMARY_PREFIX = "__EVALKIT_SUMMARY__:"
_READ_CHUNK_SIZE = 4096

# Fixed harness executed inside the container; never interpolated with model output.
_HARNESS_SCRIPT = """\
import importlib.util
import inspect
import json
import sys
import traceback

SUMMARY_PREFIX = "__EVALKIT_SUMMARY__:"

sys.path.insert(0, "/workspace")

def _run() -> int:
    passed = 0
    failed = 0
    try:
        spec = importlib.util.spec_from_file_location(
            "test_solution", "/workspace/test_solution.py"
        )
        if spec is None or spec.loader is None:
            raise RuntimeError("Could not load test_solution.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except BaseException:
        traceback.print_exc()
        print(f"{SUMMARY_PREFIX}{json.dumps({'passed': 0, 'failed': 1})}", flush=True)
        return 1

    test_funcs = [
        (name, obj)
        for name, obj in inspect.getmembers(module, inspect.isfunction)
        if name.startswith("test_") and obj.__module__ == module.__name__
    ]
    if not test_funcs:
        print(f"{SUMMARY_PREFIX}{json.dumps({'passed': 1, 'failed': 0})}", flush=True)
        return 0

    for name, func in test_funcs:
        try:
            func()
            passed += 1
        except BaseException:
            failed += 1
            print(f"FAIL: {name}", file=sys.stderr)
            traceback.print_exc()

    print(f"{SUMMARY_PREFIX}{json.dumps({'passed': passed, 'failed': failed})}", flush=True)
    return 0 if failed == 0 else 1

sys.exit(_run())
"""


def is_docker_available(docker_bin: str = "docker") -> bool:
    """Return True if the Docker CLI is installed and the daemon responds."""
    try:
        completed = subprocess.run(
            [docker_bin, "info"],
            capture_output=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return completed.returncode == 0


async def _read_bounded(
    stream: asyncio.StreamReader | None,
    max_bytes: int,
) -> tuple[str, bool]:
    """Read at most ``max_bytes`` from ``stream`` while draining the rest to avoid deadlocks."""
    if stream is None:
        return "", False

    chunks: list[bytes] = []
    stored = 0
    truncated = False

    while True:
        chunk = await stream.read(_READ_CHUNK_SIZE)
        if not chunk:
            break
        remaining = max_bytes - stored
        if remaining > 0:
            if len(chunk) > remaining:
                chunks.append(chunk[:remaining])
                stored += remaining
                truncated = True
            else:
                chunks.append(chunk)
                stored += len(chunk)
        else:
            truncated = True

    return b"".join(chunks).decode("utf-8", errors="replace"), truncated


def _parse_summary(stdout: str) -> tuple[str, int, int]:
    """Extract and strip the harness JSON summary marker from stdout."""
    cleaned_lines: list[str] = []
    passed = 0
    failed = 0

    for line in stdout.splitlines():
        if line.startswith(_SUMMARY_PREFIX):
            raw_json = line.removeprefix(_SUMMARY_PREFIX).strip()
            try:
                data = json.loads(raw_json)
            except json.JSONDecodeError:
                cleaned_lines.append(line)
                continue
            if isinstance(data, dict):
                passed = int(data.get("passed", 0))
                failed = int(data.get("failed", 0))
                continue
        cleaned_lines.append(line)

    cleaned = "\n".join(cleaned_lines)
    return cleaned, passed, failed


class DockerSandboxRunner(SandboxRunner):
    """Runs untrusted Python code inside a throwaway hardened Docker container."""

    def __init__(
        self,
        *,
        image: str = DEFAULT_PYTHON_IMAGE,
        docker_bin: str = "docker",
    ) -> None:
        self._image = image
        self._docker_bin = docker_bin

    def _build_command(
        self,
        *,
        container_name: str,
        workdir: Path,
        request: SandboxRequest,
    ) -> list[str]:
        """Build the argument list for ``docker run`` without any shell interpolation."""
        return [
            self._docker_bin,
            "run",
            "--name",
            container_name,
            "--network",
            "none",
            "--read-only",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,size=64m",
            "--user",
            "65534:65534",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges:true",
            "--cpus",
            str(request.cpus),
            "--memory",
            f"{request.memory_mb}m",
            "--memory-swap",
            f"{request.memory_mb}m",
            "--pids-limit",
            str(request.pids_limit),
            "-v",
            f"{workdir}:/workspace:ro",
            "-w",
            "/workspace",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-e",
            "HOME=/tmp",
            self._image,
            "python3",
            "/workspace/_evalkit_runner.py",
        ]

    async def _inspect_oom_killed(self, container_name: str) -> bool:
        try:
            proc = await asyncio.create_subprocess_exec(
                self._docker_bin,
                "inspect",
                "--format",
                "{{.State.OOMKilled}}",
                container_name,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
            stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=5.0)
        except (OSError, TimeoutError):
            return False
        return stdout.decode("utf-8", errors="replace").strip().casefold() == "true"

    async def _remove_container(self, container_name: str) -> None:
        try:
            proc = await asyncio.create_subprocess_exec(
                self._docker_bin,
                "rm",
                "-f",
                container_name,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await asyncio.wait_for(proc.wait(), timeout=10.0)
        except (OSError, TimeoutError):
            return

    async def execute(self, request: SandboxRequest) -> SandboxResult:
        """Execute Python code and tests in a throwaway Docker container."""
        container_name = f"evalkit-sbx-{uuid.uuid4().hex}"
        started = time.perf_counter()

        with tempfile.TemporaryDirectory(prefix="evalkit-sbx-") as tmpdir_str:
            workdir = Path(tmpdir_str)
            # Ensure non-root UID 65534 (nobody) inside the read-only bind mount can read files.
            os.chmod(workdir, 0o755)
            files_to_write = {
                "solution.py": request.code,
                "test_solution.py": request.tests,
                "_evalkit_runner.py": _HARNESS_SCRIPT,
            }
            for filename, content in files_to_write.items():
                file_path = workdir / filename
                file_path.write_text(content, encoding="utf-8")
                os.chmod(file_path, 0o644)

            cmd = self._build_command(
                container_name=container_name,
                workdir=workdir,
                request=request,
            )

            try:
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
            except FileNotFoundError as exc:
                duration_ms = (time.perf_counter() - started) * 1000.0
                return SandboxResult(
                    outcome="sandbox_error",
                    duration_ms=duration_ms,
                    error_message=f"Docker CLI not found: {exc}",
                )
            except OSError as exc:
                duration_ms = (time.perf_counter() - started) * 1000.0
                return SandboxResult(
                    outcome="sandbox_error",
                    duration_ms=duration_ms,
                    error_message=f"Failed to start Docker container: {exc}",
                )

            try:
                stdout_task = asyncio.create_task(
                    _read_bounded(proc.stdout, request.max_output_bytes)
                )
                stderr_task = asyncio.create_task(
                    _read_bounded(proc.stderr, request.max_output_bytes)
                )
                try:
                    await asyncio.wait_for(proc.wait(), timeout=request.timeout_seconds)
                except TimeoutError:
                    proc.kill()
                    await self._remove_container(container_name)
                    await asyncio.gather(stdout_task, stderr_task, return_exceptions=True)
                    duration_ms = (time.perf_counter() - started) * 1000.0
                    return SandboxResult(
                        outcome="timeout",
                        exit_code=None,
                        duration_ms=duration_ms,
                        error_message=f"execution exceeded {request.timeout_seconds}s timeout",
                    )

                raw_stdout, stdout_truncated = await stdout_task
                raw_stderr, stderr_truncated = await stderr_task
                exit_code = proc.returncode
                duration_ms = (time.perf_counter() - started) * 1000.0

                if exit_code == 137 and await self._inspect_oom_killed(container_name):
                    return SandboxResult(
                        outcome="oom",
                        exit_code=exit_code,
                        stdout=raw_stdout,
                        stderr=raw_stderr,
                        stdout_truncated=stdout_truncated,
                        stderr_truncated=stderr_truncated,
                        duration_ms=duration_ms,
                        error_message=f"container exceeded {request.memory_mb}MB memory limit",
                    )

                cleaned_stdout, tests_passed, tests_failed = _parse_summary(raw_stdout)

                if exit_code in {125, 126, 127} and tests_passed == 0 and tests_failed == 0:
                    return SandboxResult(
                        outcome="sandbox_error",
                        exit_code=exit_code,
                        stdout=cleaned_stdout,
                        stderr=raw_stderr,
                        stdout_truncated=stdout_truncated,
                        stderr_truncated=stderr_truncated,
                        duration_ms=duration_ms,
                        error_message=raw_stderr.strip() or f"docker exited with code {exit_code}",
                    )

                outcome: SandboxOutcome = (
                    "ok" if exit_code == 0 and tests_failed == 0 else "test_failure"
                )
                return SandboxResult(
                    outcome=outcome,
                    exit_code=exit_code,
                    stdout=cleaned_stdout,
                    stderr=raw_stderr,
                    stdout_truncated=stdout_truncated,
                    stderr_truncated=stderr_truncated,
                    duration_ms=duration_ms,
                    tests_passed=tests_passed,
                    tests_failed=tests_failed,
                )
            finally:
                await self._remove_container(container_name)
