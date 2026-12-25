from __future__ import annotations

from pathlib import Path

import pytest

from evalkit.models.results import ModelResponse
from evalkit.models.suite import CodeTestConfig, ScorerConfig, TestCase
from evalkit.sandbox import (
    DockerSandboxRunner,
    FakeSandboxRunner,
    SandboxRequest,
    SandboxResult,
    is_docker_available,
)
from evalkit.scorers import CodeExecScorer, get_scorer


def _response(text: str) -> ModelResponse:
    return ModelResponse(text=text, model="mock", latency_ms=0.0)


def _code_case(tests: str = "def test_ok(): pass", timeout_seconds: float = 5.0) -> TestCase:
    return TestCase(
        id="c1",
        prompt="write code",
        code_test=CodeTestConfig(language="python", tests=tests, timeout_seconds=timeout_seconds),
    )


async def test_code_exec_scorer_pass_partial_fail_and_statuses() -> None:
    case = _code_case()

    # Pass
    fake_ok = FakeSandboxRunner(
        default_result=SandboxResult(
            outcome="ok", exit_code=0, tests_passed=3, tests_failed=0, duration_ms=120.0
        )
    )
    ok_res = await CodeExecScorer(fake_ok).score(case, _response("```python\nx = 1\n```"))
    assert ok_res.passed is True
    assert ok_res.status == "pass"
    assert ok_res.score == 1.0
    assert ok_res.details["tests_passed"] == 3
    assert len(fake_ok.requests) == 1

    # No code found (does not invoke sandbox)
    fake_unused = FakeSandboxRunner()
    no_code = await CodeExecScorer(fake_unused).score(case, _response("Sorry, no code here."))
    assert no_code.passed is False
    assert no_code.status == "no_code_found"
    assert no_code.score == 0.0
    assert fake_unused.requests == []

    # Partial test failure
    fake_fail = FakeSandboxRunner(
        default_result=SandboxResult(
            outcome="test_failure",
            exit_code=1,
            tests_passed=1,
            tests_failed=3,
            stderr="AssertionError",
            stderr_truncated=True,
        )
    )
    fail_res = await CodeExecScorer(fake_fail).score(case, _response("```python\nx = 1\n```"))
    assert fail_res.passed is False
    assert fail_res.status == "fail"
    assert fail_res.score == pytest.approx(0.25)
    assert fail_res.details["stderr_truncated"] is True

    # Timeout
    fake_timeout = FakeSandboxRunner(
        default_result=SandboxResult(outcome="timeout", error_message="timed out")
    )
    to_res = await CodeExecScorer(fake_timeout).score(
        case, _response("```python\nwhile True: pass\n```")
    )
    assert to_res.status == "timeout"
    assert to_res.score == 0.0

    # OOM
    fake_oom = FakeSandboxRunner(
        default_result=SandboxResult(outcome="oom", exit_code=137, error_message="OOM killed")
    )
    oom_res = await CodeExecScorer(fake_oom).score(case, _response("```python\na = [0]*10**9\n```"))
    assert oom_res.status == "oom"
    assert oom_res.score == 0.0

    # Sandbox error
    fake_err = FakeSandboxRunner(
        default_result=SandboxResult(outcome="sandbox_error", error_message="docker missing")
    )
    err_res = await CodeExecScorer(fake_err).score(case, _response("```python\nx = 1\n```"))
    assert err_res.status == "sandbox_error"
    assert err_res.score is None


def test_docker_command_sets_hard_limits_and_no_code_interpolation(tmp_path: Path) -> None:
    runner = DockerSandboxRunner(image="python:3.12-slim")
    malicious = "import os; os.system('echo INJECTED')"
    req = SandboxRequest(
        code=malicious,
        tests="def test_ok(): pass",
        timeout_seconds=2.0,
        memory_mb=128,
        cpus=0.5,
        pids_limit=32,
    )
    cmd = runner._build_command(container_name="evalkit-test", workdir=tmp_path, request=req)
    assert "--network" in cmd and cmd[cmd.index("--network") + 1] == "none"
    assert "--read-only" in cmd
    assert "--user" in cmd and cmd[cmd.index("--user") + 1] == "65534:65534"
    assert "--cap-drop" in cmd and cmd[cmd.index("--cap-drop") + 1] == "ALL"
    assert "--security-opt" in cmd and "no-new-privileges:true" in cmd
    assert "--memory" in cmd and cmd[cmd.index("--memory") + 1] == "128m"
    assert "--memory-swap" in cmd and cmd[cmd.index("--memory-swap") + 1] == "128m"
    assert "--cpus" in cmd and cmd[cmd.index("--cpus") + 1] == "0.5"
    assert "--pids-limit" in cmd and cmd[cmd.index("--pids-limit") + 1] == "32"
    assert all("INJECTED" not in arg for arg in cmd)


def test_get_scorer_returns_code_exec_scorer() -> None:
    scorer = get_scorer(ScorerConfig(type="code_exec"), sandbox_runner=FakeSandboxRunner())
    assert isinstance(scorer, CodeExecScorer)


@pytest.mark.docker
@pytest.mark.skipif(not is_docker_available(), reason="Docker daemon is not available")
async def test_docker_sandbox_enforces_limits() -> None:
    runner = DockerSandboxRunner()

    # Passing code
    ok = await runner.execute(
        SandboxRequest(
            code="def add(a, b):\n    return a + b\n",
            tests="from solution import add\ndef test_add(): assert add(2, 3) == 5\n",
            timeout_seconds=5.0,
        )
    )
    assert ok.outcome == "ok"
    assert ok.tests_passed == 1
    assert ok.tests_failed == 0

    # Timeout (infinite loop)
    timeout_res = await runner.execute(
        SandboxRequest(
            code="def spin():\n    while True:\n        pass\n",
            tests="from solution import spin\ndef test_spin(): spin()\n",
            timeout_seconds=1.5,
        )
    )
    assert timeout_res.outcome == "timeout"

    # Memory limit (OOM)
    oom_res = await runner.execute(
        SandboxRequest(
            code="def eat():\n    return bytearray(256 * 1024 * 1024)\n",
            tests="from solution import eat\ndef test_eat(): eat()\n",
            timeout_seconds=5.0,
            memory_mb=64,
        )
    )
    assert oom_res.outcome == "oom"

    # Network blocked
    net_res = await runner.execute(
        SandboxRequest(
            code=(
                "import socket\n"
                "def dial():\n"
                "    with socket.create_connection(('1.1.1.1', 80), timeout=1):\n"
                "        return True\n"
            ),
            tests="from solution import dial\ndef test_net(): assert dial() is True\n",
            timeout_seconds=5.0,
        )
    )
    assert net_res.outcome == "test_failure"
    assert net_res.tests_failed == 1
