"""Sandboxed code-execution scorer."""

from __future__ import annotations

from evalkit.models.results import ModelResponse, ScoreResult, ScoreStatus
from evalkit.models.suite import ScorerConfig, TestCase
from evalkit.sandbox.base import SandboxRequest, SandboxResult, SandboxRunner
from evalkit.scorers.base import Scorer
from evalkit.scorers.code_extract import extract_code


def _build_details(result: SandboxResult) -> dict[str, object]:
    return {
        "tests_passed": result.tests_passed,
        "tests_failed": result.tests_failed,
        "exit_code": result.exit_code,
        "duration_ms": result.duration_ms,
        "stdout": result.stdout,
        "stderr": result.stderr,
        "stdout_truncated": result.stdout_truncated,
        "stderr_truncated": result.stderr_truncated,
        "error_message": result.error_message,
    }


class CodeExecScorer(Scorer):
    """Extracts model code and executes it against case tests inside a SandboxRunner."""

    name = "code_exec"

    def __init__(
        self,
        sandbox_runner: SandboxRunner,
        config: ScorerConfig | None = None,
    ) -> None:
        self._sandbox_runner = sandbox_runner
        self._config = config if config is not None else ScorerConfig(type="code_exec")

    async def score(self, case: TestCase, response: ModelResponse) -> ScoreResult:
        if case.code_test is None:
            return ScoreResult(
                passed=False,
                score=0.0,
                scorer=self.name,
                status="fail",
                reason="code_exec requires 'code_test' to be set on the test case",
                details={"error_type": "missing_code_test"},
            )

        code = extract_code(response.text, language=case.code_test.language)
        if code is None:
            return ScoreResult(
                passed=False,
                score=0.0,
                scorer=self.name,
                status="no_code_found",
                reason=f"no {case.code_test.language} code found in model output",
                details={"error_type": "no_code_found", "language": case.code_test.language},
            )

        request = SandboxRequest(
            code=code,
            tests=case.code_test.tests,
            language=case.code_test.language,
            timeout_seconds=case.code_test.timeout_seconds,
            memory_mb=case.code_test.memory_mb,
            cpus=case.code_test.cpus,
            pids_limit=case.code_test.pids_limit,
        )
        result = await self._sandbox_runner.execute(request)
        details = _build_details(result)

        if result.outcome == "ok":
            return ScoreResult(
                passed=True,
                score=1.0,
                scorer=self.name,
                status="pass",
                reason=f"all {result.tests_passed} test(s) passed",
                details=details,
            )

        if result.outcome == "sandbox_error":
            return ScoreResult(
                passed=False,
                score=None,
                scorer=self.name,
                status="sandbox_error",
                reason=result.error_message or "sandbox execution error",
                details=details,
            )

        if result.outcome in {"timeout", "oom"}:
            status: ScoreStatus = "timeout" if result.outcome == "timeout" else "oom"
            default_reason = (
                "execution timed out" if status == "timeout" else "container exceeded memory limit"
            )
            return ScoreResult(
                passed=False,
                score=0.0,
                scorer=self.name,
                status=status,
                reason=result.error_message or default_reason,
                details=details,
            )

        total_tests = result.tests_passed + result.tests_failed
        partial_score = result.tests_passed / total_tests if total_tests > 0 else 0.0
        reason = (
            f"{result.tests_passed}/{total_tests} test(s) passed"
            if total_tests > 0
            else f"tests failed (exit code {result.exit_code})"
        )
        return ScoreResult(
            passed=False,
            score=partial_score,
            scorer=self.name,
            status="fail",
            reason=reason,
            details=details,
        )
