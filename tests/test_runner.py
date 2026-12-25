from __future__ import annotations

import asyncio
import json

import pytest

from evalkit.adapters.base import ModelAdapter, NonRetryableAdapterError, RetryableAdapterError
from evalkit.adapters.mock import MockAdapter
from evalkit.models.results import AdapterParams, ModelResponse
from evalkit.models.suite import RubricCriterion, ScorerConfig, Suite, TestCase
from evalkit.runner import RetryPolicy, RunnerConfig, SuiteRunner


def _make_suite(count: int) -> Suite:
    cases = [
        TestCase(id=f"case-{i}", prompt=f"Echo: answer-{i}", expected=f"answer-{i}")
        for i in range(count)
    ]
    return Suite(name="runner-test", cases=cases)


async def test_runner_preserves_order_and_scores_cases() -> None:
    suite = _make_suite(4)
    adapter = MockAdapter(params=AdapterParams(temperature=0.0, seed=1))
    runner = SuiteRunner(adapter, git_commit="b" * 40)

    run_result = await runner.run(suite)
    assert run_result.suite_name == "runner-test"
    assert run_result.suite_content_hash == suite.content_hash()
    assert run_result.model == "mock"
    assert run_result.model_version == "mock-1.0"
    assert run_result.adapter_params == {"temperature": 0.0, "seed": 1}
    assert run_result.git_commit == "b" * 40
    assert run_result.status == "completed"
    assert [r.case_id for r in run_result.results] == [f"case-{i}" for i in range(4)]
    assert run_result.total == 4
    assert run_result.passed_count == 4
    assert run_result.failed_count == 0
    assert run_result.pass_rate == 1.0


async def test_runner_enforces_concurrency_limit() -> None:
    class SlowAdapter(ModelAdapter):
        def __init__(self) -> None:
            self.active = 0
            self.peak = 0

        @property
        def name(self) -> str:
            return "slow-mock"

        async def generate(self, prompt: str) -> ModelResponse:
            self.active += 1
            self.peak = max(self.peak, self.active)
            try:
                await asyncio.sleep(0.02)
                return ModelResponse(
                    text=prompt.removeprefix("Echo: ").strip(),
                    model=self.name,
                    latency_ms=20.0,
                )
            finally:
                self.active -= 1

    adapter = SlowAdapter()
    runner = SuiteRunner(adapter, RunnerConfig(concurrency=2))
    run_result = await runner.run(_make_suite(6))

    assert run_result.passed_count == 6
    assert adapter.peak <= 2
    assert adapter.peak == 2


async def test_runner_retries_transient_error_with_backoff() -> None:
    recorded_delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        recorded_delays.append(delay)

    def flaky(prompt: str, attempt: int) -> str:
        if attempt < 3:
            raise RetryableAdapterError(f"transient failure #{attempt}")
        return prompt.removeprefix("Echo: ").strip()

    adapter = MockAdapter(side_effect=flaky)
    config = RunnerConfig(
        concurrency=1,
        retry_policy=RetryPolicy(max_attempts=3, base_delay=0.5, max_delay=5.0, jitter=0.0),
    )
    runner = SuiteRunner(adapter, config, sleep=fake_sleep)
    run_result = await runner.run(_make_suite(1))

    result = run_result.results[0]
    assert result.passed is True
    assert result.attempts == 3
    assert recorded_delays == [0.5, 1.0]


async def test_runner_records_error_when_retries_exhausted() -> None:
    recorded_delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        recorded_delays.append(delay)

    def always_fail(prompt: str, attempt: int) -> str:
        raise RetryableAdapterError("still down")

    adapter = MockAdapter(side_effect=always_fail)
    config = RunnerConfig(
        retry_policy=RetryPolicy(max_attempts=3, base_delay=0.25, jitter=0.0),
    )
    runner = SuiteRunner(adapter, config, sleep=fake_sleep)
    run_result = await runner.run(_make_suite(1))

    result = run_result.results[0]
    assert result.passed is False
    assert result.error == "still down"
    assert result.output is None
    assert result.attempts == 3
    assert run_result.status == "failed"
    assert recorded_delays == [0.25, 0.5]


async def test_runner_does_not_retry_non_retryable_error() -> None:
    recorded_delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        recorded_delays.append(delay)

    def permanent_fail(prompt: str, attempt: int) -> str:
        raise NonRetryableAdapterError("invalid api key")

    adapter = MockAdapter(side_effect=permanent_fail)
    config = RunnerConfig(
        retry_policy=RetryPolicy(max_attempts=3, base_delay=0.5, jitter=0.0),
    )
    runner = SuiteRunner(adapter, config, sleep=fake_sleep)
    run_result = await runner.run(_make_suite(1))

    result = run_result.results[0]
    assert result.passed is False
    assert result.error == "invalid api key"
    assert result.attempts == 1
    assert recorded_delays == []


async def test_runner_repeat_and_flakiness_detection() -> None:
    suite = Suite(
        name="flakiness-suite",
        cases=[
            TestCase(id="stable-pass", prompt="p-pass", expected="yes"),
            TestCase(id="stable-fail", prompt="p-fail", expected="yes"),
            TestCase(id="flaky-case", prompt="p-flaky", expected="yes"),
        ],
    )
    adapter = MockAdapter(
        responses_sequence={
            "p-pass": ["yes", "yes", "yes"],
            "p-fail": ["no", "no", "no"],
            "p-flaky": ["yes", "no", "yes"],
        }
    )
    runner = SuiteRunner(adapter, RunnerConfig(concurrency=1, repeat=3))
    run_result = await runner.run(suite)

    assert run_result.repeat_count == 3
    assert len(run_result.results) == 9
    assert [r.repeat_index for r in run_result.results[:3]] == [0, 1, 2]

    summaries = {s.case_id: s for s in run_result.case_summaries()}
    assert summaries["stable-pass"].pass_rate == 1.0
    assert summaries["stable-pass"].score_variance == 0.0
    assert summaries["stable-pass"].is_flaky is False

    assert summaries["stable-fail"].pass_rate == 0.0
    assert summaries["stable-fail"].score_variance == 0.0
    assert summaries["stable-fail"].is_flaky is False

    flaky = summaries["flaky-case"]
    assert flaky.pass_rate == pytest.approx(2 / 3)
    assert flaky.mean_score == pytest.approx(2 / 3)
    assert flaky.score_variance == pytest.approx(2 / 9)
    assert flaky.is_flaky is True
    assert run_result.flaky_cases == ["flaky-case"]


async def test_runner_supports_llm_judge_and_handles_missing_judge() -> None:
    suite = Suite(
        name="judge-suite",
        default_scorer=ScorerConfig(type="llm_judge", pass_threshold=0.7),
        cases=[
            TestCase(
                id="j1",
                prompt="Echo: helpful answer",
                rubric=[RubricCriterion(name="helpfulness", description="Is helpful", weight=1.0)],
            )
        ],
    )
    judge_output = json.dumps(
        {
            "criteria": [{"name": "helpfulness", "score": 0.9, "rationale": "Very helpful."}],
            "summary": "Great.",
        }
    )
    run_ok = await SuiteRunner(
        MockAdapter(),
        judge_adapter=MockAdapter(default_response=judge_output, name="mock-judge"),
    ).run(suite)
    assert run_ok.passed_count == 1
    assert run_ok.status == "completed"
    assert run_ok.results[0].score_result is not None
    assert run_ok.results[0].score_result.judge_model == "mock-judge"

    run_missing = await SuiteRunner(MockAdapter()).run(suite)
    assert run_missing.results[0].is_scoring_error is True
    assert run_missing.status == "failed"
