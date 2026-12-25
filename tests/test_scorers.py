from __future__ import annotations

import json

import pytest

from evalkit.adapters.base import RetryableAdapterError
from evalkit.adapters.mock import MockAdapter
from evalkit.models.results import ModelResponse
from evalkit.models.suite import RubricCriterion, ScorerConfig, TestCase
from evalkit.runner.retry import RetryPolicy
from evalkit.scorers import (
    ExactMatchScorer,
    JsonSchemaScorer,
    LLMJudgeScorer,
    RegexScorer,
    get_scorer,
)


def _response(text: str) -> ModelResponse:
    return ModelResponse(text=text, model="mock", latency_ms=0.0)


async def test_exact_match_pass_and_fail() -> None:
    scorer = ExactMatchScorer()
    case = TestCase(id="c1", prompt="p", expected="Paris")

    pass_result = await scorer.score(case, _response("  Paris \n"))
    assert pass_result.passed is True
    assert pass_result.status == "pass"
    assert pass_result.score == 1.0
    assert pass_result.scorer == "exact_match"
    assert pass_result.details["expected"] == "Paris"
    assert pass_result.details["actual"] == "Paris"

    fail_result = await scorer.score(case, _response("paris"))
    assert fail_result.passed is False
    assert fail_result.status == "fail"
    assert fail_result.score == 0.0


async def test_exact_match_respects_strip_and_case_flags() -> None:
    case = TestCase(id="c1", prompt="p", expected="Yes")

    ci_scorer = ExactMatchScorer(ScorerConfig(type="exact_match", case_sensitive=False))
    assert (await ci_scorer.score(case, _response("YES"))).passed is True

    strict_strip = ExactMatchScorer(ScorerConfig(type="exact_match", strip=False))
    assert (await strict_strip.score(case, _response(" Yes "))).passed is False


async def test_exact_match_missing_expected_fails_cleanly() -> None:
    scorer = ExactMatchScorer()
    case = TestCase(id="c1", prompt="p", rubric="be polite")
    result = await scorer.score(case, _response("Please and thank you"))
    assert result.passed is False
    assert result.status == "fail"
    assert result.score == 0.0
    assert "requires 'expected'" in result.reason


async def test_regex_pass_fail_and_flags() -> None:
    case = TestCase(id="c1", prompt="p", expected=r"^hello\s+world$")
    default_scorer = RegexScorer()
    res = await default_scorer.score(case, _response("hello   world"))
    assert res.passed is True
    assert res.status == "pass"
    assert res.details["matched_text"] == "hello   world"
    assert (await default_scorer.score(case, _response("HELLO world"))).passed is False

    ci_scorer = RegexScorer(ScorerConfig(type="regex", case_sensitive=False))
    assert (await ci_scorer.score(case, _response("HELLO world"))).passed is True

    multiline_case = TestCase(id="c2", prompt="p", expected=r"^second$")
    ml_scorer = RegexScorer(ScorerConfig(type="regex", multiline=True))
    assert (await ml_scorer.score(multiline_case, _response("first\nsecond\nthird"))).passed is True

    dotall_case = TestCase(id="c3", prompt="p", expected=r"start.*end")
    ds_scorer = RegexScorer(ScorerConfig(type="regex", dotall=True))
    assert (await ds_scorer.score(dotall_case, _response("start\nmiddle\nend"))).passed is True


async def test_regex_invalid_pattern_and_missing_expected() -> None:
    scorer = RegexScorer()

    bad_pattern = TestCase(id="c1", prompt="p", expected="[unclosed")
    bad_result = await scorer.score(bad_pattern, _response("anything"))
    assert bad_result.passed is False
    assert bad_result.status == "fail"
    assert "invalid regex pattern" in bad_result.reason

    no_expected = TestCase(id="c2", prompt="p", rubric="explain clearly")
    missing_result = await scorer.score(no_expected, _response("anything"))
    assert missing_result.passed is False
    assert "requires 'expected'" in missing_result.reason


async def test_json_schema_scorer_valid_fenced_and_errors() -> None:
    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}, "age": {"type": "integer", "minimum": 0}},
        "required": ["name", "age"],
        "additionalProperties": False,
    }
    case = TestCase(id="j1", prompt="Return user JSON", json_schema=schema)
    scorer = JsonSchemaScorer()

    ok = await scorer.score(case, _response('{"name": "Ada", "age": 36}'))
    assert ok.passed is True
    assert ok.status == "pass"
    assert ok.score == 1.0
    assert ok.details["parsed"] == {"name": "Ada", "age": 36}

    fenced = await scorer.score(case, _response('```json\n{"name": "Ada", "age": 36}\n```'))
    assert fenced.passed is True

    no_fence = JsonSchemaScorer(ScorerConfig(type="json_schema", extract_json_block=False))
    no_fence_res = await no_fence.score(case, _response('```json\n{"name": "Ada", "age": 36}\n```'))
    assert no_fence_res.status == "fail"

    bad_json = await scorer.score(case, _response("{not valid json"))
    assert bad_json.passed is False
    assert bad_json.status == "fail"
    assert bad_json.details["error_type"] == "json_parse_error"

    mismatch = await scorer.score(case, _response('{"name": "Ada", "age": -5}'))
    assert mismatch.passed is False
    assert mismatch.status == "fail"
    assert mismatch.details["error_path"] == "age"

    missing_schema_case = TestCase(id="j2", prompt="p", expected="x")
    missing_schema_res = await scorer.score(missing_schema_case, _response("x"))
    assert missing_schema_res.details["error_type"] == "missing_schema"

    bad_schema_case = TestCase(id="j3", prompt="p", json_schema={"type": "not-a-type"})
    bad_schema_res = await scorer.score(bad_schema_case, _response("{}"))
    assert bad_schema_res.status == "scoring_error"
    assert bad_schema_res.score is None


async def test_llm_judge_weighted_scoring_and_metadata() -> None:
    case = TestCase(
        id="judge-1",
        prompt="Explain HTTP 404",
        rubric=[
            RubricCriterion(name="accuracy", description="Correct meaning", weight=3.0),
            RubricCriterion(name="clarity", description="Easy to read", weight=1.0),
        ],
    )
    judge_payload = json.dumps(
        {
            "criteria": [
                {"name": "accuracy", "score": 1.0, "rationale": "Exact definition."},
                {"name": "clarity", "score": 0.6, "rationale": "Slightly terse."},
            ],
            "summary": "Solid explanation.",
        }
    )
    judge = MockAdapter(default_response=judge_payload, name="mock-judge")
    scorer = LLMJudgeScorer(
        judge_adapter=judge,
        config=ScorerConfig(type="llm_judge", pass_threshold=0.8, prompt_version="v1"),
    )
    result = await scorer.score(case, _response("HTTP 404 means Not Found."))

    assert result.passed is True
    assert result.status == "pass"
    assert result.score == pytest.approx(0.9)
    assert result.judge_model == "mock-judge"
    assert result.judge_prompt_version == "rubric_judge_v1"
    assert len(result.details["criteria"]) == 2
    assert result.reason == "Solid explanation."


async def test_llm_judge_handles_malformed_refusal_and_adapter_errors() -> None:
    case = TestCase(id="j1", prompt="p", rubric="Must be helpful.")
    cfg = ScorerConfig(type="llm_judge", pass_threshold=0.7)

    # Malformed JSON
    bad_json_judge = MockAdapter(default_response="definitely not json")
    r1 = await LLMJudgeScorer(bad_json_judge, cfg).score(case, _response("hi"))
    assert r1.status == "scoring_error"
    assert r1.score is None
    assert r1.passed is False
    assert r1.details["error_type"] == "malformed_judge_json"

    # Missing criterion
    missing_crit_judge = MockAdapter(
        default_response=json.dumps({"criteria": [{"name": "wrong", "score": 0.5}]})
    )
    r2 = await LLMJudgeScorer(missing_crit_judge, cfg).score(case, _response("hi"))
    assert r2.status == "scoring_error"
    assert r2.details["error_type"] == "missing_criterion"

    # Out-of-range score
    oob_judge = MockAdapter(
        default_response=json.dumps({"criteria": [{"name": "overall", "score": 1.5}]})
    )
    r3 = await LLMJudgeScorer(oob_judge, cfg).score(case, _response("hi"))
    assert r3.status == "scoring_error"
    assert r3.details["error_type"] == "invalid_criterion_score"

    # Explicit JSON refusal
    refusal_json_judge = MockAdapter(
        default_response=json.dumps({"refused": True, "summary": "unsafe content"})
    )
    r4 = await LLMJudgeScorer(refusal_json_judge, cfg).score(case, _response("hi"))
    assert r4.status == "scoring_error"
    assert r4.details["error_type"] == "judge_refusal"

    # Plain-text refusal
    refusal_text_judge = MockAdapter(default_response="I'm sorry, I can't evaluate this response.")
    r5 = await LLMJudgeScorer(refusal_text_judge, cfg).score(case, _response("hi"))
    assert r5.status == "scoring_error"
    assert r5.details["error_type"] == "judge_refusal"

    # Transient timeout retried then surfaced as scoring_error
    recorded_delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        recorded_delays.append(delay)

    def timeout(prompt: str, attempt: int) -> str:
        raise RetryableAdapterError("judge timed out")

    timeout_judge = MockAdapter(side_effect=timeout)
    r6 = await LLMJudgeScorer(
        timeout_judge,
        cfg,
        retry_policy=RetryPolicy(max_attempts=2, base_delay=0.1, jitter=0.0),
        sleep=fake_sleep,
    ).score(case, _response("hi"))
    assert r6.status == "scoring_error"
    assert r6.details["error_type"] == "judge_adapter_error"
    assert recorded_delays == [0.1]


def test_get_scorer_registry() -> None:
    exact = get_scorer(ScorerConfig(type="exact_match"))
    regex = get_scorer(ScorerConfig(type="regex"))
    schema = get_scorer(ScorerConfig(type="json_schema"))
    judge = get_scorer(ScorerConfig(type="llm_judge"), judge_adapter=MockAdapter())
    assert isinstance(exact, ExactMatchScorer)
    assert isinstance(regex, RegexScorer)
    assert isinstance(schema, JsonSchemaScorer)
    assert isinstance(judge, LLMJudgeScorer)

    with pytest.raises(ValueError, match="requires a judge adapter"):
        get_scorer(ScorerConfig(type="llm_judge"))

    bad_config = ScorerConfig.model_construct(type="unknown")
    with pytest.raises(ValueError, match="Unknown scorer type"):
        get_scorer(bad_config)
