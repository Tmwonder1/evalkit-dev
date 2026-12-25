from __future__ import annotations

import pytest

from evalkit.models.results import ModelResponse
from evalkit.models.suite import ScorerConfig, TestCase
from evalkit.scorers import ExactMatchScorer, RegexScorer, get_scorer


def _response(text: str) -> ModelResponse:
    return ModelResponse(text=text, model="mock", latency_ms=0.0)


async def test_exact_match_pass_and_fail() -> None:
    scorer = ExactMatchScorer()
    case = TestCase(id="c1", prompt="p", expected="Paris")

    pass_result = await scorer.score(case, _response("  Paris \n"))
    assert pass_result.passed is True
    assert pass_result.score == 1.0
    assert pass_result.scorer == "exact_match"

    fail_result = await scorer.score(case, _response("paris"))
    assert fail_result.passed is False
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
    assert result.score == 0.0
    assert "requires 'expected'" in result.reason


async def test_regex_pass_fail_and_flags() -> None:
    case = TestCase(id="c1", prompt="p", expected=r"^hello\s+world$")
    default_scorer = RegexScorer()
    assert (await default_scorer.score(case, _response("hello   world"))).passed is True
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
    assert "invalid regex pattern" in bad_result.reason

    no_expected = TestCase(id="c2", prompt="p", rubric="explain clearly")
    missing_result = await scorer.score(no_expected, _response("anything"))
    assert missing_result.passed is False
    assert "requires 'expected'" in missing_result.reason


def test_get_scorer_registry() -> None:
    exact = get_scorer(ScorerConfig(type="exact_match"))
    regex = get_scorer(ScorerConfig(type="regex"))
    assert isinstance(exact, ExactMatchScorer)
    assert isinstance(regex, RegexScorer)

    bad_config = ScorerConfig.model_construct(type="unknown")
    with pytest.raises(ValueError, match="Unknown scorer type"):
        get_scorer(bad_config)
