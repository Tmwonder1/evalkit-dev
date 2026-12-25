from __future__ import annotations

from pathlib import Path

import pytest

from evalkit.loader import SuiteLoadError, load_suite

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "suites" / "examples"


def test_load_example_basic_suite() -> None:
    suite = load_suite(EXAMPLES_DIR / "basic.yaml")
    assert suite.name == "basic-exact-match"
    assert suite.default_scorer.type == "exact_match"
    assert len(suite.cases) == 3
    assert suite.resolve_scorer(suite.cases[0]).case_sensitive is True
    assert suite.resolve_scorer(suite.cases[2]).case_sensitive is False


def test_load_example_regex_suite() -> None:
    suite = load_suite(EXAMPLES_DIR / "regex_extraction.yaml")
    assert suite.name == "regex-extraction"
    assert suite.default_scorer.type == "regex"
    assert len(suite.cases) == 3
    assert suite.resolve_scorer(suite.cases[0]).type == "regex"
    assert suite.resolve_scorer(suite.cases[2]).case_sensitive is False


def test_shorthand_and_mapping_scorer_config(tmp_path: Path) -> None:
    suite_file = tmp_path / "suite.yaml"
    suite_file.write_text(
        """
name: scorer-config
default_scorer: regex
cases:
  - id: uses-default
    prompt: "hi"
    expected: "hi"
  - id: overrides-with-mapping
    prompt: "hello"
    expected: "HELLO"
    scorer:
      type: exact_match
      case_sensitive: false
      strip: false
  - id: rubric-only
    prompt: "explain recursion"
    rubric: "Mentions base case and recursive step."
""",
        encoding="utf-8",
    )
    suite = load_suite(suite_file)
    assert suite.default_scorer.type == "regex"
    override = suite.resolve_scorer(suite.cases[1])
    assert override.type == "exact_match"
    assert override.case_sensitive is False
    assert override.strip is False
    assert suite.cases[2].expected is None
    assert suite.cases[2].rubric is not None


def test_missing_file_raises_suite_load_error(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.yaml"
    with pytest.raises(SuiteLoadError, match="does not exist") as exc_info:
        load_suite(missing)
    assert exc_info.value.path == missing


def test_directory_path_raises_suite_load_error(tmp_path: Path) -> None:
    with pytest.raises(SuiteLoadError, match="not a file"):
        load_suite(tmp_path)


def test_malformed_yaml_reports_location(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("name: broken\ncases: [unclosed\n", encoding="utf-8")
    with pytest.raises(SuiteLoadError, match="invalid YAML at line"):
        load_suite(bad_yaml)


def test_non_mapping_root_raises_suite_load_error(tmp_path: Path) -> None:
    list_yaml = tmp_path / "list.yaml"
    list_yaml.write_text("- item1\n- item2\n", encoding="utf-8")
    with pytest.raises(SuiteLoadError, match="expected a YAML mapping at the root"):
        load_suite(list_yaml)


def test_duplicate_case_ids_rejected(tmp_path: Path) -> None:
    dup_yaml = tmp_path / "dup.yaml"
    dup_yaml.write_text(
        """
name: duplicates
cases:
  - id: c1
    prompt: "a"
    expected: "a"
  - id: c1
    prompt: "b"
    expected: "b"
""",
        encoding="utf-8",
    )
    with pytest.raises(SuiteLoadError, match=r"duplicate case id\(s\): c1"):
        load_suite(dup_yaml)


def test_case_without_expected_or_rubric_rejected(tmp_path: Path) -> None:
    missing_target = tmp_path / "missing_target.yaml"
    missing_target.write_text(
        """
name: missing-target
cases:
  - id: c1
    prompt: "a"
""",
        encoding="utf-8",
    )
    with pytest.raises(SuiteLoadError, match=r"cases\.0"):
        load_suite(missing_target)


def test_unknown_field_rejected(tmp_path: Path) -> None:
    extra_field = tmp_path / "extra.yaml"
    extra_field.write_text(
        """
name: extra
unknown_key: true
cases:
  - id: c1
    prompt: "a"
    expected: "a"
""",
        encoding="utf-8",
    )
    with pytest.raises(SuiteLoadError, match="unknown_key"):
        load_suite(extra_field)


def test_structured_rubric_json_schema_and_content_hash(tmp_path: Path) -> None:
    suite_file = tmp_path / "rich.yaml"
    suite_file.write_text(
        """
name: rich-suite
cases:
  - id: schema-case
    prompt: "Return JSON"
    scorer: json_schema
    json_schema:
      type: object
      properties:
        answer:
          type: string
      required: [answer]
  - id: judge-case
    prompt: "Explain TCP"
    scorer:
      type: llm_judge
      pass_threshold: 0.8
      judge_model: mock
      prompt_version: v1
    rubric:
      - name: accuracy
        description: Facts are accurate.
        weight: 2.0
      - name: clarity
        description: Explanation is easy to follow.
        weight: 1.0
""",
        encoding="utf-8",
    )
    s1 = load_suite(suite_file)
    s2 = load_suite(suite_file)
    assert s1.content_hash() == s2.content_hash()
    assert len(s1.content_hash()) == 64
    assert s1.cases[0].json_schema is not None
    assert isinstance(s1.cases[1].rubric, list)
    assert s1.cases[1].rubric[0].weight == 2.0
    assert s1.resolve_scorer(s1.cases[1]).pass_threshold == 0.8


def test_empty_rubric_list_rejected(tmp_path: Path) -> None:
    bad_file = tmp_path / "empty_rubric.yaml"
    bad_file.write_text(
        """
name: bad
cases:
  - id: c1
    prompt: "p"
    rubric: []
""",
        encoding="utf-8",
    )
    with pytest.raises(SuiteLoadError, match="at least one criterion"):
        load_suite(bad_file)
