from __future__ import annotations

from evalkit.scorers.code_extract import extract_code


def test_extract_single_python_fence() -> None:
    text = (
        "Here is the solution:\n"
        "```python\ndef add(a, b):\n    return a + b\n```\n"
        "Hope this helps!"
    )
    assert extract_code(text) == "def add(a, b):\n    return a + b"


def test_extract_py_and_python3_aliases() -> None:
    assert extract_code("```py\nx = 1\n```") == "x = 1"
    assert extract_code("```python3\nx = 2\n```") == "x = 2"


def test_extract_multiple_python_blocks_joined() -> None:
    text = (
        "First, import math:\n```python\nimport math\n```\n"
        "Then define the helper:\n```python\ndef area(r):\n    return math.pi * r * r\n```"
    )
    assert extract_code(text) == (
        "import math\n\ndef area(r):\n    return math.pi * r * r"
    )


def test_extract_prefers_python_over_other_fences() -> None:
    text = "```bash\npip install foo\n```\n```python\ndef f():\n    return 1\n```"
    assert extract_code(text) == "def f():\n    return 1"


def test_extract_returns_none_for_only_non_python_fence() -> None:
    text = "```sql\nSELECT * FROM users;\n```"
    assert extract_code(text) is None


def test_extract_falls_back_to_untagged_fence() -> None:
    text = "Solution:\n```\ndef square(n):\n    return n * n\n```"
    assert extract_code(text) == "def square(n):\n    return n * n"


def test_extract_unfenced_valid_python() -> None:
    code = "def greet(name: str) -> str:\n    return f'hello {name}'"
    assert extract_code(code) == code


def test_extract_returns_none_for_prose_empty_and_bare_values() -> None:
    assert extract_code("") is None
    assert extract_code("   \n\t  ") is None
    assert extract_code("Sorry, I cannot write that code for you.") is None
    assert extract_code("ok") is None
    assert extract_code("42") is None
    assert extract_code("def broken(:\n    pass") is None
