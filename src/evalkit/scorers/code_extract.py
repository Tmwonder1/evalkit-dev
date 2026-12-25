"""Robust code extraction from untrusted LLM outputs."""

from __future__ import annotations

import ast
import re

_FENCE_RE = re.compile(r"```([^\n`]*)\n(.*?)```", re.DOTALL)
_PYTHON_TAGS = frozenset({"python", "py", "python3"})
_LANGUAGE_ALIASES: dict[str, frozenset[str]] = {
    "python": _PYTHON_TAGS,
}


def _normalize_tag(raw_tag: str) -> str:
    token = raw_tag.strip().split(maxsplit=1)
    return token[0].casefold() if token else ""


def _is_meaningful_python(source: str) -> bool:
    """Return True if ``source`` parses as Python containing at least one code statement."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False
    if not tree.body:
        return False
    # Reject bare literal/identifier-only strings such as "hello" or "42" or "ok".
    if len(tree.body) == 1 and isinstance(tree.body[0], ast.Expr):
        value = tree.body[0].value
        if isinstance(value, (ast.Constant, ast.Name)):
            return False
    return True


def extract_code(text: str, *, language: str = "python") -> str | None:
    """Extract executable source code for ``language`` from model output.

    Precedence:
      1. Fenced code blocks explicitly tagged with ``language`` (or an alias),
         joined with blank lines when multiple blocks match.
      2. Untagged fenced code blocks (`` ``` ``).
      3. Whole output if there are no fenced blocks and it parses as meaningful
         code for the target language.
    """
    stripped = text.strip()
    if not stripped:
        return None

    aliases = _LANGUAGE_ALIASES.get(language.casefold(), frozenset({language.casefold()}))
    fenced_blocks = [
        (_normalize_tag(tag), body.strip("\r\n"))
        for tag, body in _FENCE_RE.findall(stripped)
        if body.strip()
    ]

    if fenced_blocks:
        matching = [body for tag, body in fenced_blocks if tag in aliases]
        if matching:
            return "\n\n".join(matching)
        untagged = [body for tag, body in fenced_blocks if tag == ""]
        if untagged:
            return "\n\n".join(untagged)
        return None

    if language.casefold() == "python" and _is_meaningful_python(stripped):
        return stripped
    return None
