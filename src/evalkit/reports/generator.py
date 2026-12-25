"""Markdown and self-contained HTML report generation using Jinja2."""

from __future__ import annotations

from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape
from pydantic import BaseModel

from evalkit.diff import RunDiff
from evalkit.models.results import CaseSummary, RunResult

_TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
_HTML_ENV = Environment(
    loader=FileSystemLoader(str(_TEMPLATES_DIR)),
    autoescape=select_autoescape(["html", "j2"]),
    trim_blocks=True,
    lstrip_blocks=True,
)
_MD_ENV = Environment(
    loader=FileSystemLoader(str(_TEMPLATES_DIR)),
    autoescape=False,
    trim_blocks=True,
    lstrip_blocks=True,
)


class TagStat(BaseModel):
    """Pass-rate rollup for a single tag across a run."""

    tag: str
    total: int
    passed: int
    pass_rate: float


class SlowCase(BaseModel):
    """Latency entry for the slowest-cases table."""

    case_id: str
    repeat_index: int
    latency_ms: float


class FailureEntry(BaseModel):
    """Truncated failure/error summary for reports."""

    case_id: str
    repeat_index: int
    status: str
    score: float | None
    reason: str
    output_preview: str | None
    output_truncated: bool
    error: str | None


class ReportContext(BaseModel):
    """Normalized view model passed to Markdown and HTML report templates."""

    run: RunResult
    case_summaries: list[CaseSummary]
    tag_stats: list[TagStat]
    flaky_cases: list[CaseSummary]
    slowest_cases: list[SlowCase]
    failures: list[FailureEntry]
    diff: RunDiff | None = None


def _compute_tag_stats(run: RunResult) -> list[TagStat]:
    counts: dict[str, list[int]] = {}
    for result in run.results:
        for tag in result.tags:
            entry = counts.setdefault(tag, [0, 0])
            entry[0] += 1
            if result.passed:
                entry[1] += 1

    return [
        TagStat(tag=tag, total=total, passed=passed, pass_rate=passed / total)
        for tag, (total, passed) in sorted(counts.items())
    ]


def build_report_context(
    run: RunResult,
    *,
    diff: RunDiff | None = None,
    max_output_chars: int = 400,
    slowest_limit: int = 5,
) -> ReportContext:
    """Build aggregated report data from a RunResult and optional RunDiff."""
    summaries = run.case_summaries()
    flaky = [item for item in summaries if item.is_flaky]

    with_latency = [
        SlowCase(
            case_id=item.case_id,
            repeat_index=item.repeat_index,
            latency_ms=item.latency_ms,
        )
        for item in run.results
        if item.latency_ms is not None
    ]
    slowest = sorted(with_latency, key=lambda item: item.latency_ms, reverse=True)[:slowest_limit]

    failures: list[FailureEntry] = []
    for item in run.results:
        if item.passed:
            continue
        status = (
            "error"
            if item.error is not None
            else (item.score_result.status if item.score_result is not None else "error")
        )
        score = item.score_result.score if item.score_result is not None else None
        reason = item.score_result.reason if item.score_result is not None else ""
        output_preview: str | None = None
        output_truncated = False
        if item.output is not None:
            if len(item.output) > max_output_chars:
                output_preview = item.output[:max_output_chars]
                output_truncated = True
            else:
                output_preview = item.output

        failures.append(
            FailureEntry(
                case_id=item.case_id,
                repeat_index=item.repeat_index,
                status=status,
                score=score,
                reason=reason,
                output_preview=output_preview,
                output_truncated=output_truncated,
                error=item.error,
            )
        )

    return ReportContext(
        run=run,
        case_summaries=summaries,
        tag_stats=_compute_tag_stats(run),
        flaky_cases=flaky,
        slowest_cases=slowest,
        failures=failures,
        diff=diff,
    )


def _render_kwargs(context: ReportContext) -> dict[str, object]:
    return {
        "run": context.run,
        "case_summaries": context.case_summaries,
        "tag_stats": context.tag_stats,
        "flaky_cases": context.flaky_cases,
        "slowest_cases": context.slowest_cases,
        "failures": context.failures,
        "diff": context.diff,
    }


def render_markdown_report(run: RunResult, *, diff: RunDiff | None = None) -> str:
    """Render a Markdown report for ``run`` (and optional baseline ``diff``)."""
    context = build_report_context(run, diff=diff)
    template = _MD_ENV.get_template("report.md.j2")
    return template.render(**_render_kwargs(context))


def render_html_report(run: RunResult, *, diff: RunDiff | None = None) -> str:
    """Render a self-contained, auto-escaped HTML report for ``run``."""
    context = build_report_context(run, diff=diff)
    template = _HTML_ENV.get_template("report.html.j2")
    return template.render(**_render_kwargs(context))
