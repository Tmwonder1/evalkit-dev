"""Markdown and HTML report generators for evaluation runs and diffs."""

from evalkit.reports.generator import (
    FailureEntry,
    ReportContext,
    SlowCase,
    TagStat,
    build_report_context,
    render_html_report,
    render_markdown_report,
)

__all__ = [
    "FailureEntry",
    "ReportContext",
    "SlowCase",
    "TagStat",
    "build_report_context",
    "render_html_report",
    "render_markdown_report",
]
