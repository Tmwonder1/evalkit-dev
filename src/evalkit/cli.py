"""Command-line interface for evalkit."""

import asyncio
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from evalkit.adapters import AdapterError, create_adapter
from evalkit.loader import SuiteLoadError, load_suite
from evalkit.models.results import CaseResult, RunResult
from evalkit.models.suite import Suite
from evalkit.runner import RetryPolicy, RunnerConfig, SuiteRunner

app = typer.Typer(
    name="evalkit",
    help="Open-source LLM evaluation and regression-testing tool.",
    no_args_is_help=True,
)


@app.callback()
def _root_callback() -> None:
    """Keep 'run' as an explicit subcommand ready for future CLI commands."""


def _format_case_row(result: CaseResult) -> tuple[str, str, str, str]:
    if result.error is not None:
        return result.case_id, "[bold red]ERROR[/bold red]", "-", result.error
    score_result = result.score_result
    if score_result is None:
        return result.case_id, "[bold red]ERROR[/bold red]", "-", "missing score result"
    status = "[bold green]PASS[/bold green]" if score_result.passed else "[bold red]FAIL[/bold red]"
    score_text = f"{score_result.score:.2f}"
    return result.case_id, status, score_text, score_result.reason


def _render_results(run_result: RunResult) -> None:
    table = Table(title=f"evalkit — {run_result.suite_name} ({run_result.model})")
    table.add_column("Case ID", style="cyan", no_wrap=True)
    table.add_column("Status", no_wrap=True)
    table.add_column("Score", justify="right", no_wrap=True)
    table.add_column("Details")

    for case_result in run_result.results:
        table.add_row(*_format_case_row(case_result))

    console = Console()
    console.print(table)
    pct = run_result.pass_rate * 100.0
    console.print(f"Passed: {run_result.passed_count}/{run_result.total} ({pct:.1f}%)")


async def _execute_suite(suite: Suite, model_spec: str, config: RunnerConfig) -> RunResult:
    adapter = create_adapter(model_spec)
    async with adapter:
        runner = SuiteRunner(adapter, config)
        return await runner.run(suite)


@app.command()
def run(
    suite_path: Annotated[Path, typer.Argument(help="Path to a YAML evaluation suite.")],
    model: Annotated[
        str,
        typer.Option("--model", "-m", help="Model spec: 'mock', 'openai', or 'openai:<model>'."),
    ] = "mock",
    concurrency: Annotated[
        int,
        typer.Option("--concurrency", "-c", min=1, help="Maximum concurrent case executions."),
    ] = 5,
    max_retries: Annotated[
        int,
        typer.Option("--max-retries", min=0, help="Maximum retries for transient errors."),
    ] = 3,
) -> None:
    """Run an evaluation suite against a model and print a results table."""
    try:
        suite = load_suite(suite_path)
    except SuiteLoadError as exc:
        Console(stderr=True).print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=2) from exc

    config = RunnerConfig(
        concurrency=concurrency,
        retry_policy=RetryPolicy(max_attempts=max_retries + 1),
    )

    try:
        run_result = asyncio.run(_execute_suite(suite, model, config))
    except AdapterError as exc:
        Console(stderr=True).print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=2) from exc

    _render_results(run_result)
    if run_result.failed_count > 0:
        raise typer.Exit(code=1)
