"""Command-line interface for evalkit."""

import asyncio
import os
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Annotated
from uuid import UUID

import typer
from rich.console import Console
from rich.table import Table

from evalkit.adapters import AdapterError, create_adapter
from evalkit.db import RunRepository, create_db_engine, create_session_factory
from evalkit.loader import SuiteLoadError, load_suite
from evalkit.models.results import AdapterParams, CaseResult, RunResult
from evalkit.models.suite import Suite
from evalkit.runner import RetryPolicy, RunnerConfig, SuiteRunner

app = typer.Typer(
    name="evalkit",
    help="Open-source LLM evaluation and regression-testing tool.",
    no_args_is_help=True,
)
runs_app = typer.Typer(
    help="Inspect evaluation runs stored in PostgreSQL.",
    no_args_is_help=True,
)
app.add_typer(runs_app, name="runs")


@app.callback()
def _root_callback() -> None:
    """Keep 'run' and 'runs' as explicit subcommands."""


@contextmanager
def _open_repository(database_url: str) -> Iterator[RunRepository]:
    engine = create_db_engine(database_url)
    try:
        yield RunRepository(create_session_factory(engine))
    finally:
        engine.dispose()


def _require_database_url() -> str:
    database_url = os.environ.get("DATABASE_URL", "").strip()
    if not database_url:
        Console(stderr=True).print(
            "[bold red]Error:[/bold red] DATABASE_URL environment variable is not set."
        )
        raise typer.Exit(code=2)
    return database_url


def _format_case_row(result: CaseResult) -> tuple[str, str, str, str]:
    if result.error is not None:
        return result.case_id, "[bold red]ERROR[/bold red]", "-", result.error
    score_result = result.score_result
    if score_result is None:
        return result.case_id, "[bold red]ERROR[/bold red]", "-", "missing score result"
    if score_result.status == "scoring_error":
        return result.case_id, "[bold yellow]SCORING_ERROR[/bold yellow]", "-", score_result.reason
    status = "[bold green]PASS[/bold green]" if score_result.passed else "[bold red]FAIL[/bold red]"
    score_text = f"{score_result.score:.2f}" if score_result.score is not None else "-"
    return result.case_id, status, score_text, score_result.reason


def _render_single_run(console: Console, run_result: RunResult) -> None:
    table = Table(title=f"evalkit — {run_result.suite_name} ({run_result.model})")
    table.add_column("Case ID", style="cyan", no_wrap=True)
    table.add_column("Status", no_wrap=True)
    table.add_column("Score", justify="right", no_wrap=True)
    table.add_column("Details")

    for case_result in run_result.results:
        table.add_row(*_format_case_row(case_result))

    console.print(table)
    pct = run_result.pass_rate * 100.0
    console.print(f"Passed: {run_result.passed_count}/{run_result.total} ({pct:.1f}%)")


def _render_repeat_run(console: Console, run_result: RunResult) -> None:
    table = Table(
        title=(
            f"evalkit — {run_result.suite_name} ({run_result.model}, "
            f"repeat={run_result.repeat_count})"
        )
    )
    table.add_column("Case ID", style="cyan", no_wrap=True)
    table.add_column("Pass Rate", justify="right", no_wrap=True)
    table.add_column("Mean Score", justify="right", no_wrap=True)
    table.add_column("Variance", justify="right", no_wrap=True)
    table.add_column("Flag", no_wrap=True)

    for summary in run_result.case_summaries():
        pass_rate_text = (
            f"{summary.passed_count}/{summary.repeats} ({summary.pass_rate * 100:.0f}%)"
        )
        mean_text = f"{summary.mean_score:.2f}" if summary.mean_score is not None else "-"
        var_text = f"{summary.score_variance:.4f}" if summary.score_variance is not None else "-"
        flag = "[bold yellow]FLAKY[/bold yellow]" if summary.is_flaky else "[green]STABLE[/green]"
        table.add_row(summary.case_id, pass_rate_text, mean_text, var_text, flag)

    console.print(table)
    pct = run_result.pass_rate * 100.0
    flaky_count = len(run_result.flaky_cases)
    console.print(
        f"Passed: {run_result.passed_count}/{run_result.total} ({pct:.1f}%) | "
        f"Flaky cases: {flaky_count}"
    )


def _render_results(run_result: RunResult) -> None:
    console = Console()
    if run_result.repeat_count > 1:
        _render_repeat_run(console, run_result)
    else:
        _render_single_run(console, run_result)


def _resolve_judge_model(suite: Suite, cli_judge_model: str | None) -> str | None:
    if cli_judge_model:
        return cli_judge_model
    for case in suite.cases:
        cfg = suite.resolve_scorer(case)
        if cfg.type == "llm_judge" and cfg.judge_model:
            return cfg.judge_model
    return None


async def _execute_suite(
    suite: Suite,
    model_spec: str,
    config: RunnerConfig,
    *,
    params: AdapterParams,
    judge_model: str | None,
) -> RunResult:
    adapter = create_adapter(model_spec, params=params)
    judge_adapter = create_adapter(judge_model) if judge_model else None

    async with adapter:
        if judge_adapter is not None:
            async with judge_adapter:
                runner = SuiteRunner(adapter, config, judge_adapter=judge_adapter)
                return await runner.run(suite)
        runner = SuiteRunner(adapter, config)
        return await runner.run(suite)


@app.command()
def run(
    suite_path: Annotated[Path, typer.Argument(help="Path to a YAML evaluation suite.")],
    model: Annotated[
        str,
        typer.Option("--model", "-m", help="Model spec: 'mock', 'openai', or 'openai:<model>'."),
    ] = "mock",
    judge_model: Annotated[
        str | None,
        typer.Option("--judge-model", help="Judge model spec for llm_judge scorers."),
    ] = None,
    concurrency: Annotated[
        int,
        typer.Option("--concurrency", "-c", min=1, help="Maximum concurrent case executions."),
    ] = 5,
    repeat: Annotated[
        int,
        typer.Option("--repeat", "-r", min=1, help="Number of times to execute each case."),
    ] = 1,
    max_retries: Annotated[
        int,
        typer.Option("--max-retries", min=0, help="Maximum retries for transient errors."),
    ] = 3,
    temperature: Annotated[
        float | None,
        typer.Option("--temperature", min=0.0, max=2.0, help="Sampling temperature."),
    ] = None,
    max_tokens: Annotated[
        int | None,
        typer.Option("--max-tokens", min=1, help="Maximum output tokens."),
    ] = None,
    seed: Annotated[
        int | None,
        typer.Option("--seed", help="Optional random seed for reproducibility."),
    ] = None,
    save: Annotated[
        bool | None,
        typer.Option(
            "--save/--no-save",
            help="Save run to PostgreSQL (defaults to saving when DATABASE_URL is set).",
        ),
    ] = None,
) -> None:
    """Run an evaluation suite against a model and print a results table."""
    try:
        suite = load_suite(suite_path)
    except SuiteLoadError as exc:
        Console(stderr=True).print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=2) from exc

    env_db_url = os.environ.get("DATABASE_URL", "").strip()
    should_save = save if save is not None else bool(env_db_url)
    if should_save and not env_db_url:
        Console(stderr=True).print(
            "[bold red]Error:[/bold red] --save requires DATABASE_URL environment variable."
        )
        raise typer.Exit(code=2)

    params = AdapterParams(temperature=temperature, max_tokens=max_tokens, seed=seed)
    config = RunnerConfig(
        concurrency=concurrency,
        repeat=repeat,
        retry_policy=RetryPolicy(max_attempts=max_retries + 1),
    )
    resolved_judge = _resolve_judge_model(suite, judge_model)

    try:
        run_result = asyncio.run(
            _execute_suite(suite, model, config, params=params, judge_model=resolved_judge)
        )
    except AdapterError as exc:
        Console(stderr=True).print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=2) from exc

    if should_save:
        with ExitStack() as stack:
            repo = stack.enter_context(_open_repository(env_db_url))
            run_id = repo.save_run(suite, run_result)
            run_result = run_result.model_copy(update={"run_id": run_id})

    _render_results(run_result)
    if run_result.run_id is not None:
        Console().print(f"Saved run: {run_result.run_id}")

    if run_result.failed_count > 0:
        raise typer.Exit(code=1)


@runs_app.command("list")
def list_runs(
    limit: Annotated[int, typer.Option("--limit", "-n", min=1, help="Max runs to display.")] = 20,
    suite: Annotated[str | None, typer.Option("--suite", help="Filter by suite name.")] = None,
) -> None:
    """List recent evaluation runs stored in PostgreSQL."""
    database_url = _require_database_url()
    with _open_repository(database_url) as repo:
        summaries = repo.list_runs(limit=limit, suite_name=suite)

    console = Console()
    if not console.is_terminal and console.width < 130:
        console = Console(width=130)
    if not summaries:
        console.print("No stored runs found.")
        return

    table = Table(title="evalkit — Stored Runs")
    table.add_column("Run ID", style="cyan", no_wrap=True, min_width=36)
    table.add_column("Suite")
    table.add_column("Model")
    table.add_column("Rep", justify="right", no_wrap=True)
    table.add_column("Pass Rate", justify="right", no_wrap=True)
    table.add_column("Flaky", justify="right", no_wrap=True)
    table.add_column("Status", no_wrap=True)
    table.add_column("Started", no_wrap=True)

    for row in summaries:
        pass_text = f"{row.passed_count}/{row.total} ({row.pass_rate * 100:.0f}%)"
        flaky_text = f"[bold yellow]{row.flaky_count}[/bold yellow]" if row.flaky_count else "0"
        started_text = row.started_at.strftime("%Y-%m-%d %H:%M UTC")
        table.add_row(
            str(row.run_id),
            row.suite_name,
            row.model,
            str(row.repeat_count),
            pass_text,
            flaky_text,
            row.status,
            started_text,
        )
    console.print(table)


@runs_app.command("show")
def show_run(
    run_id: Annotated[str, typer.Argument(help="UUID of the stored run.")],
) -> None:
    """Display metadata and detailed results for a stored evaluation run."""
    try:
        parsed_id = UUID(run_id)
    except ValueError as exc:
        Console(stderr=True).print(f"[bold red]Error:[/bold red] Invalid run ID '{run_id}'.")
        raise typer.Exit(code=2) from exc

    database_url = _require_database_url()
    with _open_repository(database_url) as repo:
        run_result = repo.get_run(parsed_id)

    if run_result is None:
        Console(stderr=True).print(f"[bold red]Error:[/bold red] Run '{parsed_id}' not found.")
        raise typer.Exit(code=2)

    console = Console()
    console.print(f"[bold]Run ID:[/bold] {run_result.run_id}")
    console.print(
        f"[bold]Suite:[/bold] {run_result.suite_name} "
        f"(hash: {run_result.suite_content_hash[:12]})"
    )
    version = f" ({run_result.model_version})" if run_result.model_version else ""
    console.print(f"[bold]Model:[/bold] {run_result.model}{version}")
    if run_result.adapter_params:
        console.print(f"[bold]Params:[/bold] {run_result.adapter_params}")
    if run_result.git_commit:
        console.print(f"[bold]Commit:[/bold] {run_result.git_commit[:12]}")
    console.print(f"[bold]Status:[/bold] {run_result.status}")
    console.print(
        f"[bold]Started:[/bold] {run_result.started_at.isoformat()} | "
        f"[bold]Finished:[/bold] {run_result.finished_at.isoformat()}"
    )
    _render_results(run_result)
