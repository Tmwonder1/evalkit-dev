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
from evalkit.db import (
    ApiKeyRepository,
    RunRepository,
    create_db_engine,
    create_session_factory,
)
from evalkit.diff import (
    DEFAULT_ALPHA,
    DEFAULT_PASS_RATE_THRESHOLD,
    DEFAULT_SCORE_THRESHOLD,
    RunDiff,
    StatTest,
    diff_runs,
)
from evalkit.loader import SuiteLoadError, load_suite
from evalkit.models.results import AdapterParams, CaseResult, RunResult
from evalkit.models.suite import Suite
from evalkit.reports import render_html_report, render_markdown_report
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
keys_app = typer.Typer(
    help="Manage API keys for the evalkit HTTP service.",
    no_args_is_help=True,
)
app.add_typer(runs_app, name="runs")
app.add_typer(keys_app, name="keys")


@app.callback()
def _root_callback() -> None:
    """Keep subcommands explicit."""


@contextmanager
def _open_repository(database_url: str) -> Iterator[RunRepository]:
    engine = create_db_engine(database_url)
    try:
        yield RunRepository(create_session_factory(engine))
    finally:
        engine.dispose()


@contextmanager
def _open_api_key_repository(database_url: str) -> Iterator[ApiKeyRepository]:
    engine = create_db_engine(database_url)
    try:
        yield ApiKeyRepository(create_session_factory(engine))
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


_STATUS_BADGES: dict[str, str] = {
    "pass": "[bold green]PASS[/bold green]",
    "fail": "[bold red]FAIL[/bold red]",
    "scoring_error": "[bold yellow]SCORING_ERROR[/bold yellow]",
    "no_code_found": "[bold yellow]NO_CODE[/bold yellow]",
    "timeout": "[bold magenta]TIMEOUT[/bold magenta]",
    "oom": "[bold red]OOM[/bold red]",
    "sandbox_error": "[bold yellow]SANDBOX_ERROR[/bold yellow]",
}


def _format_case_row(result: CaseResult) -> tuple[str, str, str, str]:
    if result.error is not None:
        return result.case_id, "[bold red]ERROR[/bold red]", "-", result.error
    score_result = result.score_result
    if score_result is None:
        return result.case_id, "[bold red]ERROR[/bold red]", "-", "missing score result"
    badge = _STATUS_BADGES.get(
        score_result.status,
        "[bold green]PASS[/bold green]" if score_result.passed else "[bold red]FAIL[/bold red]",
    )
    score_text = f"{score_result.score:.2f}" if score_result.score is not None else "-"
    return result.case_id, badge, score_text, score_result.reason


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
    finished_str = (
        run_result.finished_at.isoformat() if run_result.finished_at is not None else "-"
    )
    console.print(
        f"[bold]Started:[/bold] {run_result.started_at.isoformat()} | "
        f"[bold]Finished:[/bold] {finished_str}"
    )
    _render_results(run_result)


_DIFF_BADGES: dict[str, str] = {
    "regression": "[bold red]REGRESSION[/bold red]",
    "improvement": "[bold green]IMPROVEMENT[/bold green]",
    "newly_flaky": "[bold yellow]NEWLY_FLAKY[/bold yellow]",
    "error_in_one_run": "[bold magenta]ERROR_SHIFT[/bold magenta]",
    "unchanged": "UNCHANGED",
}


def _render_diff_table(console: Console, run_diff: RunDiff) -> None:
    for warning in run_diff.warnings:
        console.print(f"[bold yellow]Warning:[/bold yellow] {warning}")

    summary = run_diff.summary
    delta_str = f"{summary.mean_score_delta:+.3f}" if summary.mean_score_delta is not None else "-"
    console.print(
        f"[bold]Summary:[/bold] matched={summary.total_matched} | "
        f"regressions={summary.regressions} | improvements={summary.improvements} | "
        f"newly_flaky={summary.newly_flaky} | error_in_one_run={summary.error_in_one_run} | "
        f"unchanged={summary.unchanged} | added={summary.added_count} | "
        f"removed={summary.removed_count} | mean_score_delta={delta_str}"
    )

    if run_diff.added_cases:
        console.print(f"[green]Added cases:[/green] {', '.join(run_diff.added_cases)}")
    if run_diff.removed_cases:
        console.print(f"[red]Removed cases:[/red] {', '.join(run_diff.removed_cases)}")

    if run_diff.stat_test is not None:
        console.print(f"Statistical test: {run_diff.stat_test} (alpha={run_diff.alpha})")
        changed = run_diff.cases
    else:
        changed = [case for case in run_diff.cases if case.category != "unchanged"]
    if not changed:
        console.print("No changed cases.")
        return

    title = "evalkit — Statistical Comparison" if run_diff.stat_test else "evalkit — Changed Cases"
    table = Table(title=title)
    table.add_column("Case ID", style="cyan", no_wrap=True)
    table.add_column("Category", no_wrap=True)
    table.add_column("Pass A -> B", justify="right", no_wrap=True)
    table.add_column("Score A -> B", justify="right", no_wrap=True)
    table.add_column("Reason")

    for case in changed:
        pass_text = f"{case.pass_rate_a:.0%} -> {case.pass_rate_b:.0%}"
        score_a = f"{case.mean_score_a:.2f}" if case.mean_score_a is not None else "-"
        score_b = f"{case.mean_score_b:.2f}" if case.mean_score_b is not None else "-"
        table.add_row(
            case.case_id,
            _DIFF_BADGES.get(case.category, case.category),
            pass_text,
            f"{score_a} -> {score_b}",
            case.reason,
        )
    console.print(table)


@app.command()
def diff(
    run_a: Annotated[str, typer.Argument(help="Baseline run UUID.")],
    run_b: Annotated[str, typer.Argument(help="Candidate run UUID.")],
    output_format: Annotated[
        str,
        typer.Option("--format", "-f", help="Output format: 'table' or 'json'."),
    ] = "table",
    fail_on_regression: Annotated[
        bool,
        typer.Option(
            "--fail-on-regression",
            help="Exit with code 1 when regressions are detected (for CI gates).",
        ),
    ] = False,
    score_threshold: Annotated[
        float,
        typer.Option(
            "--score-threshold",
            min=0.0,
            max=1.0,
            help="Minimum mean score delta to classify as regression/improvement.",
        ),
    ] = DEFAULT_SCORE_THRESHOLD,
    pass_rate_threshold: Annotated[
        float,
        typer.Option(
            "--pass-rate-threshold",
            min=0.0,
            max=1.0,
            help="Minimum pass rate delta to classify as regression/improvement.",
        ),
    ] = DEFAULT_PASS_RATE_THRESHOLD,
    stat_test: Annotated[
        str | None,
        typer.Option("--stat-test", help="Optional significance test: fisher or bootstrap."),
    ] = None,
    alpha: Annotated[
        float,
        typer.Option("--alpha", help="Significance level (strictly between 0 and 1)."),
    ] = DEFAULT_ALPHA,
) -> None:
    """Compare two stored runs to flag regressions, improvements, and flakiness."""
    selected_test: StatTest | None = None
    if stat_test == "fisher":
        selected_test = "fisher"
    elif stat_test == "bootstrap":
        selected_test = "bootstrap"
    elif stat_test is not None:
        Console(stderr=True).print("Error: --stat-test must be fisher or bootstrap.")
        raise typer.Exit(code=2)
    if not 0 < alpha < 1:
        Console(stderr=True).print("Error: --alpha must be strictly between 0 and 1.")
        raise typer.Exit(code=2)

    if output_format not in {"table", "json"}:
        Console(stderr=True).print(
            f"[bold red]Error:[/bold red] Invalid format '{output_format}'. "
            "Expected 'table' or 'json'."
        )
        raise typer.Exit(code=2)

    try:
        uuid_a = UUID(run_a)
        uuid_b = UUID(run_b)
    except ValueError as exc:
        Console(stderr=True).print(f"[bold red]Error:[/bold red] Invalid run ID: {exc}")
        raise typer.Exit(code=2) from exc

    database_url = _require_database_url()
    with _open_repository(database_url) as repo:
        result_a, result_b = repo.get_runs_pair(uuid_a, uuid_b)

    if result_a is None:
        Console(stderr=True).print(f"[bold red]Error:[/bold red] Run '{uuid_a}' not found.")
        raise typer.Exit(code=2)
    if result_b is None:
        Console(stderr=True).print(f"[bold red]Error:[/bold red] Run '{uuid_b}' not found.")
        raise typer.Exit(code=2)

    run_diff = diff_runs(
        result_a,
        result_b,
        score_threshold=score_threshold,
        pass_rate_threshold=pass_rate_threshold,
        stat_test=selected_test,
        alpha=alpha,
    )

    if output_format == "json":
        typer.echo(run_diff.model_dump_json(indent=2))
    else:
        _render_diff_table(Console(), run_diff)

    if fail_on_regression and run_diff.has_regressions:
        raise typer.Exit(code=1)


@app.command()
def report(
    run_id: Annotated[str, typer.Argument(help="UUID of the stored run.")],
    output_format: Annotated[
        str,
        typer.Option("--format", "-f", help="Report format: 'html' or 'md'."),
    ] = "html",
    out: Annotated[
        Path | None,
        typer.Option("--out", "-o", help="Write report to this file path (defaults to stdout)."),
    ] = None,
    base: Annotated[
        str | None,
        typer.Option("--base", help="Optional baseline run UUID to include a diff section."),
    ] = None,
) -> None:
    """Render a Markdown or self-contained HTML report for a stored run."""
    if output_format not in {"html", "md"}:
        Console(stderr=True).print(
            f"[bold red]Error:[/bold red] Invalid format '{output_format}'. "
            "Expected 'html' or 'md'."
        )
        raise typer.Exit(code=2)

    try:
        parsed_run_id = UUID(run_id)
        parsed_base_id = UUID(base) if base is not None else None
    except ValueError as exc:
        Console(stderr=True).print(f"[bold red]Error:[/bold red] Invalid run ID: {exc}")
        raise typer.Exit(code=2) from exc

    database_url = _require_database_url()
    with _open_repository(database_url) as repo:
        if parsed_base_id is not None:
            base_run, target_run = repo.get_runs_pair(parsed_base_id, parsed_run_id)
            if base_run is None:
                Console(stderr=True).print(
                    f"[bold red]Error:[/bold red] Baseline run '{parsed_base_id}' not found."
                )
                raise typer.Exit(code=2)
        else:
            base_run = None
            target_run = repo.get_run(parsed_run_id)

    if target_run is None:
        Console(stderr=True).print(f"[bold red]Error:[/bold red] Run '{parsed_run_id}' not found.")
        raise typer.Exit(code=2)

    run_diff = diff_runs(base_run, target_run) if base_run is not None else None
    rendered = (
        render_html_report(target_run, diff=run_diff)
        if output_format == "html"
        else render_markdown_report(target_run, diff=run_diff)
    )

    if out is not None:
        out.write_text(rendered, encoding="utf-8")
        Console().print(f"Wrote {output_format} report to {out}")
    else:
        typer.echo(rendered)


@keys_app.command("create")
def create_key(
    name: Annotated[str, typer.Option("--name", "-n", help="Human-readable label for this key.")],
) -> None:
    """Create a new API key (plaintext value is printed only once)."""
    database_url = _require_database_url()
    with _open_api_key_repository(database_url) as repo:
        created = repo.create_key(name)

    console = Console()
    console.print(f"[bold green]Created API key:[/bold green] {created.info.name}")
    console.print(f"[bold]ID:[/bold] {created.info.id}")
    console.print(f"[bold]Prefix:[/bold] {created.info.key_prefix}")
    console.print(f"[bold]Key:[/bold] {created.raw_key}")
    console.print(
        "[bold yellow]Save this key now — it is stored hashed and will not be shown again."
        "[/bold yellow]"
    )


@keys_app.command("list")
def list_keys(
    include_revoked: Annotated[
        bool,
        typer.Option("--all", help="Include revoked keys."),
    ] = False,
) -> None:
    """List stored API keys (metadata only)."""
    database_url = _require_database_url()
    with _open_api_key_repository(database_url) as repo:
        keys = repo.list_keys(include_revoked=include_revoked)

    console = Console()
    if not console.is_terminal and console.width < 120:
        console = Console(width=120)
    if not keys:
        console.print("No API keys found.")
        return

    table = Table(title="evalkit — API Keys")
    table.add_column("ID", style="cyan", no_wrap=True, min_width=36)
    table.add_column("Prefix", no_wrap=True)
    table.add_column("Name")
    table.add_column("Status", no_wrap=True)
    table.add_column("Created", no_wrap=True)

    for item in keys:
        status = "[green]active[/green]" if item.is_active else "[red]revoked[/red]"
        created_str = item.created_at.strftime("%Y-%m-%d %H:%M UTC")
        table.add_row(str(item.id), item.key_prefix, item.name, status, created_str)
    console.print(table)


@keys_app.command("revoke")
def revoke_key(
    identifier: Annotated[str, typer.Argument(help="API key UUID or visible prefix.")],
) -> None:
    """Revoke an existing API key."""
    database_url = _require_database_url()
    with _open_api_key_repository(database_url) as repo:
        revoked = repo.revoke_key(identifier)

    if revoked is None:
        Console(stderr=True).print(
            f"[bold red]Error:[/bold red] API key '{identifier}' not found."
        )
        raise typer.Exit(code=2)

    Console().print(f"Revoked API key '{revoked.name}' ({revoked.key_prefix}).")
