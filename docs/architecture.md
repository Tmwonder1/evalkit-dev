# evalkit Architecture

`evalkit` separates suite definition, execution, scoring, reporting, diffing, persistence, and HTTP transport so the CLI and FastAPI service reuse the exact same core modules.

```mermaid
flowchart TB
  subgraph Clients
    CLI["Typer CLI\n(run, runs, diff, report, keys)"]
    HTTP["HTTP Client / CI Gate\n(curl, GitHub Actions)"]
  end

  subgraph Service["FastAPI /v1 Service"]
    MW["Request ID + JSON Logging\nBearer Auth + Token-Bucket Rate Limit"]
    Routes["Thin /v1 Routes\n(/runs, /diff, /report, /health, /ready)"]
    Worker["In-Process RunWorker\n(asyncio tasks + crash recovery)"]
  end

  subgraph Core["Core Evaluation Engine"]
    Loader["YAML Loader & Pydantic Models\n(Suite, TestCase, content_hash)"]
    Runner["SuiteRunner\n(Semaphore, retry, --repeat, flakiness)"]
    Adapters["ModelAdapter ABC\n(MockAdapter, OpenAIAdapter)"]
    Scorers["Scorer ABC\n(exact_match, regex, json_schema,\nllm_judge, code_exec)"]
    Diff["Run Diff Engine\n(regression, improvement,\nnewly_flaky, error_in_one_run)"]
    Reports["Jinja2 Reports\n(Markdown & escaped HTML)"]
  end

  subgraph Isolation["Sandboxed Execution"]
    Sandbox["SandboxRunner ABC\n(FakeSandboxRunner, DockerSandboxRunner)"]
    Container["Throwaway Docker Container\n(no network, read-only FS, non-root,\nCPU/mem/PID limits, timeout)"]
  end

  subgraph Persistence["PostgreSQL (SQLAlchemy 2.x + Alembic)"]
    Repo["RunRepository & ApiKeyRepository"]
    DB[("PostgreSQL 16\n(suites, cases, runs,\nresults, scores, api_keys)")]
  end

  CLI --> Loader
  CLI --> Runner
  CLI --> Diff
  CLI --> Reports
  CLI --> Repo

  HTTP --> MW --> Routes
  Routes --> Worker
  Routes --> Diff
  Routes --> Reports
  Routes --> Repo
  Worker --> Runner

  Loader --> Runner
  Runner --> Adapters
  Runner --> Scorers
  Scorers -->|"code_exec"| Sandbox --> Container
  Scorers -->|"llm_judge"| Adapters

  Repo --> DB
```

## Layer Responsibilities

- **CLI (`src/evalkit/cli.py`) & API (`src/evalkit/api/`):** Parse input, enforce auth/rate limits, manage run lifecycle, and format output (Rich tables, JSON, Markdown/HTML).
- **Runner (`src/evalkit/runner/`):** Executes `(case, repeat_index)` tasks concurrently with retry/backoff and no SQLAlchemy dependency.
- **Adapters (`src/evalkit/adapters/`):** Normalize provider HTTP calls and error classification (`RetryableAdapterError` vs. `NonRetryableAdapterError`).
- **Scorers (`src/evalkit/scorers/`) & Sandbox (`src/evalkit/sandbox/`):** Produce structured `ScoreResult` objects (`pass`, `fail`, `scoring_error`, `no_code_found`, `timeout`, `oom`, `sandbox_error`).
- **Repository (`src/evalkit/db/`):** Manages Alembic-versioned PostgreSQL tables (`suites`, `cases`, `runs`, `results`, `scores`, `api_keys`).
- **Diff (`src/evalkit/diff.py`) & Reports (`src/evalkit/reports/`):** Pure functions over `RunResult` / `RunDiff` reused identically by the CLI and HTTP API.
