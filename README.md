# evalkit

An open-source LLM evaluation and regression-testing tool.

Users define test suites in YAML containing prompts, expected outputs, JSON schemas, weighted rubrics, or sandboxed Python code tests. `evalkit` runs suites asynchronously against one or more LLM adapters, scores outputs with pluggable scorers, repeats cases to surface flakiness, persists runs to PostgreSQL, and diffs runs to flag regressions.

> **Status:** Milestone 3 — suite schema, YAML loader, model adapters (`mock`, `openai`), structured scorers (`exact_match`, `regex`, `json_schema`, versioned `llm_judge`, sandboxed `code_exec`), async runner with retry/concurrency/repeats/flakiness detection, SQLAlchemy 2.x + Alembic PostgreSQL persistence, run diffing (`evalkit diff`), CLI, tests, and CI. FastAPI service and HTML reports are out of scope for now.

## Quickstart

### Prerequisites
- Python 3.12+
- `uv` (recommended) or `pip`
- Docker (for local PostgreSQL and sandboxed `code_exec` scoring)

### Setup

```bash
# Create virtual environment and install in editable mode with dev tools
uv venv --python 3.12
uv pip install -e ".[dev]"

# Or with standard pip:
# python -m venv .venv
# .venv/Scripts/activate   # Windows (source .venv/bin/activate on macOS/Linux)
# pip install -e ".[dev]"
```

### Start local PostgreSQL and run migrations

```bash
docker compose up -d

export DATABASE_URL="postgresql+psycopg://evalkit:evalkit@localhost:5432/evalkit"
# PowerShell:
# $env:DATABASE_URL = "postgresql+psycopg://evalkit:evalkit@localhost:5432/evalkit"

alembic upgrade head
```

### Run evaluation suites

```bash
# Deterministic local run (no API key required)
evalkit run suites/examples/basic.yaml --model mock

# JSON Schema validation example
evalkit run suites/examples/json_schema.yaml --model mock

# Sandboxed Python code-execution example (requires Docker daemon)
docker pull python:3.12-slim
evalkit run suites/examples/coding_python.yaml --model mock

# Repeat each case 3 times to compute pass rate, score variance, and flaky flags
evalkit run suites/examples/basic.yaml --model mock --repeat 3

# Force saving / skipping persistence (defaults to saving when DATABASE_URL is set)
evalkit run suites/examples/basic.yaml --model mock --save
evalkit run suites/examples/basic.yaml --model mock --no-save

# Against an OpenAI-compatible provider with generation params and LLM judge
export OPENAI_API_KEY="sk-..."
# Optional: export OPENAI_BASE_URL="https://api.openai.com/v1"
evalkit run suites/examples/basic.yaml --model openai:gpt-4o-mini --temperature 0 --max-tokens 256 --seed 42
evalkit run my_rubric_suite.yaml --model openai:gpt-4o-mini --judge-model openai:gpt-4o-mini
```

### Inspect stored runs and diff for regressions

```bash
evalkit runs list
evalkit runs list --suite basic-exact-match --limit 10
evalkit runs show <run_id>

# Compare baseline run A against candidate run B
evalkit diff <run_a_id> <run_b_id>
evalkit diff <run_a_id> <run_b_id> --score-threshold 0.05 --pass-rate-threshold 0.05
evalkit diff <run_a_id> <run_b_id> --format json
evalkit diff <run_a_id> <run_b_id> --fail-on-regression
```

#### Example CI regression gate

```yaml
- name: Gate PR on eval regressions
  env:
    DATABASE_URL: ${{ secrets.EVALKIT_DATABASE_URL }}
    OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
  run: |
    evalkit diff "$BASELINE_RUN_ID" "$CANDIDATE_RUN_ID" \
      --score-threshold 0.05 \
      --pass-rate-threshold 0.05 \
      --fail-on-regression
```

Exit codes: `0` on success (or no regressions), `1` when one or more cases fail/error (or regressions exist with `--fail-on-regression`), `2` for invalid inputs, missing `DATABASE_URL`, unknown run IDs, or adapter errors.

## Code-Execution Sandbox

`code_exec` extracts Python code from model output (preferring `python`/`py`/`python3` fenced blocks, then untagged fences, then valid unfenced Python statements) and executes it against the case's tests inside a throwaway `python:3.12-slim` Docker container with:

- `--network none` (no external network access)
- `--read-only` root filesystem + `--tmpfs /tmp:rw,noexec,nosuid,size=64m`
- Dedicated temp directory mounted read-only at `/workspace:ro` and removed after every attempt
- `--user 65534:65534` (non-root), `--cap-drop ALL`, `--security-opt no-new-privileges:true`
- `--cpus`, `--memory` + equal `--memory-swap` (no swap), `--pids-limit`
- Wall-clock timeout with forced `docker rm -f` cleanup and 64 KiB cap per output stream
- Zero `shell=True` and zero model output interpolated into CLI arguments

Distinct statuses are reported for `no_code_found`, `timeout`, `oom`, `sandbox_error`, and ordinary `fail` (with passed/failed test counts and truncated stdout/stderr).

### Sandbox Limitations

Standard Docker containers provide defense-in-depth process and namespace isolation, **not** a hardware VM boundary. This sandbox does **not** protect against:

- Linux kernel privilege-escalation vulnerabilities (since containers share the host kernel; use gVisor, Kata Containers, or Firecracker microVMs for hostile multi-tenant workloads)
- Side-channel attacks (e.g., CPU timing/cache attacks) or container-runtime bugs in Docker itself
- Disk/host exhaustion if a user configures very large resource limits or runs excessive parallel sandboxes without tuning `--concurrency`
- Pulling untrusted base images — always pin trusted, digested images in production

## Development Checks

```bash
ruff check .
mypy src
pytest
```

Postgres tests (`test_migrations.py`, `test_repository.py`) run when `TEST_DATABASE_URL` or `DATABASE_URL` points to a reachable PostgreSQL instance. Docker sandbox limit tests (`@pytest.mark.docker`) run when a Docker daemon is available. Both skip cleanly otherwise and run automatically in GitHub Actions CI.

## Architecture Overview

```text
suites/*.yaml
   │
   ▼
loader.py        ──▶ Pydantic Suite / TestCase models (+ content_hash, code_test)
   │
   ▼
runner/engine.py ──▶ asyncio.Semaphore + runner/retry.py + repeat execution
   │                    ├── adapters/  (ModelAdapter ABC, MockAdapter, OpenAIAdapter)
   │                    ├── scorers/   (exact_match, regex, json_schema, llm_judge, code_exec)
   │                    └── sandbox/   (SandboxRunner ABC, FakeSandboxRunner, DockerSandboxRunner)
   ▼
models/results.py ─▶ RunResult / CaseResult / CaseSummary (pass rate, variance, flaky flag)
   │
   ├──▶ diff.py     ──▶ RunDiff (regression, improvement, newly_flaky, error_in_one_run, unchanged)
   ├──▶ cli.py      ──▶ Rich tables / JSON (run, runs list, runs show, diff)
   └──▶ db/         ──▶ SQLAlchemy 2.x ORM + Alembic migrations (0001, 0002) + RunRepository
```

## Design Decisions

Design decisions are documented here as each milestone component is built.

- **Packaging & layout:** `src/evalkit` layout with `hatchling` build backend, strict `mypy` targeting Python 3.12, and `ruff` linting (`E`, `F`, `I`, `UP`, `B`, `SIM`, `RUF`).
- **Local database readiness:** `docker-compose.yml` provisions PostgreSQL 16 with a healthcheck and named volume.
- **Strict Pydantic suite schemas:** `Suite`, `TestCase`, and `ScorerConfig` set `extra="forbid"` so typos in YAML fail fast with field-path errors rather than being silently ignored.
- **Suite default scorer + per-case override:** Suites define an optional `default_scorer` (defaulting to `exact_match`, accepting either string shorthand or a full config mapping), and individual cases can override it.
- **`httpx` OpenAI-compatible adapter vs. provider SDK:** `OpenAIAdapter` calls `/chat/completions` directly via `httpx.AsyncClient` using `OPENAI_API_KEY` (and optional `OPENAI_BASE_URL`) for lean dependencies and full control over retry classification.
- **Async scorer interface with structured context:** `Scorer.score(case, response)` is async and receives the full `TestCase` and `ModelResponse` objects so sync scorers, LLM-as-judge, and sandboxed code execution share one contract.
- **Custom async retry helper vs. `tenacity`:** `runner/retry.py` implements a small, typed exponential-backoff helper with jitter and injectable `sleep` for deterministic tests and zero extra dependencies.
- **Full raw outputs vs. truncation:** `results.raw_output` is stored as unbounded PostgreSQL `TEXT` so historical runs can always be re-scored.
- **`JSONB` for `adapter_params` and `code_test`:** Avoids repeated migrations as provider parameters and language configs evolve while staying queryable in Postgres.
- **Sync SQLAlchemy 2.x + `psycopg[binary]` vs. `asyncpg`:** Persistence happens once after `SuiteRunner.run()` completes, keeping `RunRepository`, Alembic migrations, and tests simple.
- **Judge retries & `scoring_error` semantics:** `LLMJudgeScorer` retries only transient `RetryableAdapterError` failures; malformed JSON, refusals, missing criteria, out-of-range scores, and exhausted timeouts produce explicit `scoring_error` with `score=None`.
- **Docker CLI (`create_subprocess_exec`) vs. Docker Python SDK:** Zero extra dependencies, native async timeout cancellation, exact 1:1 security flags, and clean `docker inspect` (for `OOMKilled`) + `docker rm -f` lifecycle without `shell=True`.
- **One throwaway container per attempt vs. reused pool:** Guarantees zero cross-case state leakage, lingering processes, or filesystem contamination from untrusted code.
- **Fixed delta regression threshold (`0.05`) vs. statistical tests:** Small eval repeat counts (`N = 1..5`) lack statistical power for hypothesis tests; configurable fixed deltas (`--score-threshold`, `--pass-rate-threshold`) are transparent and predictable in CI.
