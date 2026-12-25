# evalkit

An open-source LLM evaluation and regression-testing tool.

Users define test suites in YAML containing prompts, expected outputs, JSON schemas, or weighted rubrics, and tags. `evalkit` runs suites asynchronously against one or more LLM adapters, scores outputs with pluggable scorers, optionally repeats cases to surface flakiness, and persists runs to PostgreSQL.

> **Status:** Milestone 2 — suite schema, YAML loader, model adapters (`mock`, `openai`), structured scorers (`exact_match`, `regex`, `json_schema`, versioned `llm_judge`), async runner with retry/concurrency/repeats/flakiness detection, SQLAlchemy 2.x + Alembic PostgreSQL persistence, CLI (`run`, `runs list`, `runs show`), tests, and CI. FastAPI service, code-execution sandbox, run diffing, and HTML reports are planned for later milestones.

## Quickstart

### Prerequisites
- Python 3.12+
- `uv` (recommended) or `pip`
- Docker (for local PostgreSQL)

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

### Run an evaluation suite

```bash
# Deterministic local run (no API key required)
evalkit run suites/examples/basic.yaml --model mock

# JSON Schema validation example
evalkit run suites/examples/json_schema.yaml --model mock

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

### Inspect stored runs

```bash
evalkit runs list
evalkit runs list --suite basic-exact-match --limit 10
evalkit runs show <run_id>
```

Exit codes: `0` when all cases pass, `1` when one or more cases fail or error, `2` for invalid suite files, missing `DATABASE_URL`, unknown run IDs, or adapter configuration errors.

### Development checks

```bash
ruff check .
mypy src
pytest
```

Postgres integration and migration tests run automatically when `TEST_DATABASE_URL` or `DATABASE_URL` points to a reachable PostgreSQL database (and skip cleanly otherwise).

## Architecture Overview

```text
suites/*.yaml
   │
   ▼
loader.py        ──▶ Pydantic Suite / TestCase models (+ content_hash)
   │
   ▼
runner/engine.py ──▶ asyncio.Semaphore + runner/retry.py + repeat execution
   │                    ├── adapters/  (ModelAdapter ABC, MockAdapter, OpenAIAdapter)
   │                    └── scorers/   (exact_match, regex, json_schema, llm_judge + versioned prompts/)
   ▼
models/results.py ─▶ RunResult / CaseResult / CaseSummary (pass rate, variance, flaky flag)
   │
   ├──▶ cli.py      ──▶ Rich tables (evalkit run, evalkit runs list, evalkit runs show)
   └──▶ db/         ──▶ SQLAlchemy 2.x ORM + Alembic migrations + RunRepository (decoupled from runner)
```

## Design Decisions

Design decisions are documented here as each milestone component is built.

- **Packaging & layout:** `src/evalkit` layout with `hatchling` build backend, strict `mypy` targeting Python 3.12, and `ruff` linting (`E`, `F`, `I`, `UP`, `B`, `SIM`, `RUF`).
- **Local database readiness:** `docker-compose.yml` provisions PostgreSQL 16 with a healthcheck and named volume.
- **Strict Pydantic suite schemas:** `Suite`, `TestCase`, and `ScorerConfig` set `extra="forbid"` so typos in YAML fail fast with field-path errors rather than being silently ignored.
- **Suite default scorer + per-case override:** Suites define an optional `default_scorer` (defaulting to `exact_match`, accepting either string shorthand or a full config mapping), and individual cases can override it. This keeps simple suites concise while supporting mixed scorers in a single file.
- **`httpx` OpenAI-compatible adapter vs. provider SDK:** `OpenAIAdapter` calls `/chat/completions` directly via `httpx.AsyncClient` using `OPENAI_API_KEY` (and optional `OPENAI_BASE_URL`). This keeps dependencies lean, gives full control over HTTP status classification for our own retry layer (avoiding double retries), and works with OpenAI, OpenRouter, Ollama, and vLLM.
- **Async scorer interface with structured context:** `Scorer.score(case, response)` is async and receives the full `TestCase` and `ModelResponse` objects. Built-in scorers (`exact_match`, `regex`) need no I/O, and the same contract supports `json_schema` and `llm_judge` without breaking changes.
- **Custom async retry helper vs. `tenacity`:** `runner/retry.py` implements a small, typed exponential-backoff helper with jitter and an injectable `sleep` function. It adds zero dependencies and lets retry tests verify exact backoff schedules without real sleeps.
- **Full raw outputs vs. truncation:** `results.raw_output` is stored as unbounded PostgreSQL `TEXT` (TOAST compresses large payloads automatically). Truncation would break reproducibility and prevent re-scoring historical runs (e.g., JSON schema checks or re-judging).
- **`JSONB` for `adapter_params` vs. normalized columns:** Generation parameters vary across providers and evolve frequently; storing `adapter_params` as `JSONB` avoids repeated schema migrations while remaining queryable in Postgres.
- **Sync SQLAlchemy 2.x + `psycopg[binary]` vs. `asyncpg`:** Persistence happens once after `SuiteRunner.run()` completes, so sync `psycopg` v3 keeps `RunRepository`, Alembic migrations, and tests simple without requiring a second sync driver for Alembic.
- **Judge retries & `scoring_error` semantics:** `LLMJudgeScorer` retries only transient `RetryableAdapterError` failures (429/5xx/timeouts). Malformed JSON, refusals, missing criteria, out-of-range scores, and exhausted timeouts return an explicit `status="scoring_error"` with `score=None` instead of crashing or silently recording `0.0`.
