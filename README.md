# evalkit

An open-source LLM evaluation and regression-testing tool.

Users define test suites in YAML containing prompts, expected outputs or rubrics, and tags. `evalkit` runs suites asynchronously against one or more LLM adapters, scores outputs with pluggable scorers, and reports results.

> **Status:** Milestone 1 — core suite schema, YAML loader, model adapters, built-in scorers, async runner with retry/concurrency control, and CLI. Persistence (PostgreSQL via SQLAlchemy + Alembic), FastAPI service, LLM-as-judge, code-execution sandbox, and run diffing are planned for later milestones.

## Quickstart

### Prerequisites
- Python 3.12+
- `uv` (recommended) or `pip`
- Docker (for local PostgreSQL, used in Milestone 2+)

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

### Start local PostgreSQL

```bash
docker compose up -d
```

### Run an evaluation suite

```bash
# Deterministic local run (no API key required)
evalkit run suites/examples/basic.yaml --model mock

# Regex extraction example suite with custom concurrency and retry limit
evalkit run suites/examples/regex_extraction.yaml --model mock --concurrency 4 --max-retries 2

# Against an OpenAI-compatible provider
export OPENAI_API_KEY="sk-..."
# Optional: export OPENAI_BASE_URL="https://api.openai.com/v1"
evalkit run suites/examples/basic.yaml --model openai:gpt-4o-mini
```

Exit codes: `0` when all cases pass, `1` when one or more cases fail or error, `2` for invalid suite files or adapter configuration errors.

### Development checks

```bash
ruff check .
mypy src
pytest
```

## Architecture Overview

```text
suites/*.yaml
   │
   ▼
loader.py        ──▶ Pydantic Suite / TestCase models
   │
   ▼
runner/engine.py ──▶ asyncio.Semaphore + runner/retry.py (exponential backoff)
   │                    ├── adapters/  (ModelAdapter ABC, MockAdapter, OpenAIAdapter)
   │                    └── scorers/   (Scorer ABC, exact_match, regex)
   ▼
models/results.py ─▶ RunResult / CaseResult
   │
   ▼
cli.py           ──▶ Rich table output (future: PostgreSQL storage & diffing)
```

## Design Decisions

Design decisions are documented here as each milestone component is built.

- **Packaging & layout:** `src/evalkit` layout with `hatchling` build backend, strict `mypy` targeting Python 3.12, and `ruff` linting (`E`, `F`, `I`, `UP`, `B`, `SIM`, `RUF`).
- **Local database readiness:** `docker-compose.yml` provisions PostgreSQL 16 with a healthcheck and named volume so Milestone 2 persistence can connect immediately.
- **Strict Pydantic suite schemas:** `Suite`, `TestCase`, and `ScorerConfig` set `extra="forbid"` so typos in YAML fail fast with field-path errors rather than being silently ignored.
- **Suite default scorer + per-case override:** Suites define an optional `default_scorer` (defaulting to `exact_match`, accepting either string shorthand or a full config mapping), and individual cases can override it. This keeps simple suites concise while supporting mixed scorers in a single file.
- **`httpx` OpenAI-compatible adapter vs. provider SDK:** `OpenAIAdapter` calls `/chat/completions` directly via `httpx.AsyncClient` using `OPENAI_API_KEY` (and optional `OPENAI_BASE_URL`). This keeps dependencies lean, gives full control over HTTP status classification for our own retry layer (avoiding double retries), and works with OpenAI, OpenRouter, Ollama, and vLLM.
- **Async scorer interface with structured context:** `Scorer.score(case, response)` is async and receives the full `TestCase` and `ModelResponse` objects. Built-in scorers (`exact_match`, `regex`) need no I/O, but this contract avoids breaking changes when adding LLM-as-judge or code-execution scorers in later milestones.
- **Custom async retry helper vs. `tenacity`:** `runner/retry.py` implements a small, typed exponential-backoff helper with jitter and an injectable `sleep` function. It adds zero dependencies and lets retry tests verify exact backoff schedules without real sleeps.
- **Full raw outputs vs. truncation:** `results.raw_output` is stored as unbounded PostgreSQL `TEXT` (TOAST compresses large payloads automatically). Truncation would break reproducibility and prevent re-scoring historical runs (e.g., JSON schema checks or re-judging).
- **`JSONB` for `adapter_params` vs. normalized columns:** Generation parameters vary across providers and evolve frequently; storing `adapter_params` as `JSONB` avoids repeated schema migrations while remaining queryable in Postgres.
- **Sync SQLAlchemy 2.x + `psycopg[binary]` vs. `asyncpg`:** Persistence happens once after `SuiteRunner.run()` completes, so sync `psycopg` v3 keeps `RunRepository`, Alembic migrations, and tests simple without requiring a second sync driver for Alembic.
- **Judge retries & `scoring_error` semantics:** `LLMJudgeScorer` retries only transient `RetryableAdapterError` failures (429/5xx/timeouts). Malformed JSON, refusals, missing criteria, out-of-range scores, and exhausted timeouts return an explicit `status="scoring_error"` with `score=None` instead of crashing or silently recording `0.0`.
