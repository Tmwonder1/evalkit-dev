# evalkit

![coverage](https://img.shields.io/badge/coverage-90%25-brightgreen)
![python](https://img.shields.io/badge/python-3.12%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

> *Coverage badge reflects the GitHub Actions CI run (**90%** across `src/evalkit`, including Postgres and Docker integration tests; **83%** locally when those services are unavailable).*

An open-source LLM evaluation and regression-testing tool.

Users define test suites in YAML containing prompts, expected outputs, JSON schemas, weighted rubrics, or sandboxed Python code tests. `evalkit` runs suites asynchronously against one or more LLM adapters, scores outputs with pluggable scorers, repeats cases to surface flakiness, persists runs to PostgreSQL, diffs runs to flag regressions, renders Markdown/HTML reports, and exposes a FastAPI `/v1` service.

See [docs/architecture.md](docs/architecture.md) for the full system diagram, [CHANGELOG.md](CHANGELOG.md) for release notes, and [docs/RELEASING.md](docs/RELEASING.md) for the `v0.1.0` release checklist.

## Quickstart

### Prerequisites
- Python 3.12+
- `uv` (recommended) or `pip`
- Docker (for PostgreSQL, the API container stack, and sandboxed `code_exec` scoring)

### Local CLI Setup

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"

# Or with standard pip:
# python -m venv .venv
# .venv/Scripts/activate   # Windows (source .venv/bin/activate on macOS/Linux)
# pip install -e ".[dev]"
```

### Start API + PostgreSQL with Docker Compose

```bash
docker compose up --build -d

# Verify liveness and DB readiness
curl -sf http://localhost:8000/health
curl -sf http://localhost:8000/ready
```

### Create an API Key (Auth Setup)

Keys are stored as SHA-256 hashes (never plaintext). The raw key is printed once on creation:

```bash
# Inside Docker Compose:
docker compose exec api evalkit keys create --name dev

# Or locally with DATABASE_URL set:
export DATABASE_URL="postgresql+psycopg://evalkit:evalkit@localhost:5432/evalkit"
evalkit keys create --name dev
evalkit keys list
evalkit keys revoke <key-id-or-prefix>
```

### HTTP Service (API) Quickstart

```bash
export EVALKIT_API_KEY="ek_..."

# 1. Start a run asynchronously (202 Accepted)
RUN_ID=$(curl -sf -X POST http://localhost:8000/v1/runs \
  -H "Authorization: Bearer $EVALKIT_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mock",
    "repeat": 3,
    "concurrency": 4,
    "suite": {
      "name": "smoke",
      "cases": [
        {"id": "hello", "prompt": "Echo: hello", "expected": "hello", "tags": ["smoke"]}
      ]
    }
  }' | python -c "import sys, json; print(json.load(sys.stdin)['run_id'])")

# 2. Poll run status until succeeded/failed/cancelled
curl -sf "http://localhost:8000/v1/runs/$RUN_ID" \
  -H "Authorization: Bearer $EVALKIT_API_KEY"

# 3. List runs with filters and pagination
curl -sf "http://localhost:8000/v1/runs?suite=smoke&model=mock&status=succeeded&limit=20&offset=0" \
  -H "Authorization: Bearer $EVALKIT_API_KEY"

# 4. Paginate per-case results
curl -sf "http://localhost:8000/v1/runs/$RUN_ID/results?limit=50&offset=0" \
  -H "Authorization: Bearer $EVALKIT_API_KEY"

# 5. Fetch self-contained HTML or Markdown report
curl -sf "http://localhost:8000/v1/runs/$RUN_ID/report?format=html" \
  -H "Authorization: Bearer $EVALKIT_API_KEY" -o report.html

# 6. Diff two runs (exact parity with evalkit diff --format json)
curl -sf "http://localhost:8000/v1/diff?base=$BASE_RUN_ID&head=$RUN_ID" \
  -H "Authorization: Bearer $EVALKIT_API_KEY"

# 7. Cancel an in-flight run
curl -sf -X POST "http://localhost:8000/v1/runs/$RUN_ID/cancel" \
  -H "Authorization: Bearer $EVALKIT_API_KEY"
```

### CLI Usage

```bash
# Deterministic local run (no API key required)
evalkit run suites/examples/basic.yaml --model mock
evalkit run suites/examples/json_schema.yaml --model mock
evalkit run suites/examples/basic.yaml --model mock --repeat 3

# Sandboxed Python code execution (requires Docker daemon)
docker pull python:3.12-slim
evalkit run suites/examples/coding_python.yaml --model mock

# Save/skip PostgreSQL persistence (auto-saves when DATABASE_URL is set)
evalkit run suites/examples/basic.yaml --model mock --save
evalkit run suites/examples/basic.yaml --model mock --no-save

# Inspect stored runs
evalkit runs list
evalkit runs show <run_id>

# Generate Markdown or self-contained HTML reports
evalkit report <run_id> --format html --out report.html
evalkit report <run_id> --format md --base <baseline_run_id> --out report.md

# Diff runs and gate CI on regressions
evalkit diff <base_run_id> <head_run_id> --format table
evalkit diff <base_run_id> <head_run_id> --format json
evalkit diff <base_run_id> <head_run_id> --score-threshold 0.05 --pass-rate-threshold 0.05 --fail-on-regression
```

#### Statistical comparison (optional)

For high-repeat runs, use a significance test instead of fixed delta thresholds:

```bash
evalkit diff <base_run_id> <head_run_id> --stat-test fisher --alpha 0.05
evalkit diff <base_run_id> <head_run_id> --stat-test bootstrap --format json --fail-on-regression
```

- Fisher uses a two-sided exact test of the pass/fail counts.
- Bootstrap uses 10,000 reproducibly seeded resamples from pooled repeats under
  the null hypothesis, comparing mean numeric scores (or pass rates when
  either run lacks complete numeric scores).
- Both assume independent repeats. The bootstrap also assumes exchangeability
  under the null. A significant negative difference is a regression, a
  significant positive difference an improvement, and otherwise the case is unchanged.
- The JSON includes per-case `p_value` (null if not tested), test name and alpha.
  Cases with fewer than two repeats or infrastructure errors are not tested;
  errors unique to one run still get their own category. Flakiness remains
  visible in the case metadata.
- Significance is assessed per case, without across-case multiplicity
  correction. A nonsignificant result does not establish equivalence.
  Fixed thresholds remain the default when no test is selected.

#### Example CI Regression Gate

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

Exit codes: `0` on success (or no regressions), `1` when cases fail/error (or regressions exist with `--fail-on-regression`), `2` for invalid inputs, missing `DATABASE_URL`, unknown IDs, or adapter errors.

## Code-Execution Sandbox

`code_exec` extracts Python code from model output (`python`/`py`/`python3` fences, untagged fences, or valid unfenced statements) and runs it inside a throwaway `python:3.12-slim` Docker container with `--network none`, `--read-only` root FS, `--tmpfs /tmp:rw,noexec,nosuid,size=64m`, `--user 65534:65534`, `--cap-drop ALL`, `--security-opt no-new-privileges:true`, CPU/memory/PID caps, wall-clock timeout with forced `docker rm -f`, 64 KiB output caps, and zero `shell=True` or command interpolation.

### Sandbox Limitations

Standard Docker containers share the host Linux kernel and do **not** provide a hardware VM boundary (use gVisor, Kata Containers, or Firecracker microVMs for hostile multi-tenant workloads). They also do not defend against CPU/cache side channels, Docker runtime vulnerabilities, or disk/memory exhaustion if excessively high limits or concurrency are configured.

## Development Checks

```bash
ruff check .
mypy src
pytest --cov=evalkit --cov-report=term-missing
```

## Design Decisions

- **Packaging & layout:** `src/evalkit` layout with `hatchling`, strict `mypy` targeting Python 3.12, and `ruff` linting (`E`, `F`, `I`, `UP`, `B`, `SIM`, `RUF`).
- **Strict Pydantic schemas:** `Suite`, `TestCase`, and `ScorerConfig` set `extra="forbid"` so YAML typos fail fast with field-path errors.
- **`httpx` OpenAI-compatible adapter vs. provider SDK:** Lean dependencies, full control over HTTP status classification for our own retry layer, and compatibility with OpenAI, OpenRouter, Ollama, and vLLM.
- **Async scorer interface with structured context:** `Scorer.score(case, response)` receives the full `TestCase` and `ModelResponse`, fitting `exact_match`, `regex`, `json_schema`, `llm_judge`, and `code_exec` uniformly.
- **Custom async retry helper vs. `tenacity`:** Small typed helper with jitter and injectable `sleep` for deterministic backoff tests.
- **Full raw outputs & `JSONB` config:** `results.raw_output` is stored as unbounded PostgreSQL `TEXT` so historical runs can be re-scored; `adapter_params` and `code_test` use `JSONB` to evolve without repeated migrations.
- **Judge retries & `scoring_error` semantics:** Only transient adapter errors are retried; malformed JSON, refusals, out-of-range scores, and exhausted timeouts emit explicit `status="scoring_error"` with `score=None`.
- **Docker CLI (`create_subprocess_exec`) vs. Docker SDK:** Zero extra dependencies, native async timeout cancellation, exact 1:1 security flags, and clean `docker inspect` + `docker rm -f` lifecycle without `shell=True`.
- **One throwaway container per attempt vs. reused pool:** Guarantees zero cross-case state leakage or lingering processes.
- **Fixed delta regression threshold (`0.05`) vs. statistical tests:** Small eval repeat counts (`N = 1..5`) lack statistical power; fixed deltas are transparent and predictable in CI.
- **In-process `asyncio` worker vs. external queue:** Keeps v0.1.0 deployment to API + Postgres only, while isolating lifecycle behind `RunWorker` so a queue backend (Celery/RQ/Arq) can replace it later.
- **Sync SQLAlchemy (`psycopg` v3) via threadpool vs. async DB driver in FastAPI:** Reuses `RunRepository` and `ApiKeyRepository` directly via `run_in_threadpool` with zero duplicated SQL/ORM code and a single driver across CLI, Alembic, and API.
- **Offset vs. cursor pagination:** Simple for `curl`/CLI consumers and provides exact `total` counts; cursor pagination can be added if run counts reach millions.
- **Hashed API keys & in-memory token bucket:** Keys use `SHA-256` + `hmac.compare_digest` (`ek_...`, never stored in plaintext). Rate limiting uses a per-key in-process token bucket that must move to Redis for multi-replica deployments.
- **Self-contained escaped HTML reports:** Jinja2 `autoescape=True` with inline CSS and zero external assets prevents XSS from malicious model outputs and works completely offline.

## Known Limitations

- **Single-process worker:** In-flight API runs live in one process's memory and cannot resume after a crash (startup recovery marks stuck `running`/`queued` runs as `failed` with a clear reason).
- **In-memory rate limiting:** Token buckets are not shared across multiple API replicas (requires Redis to scale horizontally).
- **Offset pagination:** Deep offsets scan preceding rows on very large tables.
- **Single-tenant API keys:** No multi-user accounts, RBAC, or per-key suite scoping.
- **Python-only sandbox:** Only Python is supported in `code_exec`, and standard Docker containers share the host Linux kernel (see Sandbox Limitations above).
