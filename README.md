# evalkit

**Catch LLM regressions before your users do.** evalkit runs test suites against language models, scores the outputs, stores every run in PostgreSQL, and tells you exactly which cases got better or worse between two runs.

![CI](https://github.com/Tmwonder1/evalkit-dev/actions/workflows/ci.yml/badge.svg)
![coverage](https://img.shields.io/badge/coverage-90%25-brightgreen)
![python](https://img.shields.io/badge/python-3.12%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

> *Coverage badge reflects the GitHub Actions CI run (**90%** across `src/evalkit`, including Postgres and Docker sandbox tests; **83%** locally without those services).*

## Quickstart

No API key or database required to try it with the built-in mock adapter:

```bash
git clone https://github.com/Tmwonder1/evalkit-dev.git && cd evalkit-dev
pip install -e ".[dev]"

evalkit run suites/examples/basic.yaml --model mock --repeat 3
```

Real output:

```text
             evalkit — basic-exact-match (mock, repeat=3)
┌──────────────────────┬────────────┬────────────┬──────────┬────────┐
│ Case ID              │  Pass Rate │ Mean Score │ Variance │ Flag   │
├──────────────────────┼────────────┼────────────┼──────────┼────────┤
│ greeting             │ 3/3 (100%) │       1.00 │   0.0000 │ STABLE │
│ capital-of-france    │ 3/3 (100%) │       1.00 │   0.0000 │ STABLE │
│ case-insensitive-yes │ 3/3 (100%) │       1.00 │   0.0000 │ STABLE │
└──────────────────────┴────────────┴────────────┴──────────┴────────┘
Passed: 9/9 (100.0%) | Flaky cases: 0
```

With PostgreSQL and the HTTP API (Docker Compose runs migrations automatically):

```bash
export OPENAI_API_KEY="sk-..."   # optional; omit when using --model mock
docker compose up --build -d

curl -sf http://localhost:8000/health
curl -sf http://localhost:8000/ready

# Create an API key for /v1/* (stored hashed; printed once)
docker compose exec api evalkit keys create --name dev
```

Or run the CLI directly against local Postgres:

```bash
export DATABASE_URL="postgresql+psycopg://evalkit:evalkit@localhost:5432/evalkit"
alembic upgrade head

evalkit run suites/examples/basic.yaml --model openai:gpt-4o-mini --repeat 3
evalkit runs list
evalkit runs show <run_id>
evalkit diff <base_run_id> <head_run_id> --fail-on-regression
evalkit report <run_id> --format html --out report.html
```

## Why

Changing a prompt, a model version, or a temperature setting can quietly break behavior that used to work. Spot-checking doesn't scale, and a single pass/fail run is noisy because model outputs vary. evalkit treats evaluation like regression testing:

- **Reproducible runs:** records suite content hash, model name/version, generation parameters (`temperature`, `max_tokens`, `seed`), and git commit SHA
- **Repeated attempts per case:** computes pass rate and score variance across repeats and flags flaky cases instead of hiding them
- **Signal over noise:** diffs classify each case as `regression`, `improvement`, `newly_flaky`, `error_in_one_run`, or `unchanged` using configurable thresholds by default or optional statistical tests

## Features

- **YAML test suites:** strict Pydantic v2 schemas (`extra="forbid"`) with prompts, expected outputs, JSON schemas, weighted rubrics, Python code tests, and tags
- **Pluggable scorers:** `exact_match`, `regex`, `json_schema` (Draft 2020-12), versioned rubric-based `llm_judge`, and sandboxed Python `code_exec`
- **Hardened Docker sandbox:** model-generated Python runs in a throwaway `python:3.12-slim` container (`--network none`, `--read-only` root FS, non-root `65534:65534`, `--cap-drop ALL`, `no-new-privileges`, CPU/memory/PID caps, wall-clock timeout, 64 KiB output caps)
- **PostgreSQL persistence:** suites, cases, runs, raw outputs, structured scores, and hashed API keys via SQLAlchemy 2.x and Alembic migrations
- **Run diffing:** repeat-aware regression detection with `--format table|json` and `--fail-on-regression` for CI gates
- **CLI and FastAPI `/v1` service:** Typer CLI plus an HTTP API with async background execution, crash recovery, Bearer API-key auth, per-key token-bucket rate limiting, request IDs, and structured JSON logging
- **Self-contained reports:** Markdown and auto-escaped HTML5 reports (Jinja2, inline CSS, zero external assets)

## Example suite

```yaml
name: basic-qa
cases:
  - id: capital-france
    prompt: "What is the capital of France? Answer in one word."
    expected: '^paris\.?$'
    scorer:
      type: regex
      case_sensitive: false
    tags: [geography, easy]

  - id: add-numbers
    prompt: "Write a Python function add(a, b) that returns their sum."
    scorer: code_exec
    code_test:
      language: python
      timeout_seconds: 5.0
      tests: |
        from solution import add

        def test_positive():
            assert add(2, 3) == 5
    tags: [coding]
```

## Example diff output

Captured from `diff_runs()` + the CLI table renderer across two 3-repeat mock runs (`basic-qa`):

```text
Summary: matched=4 | regressions=1 | improvements=1 | newly_flaky=1 | error_in_one_run=0 |
unchanged=1 | added=0 | removed=0 | mean_score_delta=-0.083
                                      evalkit — Changed Cases
┌──────────────┬─────────────┬─────────────┬──────────────┬────────────────────────────────────────┐
│ Case ID      │ Category    │ Pass A -> B │ Score A -> B │ Reason                                 │
├──────────────┼─────────────┼─────────────┼──────────────┼────────────────────────────────────────┤
│ greeting     │ NEWLY_FLAKY │ 100% -> 67% │ 1.00 -> 0.67 │ pass rate became flaky (100% -> 67%)   │
│ json-extract │ REGRESSION  │  100% -> 0% │ 1.00 -> 0.00 │ pass rate 100% -> 0%; score 1.00 ->    │
│              │             │             │              │ 0.00 (-1.00)                           │
│ date-check   │ IMPROVEMENT │  0% -> 100% │ 0.00 -> 1.00 │ pass rate 0% -> 100%; score 0.00 ->    │
│              │             │             │              │ 1.00 (+1.00)                           │
└──────────────┴─────────────┴─────────────┴──────────────┴────────────────────────────────────────┘
```

### Statistical comparison (optional)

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

### CI regression gate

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

## HTTP API quickstart

```bash
export EVALKIT_API_KEY="ek_..."

# Start a run asynchronously (202 Accepted)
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

curl -sf "http://localhost:8000/v1/runs/$RUN_ID" -H "Authorization: Bearer $EVALKIT_API_KEY"
curl -sf "http://localhost:8000/v1/runs?suite=smoke&limit=20&offset=0" -H "Authorization: Bearer $EVALKIT_API_KEY"
curl -sf "http://localhost:8000/v1/runs/$RUN_ID/results?limit=50&offset=0" -H "Authorization: Bearer $EVALKIT_API_KEY"
curl -sf "http://localhost:8000/v1/runs/$RUN_ID/report?format=html" -H "Authorization: Bearer $EVALKIT_API_KEY" -o report.html
curl -sf "http://localhost:8000/v1/diff?base=$BASE_RUN_ID&head=$RUN_ID" -H "Authorization: Bearer $EVALKIT_API_KEY"
curl -sf -X POST "http://localhost:8000/v1/runs/$RUN_ID/cancel" -H "Authorization: Bearer $EVALKIT_API_KEY"
```

## Architecture

```text
CLI / FastAPI -> SuiteRunner (async, retries, repeats) -> Model adapters
                      |
                      +-> Scorers -> Docker sandbox (for code_exec)
                      |
                  RunRepository -> PostgreSQL
```

See [docs/architecture.md](docs/architecture.md) for the full Mermaid diagram, [CHANGELOG.md](CHANGELOG.md) for release notes, and [docs/RELEASING.md](docs/RELEASING.md) for the `v0.1.0` release checklist.

## Design decisions

- **PostgreSQL over SQLite:** concurrent runs, JSONB flexibility for `adapter_params`/`code_test`, and indexed run history for diffs.
- **Reproducibility first:** each run records the suite content hash, model name/version, generation parameters, and git commit SHA.
- **Repeats over single shots:** diffs compare pass rates and mean scores against configurable fixed deltas (`0.05` default) or an optional significance test instead of single outputs, so jitter isn't reported as a regression.
- **Untrusted by default:** model output is never interpolated into shell commands, HTML reports are Jinja2 auto-escaped with zero external assets, and `code_exec` runs in throwaway locked-down Docker containers.
- **Thin API, shared core:** FastAPI reuses `RunRepository`, `ApiKeyRepository`, `SuiteRunner`, `diff_runs`, and report generators directly (`run_in_threadpool` for sync `psycopg` v3), avoiding duplicated SQL or scoring logic.
- **Explicit error states:** judge timeouts, refusals, and malformed JSON return `scoring_error` (`score=None`); code extraction and container failures return distinct `no_code_found`, `timeout`, `oom`, and `sandbox_error` statuses rather than silent zeros.
- **Lean adapters & retries:** `OpenAIAdapter` uses `httpx` directly and a small custom exponential-backoff helper so HTTP retry classification and tests stay simple and dependency-light.

## Known limitations

- **Single-process background worker:** API runs execute as in-process `asyncio` tasks and cannot resume across restarts (startup recovery marks stuck `running`/`queued` runs as `failed` with a clear reason). See issue [#8](https://github.com/Tmwonder1/evalkit-dev/issues/8).
- **In-memory rate limiting:** the per-key token bucket resets on restart and is not shared across multiple API replicas. See issue [#9](https://github.com/Tmwonder1/evalkit-dev/issues/9).
- **Offset pagination:** deep offsets on `GET /v1/runs` and `GET /v1/runs/{id}/results` scan preceding rows on large tables. See issue [#10](https://github.com/Tmwonder1/evalkit-dev/issues/10).
- **Container isolation boundary:** the `code_exec` sandbox uses standard Docker containers sharing the host Linux kernel; it is **not** a substitute for a VM/microVM (gVisor, Kata, Firecracker) on hostile multi-tenant workloads.
- **Python-only sandbox:** `code_exec` currently supports only Python. See issue [#6](https://github.com/Tmwonder1/evalkit-dev/issues/6).
- **Single-tenant API keys:** no multi-user accounts/RBAC.

## Roadmap

Planned work is tracked in [GitHub issues](https://github.com/Tmwonder1/evalkit-dev/issues) and the `v0.2.0` label.

## Contributing

Issues labeled `good first issue` are a good place to start. Before opening a PR, run:

```bash
ruff check .
mypy src
pytest
```

## License

MIT
