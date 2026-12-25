# Changelog

All notable changes to `evalkit` are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-25

Initial public release covering Milestones 1–4.

### Added
- **Project & CLI skeleton (M1):** `src/evalkit` layout, strict `mypy` and `ruff` configuration, Typer CLI (`evalkit run`), MIT license, and GitHub Actions CI.
- **Suite schema & YAML loader (M1):** Strict Pydantic v2 models (`Suite`, `TestCase`, `ScorerConfig`) with clear validation errors and example suites under `suites/examples/`.
- **Model adapters (M1–M2):** Abstract `ModelAdapter` interface, deterministic `MockAdapter` (with scripted response sequences), and `httpx`-based OpenAI-compatible `OpenAIAdapter` reading credentials from environment variables.
- **Async runner & reproducibility (M1–M2):** Semaphore-bounded concurrency, exponential-backoff retries with jitter, `--repeat N`, per-case pass rate, score variance, flakiness detection (`FLAKY` flag), git commit SHA, and generation parameter tracking.
- **PostgreSQL persistence & migrations (M2–M4):** SQLAlchemy 2.x ORM models and Alembic migrations `0001_initial_schema`, `0002_code_test_and_diff_index`, and `0003_api_keys_and_run_lifecycle`, decoupled behind `RunRepository` and `ApiKeyRepository`.
- **Scorers (M1–M3):** Structured `ScoreResult` across `exact_match`, `regex`, `json_schema` (Draft 2020-12), versioned rubric-based `llm_judge` (`prompts/rubric_judge_v1.txt`, explicit `scoring_error` handling), and sandboxed Python `code_exec`.
- **Docker sandbox (M3):** `SandboxRunner` ABC, `FakeSandboxRunner`, and hardened `DockerSandboxRunner` (`--network none`, `--read-only`, non-root, `--cap-drop ALL`, `no-new-privileges`, CPU/memory/PID caps, wall-clock timeout, bounded output capture, throwaway container per attempt).
- **Run diffing (M3):** Repeat-aware `diff_runs()` engine and `evalkit diff` CLI (`--format table|json`, `--fail-on-regression`, configurable score/pass-rate thresholds).
- **Reports (M4):** Markdown and self-contained, auto-escaped HTML5 report generators (Jinja2, zero external assets) and `evalkit report <run_id> --format html|md --out <path>`.
- **FastAPI `/v1` HTTP service (M4):** Async background execution via in-process `RunWorker` with startup crash recovery, `POST /v1/runs`, `GET /v1/runs` (filters + offset pagination), `GET /v1/runs/{id}`, `GET /v1/runs/{id}/results`, `POST /v1/runs/{id}/cancel`, `GET /v1/diff`, `GET /v1/runs/{id}/report`, `/health`, `/ready`, hashed Bearer API key auth (`evalkit keys create|list|revoke`), per-key token-bucket rate limiting, request IDs, and structured JSON logging.
- **Packaging & docs (M4):** Multi-stage non-root `Dockerfile`, full `docker-compose.yml` (API + Postgres), CI coverage report and Docker smoke job, `docs/architecture.md`, and `docs/RELEASING.md`.
