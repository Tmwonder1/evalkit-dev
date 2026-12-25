# Releasing evalkit (v0.1.0 Checklist)

Follow these steps to cut a tagged release of `evalkit`:

1. **Verify version alignment**
   - Confirm `version` in `pyproject.toml` matches `evalkit.__version__` in `src/evalkit/__init__.py` (`0.1.0`).
   - Confirm `CHANGELOG.md` has a dated entry for the release version.

2. **Run all local checks**
   ```bash
   ruff check .
   mypy src
   alembic upgrade head
   pytest --cov=evalkit --cov-report=term-missing
   ```

3. **Verify Docker stack & smoke test**
   ```bash
   docker compose up --build -d
   curl -sf http://localhost:8000/health
   curl -sf http://localhost:8000/ready
   docker compose exec api evalkit keys create --name smoke
   ```
   Confirm creating a run via `POST /v1/runs`, polling `GET /v1/runs/{id}`, fetching `GET /v1/runs/{id}/report?format=html`, and running `GET /v1/diff` all succeed.

4. **Confirm CI is green on `main`**
   - Both the `check` job (ruff, mypy, Alembic, pytest + Postgres + Docker sandbox, coverage upload) and the `docker-smoke` job must pass.

5. **Tag and push the release**
   ```bash
   git checkout main
   git pull origin main
   git tag -a v0.1.0 -m "Release v0.1.0"
   git push origin v0.1.0
   ```

6. **Publish GitHub release notes**
   - Copy the `[0.1.0]` section from `CHANGELOG.md` into the GitHub Release page for `v0.1.0`.
   - Note any known limitations (single-process worker, in-memory rate limiter, standard Docker container isolation).
