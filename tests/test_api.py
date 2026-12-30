from __future__ import annotations

import asyncio
import json
import logging
import time
from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

from fastapi.testclient import TestClient

from evalkit.adapters.mock import MockAdapter
from evalkit.api import create_app
from evalkit.api.logging import JsonLogFormatter
from evalkit.api.rate_limit import TokenBucketLimiter
from evalkit.db.api_keys import ApiKeyInfo, generate_api_key, hash_api_key
from evalkit.db.repository import STALE_RUN_REASON, RunSummary
from evalkit.diff import diff_runs
from evalkit.models.results import AdapterParams, CaseResult, ModelResponse, RunResult, RunStatus
from evalkit.models.suite import Suite
from evalkit.sandbox.fake import FakeSandboxRunner


class InMemoryApiKeyRepo:
    def __init__(self) -> None:
        self._by_hash: dict[str, tuple[ApiKeyInfo, bool]] = {}

    def add_key(self, name: str, *, revoked: bool = False) -> tuple[str, ApiKeyInfo]:
        raw, prefix, key_hash = generate_api_key()
        info = ApiKeyInfo(
            id=uuid4(),
            name=name,
            key_prefix=prefix,
            created_at=datetime.now(UTC),
            revoked_at=datetime.now(UTC) if revoked else None,
        )
        self._by_hash[key_hash] = (info, revoked)
        return raw, info

    def verify_key(self, raw_key: str) -> ApiKeyInfo | None:
        entry = self._by_hash.get(hash_api_key(raw_key))
        if entry is None:
            return None
        info, revoked = entry
        if revoked or not info.is_active:
            return None
        return info


class InMemoryRunRepo:
    def __init__(self, *, healthy: bool = True) -> None:
        self.healthy = healthy
        self.runs: dict[UUID, RunResult] = {}
        self.suites: dict[str, Suite] = {}

    def check_connection(self) -> bool:
        return self.healthy

    def mark_stale_runs_failed(self) -> int:
        count = 0
        now = datetime.now(UTC)
        for rid, run in list(self.runs.items()):
            if run.status in {"running", "queued"}:
                self.runs[rid] = run.model_copy(
                    update={
                        "status": "failed",
                        "status_reason": STALE_RUN_REASON,
                        "finished_at": now,
                    }
                )
                count += 1
        return count

    def create_queued_run(
        self,
        suite: Suite,
        *,
        model: str,
        adapter_params: dict[str, Any],
        repeat_count: int,
        git_commit: str | None = None,
    ) -> RunResult:
        rid = uuid4()
        self.suites[suite.name] = suite
        run = RunResult(
            run_id=rid,
            suite_name=suite.name,
            suite_content_hash=suite.content_hash(),
            model=model,
            adapter_params=dict(adapter_params),
            repeat_count=repeat_count,
            git_commit=git_commit,
            status="queued",
            started_at=datetime.now(UTC),
            finished_at=None,
            results=[],
        )
        self.runs[rid] = run
        return run

    def update_run_status(
        self,
        run_id: UUID,
        status: RunStatus,
        *,
        reason: str | None = None,
        finished_at: datetime | None = None,
    ) -> bool:
        run = self.runs.get(run_id)
        if run is None:
            return False
        updates: dict[str, Any] = {"status": status, "status_reason": reason}
        if finished_at is not None:
            updates["finished_at"] = finished_at
        self.runs[run_id] = run.model_copy(update=updates)
        return True

    def complete_run(
        self,
        run_id: UUID,
        run_result: RunResult,
        *,
        final_status: RunStatus = "succeeded",
        status_reason: str | None = None,
    ) -> RunResult:
        completed = run_result.model_copy(
            update={
                "run_id": run_id,
                "status": final_status,
                "status_reason": status_reason,
                "finished_at": run_result.finished_at or datetime.now(UTC),
            }
        )
        self.runs[run_id] = completed
        return completed

    def list_runs_paginated(
        self,
        *,
        limit: int = 20,
        offset: int = 0,
        suite_name: str | None = None,
        model: str | None = None,
        status: str | None = None,
        started_after: datetime | None = None,
        started_before: datetime | None = None,
        after: tuple[datetime, UUID] | None = None,
    ) -> tuple[list[RunSummary], int]:
        items = list(self.runs.values())
        if suite_name is not None:
            items = [r for r in items if r.suite_name == suite_name]
        if model is not None:
            items = [r for r in items if r.model == model]
        if status is not None:
            items = [r for r in items if r.status == status]
        if started_after is not None:
            items = [r for r in items if r.started_at >= started_after]
        if started_before is not None:
            items = [r for r in items if r.started_at <= started_before]
        items.sort(key=lambda r: (r.started_at, r.run_id), reverse=True)
        total = len(items)
        if after is not None:
            items = [r for r in items if (r.started_at, r.run_id) < after]
        page = items[offset : offset + limit]
        summaries = [
            RunSummary(
                run_id=r.run_id or uuid4(),
                suite_name=r.suite_name,
                suite_content_hash=r.suite_content_hash,
                model=r.model,
                model_version=r.model_version,
                repeat_count=r.repeat_count,
                status=r.status,
                status_reason=r.status_reason,
                total=r.total,
                passed_count=r.passed_count,
                failed_count=r.failed_count,
                pass_rate=r.pass_rate,
                flaky_count=len(r.flaky_cases),
                started_at=r.started_at,
                finished_at=r.finished_at,
            )
            for r in page
        ]
        return summaries, total

    def list_positioned_results(
        self,
        run_id: UUID,
        *,
        limit: int = 50,
        offset: int = 0,
        after: tuple[int, int] | None = None,
    ) -> tuple[list[tuple[int, CaseResult]], int] | None:
        run = self.runs.get(run_id)
        if run is None:
            return None
        total = len(run.results)
        positions = {case.id: i for i, case in enumerate(self.suites[run.suite_name].cases)}
        rows = [(positions[r.case_id], r) for r in run.results]
        rows.sort(key=lambda row: (row[0], row[1].repeat_index))
        if after is not None:
            rows = [(pos, r) for pos, r in rows if (pos, r.repeat_index) > after]
        return rows[offset : offset + limit], total

    def get_latest_suite_by_name(self, name: str) -> Suite | None:
        return self.suites.get(name)

    def get_run(self, run_id: UUID) -> RunResult | None:
        return self.runs.get(run_id)

    def get_runs_pair(
        self,
        run_a_id: UUID,
        run_b_id: UUID,
    ) -> tuple[RunResult | None, RunResult | None]:
        return self.runs.get(run_a_id), self.runs.get(run_b_id)


def _poll_until_done(client: TestClient, run_id: str, headers: dict[str, str]) -> dict[str, Any]:
    for _ in range(50):
        resp = client.get(f"/v1/runs/{run_id}", headers=headers)
        assert resp.status_code == 200
        data: dict[str, Any] = resp.json()
        if data["status"] in {"succeeded", "failed", "cancelled"}:
            return data
        time.sleep(0.02)
    raise AssertionError(f"Run {run_id} did not reach terminal state in time")


def test_health_ready_and_auth_failures() -> None:
    run_repo = InMemoryRunRepo(healthy=True)
    key_repo = InMemoryApiKeyRepo()
    _raw, _ = key_repo.add_key("active")
    revoked_key, _ = key_repo.add_key("revoked", revoked=True)

    app = create_app(
        run_repo=run_repo,
        api_key_repo=key_repo,
        adapter_factory=lambda spec, params=None: MockAdapter(params=params),
        sandbox_factory=FakeSandboxRunner,
        rate_limiter=TokenBucketLimiter(rate_per_sec=100.0, burst=100.0),
    )
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 200

        # Missing header
        r1 = client.get("/v1/runs")
        assert r1.status_code == 401
        assert r1.json()["error"]["code"] == "unauthorized"
        assert r1.json()["error"]["request_id"]
        assert r1.headers["X-Request-ID"] == r1.json()["error"]["request_id"]

        # Wrong key
        r2 = client.get("/v1/runs", headers={"Authorization": "Bearer ek_invalid"})
        assert r2.status_code == 401

        # Revoked key
        r3 = client.get("/v1/runs", headers={"Authorization": f"Bearer {revoked_key}"})
        assert r3.status_code == 401

    unhealthy_app = create_app(
        run_repo=InMemoryRunRepo(healthy=False),
        api_key_repo=key_repo,
        sandbox_factory=FakeSandboxRunner,
    )
    with TestClient(unhealthy_app) as client:
        assert client.get("/ready").status_code == 503


def test_rate_limiting_returns_429_with_retry_after() -> None:
    now = 100.0
    limiter = TokenBucketLimiter(rate_per_sec=1.0, burst=2.0, clock=lambda: now)
    key_repo = InMemoryApiKeyRepo()
    raw_key, _ = key_repo.add_key("limited")
    headers = {"Authorization": f"Bearer {raw_key}"}

    app = create_app(
        run_repo=InMemoryRunRepo(),
        api_key_repo=key_repo,
        rate_limiter=limiter,
        sandbox_factory=FakeSandboxRunner,
    )
    with TestClient(app) as client:
        assert client.get("/v1/runs", headers=headers).status_code == 200
        assert client.get("/v1/runs", headers=headers).status_code == 200
        blocked = client.get("/v1/runs", headers=headers)
        assert blocked.status_code == 429
        assert "Retry-After" in blocked.headers


def test_run_lifecycle_pagination_filters_diff_and_reports() -> None:
    run_repo = InMemoryRunRepo()
    key_repo = InMemoryApiKeyRepo()
    raw_key, _ = key_repo.add_key("ci")
    headers = {"Authorization": f"Bearer {raw_key}"}

    app = create_app(
        run_repo=run_repo,
        api_key_repo=key_repo,
        adapter_factory=lambda spec, params=None: MockAdapter(params=params),
        sandbox_factory=FakeSandboxRunner,
        rate_limiter=TokenBucketLimiter(rate_per_sec=100.0, burst=100.0),
    )
    suite_payload = {
        "name": "api-suite",
        "cases": [
            {
                "id": "c1",
                "prompt": "Echo: hello",
                "expected": "hello",
                "tags": ["smoke"],
            },
            {
                "id": "c2",
                "prompt": 'Echo: <script>alert("x")</script>',
                "expected": "safe",
                "tags": ["security"],
            },
        ],
    }

    with TestClient(app) as client:
        # Start run A via inline suite JSON
        resp_a = client.post(
            "/v1/runs",
            headers=headers,
            json={"suite": suite_payload, "model": "mock", "repeat": 2},
        )
        assert resp_a.status_code == 202
        run_a_id = resp_a.json()["run_id"]
        done_a = _poll_until_done(client, run_a_id, headers)
        assert done_a["status"] == "succeeded"
        assert done_a["total"] == 4

        # Start run B referencing stored suite_name
        resp_b = client.post(
            "/v1/runs",
            headers=headers,
            json={"suite_name": "api-suite", "model": "mock", "repeat": 1},
        )
        assert resp_b.status_code == 202
        run_b_id = resp_b.json()["run_id"]
        done_b = _poll_until_done(client, run_b_id, headers)
        assert done_b["status"] == "succeeded"

        # Cancel already terminal run -> 409
        cancel_done = client.post(f"/v1/runs/{run_b_id}/cancel", headers=headers)
        assert cancel_done.status_code == 409

        # Pagination + filters on /v1/runs
        listed = client.get("/v1/runs?suite=api-suite&limit=1&offset=0", headers=headers)
        assert listed.status_code == 200
        assert listed.json()["total"] == 2
        assert len(listed.json()["items"]) == 1

        empty = client.get("/v1/runs?model=nonexistent", headers=headers)
        assert empty.status_code == 200
        assert empty.json()["total"] == 0

        # Pagination on /v1/runs/{id}/results
        results_page = client.get(
            f"/v1/runs/{run_a_id}/results?limit=2&offset=1", headers=headers
        )
        assert results_page.status_code == 200
        assert results_page.json()["total"] == 4
        assert len(results_page.json()["items"]) == 2

        token = results_page.json()["next_cursor"]
        assert token
        last = client.get(
            f"/v1/runs/{run_a_id}/results", params={"cursor": token}, headers=headers
        ).json()
        assert last["total"] == 4
        assert [(r["case_id"], r["repeat_index"]) for r in last["items"]] == [("c2", 1)]
        assert last["next_cursor"] is None
        wrong_run = client.get(
            f"/v1/runs/{run_b_id}/results", params={"cursor": token}, headers=headers
        )
        assert wrong_run.status_code == 422
        assert client.get("/v1/runs", params={"cursor": token}, headers=headers).status_code == 422

        # /v1/diff parity with core diff_runs()
        diff_resp = client.get(f"/v1/diff?base={run_a_id}&head={run_b_id}", headers=headers)
        assert diff_resp.status_code == 200
        expected_diff = diff_runs(
            run_repo.runs[UUID(run_a_id)],
            run_repo.runs[UUID(run_b_id)],
        )
        assert diff_resp.json() == json.loads(expected_diff.model_dump_json())

        # HTML report escapes malicious model output; MD report renders cleanly
        html_resp = client.get(f"/v1/runs/{run_a_id}/report?format=html", headers=headers)
        assert html_resp.status_code == 200
        assert "<script>" not in html_resp.text
        assert "&lt;script&gt;" in html_resp.text

        md_resp = client.get(f"/v1/runs/{run_a_id}/report?format=md", headers=headers)
        assert md_resp.status_code == 200
        assert "# evalkit Report" in md_resp.text


def test_cancel_running_run_and_startup_crash_recovery() -> None:
    class HangingAdapter(MockAdapter):
        async def generate(self, prompt: str) -> ModelResponse:
            await asyncio.sleep(10)
            return ModelResponse(text="never", model="slow", latency_ms=10000.0)

    run_repo = InMemoryRunRepo()
    stale_id = uuid4()
    run_repo.runs[stale_id] = RunResult(
        run_id=stale_id,
        suite_name="crashed-suite",
        suite_content_hash="a" * 64,
        model="mock",
        status="running",
        started_at=datetime.now(UTC),
        finished_at=None,
        results=[],
    )

    key_repo = InMemoryApiKeyRepo()
    raw_key, _ = key_repo.add_key("ops")
    headers = {"Authorization": f"Bearer {raw_key}"}

    app = create_app(
        run_repo=run_repo,
        api_key_repo=key_repo,
        adapter_factory=lambda spec, params=None: HangingAdapter(
            params=params or AdapterParams()
        ),
        sandbox_factory=FakeSandboxRunner,
    )
    with TestClient(app) as client:
        # Startup marked stale running run as failed
        recovered = client.get(f"/v1/runs/{stale_id}", headers=headers)
        assert recovered.status_code == 200
        assert recovered.json()["status"] == "failed"
        assert "crashed" in recovered.json()["status_reason"].lower() or (
            "worker process exited" in recovered.json()["status_reason"].lower()
        )

        # Launch hanging run then cancel it
        start = client.post(
            "/v1/runs",
            headers=headers,
            json={
                "suite_yaml": (
                    "name: slow\ncases:\n  - id: c1\n    prompt: hi\n    expected: hi\n"
                ),
                "model": "mock",
            },
        )
        assert start.status_code == 202
        rid = start.json()["run_id"]
        cancel = client.post(f"/v1/runs/{rid}/cancel", headers=headers)
        assert cancel.status_code == 200
        assert cancel.json()["status"] == "cancelled"


def test_json_log_formatter_excludes_secrets_and_prompts() -> None:
    formatter = JsonLogFormatter()
    record = logging.LogRecord(
        name="evalkit.api",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="HTTP request",
        args=(),
        exc_info=None,
    )
    record.request_id = "req-123"
    record.method = "GET"
    record.path = "/v1/runs"
    record.status_code = 200
    record.duration_ms = 3.2
    record.prompt = "SUPER_SECRET_PROMPT"
    record.api_key = "ek_SECRET_KEY"

    rendered = formatter.format(record)
    parsed = json.loads(rendered)
    assert parsed["request_id"] == "req-123"
    assert parsed["status_code"] == 200
    assert "SUPER_SECRET_PROMPT" not in rendered
    assert "ek_SECRET_KEY" not in rendered


def test_run_cursor_handles_ties_filters_and_inserts() -> None:
    repo = InMemoryRunRepo()
    keys = InMemoryApiKeyRepo()
    key, _ = keys.add_key("pagination")
    timestamp = datetime.now(UTC)
    for i in (1, 3, 2, 4):
        rid = UUID(int=i)
        repo.runs[rid] = RunResult(
            run_id=rid,
            suite_name="test",
            model="mock" if i != 2 else "other",
            started_at=timestamp,
            results=[],
        )

    with TestClient(create_app(run_repo=repo, api_key_repo=keys)) as client:
        client.headers["Authorization"] = f"Bearer {key}"
        path = "/v1/runs"
        first = client.get(path, params={"model": "mock", "limit": 1}).json()
        assert first["total"] == 3
        assert first["items"][0]["run_id"] == str(UUID(int=4))
        token = first["next_cursor"]
        assert token

        # An insert ahead of the boundary must not shift the next page.
        repo.runs[UUID(int=5)] = repo.runs[UUID(int=4)].model_copy(update={"run_id": UUID(int=5)})
        page = client.get(path, params={"model": "mock", "cursor": token, "limit": 2}).json()
        assert [item["run_id"] for item in page["items"]] == [str(UUID(int=i)) for i in (3, 1)]
        assert page["total"] == 4
        assert page["next_cursor"] is None
        assert client.get(path, params={"model": "missing"}).json()["next_cursor"] is None

        for params in (
            {"cursor": ""},
            {"cursor": "!"},
            {"cursor": "e30="},
            {"cursor": token, "offset": 1},
        ):
            bad = client.get(path, params=params)
            assert bad.status_code == 422
            assert bad.json()["error"]["code"] == "validation_error"
        assert client.get(f"{path}/{rid}/results", params={"cursor": token}).status_code == 422
