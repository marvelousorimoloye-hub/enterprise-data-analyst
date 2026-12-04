"""
Phase 8: load test for rate limiting and tenant budget enforcement
under CONCURRENT requests — the property that matters is that the
limits hold when many requests arrive at once, not just in a
single-threaded sanity check.

Run with: python tests/test_load_rate_limit_and_budget.py
(sets env vars before importing app.main, so run this directly rather
than via pytest unless you set the env vars some other way first)
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("DB_READONLY_URL", "sqlite:///:memory:")
os.environ.setdefault("LLM_PROVIDER", "groq")
os.environ.setdefault("GROQ_API_KEY", "fake")
os.environ.setdefault("CHECKPOINT_DB_PATH", ":memory:")
os.environ.setdefault("AUDIT_DB_PATH", ":memory:")
os.environ.setdefault("BUDGET_DB_PATH", ":memory:")
os.environ["RATE_LIMIT_MAX_REQUESTS"] = "10"
os.environ["RATE_LIMIT_WINDOW_SECONDS"] = "60"
os.environ["DAILY_BUDGET_CALLS"] = "15"

import time  # noqa: E402
from concurrent.futures import ThreadPoolExecutor, as_completed  # noqa: E402

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402

RATE_LIMIT = 10
BUDGET_LIMIT = 15
N_CONCURRENT_REQUESTS = 40


def _fire_request(client: TestClient, index: int) -> tuple[int, dict]:
    r = client.post(
        "/ask",
        json={
            "question": f"question {index}",
            "session_id": f"load-sess-{index}",
            "user_id": "load-test-user",  # SAME user -> shared rate limit
            "tenant_id": "load-test-tenant",  # SAME tenant -> shared budget
            "role": "no_access_role",
        },
    )
    return r.status_code, (r.json() if r.status_code == 200 else r.json())


def test_rate_limit_and_budget_hold_under_concurrent_load():
    client = TestClient(app)

    with ThreadPoolExecutor(max_workers=N_CONCURRENT_REQUESTS) as executor:
        futures = [executor.submit(_fire_request, client, i) for i in range(N_CONCURRENT_REQUESTS)]
        results = [f.result() for f in as_completed(futures)]

    status_counts = {}
    for status, _ in results:
        status_counts[status] = status_counts.get(status, 0) + 1

    print(f"Fired {N_CONCURRENT_REQUESTS} concurrent requests from one user/tenant.")
    print(f"Status code breakdown: {status_counts}")

    accepted = status_counts.get(200, 0)
    rate_limited = status_counts.get(429, 0)

    # The rate limit (10) is tighter than the budget (15), so it should
    # be the binding constraint: at most RATE_LIMIT requests accepted,
    # everything else rejected as 429 — never silently accepted past
    # the limit just because requests arrived concurrently.
    print(f"Accepted: {accepted} (must be <= {RATE_LIMIT})")
    print(f"Rate-limited (429): {rate_limited}")

    assert accepted <= RATE_LIMIT, f"rate limit was exceeded under concurrent load: {accepted} accepted"
    assert accepted + rate_limited == N_CONCURRENT_REQUESTS, "every request should be either accepted or rate-limited"
    assert 403 not in status_counts, "budget (15) is looser than rate limit (10) — should never bind first here"

    # Wait for the accepted jobs to actually finish before the process
    # exits, so background threads don't race interpreter shutdown.
    for status, body in results:
        if status == 200:
            job_id = body["job_id"]
            for _ in range(100):
                job = client.get(f"/jobs/{job_id}").json()
                if job["status"] in ("done", "failed"):
                    break
                time.sleep(0.02)

    print("\nPASS: rate limit held exactly under concurrent load, no double-accept race.")


if __name__ == "__main__":
    test_rate_limit_and_budget_hold_under_concurrent_load()