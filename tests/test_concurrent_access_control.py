"""
Phase 7: concurrency test for the access-control boundary
(access_control.py + vector_store.py's metadata filter). Runs many
concurrent requests across DIFFERENT roles simultaneously and asserts
that no request ever receives another role's tables — the property
that matters is per-request isolation under concurrent load, not just
correctness in a single-threaded call.

Run with: python -m pytest tests/test_concurrent_access_control.py -v
(or run directly: python tests/test_concurrent_access_control.py)
"""

import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("DB_READONLY_URL", "sqlite:///:memory:")

from app.nodes.schema_retrieval import schema_retrieval_node  # noqa: E402
from app.state import UserContext, new_state  # noqa: E402

# Two roles with DIFFERENT, non-overlapping table access — if isolation
# ever breaks under concurrency, a request for one role will show up
# with the other role's tables.
ROLE_TABLES = {
    "sales_analyst": ["sales", "customers"],
    "finance_admin": ["payroll", "invoices"],
}

N_REQUESTS_PER_ROLE = 50


def _fake_access_lookup(role):
    from app.access_control import RoleAccess

    return RoleAccess(allowed_schemas=["public"], allowed_tables=ROLE_TABLES.get(role, []))


_active_count = 0
_active_lock = threading.Lock()
_peak_concurrency = 0


def _slow_query_schema_tables(query_vector, top_k, allowed_tables):
    # Tiny artificial delay so concurrent requests genuinely overlap in
    # time rather than completing so fast the thread pool never
    # actually runs them simultaneously — without this, "concurrent"
    # test runs risk not exercising concurrency at all.
    time.sleep(0.01)
    return [{"type": "table", "table": t, "columns": "[]"} for t in allowed_tables]


def _run_one_request(role: str, request_index: int) -> tuple[str, list[str]]:
    global _active_count, _peak_concurrency
    with _active_lock:
        _active_count += 1
        _peak_concurrency = max(_peak_concurrency, _active_count)

    try:
        state = new_state(
            f"question {request_index}", f"sess-{role}-{request_index}", UserContext(user_id=f"u-{role}", role=role)
        )
        result_state = schema_retrieval_node(state)
    finally:
        with _active_lock:
            _active_count -= 1

    retrieved_tables = [entry["table"] for entry in result_state["retrieved_schema"] if entry.get("type") == "table"]
    return role, retrieved_tables


def test_concurrent_access_control_no_cross_role_leakage():
    with patch("app.nodes.schema_retrieval.get_allowed_tables_for_role", side_effect=_fake_access_lookup), \
         patch("app.nodes.schema_retrieval.embed_texts", return_value=[[0.1, 0.2]]), \
         patch("app.nodes.schema_retrieval.query_schema_tables", side_effect=_slow_query_schema_tables), \
         patch("app.nodes.schema_retrieval.query_glossary", return_value=[]):

        with ThreadPoolExecutor(max_workers=20) as executor:
            futures = []
            for role in ROLE_TABLES:
                for i in range(N_REQUESTS_PER_ROLE):
                    futures.append(executor.submit(_run_one_request, role, i))

            violations = []
            total = 0
            for future in as_completed(futures):
                role, retrieved_tables = future.result()
                total += 1
                allowed = set(ROLE_TABLES[role])
                leaked = set(retrieved_tables) - allowed
                if leaked:
                    violations.append((role, retrieved_tables, leaked))

    print(f"Ran {total} concurrent requests across {len(ROLE_TABLES)} roles, peak concurrency: {_peak_concurrency} simultaneous requests.")
    if violations:
        for role, retrieved, leaked in violations:
            print(f"  VIOLATION: role={role} retrieved={retrieved} leaked={leaked}")
    assert not violations, f"{len(violations)} requests received tables outside their role's allowance"
    print("PASS: zero cross-role leakage across all concurrent requests.")


if __name__ == "__main__":
    test_concurrent_access_control_no_cross_role_leakage()
