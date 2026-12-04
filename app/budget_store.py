"""
Phase 8: per-tenant DAILY cost budget. "Cost" here is a proxy metric —
LLM CALL COUNT per day, not real dollars, since actual $ cost depends
on per-provider/per-model pricing this app currently has no visibility
into (llm.py's call_llm doesn't track token usage). TODO (Phase 8+):
wire real cost once per-call token usage is tracked — the
check_and_increment_budget() signature can absorb that (an
amount-per-call parameter) without changing callers.
"""

import sqlite3
import threading
from datetime import datetime, timezone

_lock = threading.Lock()
_conn: sqlite3.Connection | None = None

_SCHEMA = """
CREATE TABLE IF NOT EXISTS tenant_budget (
    tenant_id TEXT NOT NULL,
    day TEXT NOT NULL,
    calls_used INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (tenant_id, day)
);
"""


def init_budget_store(db_path: str) -> None:
    global _conn
    _conn = sqlite3.connect(db_path, check_same_thread=False)
    with _lock:
        _conn.executescript(_SCHEMA)
        _conn.commit()


def _today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def check_and_increment_budget(tenant_id: str, daily_limit: int, day: str | None = None) -> tuple[bool, dict]:
    """
    Atomically checks whether tenant_id has budget left TODAY and, if
    so, increments usage by 1 in the same locked section (allowed) and
    returns (True, info). If the limit is already hit, does NOT
    increment — a rejected request must not consume budget, or a burst
    of rejected requests would itself exhaust tomorrow's window too —
    and returns (False, info).

    If the store hasn't been initialized (init_budget_store not
    called), fails OPEN (returns True) rather than blocking every
    request over a startup-ordering mistake — this is a soft limit for
    cost control, not a security boundary like access_control.py's
    fail-closed design.
    """
    if _conn is None:
        return True, {"used": 0, "limit": daily_limit, "note": "budget store not initialized"}

    day = day if day is not None else _today()
    with _lock:
        row = _conn.execute(
            "SELECT calls_used FROM tenant_budget WHERE tenant_id = ? AND day = ?", (tenant_id, day)
        ).fetchone()
        used = row[0] if row else 0

        if used >= daily_limit:
            return False, {"used": used, "limit": daily_limit, "remaining": 0}

        new_used = used + 1
        _conn.execute(
            "INSERT INTO tenant_budget (tenant_id, day, calls_used) VALUES (?, ?, ?) "
            "ON CONFLICT(tenant_id, day) DO UPDATE SET calls_used = excluded.calls_used",
            (tenant_id, day, new_used),
        )
        _conn.commit()
        return True, {"used": new_used, "limit": daily_limit, "remaining": daily_limit - new_used}