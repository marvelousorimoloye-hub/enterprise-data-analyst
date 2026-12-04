"""
Phase 7: durable, cross-session audit log — closes the Phase 1 TODO
("also persist to a durable store... not just in-memory state, so
audit history survives past a single request/session").

state["audit_trail"] remains the per-turn, in-memory list returned in
the API response (reset every turn — see state.py). This module is
the separate, compliance-queryable record that survives past a single
request and a single process: every event recorded via
audit.record_audit_event() is also written here, best-effort.

SQLite for this phase (skeleton scope, same approach as the
checkpoint store). TODO (Phase 8): move to the Postgres warehouse or a
dedicated logging store if audit volume outgrows SQLite's
single-writer model — query_recent_events()'s signature is the
contract other modules depend on (cost_alerts.py, stats_check.py), so
keep that stable across the swap.
"""

import json
import sqlite3
import threading
import time

_lock = threading.Lock()
_conn: sqlite3.Connection | None = None

_SCHEMA = """
CREATE TABLE IF NOT EXISTS audit_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp REAL NOT NULL,
    session_id TEXT,
    user_id TEXT,
    node TEXT,
    question TEXT,
    generated_query TEXT,
    row_count INTEGER,
    latency_ms REAL,
    status TEXT,
    detail TEXT
);
CREATE INDEX IF NOT EXISTS idx_audit_user_node_ts ON audit_events(user_id, node, timestamp);
"""

_COLUMNS = [
    "id", "timestamp", "session_id", "user_id", "node", "question",
    "generated_query", "row_count", "latency_ms", "status", "detail",
]


def init_audit_store(db_path: str) -> None:
    global _conn
    _conn = sqlite3.connect(db_path, check_same_thread=False)
    with _lock:
        _conn.executescript(_SCHEMA)
        _conn.commit()


def persist_audit_event(event: dict) -> None:
    """
    Best-effort: never raises. A failure to persist the durable copy
    must never break the request — the in-memory audit_trail has
    already made it into the API response regardless of what happens
    here, same principle as memory writes elsewhere being best-effort.
    """
    if _conn is None:
        return
    try:
        with _lock:
            _conn.execute(
                "INSERT INTO audit_events (timestamp, session_id, user_id, node, question, "
                "generated_query, row_count, latency_ms, status, detail) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    event.get("timestamp"),
                    event.get("session_id"),
                    event.get("user_id"),
                    event.get("node"),
                    event.get("question"),
                    event.get("generated_query"),
                    event.get("row_count"),
                    event.get("latency_ms"),
                    event.get("status"),
                    json.dumps(event.get("detail", {})),
                ),
            )
            _conn.commit()
    except Exception:
        pass


def query_recent_events(
    user_id: str, node: str, status: str, since_seconds: float, now: float | None = None
) -> list[dict]:
    """
    Recent matching events for a user within a rolling window — the
    query cost_alerts.py runs to detect repeated cost-rejections, and
    a template for whatever else Phase 8's compliance export needs.
    Returns [] (not an error) if the store isn't initialized, so
    callers don't need to special-case a missing store.
    """
    if _conn is None:
        return []
    now = now if now is not None else time.time()
    cutoff = now - since_seconds
    with _lock:
        rows = _conn.execute(
            "SELECT " + ", ".join(_COLUMNS) + " FROM audit_events "
            "WHERE user_id = ? AND node = ? AND status = ? AND timestamp >= ? "
            "ORDER BY timestamp DESC",
            (user_id, node, status, cutoff),
        ).fetchall()
    return [dict(zip(_COLUMNS, row)) for row in rows]


def query_events_for_session(session_id: str) -> list[dict]:
    """Full audit trail for one session, across every turn — what a
    compliance reviewer actually wants when investigating a complaint
    ("this number looked wrong"), as opposed to a single turn's
    in-memory audit_trail returned by /ask."""
    if _conn is None:
        return []
    with _lock:
        rows = _conn.execute(
            "SELECT " + ", ".join(_COLUMNS) + " FROM audit_events WHERE session_id = ? ORDER BY timestamp ASC",
            (session_id,),
        ).fetchall()
    return [dict(zip(_COLUMNS, row)) for row in rows]
