"""
Phase 7: latest-snapshot store for stale-table findings from
scripts/check_table_stats.py. execution_node reads this (via
is_table_stale()) to annotate audit events with a staleness warning —
a cheap lookup against a periodically-refreshed snapshot, NOT a live
pg_stat_user_tables query per request (that would defeat the point of
staleness-checking being a periodic job, not a per-request one).
"""

import os
import sqlite3
import threading
import time

_lock = threading.Lock()
_conn: sqlite3.Connection | None = None

_SCHEMA = """
CREATE TABLE IF NOT EXISTS table_staleness (
    table_name TEXT PRIMARY KEY,
    pct_modified REAL,
    is_stale INTEGER,
    last_analyze TEXT,
    checked_at REAL
);
"""


def _get_conn(db_path: str) -> sqlite3.Connection:
    global _conn
    if _conn is None:
        _conn = sqlite3.connect(db_path, check_same_thread=False)
        with _lock:
            _conn.executescript(_SCHEMA)
            _conn.commit()
    return _conn


def write_staleness_snapshot(db_path: str, results: list) -> None:
    """
    Called by scripts/check_table_stats.py. REPLACES the whole
    snapshot each run — a table that's no longer stale should stop
    showing up as stale, not linger from a prior check.
    """
    conn = _get_conn(db_path)
    now = time.time()
    with _lock:
        conn.execute("DELETE FROM table_staleness")
        conn.executemany(
            "INSERT INTO table_staleness (table_name, pct_modified, is_stale, last_analyze, checked_at) "
            "VALUES (?, ?, ?, ?, ?)",
            [(r.table_name, r.pct_modified, int(r.is_stale), r.last_analyze, now) for r in results],
        )
        conn.commit()


def is_table_stale(db_path: str, table_name: str) -> bool:
    """
    Cheap lookup used by execution_node. Returns False (not an error)
    if the snapshot doesn't exist yet or the table isn't tracked —
    absence of staleness DATA is not evidence of staleness, so this
    never blocks a query just because the periodic job hasn't run yet.
    """
    if not os.path.exists(db_path):
        return False
    conn = _get_conn(db_path)
    with _lock:
        row = conn.execute(
            "SELECT is_stale FROM table_staleness WHERE table_name = ?", (table_name,)
        ).fetchone()
    return bool(row[0]) if row else False
