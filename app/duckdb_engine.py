"""
Phase 4: DuckDB execution engine for CSV-only and federated (CSV + DB)
queries.

Federated queries attach the SAME read-only Postgres credential via
DuckDB's postgres scanner extension — DuckDB is an additional query
surface here, not a way around the access-control or read-only
credential rules already enforced elsewhere in this app.

DuckDB has no built-in per-statement timeout equivalent to Postgres's
SET statement_timeout (as of the version this was written against) —
enforced here instead via a background thread + future timeout, with
conn.interrupt() used to ask the in-flight query to actually stop
rather than just abandoning the future and leaking a running query.
"""

import concurrent.futures

import duckdb

from app.config import Settings


def build_connection(
    settings: Settings, csv_views: list[dict], attach_postgres: bool
) -> duckdb.DuckDBPyConnection:
    """
    csv_views: entries from csv_store (each with "view_name" and
    "path") — each becomes a DuckDB view queryable by view_name.
    attach_postgres: True for federated queries; attaches the
    read-only Postgres DB under the alias "pgdb".
    """
    conn = duckdb.connect(database=":memory:")
    conn.execute(f"SET memory_limit = '{settings.duckdb_memory_limit}'")
    conn.execute(f"SET threads TO {settings.duckdb_threads}")

    for csv in csv_views:
        # CREATE VIEW can't be a prepared statement in DuckDB (confirmed
        # via testing — it raises "Unexpected prepared parameter"), so
        # the path is escaped and inlined instead of parameterized.
        # Safe here because csv["path"] comes from our own upload
        # registry (csv_store.py), never directly from user input.
        escaped_path = csv["path"].replace("'", "''")
        conn.execute(f"CREATE VIEW {csv['view_name']} AS SELECT * FROM read_csv_auto('{escaped_path}')")

    if attach_postgres:
        conn.execute("INSTALL postgres")
        conn.execute("LOAD postgres")
        conn.execute(
            f"ATTACH '{settings.db_readonly_duckdb_conn_string}' AS pgdb (TYPE postgres, READ_ONLY)"
        )

    return conn


def run_with_timeout(
    conn: duckdb.DuckDBPyConnection, sql: str, timeout_ms: int
) -> tuple[list[str], list[list]]:
    """
    Runs sql on a background thread, enforcing timeout_ms — see module
    docstring for why this exists instead of a native DB-side timeout.
    Raises TimeoutError on timeout; the caller treats that the same as
    any other execution failure (retry-worthy, not a crash).
    """

    def _run():
        result = conn.execute(sql)
        return list(result.description), result.fetchall()

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(_run)
        try:
            description, rows = future.result(timeout=timeout_ms / 1000)
        except concurrent.futures.TimeoutError:
            conn.interrupt()
            raise TimeoutError(f"Query exceeded {timeout_ms}ms timeout")

    columns = [d[0] for d in description]
    return columns, [list(row) for row in rows]
