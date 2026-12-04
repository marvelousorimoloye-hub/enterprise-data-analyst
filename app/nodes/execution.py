"""
Phase 1/2/4: executes state["generated_query"].

Branches on source_type:
  - "sql": original Postgres path (SQLAlchemy engine, statement_timeout,
    EXPLAIN-based cost check) — unchanged since Phase 2.
  - "csv" / "federated": DuckDB path (app.duckdb_engine) — builds views
    from state["available_csvs"], attaches the read-only Postgres DB
    too if federated, and enforces a timeout via the thread-based
    wrapper since DuckDB has no native statement timeout.

Every path converges on the same state updates and audit logging, so
downstream nodes (validator, narration) never need to know which
engine actually ran the query.

Phase 7: the Postgres path annotates audit events with any stale
tables the query touches (from the periodic staleness snapshot, see
stats_store.py) and checks for repeated cost-rejections from the same
user (cost_alerts.py) when a query is blocked — both are Postgres-only
for now, matching the EXPLAIN cost check's own dialect gate.
"""

import time

import sqlglot
from sqlalchemy import text

from app.audit import record_audit_event
from app.config import load_settings
from app.cost_alerts import check_repeated_cost_rejections
from app.duckdb_engine import build_connection, run_with_timeout
from app.nodes.schema_retrieval import _get_engine
from app.observability import traced_node
from app.state import AnalystState
from app.stats_store import is_table_stale


def _estimate_postgres_cost(conn, sql: str) -> float | None:
    """Returns the planner's estimated Total Cost for sql, or None if
    it can't be determined — never blocks execution on an inability
    to estimate, only on a confirmed over-threshold estimate."""
    try:
        plan_json = conn.execute(text(f"EXPLAIN (FORMAT JSON) {sql}")).scalar()
        return plan_json[0]["Plan"]["Total Cost"]
    except Exception:
        return None


def _stale_tables_touched(query: str, settings) -> list[str]:
    """
    Phase 7: cross-references the tables in this query against the
    periodic staleness snapshot (stats_store.py, populated by
    scripts/check_table_stats.py) — a cheap lookup, never a live
    pg_stat_user_tables query per request. Returns [] on any parse
    issue rather than blocking execution over an annotation feature.
    """
    try:
        parsed = sqlglot.parse_one(query, read="postgres")
        table_names = {t.name for t in parsed.find_all(sqlglot.exp.Table)}
    except Exception:
        return []
    return [t for t in table_names if is_table_stale(settings.stats_db_path, t)]


def _run_postgres(state: AnalystState, settings) -> AnalystState:
    engine = _get_engine()
    query = state["generated_query"]
    start = time.perf_counter()

    try:
        with engine.connect() as conn:
            if engine.dialect.name == "postgresql":
                conn.execute(text(f"SET statement_timeout = {settings.statement_timeout_ms}"))

                estimated_cost = _estimate_postgres_cost(conn, query)
                if (
                    estimated_cost is not None
                    and estimated_cost > settings.cost_estimate_max_total_cost
                ):
                    elapsed_ms = (time.perf_counter() - start) * 1000
                    state["execution_result"] = None
                    state["error"] = (
                        f"Query rejected before execution: estimated cost "
                        f"{estimated_cost:.0f} exceeds threshold "
                        f"{settings.cost_estimate_max_total_cost:.0f}"
                    )
                    state["validation_status"] = "retry"

                    user_id = state.get("user_context", {}).get("user_id", "")
                    detail = {
                        "estimated_cost": estimated_cost,
                        "engine": "postgres",
                        "stale_tables": _stale_tables_touched(query, settings),
                    }
                    # Checked BEFORE this event is persisted, so a
                    # threshold-crossing block still sees the prior
                    # ones in the window — the alert fires on the Nth
                    # block, not the (N+1)th.
                    alert = check_repeated_cost_rejections(user_id)
                    if alert:
                        detail["alert"] = alert

                    record_audit_event(
                        state,
                        "execution",
                        status="blocked",
                        generated_query=query,
                        latency_ms=elapsed_ms,
                        detail=detail,
                    )
                    return state

            result = conn.execute(text(query))
            columns = list(result.keys())
            rows = [list(row) for row in result.fetchall()]
    except Exception as e:
        elapsed_ms = (time.perf_counter() - start) * 1000
        state["execution_result"] = None
        state["error"] = f"Query execution failed: {e}"
        state["validation_status"] = "retry"
        record_audit_event(
            state,
            "execution",
            status="failed",
            generated_query=query,
            latency_ms=elapsed_ms,
            detail={"error": str(e), "engine": "postgres"},
        )
        return state

    elapsed_ms = (time.perf_counter() - start) * 1000
    state["execution_result"] = {"columns": columns, "rows": rows}
    state["error"] = None
    record_audit_event(
        state,
        "execution",
        status="ok",
        generated_query=query,
        row_count=len(rows),
        latency_ms=elapsed_ms,
        detail={"engine": "postgres", "stale_tables": _stale_tables_touched(query, settings)},
    )
    return state


def _run_duckdb(state: AnalystState, settings) -> AnalystState:
    # TODO (Phase 7+): no EXPLAIN-based cost check on this path yet —
    # Phase 2's cost gate is Postgres-specific (EXPLAIN FORMAT JSON +
    # planner Total Cost). DuckDB's EXPLAIN output shape differs enough
    # that it needs its own parser rather than reusing
    # _estimate_postgres_cost; the timeout wrapper is the only guard
    # against a runaway query on this path for now.
    query = state["generated_query"]
    attach_postgres = state.get("source_type") == "federated"
    start = time.perf_counter()
    conn = None

    try:
        conn = build_connection(settings, state.get("available_csvs", []), attach_postgres=attach_postgres)
        columns, rows = run_with_timeout(conn, query, settings.statement_timeout_ms)
    except Exception as e:
        elapsed_ms = (time.perf_counter() - start) * 1000
        state["execution_result"] = None
        state["error"] = f"Query execution failed: {e}"
        state["validation_status"] = "retry"
        record_audit_event(
            state,
            "execution",
            status="failed",
            generated_query=query,
            latency_ms=elapsed_ms,
            detail={"error": str(e), "engine": "duckdb", "federated": attach_postgres},
        )
        return state
    finally:
        if conn is not None:
            conn.close()

    elapsed_ms = (time.perf_counter() - start) * 1000
    state["execution_result"] = {"columns": columns, "rows": rows}
    state["error"] = None
    record_audit_event(
        state,
        "execution",
        status="ok",
        generated_query=query,
        row_count=len(rows),
        latency_ms=elapsed_ms,
        detail={"engine": "duckdb", "federated": attach_postgres},
    )
    return state


@traced_node("execution")
def execution_node(state: AnalystState) -> AnalystState:
    if not state.get("generated_query"):
        # codegen already flagged retry/failure upstream — nothing to run
        state["execution_result"] = None
        return state

    settings = load_settings()
    source_type = state.get("source_type", "sql")

    if source_type == "sql":
        return _run_postgres(state, settings)
    return _run_duckdb(state, settings)