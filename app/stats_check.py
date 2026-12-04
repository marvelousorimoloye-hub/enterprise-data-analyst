"""
Phase 7: stale table-statistics detection — the follow-up to Phase 2's
EXPLAIN-based cost check. An EXPLAIN estimate is only as good as the
planner's statistics; if a table's row-modification count since its
last ANALYZE is a large fraction of its live row count, cost estimates
for that table are working off stale data and can mislead in either
direction (block a now-cheap query, or wave through a now-expensive
one).

This is a PERIODIC check, not a per-request one — table modification
rates don't meaningfully change question-to-question, so running this
on every query would be wasted work. Run get_stale_tables() on a
schedule (cron, or any periodic task runner) via
scripts/check_table_stats.py, not from inside the graph.

The read-only analyst role almost certainly can't run ANALYZE itself
(requires table ownership or MAINTAIN in PG16+), so this module only
detects and reports — it never attempts to fix staleness itself.
"""

from dataclasses import dataclass

from sqlalchemy import text
from sqlalchemy.engine import Engine


@dataclass
class TableStaleness:
    table_name: str
    live_rows: int
    modified_since_analyze: int
    pct_modified: float
    last_analyze: str | None  # ISO string or None if never analyzed
    is_stale: bool


_STATS_QUERY = """
SELECT
    relname,
    n_live_tup,
    n_mod_since_analyze,
    COALESCE(last_analyze, last_autoanalyze) AS last_analyze
FROM pg_stat_user_tables
"""


def get_stale_tables(engine: Engine, staleness_threshold_pct: float = 20.0) -> list[TableStaleness]:
    """
    Queries pg_stat_user_tables and flags any table where
    n_mod_since_analyze is more than staleness_threshold_pct percent
    of n_live_tup. Returns ALL tables with their staleness data (not
    just the flagged ones) so a caller can log the full picture, not
    only the alerts.

    Postgres-only (pg_stat_user_tables doesn't exist on other
    engines) — returns [] on any other dialect rather than raising,
    consistent with how the rest of this app dialect-gates
    Postgres-specific features (see execution.py's statement_timeout
    and cost-check guards).
    """
    if engine.dialect.name != "postgresql":
        return []

    results = []
    with engine.connect() as conn:
        rows = conn.execute(text(_STATS_QUERY)).fetchall()

    for row in rows:
        table_name, live_rows, modified, last_analyze = row
        live_rows = live_rows or 0
        modified = modified or 0
        pct = (100.0 * modified / live_rows) if live_rows > 0 else (100.0 if modified > 0 else 0.0)
        results.append(
            TableStaleness(
                table_name=table_name,
                live_rows=live_rows,
                modified_since_analyze=modified,
                pct_modified=round(pct, 1),
                last_analyze=str(last_analyze) if last_analyze else None,
                is_stale=pct >= staleness_threshold_pct,
            )
        )
    return results
