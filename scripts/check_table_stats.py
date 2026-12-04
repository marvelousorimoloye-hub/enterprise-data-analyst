"""
Phase 7: periodic job — run get_stale_tables() and persist the
findings so execution_node can annotate audit events for queries that
touch a flagged table with "stats_confidence": "stale". This is NOT
part of the request-time graph (same pattern as index_schema.py) —
run it on a schedule (cron, or any periodic task runner), ideally
right after any bulk load the enterprise runs.

Usage: python scripts/check_table_stats.py
(run from the project root so the app.* imports resolve)
"""

from sqlalchemy import create_engine

from app.config import load_settings
from app.stats_check import get_stale_tables
from app.stats_store import write_staleness_snapshot


def main():
    settings = load_settings()
    engine = create_engine(settings.db_readonly_url, pool_pre_ping=True)

    results = get_stale_tables(engine, staleness_threshold_pct=20.0)
    if not results:
        print("No staleness data available (non-Postgres engine, or no tables tracked yet).")
        return

    write_staleness_snapshot(settings.stats_db_path, results)

    stale = [r for r in results if r.is_stale]
    print(f"Checked {len(results)} tables, {len(stale)} flagged as stale (>=20% modified since last ANALYZE):")
    for r in stale:
        print(f"  - {r.table_name}: {r.pct_modified}% modified, last analyzed {r.last_analyze or 'never'}")
    if stale:
        print(
            "\nThese tables' cost estimates (Phase 2's EXPLAIN check) may be "
            "unreliable until re-analyzed. Consider running ANALYZE on them, "
            "or scheduling autovacuum's analyze threshold tighter for "
            "high-churn tables."
        )


if __name__ == "__main__":
    main()
