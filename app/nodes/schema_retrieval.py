"""
Phase 3/4: retrieves relevant DB schema (Pinecone, access-scoped) and
business glossary terms, and — new in Phase 4 — finalizes
state["source_type"] by combining DB role access with any CSVs
router_node found for this user, then merges in CSV schema entries.

A role with no DB access is no longer automatically a dead end: that
was correct when SQL was the only source (Phase 3), but a CSV-only
user should still be able to ask questions about their own uploaded
file. This node only blocks entirely when NEITHER a DB table nor a
CSV is available to the current user.

_get_engine() is unchanged since Phase 1 and is still imported by
execution.py for the read-only Postgres connection.
"""

import json

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine

from app.access_control import get_allowed_tables_for_role
from app.audit import record_audit_event
from app.config import load_settings
from app.embeddings import embed_texts
from app.observability import traced_node
from app.state import AnalystState
from app.vector_store import query_glossary, query_schema_tables

_engine: Engine | None = None


def _get_engine() -> Engine:
    global _engine
    if _engine is None:
        settings = load_settings()
        _engine = create_engine(settings.db_readonly_url, pool_pre_ping=True)
    return _engine


def _csv_schema_entries(available_csvs: list[dict]) -> list[dict]:
    return [
        {
            "type": "csv",
            "name": csv["view_name"],
            "columns": json.dumps(csv["columns"]),
        }
        for csv in available_csvs
    ]


@traced_node("schema_retrieval")
def schema_retrieval_node(state: AnalystState) -> AnalystState:
    role = state.get("user_context", {}).get("role", "default")
    access = get_allowed_tables_for_role(role)
    state["user_context"]["allowed_schemas"] = access.allowed_schemas
    state["user_context"]["allowed_tables"] = access.allowed_tables

    has_db = bool(access.allowed_tables)
    has_csv = bool(state.get("available_csvs"))

    if has_db and has_csv:
        state["source_type"] = "federated"
    elif has_csv:
        state["source_type"] = "csv"
    elif has_db:
        state["source_type"] = "sql"
    else:
        state["source_type"] = "sql"  # irrelevant — nothing accessible either way
        state["retrieved_schema"] = []
        state["error"] = "No accessible tables or CSVs for this user/role"
        record_audit_event(
            state,
            "schema_retrieval",
            status="blocked",
            detail={"role": role, "reason": "no DB tables or CSVs available to this user"},
        )
        return state

    table_matches: list[dict] = []
    glossary_matches: list[dict] = []
    if has_db:
        [query_vector] = embed_texts([state["question"]], input_type="query")
        table_matches = query_schema_tables(query_vector, top_k=8, allowed_tables=access.allowed_tables)
        glossary_matches = query_glossary(query_vector, top_k=5)

    csv_matches = _csv_schema_entries(state.get("available_csvs", []))

    state["retrieved_schema"] = table_matches + glossary_matches + csv_matches
    record_audit_event(
        state,
        "schema_retrieval",
        status="ok",
        detail={
            "role": role,
            "source_type": state["source_type"],
            "tables_retrieved": len(table_matches),
            "glossary_retrieved": len(glossary_matches),
            "csvs_available": len(csv_matches),
        },
    )
    return state