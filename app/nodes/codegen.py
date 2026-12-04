"""
Phase 1/4: turns state["plan"] into a validated SQL string.

Branches on source_type: "sql" goes through the original Postgres
prompt + sqlglot(postgres) validation, unchanged since Phase 1.
"csv"/"federated" goes through the DuckDB-targeted prompt and
sqlglot(duckdb) validation instead — DuckDB SQL and Postgres SQL
differ enough (attached-database table naming, in particular) to
warrant a separate prompt rather than one prompt trying to cover both
dialects at once.

sqlglot still enforces exactly-one-SELECT and injects/clamps a LIMIT
under max_row_limit for BOTH dialects. Nothing that fails this check
reaches execution_node regardless of source_type.
"""

import sqlglot
from sqlglot import exp

from app.audit import record_audit_event
from app.config import load_settings
from app.llm import call_llm
from app.observability import traced_node
from app.prompts import CODEGEN_DUCKDB_SYSTEM_PROMPT, CODEGEN_SYSTEM_PROMPT
from app.state import AnalystState


def _validate_select_only(sql: str, max_row_limit: int, dialect: str) -> str:
    statements = sqlglot.parse(sql, read=dialect)
    if len(statements) != 1:
        raise ValueError("Generated output must be exactly one statement")

    stmt = statements[0]
    if not isinstance(stmt, exp.Select):
        raise ValueError("Generated statement is not a SELECT")

    existing_limit = stmt.args.get("limit")
    if existing_limit is None:
        stmt.set("limit", exp.Limit(expression=exp.Literal.number(max_row_limit)))
    else:
        try:
            requested = int(existing_limit.expression.this)
            if requested > max_row_limit:
                stmt.set("limit", exp.Limit(expression=exp.Literal.number(max_row_limit)))
        except (AttributeError, ValueError):
            stmt.set("limit", exp.Limit(expression=exp.Literal.number(max_row_limit)))

    return stmt.sql(dialect=dialect)


def _strip_fences(raw_sql: str) -> str:
    cleaned = raw_sql.strip().strip("`").strip()
    if cleaned.lower().startswith("sql\n"):
        cleaned = cleaned[4:]
    return cleaned


@traced_node("codegen")
def codegen_node(state: AnalystState) -> AnalystState:
    if not state.get("plan"):
        state["generated_query"] = None
        return state

    settings = load_settings()
    source_type = state.get("source_type", "sql")
    dialect = "postgres" if source_type == "sql" else "duckdb"
    system_prompt = CODEGEN_SYSTEM_PROMPT if source_type == "sql" else CODEGEN_DUCKDB_SYSTEM_PROMPT

    raw_sql = _strip_fences(call_llm(system_prompt, f"Plan:\n{state['plan']}"))

    try:
        safe_sql = _validate_select_only(raw_sql, settings.max_row_limit, dialect=dialect)
    except Exception as e:
        state["generated_query"] = None
        state["validation_status"] = "retry"
        state["error"] = f"SQL validation failed: {e}"
        record_audit_event(
            state,
            "codegen",
            status="blocked",
            detail={"raw_sql": raw_sql, "reason": str(e), "dialect": dialect},
        )
        return state

    state["generated_query"] = safe_sql
    state["error"] = None
    record_audit_event(state, "codegen", status="ok", generated_query=safe_sql, detail={"dialect": dialect})
    return state