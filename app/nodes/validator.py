"""
Phase 2: semantic validation beyond simple error-triggered retry.

Checks, in order:
  1. Any upstream error (codegen rejection, execution failure/cost
     block) — unchanged from Phase 1, still takes priority.
  2. The plan called for grouping but the generated SQL has no
     GROUP BY — a common LLM slip that silently returns wrong
     aggregates instead of failing loudly.
  3. Empty result set — retried exactly once, to rule out a planning
     mistake, then accepted as a legitimate answer (zero rows can be
     a correct answer, not just a bug).
  4. Row count hit max_row_limit — flagged as likely truncated, not
     retried; narration surfaces this to the user instead of silently
     presenting a partial result as complete.
"""

import sqlglot

from app.audit import record_audit_event
from app.config import load_settings
from app.observability import traced_node
from app.state import AnalystState

MAX_RETRIES = 2


def _query_has_group_by(sql: str) -> bool:
    try:
        parsed = sqlglot.parse_one(sql, read="postgres")
    except Exception:
        # codegen already validated this SQL parses — a failure here
        # means something unexpected, not something to block on
        return True
    return parsed.args.get("group") is not None


def _retry_or_fail(state: AnalystState, reason: str) -> AnalystState:
    state["error"] = reason
    if state.get("retry_count", 0) >= MAX_RETRIES:
        state["validation_status"] = "failed"
        record_audit_event(state, "validator", status="failed", detail={"reason": reason})
    else:
        state["validation_status"] = "retry"
        record_audit_event(state, "validator", status="retry", detail={"reason": reason})
    return state


@traced_node("validator")
def validator_node(state: AnalystState) -> AnalystState:
    # --- 1. upstream errors always take priority ---
    if state.get("error"):
        return _retry_or_fail(state, state["error"])

    plan = state.get("plan") or {}
    result = state.get("execution_result") or {"columns": [], "rows": []}
    settings = load_settings()

    # --- 2. missing GROUP BY when the plan called for grouping ---
    if plan.get("group_by") and state.get("generated_query"):
        if not _query_has_group_by(state["generated_query"]):
            return _retry_or_fail(
                state, "plan specified group_by but generated SQL has no GROUP BY clause"
            )

    # --- 3. empty result: re-check once, then accept as legitimate ---
    if not result["rows"]:
        if state.get("retry_count", 0) == 0:
            return _retry_or_fail(
                state, "query returned no rows — retrying once to rule out a planning mistake"
            )
        # second time empty — this is treated as a real answer, not an error
        state["error"] = None

    # --- 4. row-count truncation: flag, don't retry ---
    state["result_truncated"] = len(result["rows"]) >= settings.max_row_limit

    state["validation_status"] = "ok"
    record_audit_event(
        state,
        "validator",
        status="ok",
        detail={"truncated": state["result_truncated"], "row_count": len(result["rows"])},
    )
    return state