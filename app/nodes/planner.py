"""
Phase 1: LLM call that turns (question, retrieved_schema) into a
structured plan — tables, columns, filters, grouping, aggregation.
Kept as a plan rather than SQL directly so codegen and validation stay
separate, inspectable steps.

Phase 3: _format_schema updated for Pinecone's metadata shape — mixed
TABLE and TERM (business glossary) entries, instead of Phase 1's flat
full-schema dump. Columns arrive as a JSON string in Pinecone metadata
(metadata values must be flat types) and are parsed back here.

Phase 6: _format_recent_history adds the last couple of conversation
turns to the prompt so follow-up questions ("now break that down by
region") can resolve their reference — but the prompt explicitly
tells the model to ignore this block when the current question is
unrelated, since router_node's is_follow_up flag is a heuristic, not
a hard gate, and this planner call is the actual place relevance gets
judged.
"""

import json

from app.audit import record_audit_event
from app.llm import call_llm_json
from app.observability import traced_node
from app.prompts import PLANNER_SYSTEM_PROMPT
from app.state import AnalystState

# Only the last N turns — keeps the prompt small and avoids drowning
# the model in stale context from early in a long session.
CONVERSATION_HISTORY_LOOKBACK = 2


def _format_schema(retrieved: list[dict]) -> str:
    lines = []
    for entry in retrieved:
        if entry.get("type") == "table":
            columns = json.loads(entry.get("columns", "[]"))
            col_text = ", ".join(f"{c['name']} ({c['type']})" for c in columns)
            lines.append(f"- TABLE {entry['table']}: {col_text}")
        elif entry.get("type") == "glossary":
            maps_to = f" (maps to: {entry['maps_to']})" if entry.get("maps_to") else ""
            lines.append(f"- TERM \"{entry['term']}\": {entry['definition']}{maps_to}")
        elif entry.get("type") == "csv":
            columns = json.loads(entry.get("columns", "[]"))
            col_text = ", ".join(f"{c['name']} ({c['type']})" for c in columns)
            lines.append(f"- CSV {entry['name']}: {col_text}")
    return "\n".join(lines)


def _format_recent_history(history: list[dict]) -> str:
    if not history:
        return ""
    recent = history[-CONVERSATION_HISTORY_LOOKBACK:]
    lines = [f'- Q: "{h["question"]}" -> A: "{h["answer"]}"' for h in recent]
    return (
        "\n\nRecent conversation (use this ONLY if the current question "
        'refers back to it — e.g. "that", "now break it down", "what '
        "about last month\" — otherwise ignore it entirely and treat "
        "the current question as new and unrelated):\n" + "\n".join(lines)
    )


@traced_node("planner")
def planner_node(state: AnalystState) -> AnalystState:
    schema_text = _format_schema(state.get("retrieved_schema") or [])
    history_block = _format_recent_history(state.get("conversation_history") or [])

    retry_note = ""
    if state.get("validation_status") == "retry":
        retry_note = (
            "\n\nNote: a previous attempt at this question failed "
            f"({state.get('error', 'unknown reason')}). Adjust the plan "
            "accordingly."
        )

    user_prompt = f"Schema:\n{schema_text}\n\nQuestion: {state['question']}{history_block}{retry_note}"

    try:
        plan = call_llm_json(PLANNER_SYSTEM_PROMPT, user_prompt)
    except ValueError as e:
        state["plan"] = None
        state["error"] = str(e)
        record_audit_event(state, "planner", status="failed", detail={"error": str(e)})
        return state

    if "error" in plan:
        state["plan"] = None
        state["error"] = plan["error"]
        record_audit_event(state, "planner", status="failed", detail=plan)
        return state

    state["plan"] = plan
    state["error"] = None
    record_audit_event(state, "planner", status="ok", detail={"plan": plan})
    return state