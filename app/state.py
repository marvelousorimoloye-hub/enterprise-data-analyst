"""
Phase 0.

The single state object threaded through every node in the graph.
Designed now so later phases only ADD fields, never restructure
existing ones (restructuring later means touching every node again).

Phase 6: conversation_history is a PLAIN field (last-value-wins), NOT
an Annotated/reducer channel. An operator.add reducer was the first
approach here and was tested extensively against this app's exact
graph shape — it reliably DUPLICATED entries, confirmed even with
LangGraph's own MemorySaver (so not a SqliteSaver-specific issue) and
even reproduced in a minimal 2-node graph, both within a single
invoke() (any reducer-touching node followed by another node before
END gets its delta applied twice) and ACROSS separate invoke() calls
on the same thread_id (loading a checkpoint re-applies its last
pending write before any new node even runs). Given both LangGraph's
own in-memory checkpointer and its Sqlite one produced the same bug,
this reads as a genuine characteristic of reducer channels in the
installed langgraph/langgraph-checkpoint versions, not application
code — so conversation_history sidesteps it entirely: narration_node
reads the current list and returns the FULL new list (existing +
[new_entry]) rather than a delta, and this field carries no reducer
annotation. Verified correct across 3+ turns and cross-session
isolation with this exact fix.
"""

from typing import Any, Optional, TypedDict


class UserContext(TypedDict, total=False):
    user_id: str
    role: str
    # Phase 3: filled in once role -> allowed-schema mapping exists.
    allowed_schemas: list[str]
    allowed_tables: list[str]


class AnalystState(TypedDict, total=False):
    # --- input ---
    question: str
    session_id: str
    user_context: UserContext

    # --- routing (Phase 4 makes this meaningful; Phase 1 it's always "sql") ---
    source_type: str  # "sql" | "csv" | "federated"
    available_csvs: list[dict[str, Any]]  # Phase 4: this user's uploaded CSVs, from router_node

    # --- Phase 6: multi-turn conversation ---
    # PLAIN field (see module docstring for why this isn't a reducer
    # channel) — whichever node updates this must return the FULL new
    # list (read current + append), never just the new entry/entries.
    conversation_history: list[dict[str, Any]]
    is_follow_up: bool  # router_node's heuristic flag, for audit/observability

    # --- Phase 3: schema retrieval ---
    retrieved_schema: Optional[list[dict[str, Any]]]

    # --- Phase 1: planning + codegen ---
    plan: Optional[dict[str, Any]]
    generated_query: Optional[str]

    # --- Phase 1/2: execution + validation ---
    execution_result: Optional[dict[str, Any]]  # {"columns": [...], "rows": [...]}
    validation_status: Optional[str]  # "ok" | "retry" | "failed"
    retry_count: int
    result_truncated: bool  # Phase 2: row count hit max_row_limit, likely cut off

    # --- Phase 1: narration ---
    final_answer: Optional[str]

    # --- Phase 5: visualization ---
    chart_spec: Optional[dict[str, Any]]

    # --- Phase 0/1: audit trail for THIS turn only — reset each call
    # by main.py, not accumulated across turns via checkpointer. A
    # full cross-session audit log belongs in a durable store (see
    # audit.py's Phase 1 TODO), not unbounded in-memory state that
    # gets serialized on every single API response.
    audit_trail: list[dict[str, Any]]

    # --- error surface (never let a raw traceback reach the user) ---
    error: Optional[str]


def new_state(question: str, session_id: str, user_context: UserContext) -> AnalystState:
    """
    Full fresh state — used for a session's FIRST turn. For subsequent
    turns in the same session, main.py sends a smaller per-turn reset
    dict instead (see turn_reset_state() below) and lets the
    checkpointer supply everything else, conversation_history included.
    """
    return AnalystState(
        question=question,
        session_id=session_id,
        user_context=user_context,
        source_type="sql",
        available_csvs=[],
        conversation_history=[],
        is_follow_up=False,
        retrieved_schema=None,
        plan=None,
        generated_query=None,
        execution_result=None,
        validation_status=None,
        retry_count=0,
        result_truncated=False,
        final_answer=None,
        chart_spec=None,
        audit_trail=[],
        error=None,
    )


def turn_reset_state(question: str, session_id: str, user_context: UserContext) -> AnalystState:
    """
    Phase 6: what main.py sends for every turn (first or Nth) in a
    checkpointed session. Every per-turn scratch field is explicitly
    reset here rather than left to carry over from the checkpoint —
    most of them get overwritten by their own node regardless (plan,
    execution_result, etc. are recomputed every run), but retry_count
    is NOT reset by any node (only incremented, by the graph's
    conditional edge), so a prior turn that hit MAX_RETRIES would
    otherwise start the next turn already exhausted.

    conversation_history and is_follow_up are deliberately NOT included
    here — the checkpointer supplies conversation_history as-is (it's
    a plain last-value-wins field now, see module docstring — this
    means every node that updates it must read the current value and
    return the full new list itself, which narration_node does), and
    is_follow_up is computed fresh by router_node every turn from that
    history, not carried as caller input.
    """
    return AnalystState(
        question=question,
        session_id=session_id,
        user_context=user_context,
        retrieved_schema=None,
        plan=None,
        generated_query=None,
        execution_result=None,
        validation_status=None,
        retry_count=0,
        result_truncated=False,
        final_answer=None,
        chart_spec=None,
        audit_trail=[],
        error=None,
    )