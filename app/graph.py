"""
Phase 0/6: graph shape is decided in Phase 0 (including the Phase 2
retry loop and Phase 4 source branch as no-op conditions) so later
phases fill in node bodies and condition functions without
restructuring edges.

Phase 6: build_graph() now compiles with a SqliteSaver checkpointer,
so state persists across turns within the same thread_id (session_id)
— see main.py for how a turn's invoke() call is constructed (a
partial reset dict, not a full fresh state) and app/state.py's module
docstring for which fields persist vs. reset each turn.
"""

import sqlite3

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, StateGraph

from app.nodes.codegen import codegen_node
from app.nodes.execution import execution_node
from app.nodes.narration import narration_node
from app.nodes.planner import planner_node
from app.nodes.router import router_node
from app.nodes.schema_retrieval import schema_retrieval_node
from app.nodes.validator import validator_node
from app.nodes.visualization import visualization_node
from app.state import AnalystState


def route_after_schema_retrieval(state: AnalystState) -> str:
    """
    Phase 6 fix: schema_retrieval_node sets retrieved_schema=[] and
    state["error"] when NEITHER a DB table nor a CSV is accessible.
    Previously the graph still ran planner (and spent an LLM call)
    against an empty schema, relying on the LLM to correctly notice
    and return {"error": ...} — that's relying on model behavior for
    something the code already knows for certain. Short-circuit
    straight to narration instead, which already renders state["error"]
    as a graceful "couldn't answer" message.
    """
    if not state.get("retrieved_schema") and state.get("error"):
        return "no_access"
    return "continue"


def route_after_validation(state: AnalystState) -> str:
    """Phase 2 conditional edge: routes back to planner on a
    retry-worthy validation failure, capped by MAX_RETRIES inside
    validator_node itself (which sets validation_status="failed" once
    exhausted, falling through to "continue" here rather than looping
    forever)."""
    status = state.get("validation_status", "ok")
    if status == "retry":
        state["retry_count"] = state.get("retry_count", 0) + 1
        return "retry"
    return "continue"


def build_graph(checkpoint_db_path: str = "checkpoints.sqlite"):
    """
    checkpoint_db_path: ":memory:" for tests/ephemeral runs, or a file
    path for persistence across process restarts. check_same_thread is
    False because FastAPI may call the graph from different threads
    than the one that opened the connection — SqliteSaver's own
    locking makes this safe (confirmed against the installed
    langgraph-checkpoint-sqlite version; re-verify if you upgrade it).
    """
    graph = StateGraph(AnalystState)

    graph.add_node("router", router_node)
    graph.add_node("schema_retrieval", schema_retrieval_node)
    graph.add_node("planner", planner_node)
    graph.add_node("codegen", codegen_node)
    graph.add_node("execution", execution_node)
    graph.add_node("validator", validator_node)
    graph.add_node("narration", narration_node)
    graph.add_node("visualization", visualization_node)

    graph.set_entry_point("router")
    graph.add_edge("router", "schema_retrieval")
    graph.add_conditional_edges(
        "schema_retrieval",
        route_after_schema_retrieval,
        {
            "no_access": "narration",
            "continue": "planner",
        },
    )
    graph.add_edge("planner", "codegen")
    graph.add_edge("codegen", "execution")
    graph.add_edge("execution", "validator")

    graph.add_conditional_edges(
        "validator",
        route_after_validation,
        {
            "retry": "planner",
            "continue": "narration",
        },
    )

    # TODO (Phase 5 note, still open): make this conditional — skip
    # visualization if the question doesn't warrant a chart. Currently
    # visualization_node itself decides internally and just sets
    # chart_spec=None, which works but still spends a graph hop.
    graph.add_edge("narration", "visualization")
    graph.add_edge("visualization", END)

    conn = sqlite3.connect(checkpoint_db_path, check_same_thread=False)
    checkpointer = SqliteSaver(conn)

    return graph.compile(checkpointer=checkpointer)