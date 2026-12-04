"""
Phase 1: writes the natural-language answer strictly from
state["execution_result"] — the prompt explicitly forbids estimating
or inferring values not present in the returned rows, since this is
the one node where hallucination is genuinely dangerous.

If validation ultimately failed, this returns a clear "couldn't
answer" message instead of narrating around missing/empty data.

Phase 2: appends a truncation notice when validator_node flagged
result_truncated — the answer is narrated from a partial result set,
and the user should know that rather than reading it as complete.

Phase 6: appends this turn's {question, answer} to
state["conversation_history"] — a PLAIN field (see state.py's module
docstring for why this isn't a reducer channel: an operator.add
reducer reliably duplicated entries against this exact graph shape,
confirmed a LangGraph checkpointing characteristic, not application
code). Because it's plain, this node reads the CURRENT list and
returns the FULL new list (existing + [new_entry]), not just the new
entry — returning only a delta here would silently drop all prior
history instead of accumulating it, since a plain field is simply
overwritten with whatever is returned.
Recorded on BOTH the success and failure paths: even a "couldn't
answer that" turn is legitimate context for planner_node on the next
turn (e.g. so a rephrased follow-up doesn't repeat the same mistake).
"""

from app.audit import record_audit_event
from app.llm import call_llm
from app.observability import traced_node
from app.prompts import NARRATION_SYSTEM_PROMPT
from app.state import AnalystState


@traced_node("narration")
def narration_node(state: AnalystState) -> AnalystState:
    if state.get("validation_status") == "failed" or not state.get("execution_result"):
        state["final_answer"] = (
            "I wasn't able to get a reliable answer to that question "
            f"({state.get('error', 'unknown error')}). Try rephrasing it or "
            "being more specific about the data you want."
        )
        state["conversation_history"] = state.get("conversation_history", []) + [
            {"question": state["question"], "answer": state["final_answer"]}
        ]
        record_audit_event(state, "narration", status="failed")
        return state

    result = state["execution_result"]
    user_prompt = (
        f"Question: {state['question']}\n\n"
        f"Columns: {result['columns']}\n"
        f"Rows: {result['rows']}"
    )
    answer = call_llm(NARRATION_SYSTEM_PROMPT, user_prompt)

    if state.get("result_truncated"):
        answer += (
            "\n\n(Note: this result was capped at the maximum row limit — "
            "there may be more matching data than shown here.)"
        )

    state["final_answer"] = answer
    state["conversation_history"] = state.get("conversation_history", []) + [
        {"question": state["question"], "answer": answer}
    ]
    record_audit_event(state, "narration", status="ok", detail={"truncated": state.get("result_truncated", False)})
    return state