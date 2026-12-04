"""
Phase 4/6: looks up any CSVs the current user has uploaded, and (new
in Phase 6) computes an is_follow_up heuristic flag from
conversation_history.

is_follow_up is informational/audit-only, not a hard gate: planner_node
always includes a little recent context when history exists and lets
the planning LLM itself judge relevance — a keyword heuristic here is
too brittle to safely gate behavior on, but it's a cheap, useful signal
for the audit trail and for tuning later.
"""

from app.csv_store import get_csvs_for_user
from app.observability import traced_node
from app.state import AnalystState

_FOLLOW_UP_STARTS = ("now", "and", "what about", "also", "instead", "break that down", "break it down", "compared to that")
_FOLLOW_UP_PRONOUNS = {"that", "those", "it", "them", "there"}


def _looks_like_follow_up(question: str, has_history: bool) -> bool:
    if not has_history:
        return False
    q = question.strip().lower()
    if q.startswith(_FOLLOW_UP_STARTS):
        return True
    return bool(_FOLLOW_UP_PRONOUNS & set(q.split()))


@traced_node("router")
def router_node(state: AnalystState) -> AnalystState:
    user_id = state.get("user_context", {}).get("user_id", "")
    state["available_csvs"] = get_csvs_for_user(user_id)

    history = state.get("conversation_history", [])
    state["is_follow_up"] = _looks_like_follow_up(state["question"], has_history=bool(history))
    return state