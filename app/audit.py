"""
Phase 0/7.

Audit record schema is decided in Phase 0 so the format doesn't have
to change once real entries start being written in Phase 1. Every
node that touches the DB or produces a user-facing result should call
record_audit_event() rather than logging ad hoc.

Phase 7: every event is also persisted to the durable cross-session
store (audit_store.py), closing the Phase 1 TODO below. The
persistence call is wrapped so a store failure never breaks the
request — state["audit_trail"] (the per-turn in-memory list returned
in the API response) is unaffected either way.
"""

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

from app.audit_store import persist_audit_event


@dataclass
class AuditEvent:
    timestamp: float
    session_id: str
    user_id: str
    node: str  # which agent node emitted this event
    question: str
    generated_query: Optional[str] = None
    row_count: Optional[int] = None
    latency_ms: Optional[float] = None
    status: str = "ok"  # "ok" | "retry" | "failed" | "blocked"
    detail: dict[str, Any] = field(default_factory=dict)


def record_audit_event(state: dict, node: str, **kwargs) -> dict:
    """
    Appends one AuditEvent to state["audit_trail"] (per-turn,
    in-memory) AND persists it to the durable cross-session store.

    TODO (Phase 8): audit_store.py is SQLite for now — see its
    docstring for what moving to a production store should preserve.
    """
    event = AuditEvent(
        timestamp=time.time(),
        session_id=state.get("session_id", ""),
        user_id=state.get("user_context", {}).get("user_id", ""),
        node=node,
        question=state.get("question", ""),
        **kwargs,
    )
    event_dict = asdict(event)

    trail = state.get("audit_trail", [])
    trail.append(event_dict)
    state["audit_trail"] = trail

    persist_audit_event(event_dict)
    return state