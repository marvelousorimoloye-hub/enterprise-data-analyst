"""
Phase 7: repeated-cost-rejection alerting. A single blocked
(cost-rejected) query is normal — an LLM occasionally generates an
expensive plan. Several in a short window from the SAME user is a
different signal: possibly someone deliberately probing for expensive
queries, or a genuinely broken workflow repeatedly regenerating the
same bad query. Either way it's worth surfacing, not silently letting
the retry loop absorb it forever.

This checks the durable audit store (audit_store.py) rather than
in-memory state, since the signal needs to span the whole session
(and ideally across sessions too) — a per-turn check would miss a
user who blocks on one query, waits, then blocks again in a new turn.
"""

from app.audit_store import query_recent_events

ALERT_THRESHOLD = 3  # blocked cost-rejections
ALERT_WINDOW_SECONDS = 3600  # within this rolling window


def check_repeated_cost_rejections(user_id: str) -> dict | None:
    """
    Returns an alert dict if this user has hit ALERT_THRESHOLD or more
    cost-blocked executions within ALERT_WINDOW_SECONDS, else None.
    This only DETECTS — actually notifying someone (Slack, email,
    PagerDuty) is a TODO (Phase 8): wire this return value into
    whatever alerting channel the enterprise actually uses.
    """
    if not user_id:
        return None

    recent_blocks = query_recent_events(
        user_id=user_id, node="execution", status="blocked", since_seconds=ALERT_WINDOW_SECONDS
    )
    if len(recent_blocks) < ALERT_THRESHOLD:
        return None

    return {
        "alert": "repeated_cost_rejections",
        "user_id": user_id,
        "count": len(recent_blocks),
        "window_seconds": ALERT_WINDOW_SECONDS,
        "questions": [e.get("question") for e in recent_blocks[:ALERT_THRESHOLD]],
    }
