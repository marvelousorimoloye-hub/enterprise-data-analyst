"""
Phase 8: per-user rate limiting for /ask. Sliding-window log, in-memory
and single-process — correct for one app instance, but multiple
instances behind a load balancer would each track their own window
independently (a user could get roughly N * instance_count effective
requests). TODO (Phase 8+): move the window state to Redis (a sorted
set with ZADD/ZREMRANGEBYSCORE) once this runs behind more than one
instance — check_rate_limit()'s signature is the only thing callers
depend on, so that swap doesn't touch main.py.
"""

import threading
import time
from collections import defaultdict, deque

_lock = threading.Lock()
_request_log: dict[str, deque] = defaultdict(deque)


def check_rate_limit(
    user_id: str, max_requests: int, window_seconds: float, now: float | None = None
) -> tuple[bool, dict]:
    """
    Returns (allowed, info). info always has "remaining" and
    "retry_after_seconds" so the caller can set a Retry-After header
    on a 429 without a second lookup. A rejected request is NOT logged
    (only allowed requests consume a slot), so retrying immediately
    doesn't compound the penalty beyond the original window.
    """
    now = now if now is not None else time.time()
    with _lock:
        log = _request_log[user_id]
        cutoff = now - window_seconds
        while log and log[0] < cutoff:
            log.popleft()

        if len(log) >= max_requests:
            retry_after = round(window_seconds - (now - log[0]), 1)
            return False, {"remaining": 0, "retry_after_seconds": max(retry_after, 0.1)}

        log.append(now)
        return True, {"remaining": max_requests - len(log), "retry_after_seconds": 0}