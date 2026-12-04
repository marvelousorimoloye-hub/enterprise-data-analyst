"""
Phase 1: Langfuse wiring. init_observability() pushes credentials from
Settings into env vars Langfuse's SDK reads; traced_node() applies
Langfuse's @observe decorator to every node so tracing is automatic
going forward, plus records basic latency into
state["_node_timings"] regardless of whether Langfuse is configured,
so local dev without keys still gets timing data.

NOTE: Langfuse's decorator import path has changed across SDK major
versions. Verify `from langfuse.decorators import observe` against
your installed `langfuse` version — if it's moved, swap in whatever
your version's docs specify without changing traced_node's signature.
"""

import functools
import os
import time
from typing import Callable

from app.config import Settings


def init_observability(settings: Settings) -> None:
    if settings.langfuse_public_key and settings.langfuse_secret_key:
        os.environ["LANGFUSE_PUBLIC_KEY"] = settings.langfuse_public_key
        os.environ["LANGFUSE_SECRET_KEY"] = settings.langfuse_secret_key
        os.environ["LANGFUSE_HOST"] = settings.langfuse_host


def traced_node(node_name: str) -> Callable:
    def decorator(fn: Callable) -> Callable:
        try:
            from langfuse.decorators import observe

            traced_fn = observe(name=node_name)(fn)
        except ImportError:
            traced_fn = fn

        @functools.wraps(fn)
        def wrapper(state: dict) -> dict:
            start = time.perf_counter()
            try:
                return traced_fn(state)
            finally:
                elapsed_ms = (time.perf_counter() - start) * 1000
                timings = state.setdefault("_node_timings", {})
                timings[node_name] = elapsed_ms

        return wrapper

    return decorator