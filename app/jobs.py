"""
Phase 8: async job execution for /ask, so a slow multi-retry graph run
(LLM calls + DB queries + possible validator retries) doesn't hold an
HTTP connection open for the whole duration.

This is a lightweight in-process ThreadPoolExecutor — correct for one
app instance, not a substitute for a real task queue (Celery/RQ/Arq +
Redis) once this runs behind more than one instance, since job state
here is per-process memory, not shared. TODO (Phase 8+): swap the job
dict for Redis and the executor for a real worker pool at that point —
enqueue_job()/get_job_status()'s signatures are the contract to
preserve across that swap.

Error UX polish: a job that raises NEVER stores or returns the raw
exception/traceback — only a generic safe message. The real exception
is only logged server-side (print() here as a placeholder; wire this
to real logging/Sentry in production).
"""

import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

_executor = ThreadPoolExecutor(max_workers=8)
_lock = threading.Lock()
_jobs: dict[str, dict] = {}

_GENERIC_ERROR_MESSAGE = "Something went wrong while processing this request. Please try again."


def enqueue_job(fn: Callable, *args, **kwargs) -> str:
    job_id = uuid.uuid4().hex
    with _lock:
        _jobs[job_id] = {
            "status": "pending",
            "result": None,
            "error": None,
            "created_at": time.time(),
        }

    def _run():
        with _lock:
            _jobs[job_id]["status"] = "running"
        try:
            result = fn(*args, **kwargs)
            with _lock:
                _jobs[job_id]["status"] = "done"
                _jobs[job_id]["result"] = result
        except Exception as e:
            print(f"[job {job_id}] failed: {e!r}")  # TODO: real logging/error tracking
            with _lock:
                _jobs[job_id]["status"] = "failed"
                _jobs[job_id]["error"] = _GENERIC_ERROR_MESSAGE

    _executor.submit(_run)
    return job_id


def get_job_status(job_id: str) -> dict | None:
    with _lock:
        job = _jobs.get(job_id)
        return dict(job) if job else None