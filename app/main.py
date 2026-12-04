"""
Phase 0/6/7/8: FastAPI shell so the graph is callable over HTTP.

Phase 6 adds the checkpointer-backed thread_id (=session_id) so a
session resumes conversation state across calls. Phase 7 adds the
durable audit store and /audit/{session_id} export. Phase 8 makes
/ask asynchronous (rate-limited, budget-checked, job-based) and adds a
global exception handler so no uncaught error ever reaches a client as
a raw traceback.

BREAKING CHANGE from Phase 0-7: POST /ask no longer returns the answer
directly. It now returns {"job_id": ...} immediately, and the caller
polls GET /jobs/{job_id} for the result. This is exactly what "async
execution + job status polling" in the original Phase 8 plan calls
for — a multi-retry graph run (LLM calls + DB queries + possible
validator retries) can take long enough that holding an HTTP
connection open for the whole duration doesn't scale.
"""

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app.audit_store import init_audit_store, query_events_for_session
from app.budget_store import check_and_increment_budget, init_budget_store
from app.config import load_settings
from app.csv_store import save_uploaded_csv
from app.embeddings import init_embeddings
from app.jobs import enqueue_job, get_job_status
from app.llm import get_provider_chain, init_llm
from app.observability import init_observability
from app.rate_limiter import check_rate_limit
from app.state import UserContext, turn_reset_state
from app.vector_store import init_vector_store

app = FastAPI(title="Enterprise AI Data Analyst")

settings = load_settings()
init_observability(settings)
init_llm(settings)
init_audit_store(settings.audit_db_path)
init_budget_store(settings.budget_db_path)

# Schema-RAG clients (Phase 3). Only initialized when their keys are
# set, so a CSV-only deployment/test (no Voyage or Pinecone account)
# still starts cleanly — schema_retrieval_node only touches these for
# roles that have DB access. Previously nothing here initialized them
# (only scripts/index_schema.py did), so any DB-access request failed
# with "Embeddings client not initialized".
if settings.voyage_api_key:
    init_embeddings(settings)
if settings.pinecone_api_key:
    init_vector_store(settings)

# Imported after init_llm/init_observability: node modules call LLM and
# tracing helpers at call-time (not import-time), but keeping init calls
# first here avoids any ordering surprises as those modules grow.
from app.graph import build_graph  # noqa: E402

_graph = build_graph(checkpoint_db_path=settings.checkpoint_db_path)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    """
    Phase 8 error-UX polish: the last line of defense. Every node in
    the graph already handles its own errors gracefully (narration_node
    produces a safe user-facing message, jobs.py never leaks a raw
    exception through a job record) — this catches anything OUTSIDE
    that path (a config error, a dependency failure at the FastAPI
    layer itself) so a client NEVER sees a stack trace or internal
    detail, regardless of where the failure originated.
    """
    print(f"[unhandled] {request.method} {request.url.path}: {exc!r}")  # TODO: real logging/error tracking
    return JSONResponse(status_code=500, content={"detail": "An internal error occurred. Please try again."})


class AskRequest(BaseModel):
    question: str
    session_id: str
    # TODO (Phase 1's TODO still applies, with extra weight now that
    # sessions persist and budgets/rate-limits are keyed on these):
    # replace with real auth (JWT/session) — user_id, role, and
    # tenant_id should never be trusted from the request body past
    # local dev. A spoofed user_id doesn't just bypass access control,
    # it now also bypasses THAT USER's rate limit and hits a different
    # tenant's budget instead of the real caller's.
    user_id: str
    role: str = "default"
    # Phase 8: budget is tracked per TENANT, not per user, since an
    # enterprise customer expects one shared budget across their whole
    # org, not per-seat limits. Defaults to user_id when not given, so
    # single-tenant/local use still works without change.
    tenant_id: str | None = None


def _run_ask_job(question: str, session_id: str, user_context: UserContext) -> dict:
    """The actual graph invocation — runs on a background thread via
    jobs.enqueue_job, not inline in the request handler."""
    state = turn_reset_state(question=question, session_id=session_id, user_context=user_context)
    config = {"configurable": {"thread_id": session_id}}
    result_state = _graph.invoke(state, config=config)
    return {
        "answer": result_state.get("final_answer"),
        "chart_spec": result_state.get("chart_spec"),
        "audit_trail": result_state.get("audit_trail"),
        "error": result_state.get("error"),
        "is_follow_up": result_state.get("is_follow_up", False),
    }


@app.post("/ask")
def ask(req: AskRequest):
    tenant_id = req.tenant_id or req.user_id

    allowed, rate_info = check_rate_limit(
        req.user_id, settings.rate_limit_max_requests, settings.rate_limit_window_seconds
    )
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail={"message": "Rate limit exceeded, try again shortly.", **rate_info},
            headers={"Retry-After": str(int(rate_info["retry_after_seconds"]) + 1)},
        )

    budget_allowed, budget_info = check_and_increment_budget(tenant_id, settings.daily_budget_calls)
    if not budget_allowed:
        raise HTTPException(
            status_code=403,
            detail={"message": "Daily query budget exhausted for this tenant.", **budget_info},
        )

    user_context = UserContext(user_id=req.user_id, role=req.role)
    job_id = enqueue_job(_run_ask_job, req.question, req.session_id, user_context)

    return {"job_id": job_id, "status": "pending", "budget": budget_info}


@app.get("/jobs/{job_id}")
def get_job(job_id: str):
    job = get_job_status(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="No job found with this id.")
    return job


@app.get("/health")
def health():
    return {"status": "ok", "env": settings.env, "llm_chain": get_provider_chain()}


@app.get("/audit/{session_id}")
def get_audit_trail(session_id: str):
    """
    Phase 7: full cross-turn audit trail for one session, from the
    durable store — not the single-turn audit_trail a job's result
    carries.

    TODO (Phase 1's auth TODO applies here too, with extra weight):
    this endpoint returns generated SQL, row counts, and user_ids
    across a whole session — it must be restricted to compliance/admin
    roles before this leaves local dev, not left open to whoever knows
    a session_id.
    """
    events = query_events_for_session(session_id)
    return {"session_id": session_id, "event_count": len(events), "events": events}


@app.post("/upload_csv")
async def upload_csv(
    # TODO (Phase 1's auth TODO applies here too): user_id must come
    # from real auth, not a form field, before this leaves local dev —
    # otherwise anyone can upload "as" any user_id.
    user_id: str = Form(...),
    file: UploadFile = File(...),
):
    contents = await file.read()
    try:
        meta = save_uploaded_csv(settings, user_id=user_id, filename=file.filename, file_bytes=contents)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    # Don't echo the server-side path back to the client — it's an
    # internal detail, not something the caller needs or should see.
    return {
        "csv_id": meta["csv_id"],
        "filename": meta["filename"],
        "view_name": meta["view_name"],
        "columns": meta["columns"],
        "uploaded_at": meta["uploaded_at"],
    }