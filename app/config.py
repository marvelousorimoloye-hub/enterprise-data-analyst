"""
Phase 0.

Central config. The one rule that must never be violated by any later
phase: DB_READONLY_URL is the ONLY database credential this app ever
holds. There is no writable connection anywhere in this codebase.
"""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

# Load a .env file from the project root if one exists (find_dotenv walks
# up from this file's directory). override=False is the default and is
# deliberate: real environment variables — from a deployment platform,
# CI, or your shell — always win over anything in a .env file, so a stray
# .env can never silently override production config.
# (python-dotenv was listed in requirements.txt since Phase 0 but nothing
# ever called it, so a .env file was silently ignored until now.)
load_dotenv()


@dataclass(frozen=True)
class Settings:
    # --- Database ---
    db_readonly_url: str

    # --- Query safety (enforced starting Phase 1 Execution agent) ---
    max_row_limit: int
    statement_timeout_ms: int
    cost_estimate_max_total_cost: float

    # --- Observability ---
    langfuse_public_key: str
    langfuse_secret_key: str
    langfuse_host: str

    # --- LLM ---
    llm_provider: str  # "groq" | "gemini" | "anthropic"
    groq_api_key: str
    groq_model: str
    gemini_api_key: str
    gemini_model: str
    anthropic_api_key: str
    anthropic_model: str
    # Provider chain (see app/llm.py): LLM_PROVIDER is the primary,
    # LLM_FALLBACKS is a comma-separated list tried in order if it fails.
    llm_fallbacks: str
    llm_max_tokens: int
    openrouter_api_key: str
    openrouter_model: str
    openrouter_base_url: str
    # Generic OpenAI-compatible endpoint (NVIDIA NIM, Mistral, Cerebras,
    # GitHub Models, local Ollama/LM Studio, ...)
    openai_compat_base_url: str
    openai_compat_api_key: str
    openai_compat_model: str

    # --- Vector store (Phase 3+) ---
    pinecone_api_key: str
    pinecone_index_schema: str

    # --- Embeddings (Phase 3+) — separate from LLM_PROVIDER; embedding
    # and generation are different concerns and can use different vendors
    voyage_api_key: str
    voyage_model: str

    # --- DuckDB / CSV federation (Phase 4+) ---
    duckdb_memory_limit: str
    duckdb_threads: int
    csv_upload_dir: str
    max_csv_size_bytes: int
    # libpq-format connection string for DuckDB's postgres attach —
    # deliberately separate from db_readonly_url (a SQLAlchemy URL);
    # converting one format to the other programmatically is more
    # error-prone than just asking for both explicitly.
    db_readonly_duckdb_conn_string: str

    # --- App ---
    env: str
    app_port: int
    checkpoint_db_path: str
    audit_db_path: str
    stats_db_path: str
    budget_db_path: str
    rate_limit_max_requests: int
    rate_limit_window_seconds: float
    daily_budget_calls: int


def load_settings() -> Settings:
    return Settings(
        db_readonly_url=os.environ["DB_READONLY_URL"],
        max_row_limit=int(os.environ.get("MAX_ROW_LIMIT", 10_000)),
        statement_timeout_ms=int(os.environ.get("STATEMENT_TIMEOUT_MS", 15_000)),
        cost_estimate_max_total_cost=float(
            os.environ.get("COST_ESTIMATE_MAX_TOTAL_COST", 100_000)
        ),
        langfuse_public_key=os.environ.get("LANGFUSE_PUBLIC_KEY", ""),
        langfuse_secret_key=os.environ.get("LANGFUSE_SECRET_KEY", ""),
        langfuse_host=os.environ.get("LANGFUSE_HOST", "https://cloud.langfuse.com"),
        # --- LLM ---
        llm_provider=os.environ.get("LLM_PROVIDER", "groq"),
        groq_api_key=os.environ.get("GROQ_API_KEY", ""),
        # llama-3.3-70b-versatile was decommissioned by Groq on 2026-08-16;
        # openai/gpt-oss-120b is Groq's recommended replacement.
        groq_model=os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b"),
        gemini_api_key=os.environ.get("GEMINI_API_KEY", ""),
        gemini_model=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"),
        anthropic_api_key=os.environ.get("ANTHROPIC_API_KEY", ""),
        anthropic_model=os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-6"),
        llm_fallbacks=os.environ.get("LLM_FALLBACKS", ""),
        llm_max_tokens=int(os.environ.get("LLM_MAX_TOKENS", 2048)),
        openrouter_api_key=os.environ.get("OPENROUTER_API_KEY", ""),
        openrouter_model=os.environ.get("OPENROUTER_MODEL", "openai/gpt-oss-120b:free"),
        openrouter_base_url=os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
        openai_compat_base_url=os.environ.get("OPENAI_COMPAT_BASE_URL", ""),
        openai_compat_api_key=os.environ.get("OPENAI_COMPAT_API_KEY", ""),
        openai_compat_model=os.environ.get("OPENAI_COMPAT_MODEL", ""),
        pinecone_api_key=os.environ.get("PINECONE_API_KEY", ""),
        pinecone_index_schema=os.environ.get(
            "PINECONE_INDEX_SCHEMA", "data-analyst-schema-index"
        ),
        voyage_api_key=os.environ.get("VOYAGE_API_KEY", ""),
        voyage_model=os.environ.get("VOYAGE_MODEL", "voyage-3"),
        duckdb_memory_limit=os.environ.get("DUCKDB_MEMORY_LIMIT", "2GB"),
        duckdb_threads=int(os.environ.get("DUCKDB_THREADS", 4)),
        csv_upload_dir=os.environ.get("CSV_UPLOAD_DIR", "uploads"),
        max_csv_size_bytes=int(os.environ.get("MAX_CSV_SIZE_BYTES", 50 * 1024 * 1024)),
        db_readonly_duckdb_conn_string=os.environ.get("DB_READONLY_DUCKDB_CONN_STRING", ""),
        env=os.environ.get("ENV", "development"),
        app_port=int(os.environ.get("APP_PORT", 8000)),
        checkpoint_db_path=os.environ.get("CHECKPOINT_DB_PATH", "checkpoints.sqlite"),
        audit_db_path=os.environ.get("AUDIT_DB_PATH", "audit_log.sqlite"),
        stats_db_path=os.environ.get("STATS_DB_PATH", "table_stats.sqlite"),
        budget_db_path=os.environ.get("BUDGET_DB_PATH", "tenant_budget.sqlite"),
        rate_limit_max_requests=int(os.environ.get("RATE_LIMIT_MAX_REQUESTS", 20)),
        rate_limit_window_seconds=float(os.environ.get("RATE_LIMIT_WINDOW_SECONDS", 60)),
        daily_budget_calls=int(os.environ.get("DAILY_BUDGET_CALLS", 500)),
    )


# TODO (Phase 1): add a startup check that verifies db_readonly_url's
# role actually has no INSERT/UPDATE/DELETE/DDL grants (query
# information_schema / pg_roles) and fails fast if it does. Don't trust
# the env var name alone.

# NOTE: LLM_PROVIDER is the single switch between dev and prod model
# tiers. Dev: LLM_PROVIDER=groq or gemini. Prod: LLM_PROVIDER=anthropic
# (or whichever more capable model is chosen) — set per-environment in
# .env / deployment config, never hardcoded in node code.