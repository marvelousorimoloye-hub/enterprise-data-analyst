"""
Phase 4: uploaded-CSV registry and ownership.

get_csvs_for_user() only ever returns a user's own uploads — same
fail-closed principle as access_control.get_allowed_tables_for_role()
for DB tables. An empty/unknown user_id gets nothing, never "all
uploads."

In-memory registry for this phase (skeleton scope).
TODO (Phase 8): move to a persistent store (a DB table, or at minimum
a JSON sidecar file) so uploads survive a process restart — an
in-memory registry loses every upload on redeploy, which is fine for
local dev, not for production.
"""

import os
import re
import uuid
from datetime import datetime, timezone

import duckdb

from app.config import Settings

_registry: dict[str, list[dict]] = {}  # user_id -> [csv metadata, ...]


def _safe_view_name(filename: str, csv_id: str) -> str:
    base = os.path.splitext(filename)[0]
    cleaned = re.sub(r"[^a-zA-Z0-9_]", "_", base).lower()
    return f"csv_{cleaned}_{csv_id}"


def _infer_columns(path: str) -> list[dict]:
    conn = duckdb.connect(database=":memory:")
    try:
        described = conn.execute("DESCRIBE SELECT * FROM read_csv_auto(?)", [path]).fetchall()
        return [{"name": row[0], "type": row[1]} for row in described]
    finally:
        conn.close()


def save_uploaded_csv(settings: Settings, user_id: str, filename: str, file_bytes: bytes) -> dict:
    if not user_id:
        raise ValueError("user_id is required to own an upload")
    if not filename.lower().endswith(".csv"):
        raise ValueError("Only .csv files are accepted")
    if len(file_bytes) > settings.max_csv_size_bytes:
        raise ValueError(f"File exceeds max size of {settings.max_csv_size_bytes} bytes")

    user_dir = os.path.join(settings.csv_upload_dir, user_id)
    os.makedirs(user_dir, exist_ok=True)

    csv_id = uuid.uuid4().hex[:8]
    path = os.path.join(user_dir, f"{csv_id}_{filename}")
    with open(path, "wb") as f:
        f.write(file_bytes)

    meta = {
        "csv_id": csv_id,
        "user_id": user_id,
        "filename": filename,
        "path": path,
        "view_name": _safe_view_name(filename, csv_id),
        "columns": _infer_columns(path),
        "uploaded_at": datetime.now(timezone.utc).isoformat(),
    }
    _registry.setdefault(user_id, []).append(meta)
    return meta


def get_csvs_for_user(user_id: str) -> list[dict]:
    if not user_id:
        return []
    return list(_registry.get(user_id, []))
