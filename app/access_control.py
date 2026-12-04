"""
Phase 3: role -> allowed schema/table mapping. This is the actual
enforcement point for data access control — schema_retrieval_node
calls this BEFORE running the vector search, and the result becomes a
metadata filter on the Pinecone query itself. Access control is not a
filter applied to results after the fact.

Backed by a JSON config file for now. Swap _load_config() for a
DB-backed lookup (e.g. an access_control_roles table) once roles are
managed centrally rather than in a static file — the public function
signature below shouldn't need to change.

FAILS CLOSED: an unrecognized role gets zero allowed tables, never
"all tables." A missing or misconfigured role must never silently
mean "can see everything" — that failure mode is worse than the
query simply returning nothing.
"""

import json
import os
from dataclasses import dataclass
from functools import lru_cache

CONFIG_PATH = os.environ.get("ROLE_ACCESS_CONFIG", "config/role_access.json")


@dataclass(frozen=True)
class RoleAccess:
    allowed_schemas: list[str]
    allowed_tables: list[str]


@lru_cache(maxsize=1)
def _load_config() -> dict:
    if not os.path.exists(CONFIG_PATH):
        return {}
    with open(CONFIG_PATH) as f:
        return json.load(f)


def get_allowed_tables_for_role(role: str) -> RoleAccess:
    config = _load_config()
    entry = config.get(role)
    if entry is None:
        return RoleAccess(allowed_schemas=[], allowed_tables=[])
    return RoleAccess(
        allowed_schemas=entry.get("allowed_schemas", []),
        allowed_tables=entry.get("allowed_tables", []),
    )
