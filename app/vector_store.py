"""
Phase 3: Pinecone wrapper for the schema/glossary index.

query_schema_tables() is the access-control enforcement point: the
allowed_tables filter is passed INTO the Pinecone query as a metadata
filter, so a role with restricted access never receives vectors for
tables outside its allowance — there is no "search everything, filter
after" path here, by design.
"""

from app.config import Settings

_index = None


def init_vector_store(settings: Settings):
    global _index
    from pinecone import Pinecone

    pc = Pinecone(api_key=settings.pinecone_api_key)
    _index = pc.Index(settings.pinecone_index_schema)
    return _index


def upsert_schema_vectors(vectors: list[dict]) -> None:
    """vectors: [{"id": ..., "values": [...], "metadata": {...}}, ...]"""
    if _index is None:
        raise RuntimeError("Vector store not initialized — call init_vector_store() at startup")
    _index.upsert(vectors=vectors)


def query_schema_tables(query_vector: list[float], top_k: int, allowed_tables: list[str]) -> list[dict]:
    """
    Semantic search over TABLE vectors only, filtered to
    allowed_tables. Fails closed: an empty allowed_tables list returns
    no results rather than searching unfiltered.
    """
    if _index is None:
        raise RuntimeError("Vector store not initialized — call init_vector_store() at startup")
    if not allowed_tables:
        return []
    response = _index.query(
        vector=query_vector,
        top_k=top_k,
        filter={"type": "table", "table": {"$in": allowed_tables}},
        include_metadata=True,
    )
    return [match["metadata"] for match in response["matches"]]


def query_glossary(query_vector: list[float], top_k: int = 5) -> list[dict]:
    """
    Semantic search over GLOSSARY vectors. Not access-controlled by
    table — business term definitions are treated as organization-wide
    knowledge, not per-role restricted data. Revisit this assumption
    if a glossary term itself ever needs to be sensitive.
    """
    if _index is None:
        raise RuntimeError("Vector store not initialized — call init_vector_store() at startup")
    response = _index.query(
        vector=query_vector,
        top_k=top_k,
        filter={"type": "glossary"},
        include_metadata=True,
    )
    return [match["metadata"] for match in response["matches"]]
