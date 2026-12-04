"""
Phase 3: embedding wrapper for schema RAG. Uses Voyage AI — kept
separate from llm.py's LLM_PROVIDER switch since embedding and text
generation are different concerns and reasonably use different
vendors.
"""

from app.config import Settings

_client = None
_model: str | None = None


def init_embeddings(settings: Settings) -> None:
    global _client, _model
    import voyageai

    _client = voyageai.Client(api_key=settings.voyage_api_key)
    _model = settings.voyage_model


def embed_texts(texts: list[str], input_type: str = "document") -> list[list[float]]:
    """
    input_type: "document" when embedding schema/glossary entries for
    indexing (scripts/index_schema.py), "query" when embedding the
    user's question at retrieval time (schema_retrieval_node) — Voyage
    tunes its models differently for each, and mismatching them
    measurably hurts retrieval quality.
    """
    if _client is None:
        raise RuntimeError("Embeddings client not initialized — call init_embeddings() at startup")
    result = _client.embed(texts, model=_model, input_type=input_type)
    return result.embeddings
