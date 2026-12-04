"""
Phase 3: one-time/periodic indexing job. Introspects the live DB
schema and the business glossary config, embeds both with Voyage, and
upserts into the Pinecone schema index.

This is NOT part of the request-time graph — run it manually or on a
schedule whenever the DB schema changes or config/business_glossary.json
is updated:

    python scripts/index_schema.py

(run from the project root so the app.* imports resolve)
"""

import json
import os

from sqlalchemy import create_engine, inspect

from app.config import load_settings
from app.embeddings import embed_texts, init_embeddings
from app.vector_store import init_vector_store, upsert_schema_vectors

GLOSSARY_PATH = os.environ.get("BUSINESS_GLOSSARY_PATH", "config/business_glossary.json")


def _table_description(table_name: str, columns: list[dict]) -> str:
    col_text = ", ".join(f"{c['name']} ({c['type']})" for c in columns)
    return f"Table {table_name} with columns: {col_text}"


def index_tables(engine) -> int:
    inspector = inspect(engine)
    texts, metadatas, ids = [], [], []

    for table_name in inspector.get_table_names():
        columns = [
            {"name": c["name"], "type": str(c["type"])} for c in inspector.get_columns(table_name)
        ]
        texts.append(_table_description(table_name, columns))
        metadatas.append(
            {
                "type": "table",
                "table": table_name,
                # Pinecone metadata values must be flat types — a list
                # of dicts isn't allowed, so columns travel as JSON and
                # get parsed back in planner.py's _format_schema.
                "columns": json.dumps(columns),
            }
        )
        ids.append(f"table::{table_name}")

    if not texts:
        return 0

    embeddings = embed_texts(texts, input_type="document")
    vectors = [
        {"id": ids[i], "values": embeddings[i], "metadata": metadatas[i]} for i in range(len(texts))
    ]
    upsert_schema_vectors(vectors)
    return len(vectors)


def index_glossary() -> int:
    if not os.path.exists(GLOSSARY_PATH):
        print(f"No glossary file at {GLOSSARY_PATH}, skipping.")
        return 0

    with open(GLOSSARY_PATH) as f:
        glossary = json.load(f)  # {"term": {"definition": ..., "maps_to": "..."}}

    if not glossary:
        return 0

    terms = list(glossary.keys())
    texts = [f"{term}: {entry['definition']}" for term, entry in glossary.items()]
    embeddings = embed_texts(texts, input_type="document")

    vectors = [
        {
            "id": f"glossary::{term}",
            "values": embeddings[i],
            "metadata": {
                "type": "glossary",
                "term": term,
                "definition": glossary[term]["definition"],
                "maps_to": glossary[term].get("maps_to", ""),
            },
        }
        for i, term in enumerate(terms)
    ]
    upsert_schema_vectors(vectors)
    return len(vectors)


def main():
    settings = load_settings()
    init_embeddings(settings)
    init_vector_store(settings)
    engine = create_engine(settings.db_readonly_url, pool_pre_ping=True)

    table_count = index_tables(engine)
    print(f"Indexed {table_count} tables.")

    glossary_count = index_glossary()
    print(f"Indexed {glossary_count} glossary terms.")


if __name__ == "__main__":
    main()
