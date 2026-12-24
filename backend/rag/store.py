"""Section 3: store chunks + their vectors in ChromaDB, and search them."""
from __future__ import annotations

import chromadb

from rag.chunking import Chunk
from config import CHROMA_DIR, COLLECTION, EMBED_MODEL
from rag.embeddings import embed_documents, embed_query

_client = None


def client():
    """One embedded Chroma client per process; data lives in data/chroma/."""
    global _client
    if _client is None:
        CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        _client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return _client


def collection():
    col = client().get_or_create_collection(
        COLLECTION,
        embedding_function=None,                      # we pass our own vectors
        configuration={"hnsw": {"space": "cosine"}},  # HNSW index, cosine distance
        metadata={"embed_model": EMBED_MODEL},        # remember which model made the vectors
    )
    made_with = (col.metadata or {}).get("embed_model")
    if made_with and made_with != EMBED_MODEL:
        raise RuntimeError(f"Collection was built with {made_with!r} but EMBED_MODEL is "
                           f"{EMBED_MODEL!r}. Re-index with reset() first.")
    return col


def reset():
    try:
        client().delete_collection(COLLECTION)
    except Exception:
        pass                                          # nothing to delete yet


def clean_meta(meta: dict) -> dict:
    """Chroma accepts only str, int, float and bool values (no None, lists or dicts)."""
    out = {}
    for k, v in meta.items():
        if v is None:
            continue
        out[k] = v if isinstance(v, (str, int, float, bool)) else str(v)
    return out


def add_chunks(chunks: list[Chunk], batch_size: int = 64) -> int:
    """Embed and store chunks. upsert = insert, or overwrite if the id exists."""
    col = collection()
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        col.upsert(
            ids=[c.id for c in batch],
            documents=[c.text for c in batch],
            embeddings=embed_documents([c.text for c in batch]),
            metadatas=[clean_meta(c.meta) for c in batch],
        )
    return col.count()

def delete_project(project_id: str):
    """Remove every chunk of one project (before re-indexing it)."""
    collection().delete(where={"project": project_id})


def search(query: str, k: int = 5, where: dict | None = None) -> list[dict]:
    """Return the k chunks closest in meaning to the query, best first."""
    col = collection()
    if col.count() == 0:
        return []
    res = col.query(query_embeddings=[embed_query(query)], n_results=min(k, col.count()),
                    where=where, include=["documents", "metadatas", "distances"])
    return [
        {"id": doc_id, "text": doc, "meta": meta, "score": round(1 - dist, 4)}   # cosine similarity
        for doc_id, doc, meta, dist in zip(res["ids"][0], res["documents"][0],
                                           res["metadatas"][0], res["distances"][0])
    ]
