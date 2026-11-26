"""Chroma vector database: stores the meaning-vectors (embeddings) of the RAG facts.

Why a vector database? Each fact is turned into ~768 numbers by Ollama's nomic-embed-text.
Chroma keeps those numbers on disk and can quickly find the facts closest in meaning to a question.

  folder  : CHROMA_DIR (default: chroma_db), created automatically
  one collection per embedding model, so changing the model never mixes up vectors
  id      : a hash of the fact's text, so the same text is embedded only once
Everything here is optional: if chromadb is not installed, the explainer uses keyword search only.
"""
import os
import re
import threading

_client = None          # (path, client)
_lock = threading.RLock()  # the background indexer and a web request can touch Chroma at the same moment


def available():
    try:
        import chromadb  # noqa: F401
        return True
    except Exception:
        return False


def _get_client():
    global _client
    path = os.environ.get("CHROMA_DIR", "chroma_db")
    with _lock:                                           # two threads must never open the same folder at once
        if _client is None or _client[0] != path:
            import chromadb
            from chromadb.config import Settings
            # anonymized_telemetry=False: nothing is sent anywhere (important for government data)
            _client = (path, chromadb.PersistentClient(path=path, settings=Settings(anonymized_telemetry=False)))
        return _client[1]


def collection(model):
    name = "facts-" + re.sub(r"[^a-zA-Z0-9]+", "-", model).strip("-")[:50]
    # embedding_function=None: we send our own vectors from Ollama, Chroma must not download another model
    with _lock:
        return _get_client().get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"},
                                                      embedding_function=None)


def known_ids(col, ids):
    """Which of these ids are already stored?"""
    return set(col.get(ids=ids, include=[])["ids"]) if ids else set()


def add(col, ids, vectors, texts, metas):
    with _lock:
        col.upsert(ids=ids, embeddings=vectors, documents=texts, metadatas=metas)


def nearest(col, vector, hashes, n):
    """(id, cosine distance) of the closest facts, searching only inside `hashes` (the current plan's facts)."""
    res = col.query(query_embeddings=[vector], n_results=n, where={"h": {"$in": hashes}}, include=["distances"])
    return list(zip(res["ids"][0], res["distances"][0]))


def count(model):
    try:
        return collection(model).count()
    except Exception:
        return 0
