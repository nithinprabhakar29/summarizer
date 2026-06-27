from pathlib import Path
from typing import Any, Dict, List

import chromadb

CHROMA_DIR = Path(__file__).resolve().parent.parent.parent / "chroma_data"

_client = None


def _get_client():
    global _client
    if _client is None:
        CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        _client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return _client


def get_or_create_collection(job_id: str):
    return _get_client().get_or_create_collection(name=job_id)


def add_chunks(collection, chunks: List[Dict[str, Any]], embeddings: List[List[float]]) -> None:
    """
    Persists chunk text + timestamp metadata alongside its embedding.
    chunks: list of {"text": str, "start": float, "end": float}
    """
    ids = [str(i) for i in range(len(chunks))]
    documents = [c["text"] for c in chunks]
    metadatas = [{"start_ts": c["start"], "end_ts": c["end"]} for c in chunks]

    collection.add(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)


def query_dense(collection, query_embedding: List[float], top_k: int = 10) -> List[Dict[str, Any]]:
    """Dense vector-similarity retrieval. Returns ranked hits, best match first."""
    result = collection.query(query_embeddings=[query_embedding], n_results=top_k)

    hits = []
    for id_, text, metadata in zip(result["ids"][0], result["documents"][0], result["metadatas"][0]):
        hits.append({"id": id_, "text": text, "start_ts": metadata["start_ts"], "end_ts": metadata["end_ts"]})
    return hits


def get_all_chunks(collection) -> List[Dict[str, Any]]:
    """Fetches every chunk in the collection (used to build the BM25 index at query time)."""
    result = collection.get()
    chunks = []
    for id_, text, metadata in zip(result["ids"], result["documents"], result["metadatas"]):
        chunks.append({"id": id_, "text": text, "start_ts": metadata["start_ts"], "end_ts": metadata["end_ts"]})
    return chunks
