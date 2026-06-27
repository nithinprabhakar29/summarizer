import re
from typing import Any, Dict, List

from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from app.services import vectorstore

_cross_encoder: CrossEncoder | None = None


def _get_cross_encoder() -> CrossEncoder:
    global _cross_encoder
    if _cross_encoder is None:
        _cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _cross_encoder


def _tokenize(text: str) -> List[str]:
    """Lowercases and strips punctuation so 'India.' / 'India's' match the
    bare query token 'india' instead of being treated as distinct words."""
    return re.findall(r"\b\w+\b", text.lower())


def _bm25_rank(query: str, chunks: List[Dict[str, Any]], top_k: int) -> List[str]:
    """Sparse keyword retrieval. Returns ranked chunk ids, best match first."""
    tokenized_corpus = [_tokenize(c["text"]) for c in chunks]
    bm25 = BM25Okapi(tokenized_corpus)

    scores = bm25.get_scores(_tokenize(query))
    ranked_indices = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)

    return [chunks[i]["id"] for i in ranked_indices[:top_k]]


def _reciprocal_rank_fusion(ranked_lists: List[List[str]], k: int = 60) -> List[str]:
    """
    Fuses multiple ranked id lists into one ranking via Reciprocal Rank
    Fusion: each id's score is the sum of 1/(k + rank) across every list it
    appears in. Rewards ids that rank well across multiple retrievers,
    without needing the retrievers' raw scores to be on comparable scales.
    """
    scores: Dict[str, float] = {}
    for ranked_ids in ranked_lists:
        for rank, id_ in enumerate(ranked_ids):
            scores[id_] = scores.get(id_, 0.0) + 1.0 / (k + rank + 1)

    return sorted(scores.keys(), key=lambda id_: scores[id_], reverse=True)


def hybrid_retrieve(
    collection,
    query: str,
    query_embedding: List[float],
    top_k: int = 5,
    candidate_pool: int = 15,
) -> List[Dict[str, Any]]:
    """
    Retrieves the top-k most relevant chunks for a question via:
      1. Dense retrieval (embedding cosine similarity) -- catches semantic
         matches with no literal keyword overlap.
      2. Sparse retrieval (BM25) -- catches literal keyword/name/number
         matches that embeddings can blur together.
      3. Reciprocal Rank Fusion -- merges both ranked lists into one,
         without needing the retrievers' scores to be on the same scale.
      4. Cross-encoder reranking -- a slower but far more precise model
         rescores the fused candidates directly against the query; the
         final top-k is taken from that rescoring, not the fused ranking.
    """
    all_chunks = vectorstore.get_all_chunks(collection)
    chunks_by_id = {c["id"]: c for c in all_chunks}

    dense_hits = vectorstore.query_dense(collection, query_embedding, top_k=candidate_pool)
    dense_ranking = [hit["id"] for hit in dense_hits]

    sparse_ranking = _bm25_rank(query, all_chunks, top_k=candidate_pool)

    fused_ranking = _reciprocal_rank_fusion([dense_ranking, sparse_ranking])
    candidate_ids = fused_ranking[:candidate_pool]

    cross_encoder = _get_cross_encoder()
    pairs = [(query, chunks_by_id[id_]["text"]) for id_ in candidate_ids]
    rerank_scores = cross_encoder.predict(pairs)

    reranked = sorted(zip(candidate_ids, rerank_scores), key=lambda pair: pair[1], reverse=True)

    return [chunks_by_id[id_] for id_, _ in reranked[:top_k]]
