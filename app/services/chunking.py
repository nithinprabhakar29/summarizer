from typing import Any, Dict, List

import numpy as np
from sentence_transformers import SentenceTransformer

_sentence_model: SentenceTransformer | None = None


def _get_sentence_model() -> SentenceTransformer:
    """Lazily loads the embedding model used for semantic chunking (not the
    model used for the actual RAG index -- this one only detects topic
    boundaries)."""
    global _sentence_model
    if _sentence_model is None:
        _sentence_model = SentenceTransformer("all-MiniLM-L6-v2")
    return _sentence_model


def chunk_segments(
    segments: List[Dict[str, Any]], max_words: int = 1500, overlap_segments: int = 3
) -> List[Dict[str, Any]]:
    """
    Sliding-window chunking (Flow 1). Groups transcript segments into
    fixed-size chunks by word count, with a few segments of overlap between
    adjacent chunks so no sentence is cut off mid-thought at a boundary.
    Returns a list of chunks, each retaining start/end timestamps.
    """
    chunks = []
    current_chunk_segments = []
    current_word_count = 0

    for seg in segments:
        words = len(seg["text"].split())
        if current_word_count + words > max_words and current_chunk_segments:
            chunk_text = " ".join(s["text"] for s in current_chunk_segments)
            chunks.append({
                "text": chunk_text,
                "start": current_chunk_segments[0]["start"],
                "end": current_chunk_segments[-1]["end"],
            })
            current_chunk_segments = current_chunk_segments[-overlap_segments:]
            current_word_count = sum(len(s["text"].split()) for s in current_chunk_segments)

        current_chunk_segments.append(seg)
        current_word_count += words

    if current_chunk_segments:
        chunk_text = " ".join(s["text"] for s in current_chunk_segments)
        chunks.append({
            "text": chunk_text,
            "start": current_chunk_segments[0]["start"],
            "end": current_chunk_segments[-1]["end"],
        })

    return chunks


def semantic_chunk(
    segments: List[Dict[str, Any]],
    similarity_threshold: float = 0.5,
    min_chunk_segments: int = 3,
    max_chunk_words: int = 400,
) -> List[Dict[str, Any]]:
    """
    Semantic chunking (Flow 2). Embeds each transcript segment and measures
    cosine similarity between consecutive segments. A similarity below
    `similarity_threshold` signals a topic boundary, producing chapter-like
    chunks instead of arbitrary size-based splits. A chunk is also force-split
    if it grows past `max_chunk_words`, so a single on-topic stretch can't
    grow into one giant, low-precision retrieval unit.
    """
    if not segments:
        return []

    model = _get_sentence_model()
    texts = [s["text"] for s in segments]
    embeddings = model.encode(texts, normalize_embeddings=True)

    chunks: List[Dict[str, Any]] = []
    current_segments = [segments[0]]
    current_word_count = len(segments[0]["text"].split())

    for i in range(1, len(segments)):
        similarity = float(np.dot(embeddings[i - 1], embeddings[i]))
        words = len(segments[i]["text"].split())

        is_topic_boundary = similarity < similarity_threshold and len(current_segments) >= min_chunk_segments
        is_too_long = current_word_count + words > max_chunk_words

        if (is_topic_boundary or is_too_long) and current_segments:
            chunks.append(_finalize_chunk(current_segments))
            current_segments = []
            current_word_count = 0

        current_segments.append(segments[i])
        current_word_count += words

    if current_segments:
        chunks.append(_finalize_chunk(current_segments))

    return chunks


def _finalize_chunk(segments: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "text": " ".join(s["text"] for s in segments),
        "start": segments[0]["start"],
        "end": segments[-1]["end"],
    }
