import json
from typing import Any, Dict, List
from openai import OpenAI

def chunk_segments(segments: List[Dict[str, Any]], max_words: int = 1500, overlap_segments: int = 3) -> List[Dict[str, Any]]:
    """
    Groups smaller transcript segments into larger chunks with overlap
    Uses simple word count approximation to enforce chunk limits without external tokenizers
    Returns a list of chunks, retaining the exact start and end timestamps.
    """

    chunks = []
    current_chunk_segments = []
    current_word_count = 0

    for seg in segments:
        words = len(seg["text"].split())
        # If adding this segment exceeds the words limit, finalize the current chunk
        if current_word_count + words > max_words and current_chunk_segments:
            chunk_text = " ".join([s["text"] for s in current_chunk_segments])
            chunks.append({
                "text": chunk_text,
                "start": current_chunk_segments[0]["start"],
                "end": current_chunk_segments[-1]["end"]

            })
            # Retain the last few segments to create overlap

            current_chunk_segments = current_chunk_segments[-overlap_segments:]
            current_word_count = sum(len(s["text"].split()) for s in current_chunk_segments)

        current_chunk_segments.append(seg)
        current_word_count += words

    # Add remaining segments as final chunk
    if current_chunk_segments:
        chunk_text = " ".join([s["text"] for s in current_chunk_segments])
        chunks.append({
            "text": chunk_text,
            "start": current_chunk_segments[0]["start"],
            "end": current_chunk_segments[-1]["end"]
        })

    return chunks

def summarize_chunk(chunk_text: str, api_key: str, model_name: str, base_url: str | None = None) -> str:
    """
    Summarizes a single chunk of text using the designated LLM.
    Returns the raw string summary of that specific chunk.
    """
    client = OpenAI(api_key= api_key, base_url=base_url)

    prompt = f"Summarize the following transcript chunk. Retain all crucial facts and context. \nTranscript: \n{chunk_text}"

    response = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content

def synthesize_chapters(chunk_summaries: List[Dict[str, Any]], api_key: str, model_name: str, base_url: str | None = None) -> List[Dict[str, Any]]:

    client = OpenAI(api_key=api_key, base_url=base_url)
    input_data = json.dumps(chunk_summaries)

    prompt = f"""
    You are a video summarization assistant. I will provide a chronological list of transcript chunk summaries with their start and end timestamps.
    Combine these into a cohesive list of video chapters. 
    Output strictly as a JSON object with a single key 'chapters' containing an array of objects. 
    Each object must have:
    - "start_ts": float
    - "end_ts": float
    - "title": string (short, catchy)
    - "summary_text": string (detailed paragraph)
    
    Input Summaries:
    {input_data}
    """

    response = client.chat.completions.create(
        model=model_name,
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": prompt}]
    )

    content = response.choices[0].message.content or "{}"
    parsed_json = json.loads(content)

    return parsed_json.get("chapters", [])

def run_summarization_pipeline(
    segments: List[Dict[str, Any]],
    api_key: str,
    model_name: str,
    base_url: str | None = None,
) -> Dict[str, Any]:
    """
    Flow 1 orchestrator: transcript segments -> chunks -> per-chunk summaries
    (map) -> synthesized chapters (reduce).

    Returns a dict: {"chapters": [...], "chunk_count": int}.
    """
    chunks = chunk_segments(segments)

    # Map phase: summarize each chunk, preserving its timestamps.
    chunk_summaries: List[Dict[str, Any]] = []
    for chunk in chunks:
        summary_text = summarize_chunk(
            chunk["text"], api_key=api_key, model_name=model_name, base_url=base_url
        )
        chunk_summaries.append(
            {
                "text": summary_text,
                "start": chunk["start"],
                "end": chunk["end"],
            }
        )

    # Reduce phase: synthesize the chunk summaries into cohesive chapters.
    chapters = synthesize_chapters(
        chunk_summaries, api_key=api_key, model_name=model_name, base_url=base_url
    )

    return {"chapters": chapters, "chunk_count": len(chunks)}
    