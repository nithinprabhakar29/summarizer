from typing import Any, Dict, List

from openai import OpenAI


def generate_answer(
    question: str,
    chunks: List[Dict[str, Any]],
    api_key: str,
    model_name: str,
    base_url: str | None = None,
) -> str:
    """
    Builds a RAG prompt from retrieved, timestamped chunks and asks the LLM
    to answer the question using only that context.
    """
    client = OpenAI(api_key=api_key, base_url=base_url)

    context_blocks = "\n\n".join(
        f"[{c['start_ts']:.1f}s - {c['end_ts']:.1f}s]: {c['text']}" for c in chunks
    )

    prompt = f"""You are answering questions about a video using only the transcript excerpts below.
Each excerpt is labeled with its timestamp range. Answer the question using only
information from these excerpts. If the excerpts don't contain the answer, say so.

Transcript excerpts:
{context_blocks}

Question: {question}

Answer concisely, and where relevant reference the timestamp(s) the information came from."""

    response = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": prompt}],
    )

    return response.choices[0].message.content
