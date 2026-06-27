from typing import List

from openai import OpenAI


def embed_texts(
    texts: List[str],
    api_key: str,
    model_name: str = "text-embedding-3-small",
    base_url: str | None = None,
) -> List[List[float]]:
    """
    Embeds a batch of texts using an OpenAI-compatible embeddings endpoint.
    Returns one dense vector per input text, in the same order.
    """
    client = OpenAI(api_key=api_key, base_url=base_url)

    response = client.embeddings.create(model=model_name, input=texts)

    return [item.embedding for item in response.data]
