from pydantic import BaseModel, HttpUrl, Field
from typing import List


class SummarizeRequest(BaseModel):
    url: HttpUrl = Field(..., description="The URL of the video to summarize (YouTube, Loom, Vimeo).")
    whisper_model: str = Field(
        default="whisper-1",
        description="The whisper model name (e.g., whisper-1 for OpenAI, whisper-large-v3 for Groq).",
    )
    llm_model: str = Field(
        default="gpt-4o-mini",
        description="The LLM model name (e.g., gpt-4o, gpt-4o-mini, claude-3-haiku, llama3).",
    )


class Chapter(BaseModel):
    start_ts: float
    end_ts: float
    title: str
    summary_text: str


class SummarizeResponse(BaseModel):
    url: HttpUrl
    whisper_model: str
    llm_model: str
    chunk_count: int
    chapters: List[Chapter]
