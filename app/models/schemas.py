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


class IndexRequest(BaseModel):
    url: HttpUrl = Field(..., description="The URL of the video to index for Q&A.")
    whisper_model: str = Field(default="whisper-1")
    llm_model: str = Field(default="gpt-4o-mini")
    embedding_model: str = Field(default="text-embedding-3-small")


class IndexResponse(BaseModel):
    job_id: str
    state: str


class JobStatus(BaseModel):
    job_id: str
    url: str
    state: str
    progress: int
    error: str | None = None


class AskRequest(BaseModel):
    question: str
    k: int = Field(default=5, description="Number of cited chunks to retrieve.")


class Citation(BaseModel):
    start_ts: float
    end_ts: float
    chunk_text: str


class AskResponse(BaseModel):
    answer: str
    citations: List[Citation]
