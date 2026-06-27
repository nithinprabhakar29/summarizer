import shutil
import tempfile
import uuid
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Header, HTTPException

from app.core.config import DEFAULT_BASE_URL
from app.models.schemas import (
    AskRequest,
    AskResponse,
    Citation,
    IndexRequest,
    IndexResponse,
    JobStatus,
    SummarizeRequest,
    SummarizeResponse,
)
from app.services import jobs, vectorstore
from app.services.chunking import semantic_chunk
from app.services.embedding import embed_texts
from app.services.ingestion import ingest_video_url
from app.services.qa import generate_answer
from app.services.retrieval import hybrid_retrieve
from app.services.summarization import run_summarization_pipeline
from app.services.transcription import transcribe_long_audio

router = APIRouter()


@router.get("/health")
async def health():
    return {"status": "ok"}


# Flow 1: Quick Summary — stateless URL in, summary out.
@router.post("/summarize", response_model=SummarizeResponse)
async def summarize_video(
    request: SummarizeRequest,
    x_api_key: str = Header(..., description="Generic API Key (OpenAI, OpenRouter, Groq, etc.)"),
    x_base_url: str | None = Header(None, description="Optional custom base URL for the API provider"),
):
    base_url = x_base_url or DEFAULT_BASE_URL

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_dir_path = Path(temp_dir)

        try:
            wav_path = ingest_video_url(str(request.url), temp_dir_path)

            segments = transcribe_long_audio(
                wav_path,
                temp_dir_path,
                api_key=x_api_key,
                model_name=request.whisper_model,
                base_url=base_url,
            )

            result = run_summarization_pipeline(
                segments,
                api_key=x_api_key,
                model_name=request.llm_model,
                base_url=base_url,
            )

            return SummarizeResponse(
                url=request.url,
                whisper_model=request.whisper_model,
                llm_model=request.llm_model,
                chunk_count=result["chunk_count"],
                chapters=result["chapters"],
            )

        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Summarization failed: {str(e)}")


def _run_index_job(
    job_id: str,
    url: str,
    whisper_model: str,
    llm_model: str,
    embedding_model: str,
    api_key: str,
    base_url: str,
) -> None:
    """Background worker for Flow 2: ingest -> transcribe -> semantic chunk -> embed -> store."""
    temp_dir = Path(tempfile.mkdtemp())
    try:
        jobs.update_job(job_id, state="transcribing", progress=10)
        wav_path = ingest_video_url(url, temp_dir)
        segments = transcribe_long_audio(
            wav_path, temp_dir, api_key=api_key, model_name=whisper_model, base_url=base_url
        )

        jobs.update_job(job_id, state="chunking", progress=40)
        chunks = semantic_chunk(segments)

        jobs.update_job(job_id, state="embedding", progress=60)
        embeddings = embed_texts(
            [c["text"] for c in chunks], api_key=api_key, model_name=embedding_model, base_url=base_url
        )

        collection = vectorstore.get_or_create_collection(job_id)
        vectorstore.add_chunks(collection, chunks, embeddings)

        jobs.update_job(job_id, state="complete", progress=100)
    except Exception as e:
        jobs.update_job(job_id, state="error", error=str(e))
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


# Flow 2: Deep Dive — index a video for Q&A.
@router.post("/index", response_model=IndexResponse)
async def index_video(
    request: IndexRequest,
    background_tasks: BackgroundTasks,
    x_api_key: str = Header(..., description="Generic API Key (OpenAI, OpenRouter, Groq, etc.)"),
    x_base_url: str | None = Header(None, description="Optional custom base URL for the API provider"),
):
    base_url = x_base_url or DEFAULT_BASE_URL
    job_id = uuid.uuid4().hex

    jobs.create_job(
        job_id, url=str(request.url), embedding_model=request.embedding_model, llm_model=request.llm_model
    )

    background_tasks.add_task(
        _run_index_job,
        job_id,
        str(request.url),
        request.whisper_model,
        request.llm_model,
        request.embedding_model,
        x_api_key,
        base_url,
    )

    return IndexResponse(job_id=job_id, state="queued")


@router.get("/status/{job_id}", response_model=JobStatus)
async def get_status(job_id: str):
    job = jobs.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return JobStatus(**job)


@router.post("/ask/{job_id}", response_model=AskResponse)
async def ask_question(
    job_id: str,
    request: AskRequest,
    x_api_key: str = Header(..., description="Generic API Key (OpenAI, OpenRouter, Groq, etc.)"),
    x_base_url: str | None = Header(None, description="Optional custom base URL for the API provider"),
):
    base_url = x_base_url or DEFAULT_BASE_URL

    job = jobs.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if job["state"] != "complete":
        raise HTTPException(status_code=409, detail=f"Job is not ready (state: {job['state']})")

    try:
        collection = vectorstore.get_or_create_collection(job_id)
        query_embedding = embed_texts(
            [request.question], api_key=x_api_key, model_name=job["embedding_model"], base_url=base_url
        )[0]

        chunks = hybrid_retrieve(collection, request.question, query_embedding, top_k=request.k)

        answer = generate_answer(
            request.question, chunks, api_key=x_api_key, model_name=job["llm_model"], base_url=base_url
        )

        citations = [
            Citation(start_ts=c["start_ts"], end_ts=c["end_ts"], chunk_text=c["text"]) for c in chunks
        ]

        return AskResponse(answer=answer, citations=citations)

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Q&A failed: {str(e)}")
