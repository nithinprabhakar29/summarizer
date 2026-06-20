from fastapi import APIRouter, Header, HTTPException
import tempfile
from pathlib import Path

from app.models.schemas import SummarizeRequest, SummarizeResponse
from app.services.ingestion import ingest_video_url
from app.services.transcription import transcribe_audio
from app.services.summarization import run_summarization_pipeline
from app.core.config import DEFAULT_BASE_URL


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
            # Stage 1: download + convert to 16kHz mono WAV
            wav_path = ingest_video_url(str(request.url), temp_dir_path)

            # Stage 2: transcribe to timestamped segments
            segments = transcribe_audio(
                wav_path,
                api_key=x_api_key,
                model_name=request.whisper_model,
                base_url=base_url,
            )

            # Stage 3: chunk -> map-reduce -> chapters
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
