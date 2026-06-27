from pathlib import Path
from openai import OpenAI
from typing import Any, Dict, List

from app.services.ingestion import split_wav_into_windows

# OpenAI's Whisper API rejects uploads over 25MB; stay safely under that.
WHISPER_MAX_BYTES = 24 * 1024 * 1024

def transcribe_audio(
        audio_path: Path,
        api_key:str,
        model_name: str = "whisper-1",
        base_url:str | None = None
) -> List[Dict[str,Any]]:
    
    """Calls an OpenAI or compatible API to transcribe audio, groups speech by natural pauses
       Returns a list of segment dictionaries, each containing 'text' (str), 'start' (float) and 'end' (float).
    """

    client = OpenAI(
        api_key=api_key,
        base_url=base_url
    )

    with open(audio_path, "rb") as audio_file:
        response = client.audio.transcriptions.create(
            model=model_name,
            file=audio_file,
            response_format="verbose_json"
        )
    """
    Extract the segments list. We use getattr/isinstance checks to handle 
    differences between raw dicts and Pydantic objects from various providers.
    """
    segments_data = []
    segments = getattr(response, "segments", []) if not isinstance(response, dict) else response.get("segments", [])
    
    for s in segments:
        if isinstance(s, dict):
            segments_data.append({"text": s["text"], "start": s["start"], "end": s["end"]})
        else:
            segments_data.append({"text": s.text, "start": s.start, "end": s.end})

    return segments_data


def transcribe_long_audio(
    audio_path: Path,
    temp_dir: Path,
    api_key: str,
    model_name: str = "whisper-1",
    base_url: str | None = None,
    window_seconds: float = 600,
    overlap_seconds: float = 10,
) -> List[Dict[str, Any]]:
    """
    Transcribes an audio file of any length. If the file fits under the
    API's size limit, transcribes it directly. Otherwise splits it into
    overlapping windows, transcribes each window independently, offsets
    each window's timestamps onto the original file's timeline, and drops
    the duplicated overlap text so the merged result reads as one
    continuous transcript with no seams.
    """
    if audio_path.stat().st_size <= WHISPER_MAX_BYTES:
        return transcribe_audio(audio_path, api_key=api_key, model_name=model_name, base_url=base_url)

    windows = split_wav_into_windows(audio_path, temp_dir, window_seconds, overlap_seconds)

    merged_segments: List[Dict[str, Any]] = []
    for window_index, (window_path, start_offset) in enumerate(windows):
        window_segments = transcribe_audio(
            window_path, api_key=api_key, model_name=model_name, base_url=base_url
        )

        for seg in window_segments:
            # Every window after the first re-transcribes the overlap region
            # already covered by the previous window (which had better
            # preceding context for it) -- drop that duplicate.
            if window_index > 0 and seg["start"] < overlap_seconds:
                continue
            merged_segments.append({
                "text": seg["text"],
                "start": seg["start"] + start_offset,
                "end": seg["end"] + start_offset,
            })

        window_path.unlink()

    return merged_segments