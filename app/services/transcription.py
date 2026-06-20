from pathlib import Path
from openai import OpenAI
from typing import Any, Dict, List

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