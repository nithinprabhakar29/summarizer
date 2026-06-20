import yt_dlp
from pathlib import Path
import subprocess

def download_audio_from_url(url: str, output_dir: Path) -> Path:
    """
    Downloads the best available audio stream from a 
    video URL
    Returns the absolute path to the newly downloaded raw audio file.
    """
    outtmpl = str(output_dir / '%(id)s.%(ext)s')

    ydl_opts = {
        'format': 'bestaudio/best',
        'outtmpl': outtmpl,
        'quiet': True,
        'noplaylist': True,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info_dict = ydl.extract_info(url, download=True)
        downloaded_file_path = ydl.prepare_filename(info_dict)

    return Path(downloaded_file_path)


def convert_to_wav(input_file: Path, output_dir: Path) -> Path:
    """Converts audio or video file into wav format using the original file's stem
        Returns absolute path to the newly created standardized WAV file.
    """
    output_path = output_dir / f"{input_file.stem}_16kHz.wav"

    command = [
        'ffmpeg',               
        '-y',                   # Overwrite output files without prompting        
        '-i', str(input_file),  # Input file path
        '-vn',                  # Strip video stream entirely
        '-ar', '16000',         # Set sample rate to 16kHz (ideal for whisper)
        '-ac', '1',             # Downmix to 1 channel (mono)
        str(output_path)
    ]

    subprocess.run(
        command,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )
    """
    Execute the ffmpeg command. Check= True ensure an exception is raised if it fails.
    stdout and stderr are routed to DEVNULL to keep your server logs clean.
    """

    return output_path

def ingest_video_url(url: str, temp_dir:Path) -> Path:
    """
    Downloads raw audio and converts into WAV
    Deletes intermediate file and returns final WAV
    """
    raw_path = download_audio_from_url(url, temp_dir)

    wav_path = convert_to_wav(raw_path, temp_dir)

    if raw_path.exists():
        raw_path.unlink()  # Delete the intermediate raw audio file

    return wav_path
