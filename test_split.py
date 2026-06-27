import sys
from pathlib import Path
import tempfile

sys.path.insert(0, ".")
from app.services.ingestion import split_wav_into_windows, get_audio_duration_seconds

wav_path = Path("test_long.wav")
duration = get_audio_duration_seconds(wav_path)
print(f"Audio duration: {duration:.1f}s ({duration/60:.1f} min)")
print(f"File size: {wav_path.stat().st_size / (1024*1024):.1f} MB")

with tempfile.TemporaryDirectory() as tmp:
    windows = split_wav_into_windows(wav_path, Path(tmp), window_seconds=600, overlap_seconds=10)
    print(f"\nSplit into {len(windows)} windows:")
    for path, offset in windows:
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"  offset={offset:6.1f}s  size={size_mb:.1f}MB  under_limit={size_mb < 24}")
