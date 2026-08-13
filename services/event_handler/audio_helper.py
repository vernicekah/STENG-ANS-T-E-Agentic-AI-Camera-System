import subprocess
import tempfile

YAMNET_SAMPLE_RATE = 16000


def clip_has_audio(clip_bytes):
    """True if the mp4 clip has at least one audio stream. ffprobe (not
    cv2, which is video-only) is the only thing here that can see audio.
    """
    with tempfile.NamedTemporaryFile(suffix=".mp4") as tmp:
        tmp.write(clip_bytes)
        tmp.flush()
        try:
            result = subprocess.run(
                [
                    "ffprobe", "-v", "error",
                    "-select_streams", "a",
                    "-show_entries", "stream=index",
                    "-of", "csv=p=0",
                    tmp.name,
                ],
                capture_output=True,
                timeout=10,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            print(f"[event_handler] ffprobe failed, assuming no audio: {exc}")
            return False
    return result.returncode == 0 and bool(result.stdout.strip())


def extract_clip_audio_f32(clip_bytes, sample_rate=YAMNET_SAMPLE_RATE):
    """Decode the clip's audio track into mono float32 PCM at `sample_rate`
    (raw samples, no WAV header) -- the format YAMNet's tf-hub model expects,
    matching what sounddevice hands the live mic path in live_audio.py.

    Returns None if extraction fails (e.g. the "audio stream" ffprobe found
    turns out to be empty/unreadable).
    """
    with tempfile.NamedTemporaryFile(suffix=".mp4") as tmp:
        tmp.write(clip_bytes)
        tmp.flush()
        try:
            result = subprocess.run(
                [
                    "ffmpeg", "-v", "error", "-y",
                    "-i", tmp.name,
                    "-vn", "-ac", "1", "-ar", str(sample_rate),
                    "-f", "f32le", "-",
                ],
                capture_output=True,
                timeout=30,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            print(f"[event_handler] ffmpeg audio extraction failed: {exc}")
            return None

    if result.returncode != 0 or not result.stdout:
        if result.returncode != 0:
            print(f"[event_handler] ffmpeg audio extraction failed: {result.stderr.decode(errors='replace')}")
        return None

    return result.stdout
