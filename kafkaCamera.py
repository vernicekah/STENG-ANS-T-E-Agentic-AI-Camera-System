"""
kafkaCamera.py

Reusable helper for camera/VLM code.

Your friend can keep doing:

    import kafkaCamera as kafka
    kafka.send(msg)

New video support:
- Add "video_file": "path/to/clip.mp4" inside msg.
- Kafka sends metadata only.
- HTTP API uploads the actual MP4 to the dashboard.
- High/critical videos upload immediately.
- Low/medium/safe videos stay on the camera laptop until dashboard requests them.
- This module listens to camera-commands in the background so the dashboard can request/retrieve stored videos later.

Required:
    pip install confluent-kafka requests

Recommended for browser playback:
    winget install Gyan.FFmpeg
"""

import json
import re
import shutil
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from confluent_kafka import Producer, Consumer

try:
    import requests
except ImportError:
    requests = None

try:
    from kakfaConfig import (
        KAFKA_BOOTSTRAP_SERVERS,
        CAMERA_ID,
        BUILDING_NAME,
        CAMERA_LOCATION,
        DEFAULT_CAMERA_EVENT_TOPIC,
        TOPIC_CAMERA_COMMANDS,
        SNIPPET_DIR,
        DASHBOARD_HTTP_BASE_URL,
        IMMEDIATE_UPLOAD_SEVERITIES,
        ENABLE_VIDEO_REQUEST_LISTENER,
        FFMPEG_EXE,
    )
except ImportError:
    # Fallback values if config import fails.
    KAFKA_BOOTSTRAP_SERVERS = "127.0.0.1:9092"
    CAMERA_ID = "Camera01"
    BUILDING_NAME = "Jurong East ST"
    CAMERA_LOCATION = "PMO Office"
    DEFAULT_CAMERA_EVENT_TOPIC = "JurongEast-Camera01-PMOOffice-CameraEvent"
    TOPIC_CAMERA_COMMANDS = "camera-commands"
    SNIPPET_DIR = "snippets"
    DASHBOARD_HTTP_BASE_URL = "http://127.0.0.1:8000"
    IMMEDIATE_UPLOAD_SEVERITIES = {"high", "critical"}
    ENABLE_VIDEO_REQUEST_LISTENER = True
    FFMPEG_EXE = ""

DEFAULT_TOPIC = DEFAULT_CAMERA_EVENT_TOPIC
DEFAULT_KEY = CAMERA_ID

producer = Producer({
    "bootstrap.servers": KAFKA_BOOTSTRAP_SERVERS
})

_command_consumer = None
_command_thread = None
_listener_running = False
_index_lock = threading.Lock()


def now_iso():
    return datetime.now(timezone.utc).isoformat()


def safe_filename_part(value):
    value = str(value or "")
    value = value.replace(":", "-").replace("/", "-").replace("\\", "-")
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value)
    return value.strip("_") or "unknown"


def normalize_video_path(video_path):
    if not video_path:
        return ""

    path = str(video_path).replace("\\", "/").lstrip("/")
    safe_parts = []

    for part in path.split("/"):
        if part in ("", ".", ".."):
            continue
        safe_parts.append(part)

    return "/".join(safe_parts)


def build_video_path(camera_id, event, date_time, source_file=None):
    suffix = ".mp4"
    if source_file:
        suffix = Path(source_file).suffix or ".mp4"

    filename = (
        f"{safe_filename_part(camera_id)}-"
        f"{safe_filename_part(event)}-"
        f"{safe_filename_part(date_time)}"
        f"{suffix.lower()}"
    )

    return normalize_video_path(f"{camera_id}/{filename}")


def get_local_video_path(video_path):
    safe_video_path = normalize_video_path(video_path)
    if not safe_video_path:
        raise ValueError("Invalid video_path")

    path = Path(SNIPPET_DIR) / Path(*safe_video_path.split("/"))
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def index_file_path():
    folder = Path(SNIPPET_DIR) / CAMERA_ID
    folder.mkdir(parents=True, exist_ok=True)
    return folder / "video_index.json"


def load_video_index():
    path = index_file_path()
    if not path.exists():
        return {}

    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_video_index(index):
    path = index_file_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(index, indent=2), encoding="utf-8")


def remember_video(video_path, local_file):
    with _index_lock:
        index = load_video_index()
        index[normalize_video_path(video_path)] = str(Path(local_file).resolve())
        save_video_index(index)


def find_local_video(video_path):
    safe_video_path = normalize_video_path(video_path)

    direct_path = get_local_video_path(safe_video_path)
    if direct_path.exists():
        return direct_path

    with _index_lock:
        index = load_video_index()

    indexed = index.get(safe_video_path)
    if indexed and Path(indexed).exists():
        return Path(indexed)

    return None


def find_ffmpeg_exe():
    if FFMPEG_EXE:
        possible = Path(FFMPEG_EXE)
        if possible.exists():
            return str(possible)

    found = shutil.which("ffmpeg") or shutil.which("ffmpeg.exe")
    if found:
        return found

    candidates = [
        Path(r"C:\ffmpeg\bin\ffmpeg.exe"),
        Path(r"C:\Program Files\ffmpeg\bin\ffmpeg.exe"),
        Path(r"C:\Program Files (x86)\ffmpeg\bin\ffmpeg.exe"),
    ]

    winget_root = Path.home() / "AppData" / "Local" / "Microsoft" / "WinGet" / "Packages"
    if winget_root.exists():
        candidates.extend(winget_root.glob("**/ffmpeg.exe"))

    for candidate in candidates:
        if candidate.exists():
            return str(candidate)

    return None


def convert_to_browser_h264(source_file, output_file):
    """
    Convert any input video to browser-safe H.264 MP4.

    If FFmpeg is missing, it falls back to copying the original file.
    Browser playback is most reliable when ffprobe shows: Video: h264.
    """
    source_file = Path(source_file)
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    if not source_file.exists():
        raise FileNotFoundError(f"Video file does not exist: {source_file}")

    ffmpeg = find_ffmpeg_exe()

    if not ffmpeg:
        print("FFmpeg not found. Copying original video without H.264 conversion.")
        print("Install FFmpeg if browser shows 0:00 video.")
        if source_file.resolve() != output_file.resolve():
            shutil.copy2(source_file, output_file)
        return output_file

    temp_output = output_file.with_name(output_file.stem + "_h264_tmp.mp4")

    cmd = [
        ffmpeg,
        "-y",
        "-i", str(source_file),
        "-map", "0:v:0",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-profile:v", "baseline",
        "-level", "3.0",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-an",
        str(temp_output),
    ]

    print("Converting video to browser-safe H.264:")
    print(" ".join(f'"{x}"' if " " in str(x) else str(x) for x in cmd))

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)

    if result.returncode != 0:
        if temp_output.exists():
            temp_output.unlink(missing_ok=True)
        print("FFmpeg conversion failed. STDERR:")
        print(result.stderr)
        raise RuntimeError("FFmpeg conversion failed")

    if not temp_output.exists() or temp_output.stat().st_size == 0:
        raise RuntimeError("FFmpeg output missing/empty")

    if output_file.exists():
        output_file.unlink(missing_ok=True)

    temp_output.replace(output_file)
    return output_file


def prepare_video_file(source_file, video_path):
    """
    Copy/convert the friend's camera clip into this module's local snippet folder.

    The final file path is based on video_path so the dashboard can request it later.
    """
    final_local_path = get_local_video_path(video_path)
    converted_path = convert_to_browser_h264(source_file, final_local_path)
    remember_video(video_path, converted_path)
    return converted_path


def upload_video_to_dashboard(video_path, event_db_id="", upload_url=None):
    """
    Upload one video file to the dashboard HTTP API.

    Kafka does NOT carry the video bytes. Kafka only carries metadata/commands.
    """
    if requests is None:
        raise ImportError("requests is not installed. Run: pip install requests")

    safe_video_path = normalize_video_path(video_path)
    local_file = find_local_video(safe_video_path)

    if not local_file:
        print(f"Cannot upload. Local video not found for video_path={safe_video_path}")
        return False

    upload_url = upload_url or f"{DASHBOARD_HTTP_BASE_URL.rstrip('/')}/api/upload-snippet"

    print(f"Uploading video to dashboard over HTTP: {upload_url}")
    print(f"Local file: {local_file}")
    print(f"Dashboard video_path: {safe_video_path}")

    try:
        with local_file.open("rb") as f:
            response = requests.post(
                upload_url,
                data={
                    "camera_id": CAMERA_ID,
                    "video_path": safe_video_path,
                    "event_db_id": str(event_db_id or ""),
                },
                files={
                    "file": (Path(safe_video_path).name, f, "video/mp4"),
                },
                timeout=60,
            )

        if response.ok:
            print("Video upload success:", response.text)
            return True

        print("Video upload failed:", response.status_code, response.text)
        return False

    except Exception as e:
        print("Video upload error:", e)
        return False


def should_upload_immediately(severity):
    return str(severity or "").strip().lower() in {
        str(s).lower() for s in IMMEDIATE_UPLOAD_SEVERITIES
    }


def send(message, topic=None, key=None):
    """
    Send camera event metadata to Kafka.

    Optional video support:
        message["video_file"] = "path/to/local/video.mp4"

    Behavior:
    - high/critical: upload video to dashboard immediately over HTTP
    - low/medium/safe/normal: do NOT upload immediately
    - dashboard can later request the video; this module's background listener uploads it then
    """
    if not isinstance(message, dict):
        raise TypeError("message must be a Python dictionary")

    payload = dict(message)

    camera_id = str(payload.get("camera_id") or CAMERA_ID)
    event = str(payload.get("event") or payload.get("event_type") or "normal_activity")
    severity = str(payload.get("severity") or "safe").lower()
    date_time = str(payload.get("date_time") or now_iso())

    payload.setdefault("building_name", BUILDING_NAME)
    payload.setdefault("camera_id", camera_id)
    payload.setdefault("location", CAMERA_LOCATION)
    payload.setdefault("date_time", date_time)
    payload.setdefault("event", event)
    payload.setdefault("severity", severity)

    video_file = payload.pop("video_file", None)
    video_uploaded = False

    if video_file:
        video_path = normalize_video_path(
            payload.get("video_path") or build_video_path(camera_id, event, date_time, video_file)
        )

        payload["video_path"] = video_path
        payload["video_status"] = "stored_on_camera"
        payload["http_uploaded_to_dashboard"] = False

        try:
            prepare_video_file(video_file, video_path)

            if should_upload_immediately(severity):
                video_uploaded = upload_video_to_dashboard(video_path)
                payload["http_uploaded_to_dashboard"] = video_uploaded
                payload["video_status"] = "uploaded_to_dashboard" if video_uploaded else "auto_upload_failed"
            else:
                print("Non high/critical event. Video stored locally until dashboard requests it.")

        except Exception as e:
            print("Video preparation/upload failed:", e)
            payload["video_status"] = "video_prepare_failed"
            payload["video_error"] = str(e)

    final_topic = topic or payload.get("topic") or DEFAULT_TOPIC
    final_key = key or payload.get("camera_id") or DEFAULT_KEY

    # Do not store topic inside payload sent to dashboard/DB.
    payload.pop("topic", None)

    producer.produce(
        topic=final_topic,
        key=str(final_key).encode("utf-8"),
        value=json.dumps(payload).encode("utf-8"),
    )

    producer.flush()

    print(f"Sent Kafka metadata to topic={final_topic}, key={final_key}")
    return payload


# Alias because you typed kafka.seng(msg)
def seng(message, topic=None, key=None):
    return send(message, topic=topic, key=key)


def _handle_command(command):
    if not isinstance(command, dict):
        return

    target_camera = str(command.get("camera_id") or "")
    if target_camera and target_camera != CAMERA_ID:
        return

    action = command.get("command")

    if action != "request_video_snippet":
        return

    video_path = normalize_video_path(command.get("video_path", ""))
    event_db_id = command.get("event_db_id", "")
    upload_url = command.get("upload_url")

    print("\n========== VIDEO REQUEST RECEIVED ==========")
    print(json.dumps(command, indent=2))
    print("===========================================\n")

    if not video_path:
        print("Request missing video_path.")
        return

    local_file = find_local_video(video_path)
    if not local_file:
        print(f"Requested video not found locally: {video_path}")
        print(f"Expected location: {get_local_video_path(video_path)}")
        return

    upload_video_to_dashboard(video_path, event_db_id=event_db_id, upload_url=upload_url)


def start_video_request_listener():
    """
    Start background Kafka consumer for dashboard video retrieval requests.

    This is needed so the dashboard can request low/medium/safe videos later.
    """
    global _command_consumer, _command_thread, _listener_running

    if _listener_running:
        return

    _command_consumer = Consumer({
        "bootstrap.servers": KAFKA_BOOTSTRAP_SERVERS,
        "group.id": f"{CAMERA_ID}-video-request-listener-v1",
        "auto.offset.reset": "latest",
    })

    _command_consumer.subscribe([TOPIC_CAMERA_COMMANDS])
    _listener_running = True

    def loop():
        print(f"Video request listener started on topic={TOPIC_CAMERA_COMMANDS} for camera_id={CAMERA_ID}")

        while _listener_running:
            try:
                msg = _command_consumer.poll(1.0)

                if msg is None:
                    continue

                if msg.error():
                    print("Video request listener error:", msg.error())
                    continue

                command = json.loads(msg.value().decode("utf-8"))
                _handle_command(command)

            except Exception as e:
                print("Video request listener exception:", e)
                time.sleep(1)

    _command_thread = threading.Thread(target=loop, daemon=True)
    _command_thread.start()


def stop_video_request_listener():
    global _listener_running

    _listener_running = False

    if _command_consumer is not None:
        _command_consumer.close()


if ENABLE_VIDEO_REQUEST_LISTENER:
    start_video_request_listener()
