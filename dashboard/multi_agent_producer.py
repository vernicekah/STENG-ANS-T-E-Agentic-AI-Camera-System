import json
import random
import re
import time
import shutil
import subprocess
import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

from confluent_kafka import Producer, Consumer

try:
    import cv2
except ImportError:
    cv2 = None

try:
    import requests
except ImportError:
    requests = None

from config import (
    KAFKA_BOOTSTRAP_SERVERS,
    CAMERA_ID,
    BUILDING_NAME,
    CAMERA_LOCATION,
    DEFAULT_CAMERA_EVENT_TOPIC,
    DEFAULT_SYSTEM_HEALTH_TOPIC,
    TOPIC_CAMERA_COMMANDS,
    SNIPPET_DIR,
)

try:
    from config import DASHBOARD_HTTP_BASE_URL
except ImportError:
    DASHBOARD_HTTP_BASE_URL = "http://127.0.0.1:8000"

producer = Producer({"bootstrap.servers": KAFKA_BOOTSTRAP_SERVERS})

command_consumer = Consumer({
    "bootstrap.servers": KAFKA_BOOTSTRAP_SERVERS,
    "group.id": f"{CAMERA_ID}-command-consumer",
    "auto.offset.reset": "latest",
})

command_consumer.subscribe([TOPIC_CAMERA_COMMANDS])

active_event_topics = [DEFAULT_CAMERA_EVENT_TOPIC]
custom_detection_rules = []

IMMEDIATE_DASHBOARD_SEVERITIES = {"high", "critical"}

# Webcam recording settings. On Windows, OpenCV sometimes fails with the default
# backend, so the recorder tries several indexes/backends automatically.
try:
    from config import PRE_EVENT_SECONDS
except ImportError:
    PRE_EVENT_SECONDS = 2

try:
    from config import POST_EVENT_SECONDS
except ImportError:
    POST_EVENT_SECONDS = 3

SNIPPET_SECONDS = PRE_EVENT_SECONDS + POST_EVENT_SECONDS

try:
    from config import WEBCAM_INDEXES
except ImportError:
    WEBCAM_INDEXES = [0, 1, 2]

EVENT_TYPES = [
    "normal_activity",
    "person_detected",
    "fire",
    "smoke",
    "intrusion",
    "crowding",
    "fight",
    "abandoned_object",
]


def now_iso():
    return datetime.now(timezone.utc).isoformat()


def safe_filename_part(value):
    value = str(value)
    value = value.replace(":", "-").replace("/", "-").replace("\\", "-")
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value)
    return value.strip("_")


def build_clip_filename(camera_id, event_type, date_time):
    return f"{safe_filename_part(camera_id)}-{safe_filename_part(event_type)}-{safe_filename_part(date_time)}.mp4"


def build_video_path(camera_id, event_type, date_time):
    return f"{camera_id}/{build_clip_filename(camera_id, event_type, date_time)}"


def ensure_camera_snippet_folder():
    folder = Path(SNIPPET_DIR) / CAMERA_ID
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def get_video_absolute_path(video_path):
    safe_path = str(video_path or "").replace("\\", "/").lstrip("/")
    safe_parts = []

    for part in safe_path.split("/"):
        if part in ("", ".", ".."):
            continue
        safe_parts.append(part)

    if not safe_parts:
        raise ValueError("Invalid video_path")

    full_path = Path(SNIPPET_DIR) / Path(*safe_parts)
    full_path.parent.mkdir(parents=True, exist_ok=True)
    return full_path



def find_ffmpeg_exe():
    """Find ffmpeg reliably, even when Python/IDE PATH is different from cmd."""
    try:
        from config import FFMPEG_EXE
        if FFMPEG_EXE and Path(FFMPEG_EXE).exists():
            return str(FFMPEG_EXE)
    except Exception:
        pass

    found = shutil.which("ffmpeg") or shutil.which("ffmpeg.exe")
    if found:
        return found

    # Common Windows locations. Add more here if your ffmpeg is elsewhere.
    candidates = [
        Path(r"C:\ffmpeg\bin\ffmpeg.exe"),
        Path(r"C:\Program Files\ffmpeg\bin\ffmpeg.exe"),
        Path(r"C:\Program Files (x86)\ffmpeg\bin\ffmpeg.exe"),
    ]

    # Winget package folders are often under LocalAppData and include versioned names.
    local_app_data = Path.home() / "AppData" / "Local"
    winget_root = local_app_data / "Microsoft" / "WinGet" / "Packages"
    if winget_root.exists():
        candidates.extend(winget_root.glob("**/ffmpeg.exe"))

    for candidate in candidates:
        if candidate.exists():
            return str(candidate)

    return None


def convert_to_browser_mp4(input_path):
    """
    Strictly convert OpenCV MP4 into browser-safe H.264 MP4.

    Chrome/Edge often cannot play OpenCV's mp4v output properly and shows 0:00.
    This replaces the original file only after FFmpeg successfully creates H.264.
    """
    input_path = Path(input_path)

    if not input_path.exists():
        print(f"FFmpeg conversion skipped. File does not exist: {input_path}")
        return False

    ffmpeg_exe = find_ffmpeg_exe()
    if not ffmpeg_exe:
        print("FFmpeg not found by Python.")
        print("Fix: add this to config.py with your actual ffmpeg.exe path:")
        print(r'FFMPEG_EXE = "C:\\path\\to\\ffmpeg.exe"')
        return False

    temp_path = input_path.with_name(input_path.stem + "_h264_tmp.mp4")

    cmd = [
        ffmpeg_exe,
        "-y",
        "-i", str(input_path),
        "-map", "0:v:0",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-profile:v", "baseline",
        "-level", "3.0",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-an",
        str(temp_path),
    ]

    print("Running FFmpeg conversion:")
    print(" ".join(f'"{x}"' if " " in str(x) else str(x) for x in cmd))

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except Exception as e:
        print("FFmpeg conversion could not start:", e)
        return False

    if result.returncode != 0:
        print("FFmpeg conversion failed:")
        print(result.stderr)
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
        return False

    if not temp_path.exists() or temp_path.stat().st_size == 0:
        print("FFmpeg conversion failed: output file is missing or empty.")
        return False

    temp_path.replace(input_path)
    print(f"Converted to browser-safe H.264 MP4: {input_path}")
    return True

def open_working_webcam():
    """
    Try multiple camera indexes and OpenCV backends.

    This fixes the common Windows issue where cv2.VideoCapture(0) does not open
    unless CAP_DSHOW or CAP_MSMF is used. The producer must be run on the laptop
    host OS that has access to the webcam, not inside Docker/WSL without camera passthrough.
    """
    if cv2 is None:
        return None, None, None

    backend_candidates = []

    # Prefer Windows-specific backends first when available.
    if hasattr(cv2, "CAP_DSHOW"):
        backend_candidates.append(("CAP_DSHOW", cv2.CAP_DSHOW))
    if hasattr(cv2, "CAP_MSMF"):
        backend_candidates.append(("CAP_MSMF", cv2.CAP_MSMF))

    # Generic fallback.
    backend_candidates.append(("DEFAULT", None))

    for index in WEBCAM_INDEXES:
        for backend_name, backend in backend_candidates:
            print(f"Trying webcam index={index}, backend={backend_name}...")

            if backend is None:
                cap = cv2.VideoCapture(index)
            else:
                cap = cv2.VideoCapture(index, backend)

            if not cap.isOpened():
                cap.release()
                continue

            # Warm up and verify that frames can actually be read.
            ok = False
            for _ in range(10):
                ok, frame = cap.read()
                if ok and frame is not None:
                    break
                time.sleep(0.05)

            if ok:
                print(f"Opened webcam successfully: index={index}, backend={backend_name}")
                return cap, index, backend_name

            cap.release()

    return None, None, None


class WebcamSnippetRecorder:
    """
    Keeps a continuous rolling webcam buffer.

    When an event happens, it saves:
      - the last PRE_EVENT_SECONDS already captured before the event
      - plus POST_EVENT_SECONDS captured after the event

    This creates a 5-second event snippet: 2 seconds before + 3 seconds after.
    """

    def __init__(self, pre_seconds=PRE_EVENT_SECONDS, post_seconds=POST_EVENT_SECONDS):
        self.pre_seconds = pre_seconds
        self.post_seconds = post_seconds
        self.cap = None
        self.used_index = None
        self.used_backend = None
        self.fps = 20.0
        self.width = 640
        self.height = 480
        self.buffer = deque()
        self.lock = threading.Lock()
        self.running = False
        self.thread = None

    def start(self):
        if cv2 is None:
            print("OpenCV is not installed. Run: pip install opencv-python")
            return False

        self.cap, self.used_index, self.used_backend = open_working_webcam()

        if self.cap is None:
            print("Could not open laptop camera/webcam using any tested index/backend.")
            print("Fix checks:")
            print("  1) Run this producer on Windows host, not inside Docker/WSL unless webcam passthrough is configured.")
            print("  2) Close Camera app/Teams/Zoom/Browser tabs that may be using the webcam.")
            print("  3) Windows Settings > Privacy & security > Camera > allow desktop apps.")
            print("  4) If needed, set WEBCAM_INDEXES = [1, 0, 2, 3] in config.py.")
            return False

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 20)

        # Webcams often report fake FPS values to OpenCV.
        # Keep this fixed so the browser duration is correct.
        self.fps = 20.0
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480

        self.running = True
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()

        print(
            f"Webcam rolling buffer started: index={self.used_index}, backend={self.used_backend}, "
            f"fps={self.fps}, size={self.width}x{self.height}, "
            f"pre={self.pre_seconds}s, post={self.post_seconds}s"
        )
        return True

    def _capture_loop(self):
        max_age = self.pre_seconds + 0.5

        while self.running:
            ok, frame = self.cap.read() if self.cap is not None else (False, None)
            now = time.time()

            if ok and frame is not None:
                with self.lock:
                    self.buffer.append((now, frame.copy()))

                    # Keep only the last ~2 seconds of pre-event video.
                    cutoff = now - max_age
                    while self.buffer and self.buffer[0][0] < cutoff:
                        self.buffer.popleft()
            else:
                time.sleep(0.03)

    def _make_writer(self, output_path):
        for codec in ["mp4v", "avc1", "H264"]:
            fourcc = cv2.VideoWriter_fourcc(*codec)
            candidate = cv2.VideoWriter(str(output_path), fourcc, self.fps, (self.width, self.height))
            if candidate.isOpened():
                return candidate, codec
            candidate.release()

        return None, None

    def record_event_snippet(self, video_path):
        output_path = get_video_absolute_path(video_path)

        if cv2 is None:
            print("OpenCV is not installed. Run: pip install opencv-python")
            return False

        if not self.running or self.cap is None:
            print("Webcam recorder is not running, trying to start it now...")
            if not self.start():
                return False

        event_time = time.time()

        with self.lock:
            pre_frames = [
                frame.copy()
                for ts, frame in self.buffer
                if ts >= event_time - self.pre_seconds
            ]

        print(
            f"Event triggered. Saving {self.pre_seconds}s before + {self.post_seconds}s after "
            f"to {output_path}"
        )

        # Do not read self.cap here, because the background capture thread is
        # already reading from it. Reading from one webcam in two places can
        # cause black/corrupted clips. Instead, wait 3 seconds and then copy
        # the post-event frames from the rolling buffer.
        end_time = event_time + self.post_seconds
        while time.time() < end_time:
            time.sleep(0.03)

        with self.lock:
            post_frames = [
                frame.copy()
                for ts, frame in self.buffer
                if event_time <= ts <= end_time
            ]

        all_frames = pre_frames + post_frames

        if not all_frames:
            print("No frames captured. Snippet not saved.")
            return False

        raw_output_path = output_path.with_name(output_path.stem + "_opencv_raw.mp4")

        writer, chosen_codec = self._make_writer(raw_output_path)
        if writer is None:
            print(f"Could not create temporary MP4 video writer for {raw_output_path}")
            return False

        for frame in all_frames:
            if frame.shape[1] != self.width or frame.shape[0] != self.height:
                frame = cv2.resize(frame, (self.width, self.height))
            writer.write(frame)

        writer.release()

        # Convert the raw OpenCV MP4 into the final browser-safe H.264 MP4 path.
        # The dashboard should only receive the final H.264 file.
        if output_path.exists():
            output_path.unlink(missing_ok=True)

        raw_output_path.replace(output_path)
        conversion_ok = convert_to_browser_mp4(output_path)

        if not conversion_ok:
            print("Snippet was recorded, but H.264 conversion failed. Not treating this as browser-ready.")
            return False

        print(
            f"Saved browser-safe 5s snippet: {output_path} "
            f"({len(pre_frames)} pre-event frames + {len(post_frames)} post-event frames, raw codec={chosen_codec})"
        )
        return True

    def stop(self):
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=2)
        if self.cap is not None:
            self.cap.release()


webcam_recorder = WebcamSnippetRecorder()


def record_laptop_camera_snippet(video_path, seconds=SNIPPET_SECONDS):
    # Kept as a compatibility wrapper for the rest of the code.
    # It now records an event-based 5s clip: 2s before + 3s after.
    return webcam_recorder.record_event_snippet(video_path)


def publish(topic, key, payload):
    producer.produce(
        topic=topic,
        key=key.encode("utf-8"),
        value=json.dumps(payload).encode("utf-8"),
    )
    producer.poll(0)



def upload_snippet_to_dashboard(video_path, event_db_id="", upload_url=None):
    """
    Upload an already-recorded MP4 snippet to the dashboard using HTTP.

    Kafka is not used for video bytes. Kafka only sends event metadata and retrieval commands.
    """
    if requests is None:
        print("requests is not installed. Run: pip install requests")
        return False

    upload_url = upload_url or f"{DASHBOARD_HTTP_BASE_URL.rstrip('/')}/api/upload-snippet"
    local_path = get_video_absolute_path(video_path)

    if not local_path.exists():
        print(f"Cannot upload snippet because file does not exist: {local_path}")
        return False

    print(f"Uploading snippet to dashboard HTTP API: {upload_url}")

    try:
        with local_path.open("rb") as f:
            response = requests.post(
                upload_url,
                data={
                    "camera_id": CAMERA_ID,
                    "video_path": video_path,
                    "event_db_id": str(event_db_id or ""),
                },
                files={
                    "file": (local_path.name, f, "video/mp4"),
                },
                timeout=20,
            )

        if response.ok:
            print("Snippet upload success:", response.text)
            return True

        print("Snippet upload failed:", response.status_code, response.text)
        return False

    except Exception as e:
        print("Snippet upload error:", e)
        return False

def generate_hot_words(event):
    hot_word_bank = {
        "normal_activity": [
            "normal activity routine safe",
            "ordinary movement calm environment",
            "routine office movement no threat",
        ],
        "person_detected": [
            "person human movement detected",
            "human presence walking standing",
            "person visible motion detected",
        ],
        "fire": [
            "fire smoke flame burning emergency",
            "flames heat smoke danger",
            "burning fire alarm emergency",
        ],
        "smoke": [
            "smoke haze burning possible fire",
            "smoke visible haze warning",
            "possible fire smoke detected",
        ],
        "intrusion": [
            "intrusion trespass unauthorized entry",
            "unauthorized person restricted area",
            "break in suspicious entry",
        ],
        "crowding": [
            "crowd gathering congestion many people",
            "dense people crowd formation",
            "large group congestion gathering",
        ],
        "fight": [
            "fight punch aggression shouting violence",
            "physical altercation aggressive movement",
            "violence punching conflict",
        ],
        "abandoned_object": [
            "abandoned bag unattended object suspicious item",
            "left object suspicious package",
            "unattended item possible threat",
        ],
    }

    if event in hot_word_bank:
        return random.choice(hot_word_bank[event])

    return f"{event} detected suspicious activity"


def handle_command(command):
    global active_event_topics
    global custom_detection_rules

    print("\n========== COMMAND RECEIVED ==========")
    print(json.dumps(command, indent=2))
    print("======================================\n")

    if command.get("camera_id") != CAMERA_ID:
        print("Command ignored. Camera ID mismatch.")
        return

    action = command.get("command")

    if action == "add_detection_rule":
        rule = {
            "detect": command["detect"],
            "severity": command["severity"],
        }

        custom_detection_rules.append(rule)

        if rule["detect"] not in EVENT_TYPES:
            EVENT_TYPES.append(rule["detect"])

        print("New detection rule added:")
        print(json.dumps(rule, indent=2))

    elif action == "add_topic":
        topic = command["topic_name"]

        if topic not in active_event_topics:
            active_event_topics.append(topic)

        print(f"Added active topic: {topic}")

    elif action == "delete_topic":
        topic = command["topic_name"]
        active_event_topics = [t for t in active_event_topics if t != topic]
        print(f"Removed active topic: {topic}")

    elif action == "rename_topic":
        old_topic = command["old_topic_name"]
        new_topic = command["new_topic_name"]

        active_event_topics = [
            new_topic if t == old_topic else t
            for t in active_event_topics
        ]

        if new_topic not in active_event_topics:
            active_event_topics.append(new_topic)

        print(f"Renamed active topic: {old_topic} -> {new_topic}")

    elif action == "request_video_snippet":
        video_path = command.get("video_path", "")
        event_id = command.get("event_db_id", "")
        event_name = command.get("event", "-")
        severity = command.get("severity", "-")
        upload_url = command.get("upload_url")

        print(f"HTTP snippet upload requested for DB event {event_id}: {event_name} severity={severity}")
        existing_path = get_video_absolute_path(video_path)

        if existing_path.exists():
            print(f"Snippet already recorded locally: {existing_path}")
        else:
            print("Expected snippet was missing locally. Recording a replacement clip now...")
            record_laptop_camera_snippet(video_path)

        upload_snippet_to_dashboard(video_path, event_db_id=event_id, upload_url=upload_url)

    else:
        print("Unknown command:", action)

    print("Current active topics:")
    print(json.dumps(active_event_topics, indent=2))


def check_for_commands():
    while True:
        msg = command_consumer.poll(0.05)

        if msg is None:
            break

        if msg.error():
            print("Command consumer error:", msg.error())
            break

        command = json.loads(msg.value().decode("utf-8"))
        handle_command(command)


def severity_from_event(event):
    for rule in custom_detection_rules:
        if event == rule["detect"]:
            return rule["severity"]

    if event in ["fire", "smoke", "fight"]:
        return random.choice(["high", "critical"])

    if event in ["intrusion", "abandoned_object"]:
        return random.choice(["medium", "high"])

    if event in ["crowding", "person_detected"]:
        return random.choice(["low", "medium"])

    return "safe"


def make_camera_event():
    event = random.choice(EVENT_TYPES)
    date_time = now_iso()
    severity = severity_from_event(event)

    video_path = build_video_path(CAMERA_ID, event, date_time)

    # Always record every event locally on the camera/laptop.
    # Only high/critical events are marked as immediately available to the dashboard.
    # Low/medium/safe events stay stored locally and are only revealed after the dashboard requests them.
    local_snippet_recorded = record_laptop_camera_snippet(video_path)
    send_video_immediately = severity in IMMEDIATE_DASHBOARD_SEVERITIES

    return {
        "building_name": BUILDING_NAME,
        "camera_id": CAMERA_ID,
        "location": CAMERA_LOCATION,
        "date_time": date_time,
        "confidence_level": round(random.uniform(0.50, 0.99), 2),
        "caption": f"{event} detected by {CAMERA_ID} at {CAMERA_LOCATION}.",
        "event": event,
        "hot_words": generate_hot_words(event),
        "video_path": video_path,
        "video_status": "available_immediately" if send_video_immediately and local_snippet_recorded else "stored_on_camera",
        "local_snippet_recorded": local_snippet_recorded,
        "send_video_immediately": send_video_immediately,
        "severity": severity,
        "light_level": round(random.uniform(0.10, 1.00), 2),
        "fps": random.randint(15, 30),
    }


def make_system_health():
    cpu_usage = round(random.uniform(0.10, 0.95), 2)
    ram_usage = round(random.uniform(0.20, 0.90), 2)
    temperature = random.randint(45, 85)

    camera_status = "warning" if (
        cpu_usage >= 0.90 or ram_usage >= 0.85 or temperature >= 80
    ) else "ok"

    return {
        "building_name": BUILDING_NAME,
        "camera_id": CAMERA_ID,
        "location": CAMERA_LOCATION,
        "date_time": now_iso(),
        "camera_status": camera_status,
        "cpu_usage": cpu_usage,
        "temperature": temperature,
        "ram_usage": ram_usage,
    }


print("Camera producer running.")
print("Initial active topics:")
print(json.dumps(active_event_topics, indent=2))

# Start the rolling webcam buffer before any event is generated.
# Leave the producer running for at least 2 seconds before the first event if you want a full pre-event buffer.
webcam_recorder.start()
time.sleep(PRE_EVENT_SECONDS)

try:
    while True:
        check_for_commands()

        camera_event = make_camera_event()

        if camera_event.get("send_video_immediately"):
            print("High/critical event detected. Uploading MP4 snippet to dashboard over HTTP before publishing metadata...")
            uploaded = upload_snippet_to_dashboard(camera_event.get("video_path", ""))
            camera_event["http_uploaded_to_dashboard"] = uploaded
            camera_event["video_status"] = "uploaded_to_dashboard" if uploaded else "auto_upload_failed"
        else:
            print("Low/medium/safe event. MP4 stays local until dashboard requests HTTP retrieval.")
            camera_event["http_uploaded_to_dashboard"] = False

        print("\nGenerated Event:")
        print(json.dumps(camera_event, indent=2))

        for topic in active_event_topics:
            print(f"Publishing to topic: {topic}")
            publish(topic, CAMERA_ID, camera_event)

        system_health = make_system_health()

        print("\nGenerated System Health:")
        print(json.dumps(system_health, indent=2))
        print(f"Publishing to topic: {DEFAULT_SYSTEM_HEALTH_TOPIC}")

        publish(DEFAULT_SYSTEM_HEALTH_TOPIC, CAMERA_ID, system_health)

        producer.flush()
        time.sleep(20)

except KeyboardInterrupt:
    print("Stopping camera producer...")

finally:
    command_consumer.close()
    producer.flush()