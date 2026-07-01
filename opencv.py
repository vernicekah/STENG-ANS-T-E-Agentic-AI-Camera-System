import multiprocessing as mp
import queue
import cv2
import spacy
import inspect
import shutil
import subprocess
import json
import threading
import importlib.util
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path
from string import punctuation
from time import time, sleep

import numpy as np
from PIL import Image
import inference_2 as demo_model
import kafkaCamera

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

config = {
    # Keep these matching kakfaConfig.py / dashboard config.py
    "camera": "Camera01",
    "building_name": "JurongEast",
    "location": "PMOOffice",

    # Local folder on THIS camera PC where 5-second clips are saved.
    "snippet_root": "snippets",

    # Clip/inference timing.
    "clip_seconds": 5,

    # Keep default as live so /live never becomes the demo video by accident.
    # Change to "demo" only when you want VLM inference on fire2_edit.mp4.
    "input_mode": "live",
    "demo_video_path": "/home/pc2/Desktop/dashboard/demo_videos/fire.mp4",
    "webcam_index": 0,
}

MODEL_KWARGS = dict(
    language_model="./deploy_internvl3_language_sl16_kv1024",
    embed_model="./deploy_internvl3_embed",
    dino_model="./source_model_files/OpenGVLab_InternVL3_5-1B_onnx/vision_model.onnx",
    mlp_model="./deploy_internvl3_mlp",
    target="ip",
    device="sakura2",
    device_ids=[0],
    model_flags="max_tokens=100,input_height=448,input_width=448",
)

DETR_MODEL_PATH = "./deploy_detr"
DETR_MODEL_FLAGS = "input_height=400,input_width=600"
DETR_TARGET = "ip"
DETR_DEVICE = "sakura2"
DETR_DEVICE_IDS = [0]

DINO_DEMO_DIR = Path("./Dinov3_demo")
DINO_MODEL_PATH = "./Dinov3_demo/deploy_dino_v3-vitb"
DINO_TARGET = "ip"
DINO_DEVICE = "sakura2"
DINO_DEVICE_IDS = [0]
DINO_THRESHOLD = 0.75
DINO_MIN_SIM = 0.5
DINO_SHOW_HEATMAP = True
DINO_CAMERA_FPS = 15
DINO_STREAM_FPS = 15       # DINO dashboard MJPEG stream is capped to 15 FPS to match overlay updates
DINO_FRAME_PERIOD = 1.0 / float(DINO_STREAM_FPS)

# VideoMAE action recognition settings.
# Change these paths to your deployed/fine-tuned VideoMAE files if needed.
VIDEOMAE_MODEL_PATH = "./VideoMAE/deploy_finetuned"
VIDEOMAE_CLASS_LABELS = "./VideoMAE/fine_tuned/labels.json"
VIDEOMAE_TARGET = "ip"
VIDEOMAE_DEVICE = "sakura2"
VIDEOMAE_DEVICE_IDS = [0]
VIDEOMAE_NUM_FRAMES = 10
VIDEOMAE_STRIDE = 8
VIDEOMAE_INPUT_SIZE = 224
VIDEOMAE_TOP_K = 5

INFERENCE_INTERVAL = 5    # seconds between InternVL3 inference dispatches
DETR_INTERVAL = 0.0         # run DETR again immediately after each result; boxes are drawn on every live frame
DINO_INTERVAL = 0.0         # run DINO again immediately after each result; overlay is drawn on every live frame
INFERENCE_TIMEOUT  = 60   # seconds before we assume the worker is dead
LIVE_OUTPUT_DIRS = {
    "live": Path("/tmp/agentic_camera_live"),
    "demo": Path("/tmp/agentic_camera_demo"),
}
DETR_RESULT_IMAGE = LIVE_OUTPUT_DIRS["live"] / "detr_result.png"
DETR_RESULT_META = LIVE_OUTPUT_DIRS["live"] / "detr_result.json"
LIVE_WRITE_INTERVAL = 0.2  # seconds between dashboard frame/state writes

# InternVL3 visual encodings are saved here.
# Folder created only after the first successful InternVL3 inference.
VISUAL_ENCODING_ROOT = Path("visual_encodings")

# MJPEG stream served directly by this camera process.
# Dashboard live tab embeds http://127.0.0.1:9001/video_feed instead of reloading latest.jpg.
STREAM_HOST = "127.0.0.1"
STREAM_PORT = 9001
STREAM_JPEG_QUALITY = 80
_latest_stream_jpeg = None
_latest_stream_lock = threading.Lock()

CONTROL_DIR = Path("/tmp/agentic_camera_control")
CONTROL_FILE = CONTROL_DIR / "source.json"
PROMPT_FILE = CONTROL_DIR / "vlm_prompt.json"
MODEL_FILE = CONTROL_DIR / "model.json"
DINO_CONTROL_FILE = CONTROL_DIR / "dino_control.json"
DEFAULT_MODEL = "internvl3"
ALLOWED_MODELS = {"internvl3", "detr", "dino", "videomae"}
DEFAULT_VLM_PROMPT = "Describe the scene in detail. Look out for held objects. Also look out for signs of fire, like smoke or bright orange lights."
DEFAULT_MAX_TOKENS = 100
MIN_MAX_TOKENS = 10
MAX_MAX_TOKENS = 300


def clamp_max_tokens(value):
    try:
        tokens = int(value)
    except Exception:
        tokens = DEFAULT_MAX_TOKENS

    if tokens < MIN_MAX_TOKENS:
        tokens = MIN_MAX_TOKENS
    if tokens > MAX_MAX_TOKENS:
        tokens = MAX_MAX_TOKENS
    return tokens


def read_requested_settings():
    """Read current VLM prompt and max_tokens set by the dashboard."""
    settings = {
        "prompt": DEFAULT_VLM_PROMPT,
        "max_tokens": DEFAULT_MAX_TOKENS,
    }

    try:
        if not PROMPT_FILE.exists():
            return settings

        data = json.loads(PROMPT_FILE.read_text(encoding="utf-8"))
        prompt = str(data.get("prompt", DEFAULT_VLM_PROMPT)).strip()
        settings["prompt"] = prompt or DEFAULT_VLM_PROMPT
        settings["max_tokens"] = clamp_max_tokens(data.get("max_tokens", DEFAULT_MAX_TOKENS))
        return settings
    except Exception as e:
        print(f"Failed to read VLM settings control file {PROMPT_FILE}: {e}")
        return settings


def read_requested_prompt():
    return read_requested_settings()["prompt"]


def read_requested_max_tokens():
    return read_requested_settings()["max_tokens"]



def read_requested_model():
    """Read selected inference model from dashboard.

    internvl3 -> normal VLM worker path
    detr     -> run DETR on the same snapshot instead; no dashboard event is sent
    """
    try:
        if not MODEL_FILE.exists():
            return DEFAULT_MODEL

        data = json.loads(MODEL_FILE.read_text(encoding="utf-8"))
        model = str(data.get("model", DEFAULT_MODEL)).strip().lower()
        return model if model in ALLOWED_MODELS else DEFAULT_MODEL
    except Exception as e:
        print(f"Failed to read model control file {MODEL_FILE}: {e}")
        return DEFAULT_MODEL




def read_dino_control_command():
    """Read one DINO dashboard command, then consume it.

    Returns a dict so upload_query can carry query_image_path from FastAPI
    to the OpenCV/DINO worker. Older callers can still read the cmd field.
    """
    try:
        if not DINO_CONTROL_FILE.exists():
            return None
        data = json.loads(DINO_CONTROL_FILE.read_text(encoding="utf-8"))
        try:
            DINO_CONTROL_FILE.unlink(missing_ok=True)
        except Exception:
            pass

        cmd = str(data.get("cmd", "")).strip().lower()
        allowed = {
            "capture_query",
            "recapture_query",
            "threshold_up",
            "threshold_down",
            "toggle_heatmap",
            "upload_query",
        }
        if cmd in allowed:
            return {
                "cmd": cmd,
                "query_image_path": str(data.get("query_image_path", "")).strip(),
            }
    except Exception as e:
        print(f"Failed to read DINO control file {DINO_CONTROL_FILE}: {e}")
    return None


def build_model_kwargs(max_tokens):
    """Build MERA init kwargs with the selected max_tokens.

    The model reads max_tokens at initialize time, so changing max_tokens restarts
    the inference worker and affects the next inference.
    """
    kwargs = dict(MODEL_KWARGS)
    kwargs["model_flags"] = f"max_tokens={clamp_max_tokens(max_tokens)},input_height=448,input_width=448"
    return kwargs


def read_requested_input_mode():
    """Read requested source mode from /tmp control file.

    live  -> webcam / RTSP source
    demo  -> file path

    If the file does not exist or is invalid, fall back to config["input_mode"].
    """
    default_mode = str(config.get("input_mode", "live")).strip().lower()
    if default_mode not in {"live", "demo"}:
        default_mode = "live"

    try:
        if not CONTROL_FILE.exists():
            return default_mode

        data = json.loads(CONTROL_FILE.read_text(encoding="utf-8"))
        mode = str(data.get("input_mode", default_mode)).strip().lower()

        if mode not in {"live", "demo"}:
            return default_mode

        return mode
    except Exception as e:
        print(f"Failed to read input mode control file {CONTROL_FILE}: {e}")
        return default_mode



def read_requested_demo_video_path():
    """Read selected demo video path from /tmp control file."""
    default_path = str(config.get("demo_video_path", "/home/pc2/Desktop/dashboard/demo_videos/fire.mp4"))

    try:
        if not CONTROL_FILE.exists():
            return default_path

        data = json.loads(CONTROL_FILE.read_text(encoding="utf-8"))
        demo_path = str(data.get("demo_video_path", default_path)).strip() or default_path
        return demo_path
    except Exception as e:
        print(f"Failed to read demo video path from control file {CONTROL_FILE}: {e}")
        return default_path

def write_requested_input_mode(mode):
    """Write the requested mode locally. Useful for testing on the camera PC."""
    mode = str(mode or "live").strip().lower()
    if mode not in {"live", "demo"}:
        mode = "live"

    CONTROL_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = CONTROL_FILE.with_suffix(".tmp")
    tmp_path.write_text(json.dumps({"input_mode": mode}, indent=2), encoding="utf-8")
    tmp_path.replace(CONTROL_FILE)
    return mode


def open_capture_for_mode(mode):
    """Open OpenCV capture for either live webcam or demo video."""
    mode = str(mode or "live").strip().lower()
    if mode not in {"live", "demo"}:
        mode = "live"

    if mode == "demo":
        video_source = read_requested_demo_video_path()
        config["demo_video_path"] = video_source
        if not Path(video_source).exists():
            raise RuntimeError(f"Demo video not found: {video_source}")
        cap = cv2.VideoCapture(video_source)
        window_title = "Demo Video Feed"
    else:
        video_source = int(config.get("webcam_index", 0))
        cap = cv2.VideoCapture(video_source)
        window_title = "Webcam Feed"

    if not cap.isOpened():
        raise RuntimeError(f"Could not open {mode} source: {video_source}")

    print(f"[main] Opened {mode} source: {video_source}")
    return cap, mode, video_source, window_title


def configure_capture_for_model(cap, model_name):
    """Tune webcam capture rate for each model. DINO is limited to 15 FPS so
    the camera/feed cadence matches the DINO overlay cadence more closely.
    """
    try:
        model_name = str(model_name or "").lower()
        if model_name == "dino":
            # Keep the camera, processing loop, and dashboard stream at 15 FPS.
            # A buffer size of 1 prevents OpenCV from giving old queued frames,
            # which is what makes the DINO overlay look delayed.
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
            try:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            except Exception:
                pass
            cap.set(cv2.CAP_PROP_FPS, DINO_CAMERA_FPS)
            print(f"[main] DINO mode: requested camera FPS={DINO_CAMERA_FPS}, stream FPS={DINO_STREAM_FPS}")
        elif model_name == "videomae":
            # VideoMAE reads a clip of frames; keep camera responsive and let
            # VIDEOMAE_STRIDE control inference frequency.
            cap.set(cv2.CAP_PROP_FPS, 30)
            print("[main] VideoMAE mode: requested camera FPS=30")
        else:
            # Do not force FPS for InternVL3/DETR; leave existing camera default.
            pass
    except Exception as e:
        print(f"[main] Could not configure capture FPS for {model_name}: {e}")


def reset_runtime_for_new_source(cap):
    """Reset FPS estimate and 5-second rolling buffer for a newly opened source."""
    camera_fps = cap.get(cv2.CAP_PROP_FPS)
    fps = int(camera_fps) if camera_fps and camera_fps > 1 else 15
    max_buffer_frames = int(max(5, fps) * config["clip_seconds"])
    frame_buffer = deque(maxlen=max_buffer_frames)
    return fps, frame_buffer



# ---------------------------------------------------------------------------
# OpenCV GUI auto-minimise helper
# ---------------------------------------------------------------------------

AUTO_MINIMISE_OPENCV_GUI = True
WINDOW_MINIMISE_INTERVAL = 0.75  # seconds; keeps window minimised on startup/source switches
_last_window_minimise_attempt = {}


def minimise_opencv_window(window_title, force=False):
    """Keep the OpenCV preview window minimised while still allowing cv2.waitKey controls.

    The dashboard already shows the MJPEG feed. This only hides the local OpenCV
    GUI so live/demo switching looks cleaner during demos.

    Requires Ubuntu/X11 with xdotool:
        sudo apt install xdotool
    """
    if not AUTO_MINIMISE_OPENCV_GUI:
        return

    now = time()
    title = str(window_title or "").strip()
    if not title:
        return

    # Avoid launching xdotool on every frame.
    if not force:
        last = _last_window_minimise_attempt.get(title, 0.0)
        if now - last < WINDOW_MINIMISE_INTERVAL:
            return
    _last_window_minimise_attempt[title] = now

    if not shutil.which("xdotool"):
        # Print once only so terminal output is not spammed.
        warn_key = "__xdotool_missing__"
        if not _last_window_minimise_attempt.get(warn_key):
            print("[gui] xdotool not found; install with: sudo apt install xdotool")
            _last_window_minimise_attempt[warn_key] = now
        return

    try:
        subprocess.Popen(
            ["xdotool", "search", "--name", title, "windowminimize"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception as e:
        print(f"[gui] Failed to minimise OpenCV window '{title}': {e}")

# ---------------------------------------------------------------------------
# Fast live MJPEG stream server
# ---------------------------------------------------------------------------

class _LiveMJPEGHandler(BaseHTTPRequestHandler):
    """Tiny HTTP server for the live camera stream.

    The dashboard embeds:
        http://127.0.0.1:9001/video_feed

    This avoids writing/reloading latest.jpg every few hundred ms.
    """

    def log_message(self, format, *args):
        # Keep terminal output clean. Comment this out if you want stream request logs.
        return

    def do_GET(self):
        if self.path.startswith("/health"):
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(b"ok")
            return

        if not self.path.startswith("/video_feed"):
            self.send_response(404)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(b"Not found")
            return

        self.send_response(200)
        self.send_header("Age", "0")
        self.send_header("Cache-Control", "no-cache, private")
        self.send_header("Pragma", "no-cache")
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()

        last_sent = None

        while True:
            with _latest_stream_lock:
                jpg = _latest_stream_jpeg

            if jpg is None:
                sleep(0.03)
                continue

            # Avoid writing the exact same bytes in a tight loop.
            if jpg is last_sent:
                sleep(0.02)
                continue

            try:
                self.wfile.write(b"--frame\r\n")
                self.wfile.write(b"Content-Type: image/jpeg\r\n")
                self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii"))
                self.wfile.write(jpg)
                self.wfile.write(b"\r\n")
                self.wfile.flush()
                last_sent = jpg
            except (BrokenPipeError, ConnectionResetError):
                break
            except Exception:
                break


def start_mjpeg_stream_server():
    """Start MJPEG stream server in a daemon thread."""
    try:
        server = ThreadingHTTPServer((STREAM_HOST, STREAM_PORT), _LiveMJPEGHandler)
        server.daemon_threads = True
    except OSError as e:
        print(f"[stream] Could not start MJPEG server on http://{STREAM_HOST}:{STREAM_PORT}: {e}")
        return None

    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    print(f"[stream] Live MJPEG stream running at http://{STREAM_HOST}:{STREAM_PORT}/video_feed")
    return server


def update_mjpeg_stream_frame(frame):
    """Encode the latest frame for the MJPEG stream."""
    global _latest_stream_jpeg

    try:
        ok, buffer = cv2.imencode(
            ".jpg",
            frame,
            [int(cv2.IMWRITE_JPEG_QUALITY), int(STREAM_JPEG_QUALITY)],
        )
        if not ok:
            return

        jpg = buffer.tobytes()
        with _latest_stream_lock:
            _latest_stream_jpeg = jpg
    except Exception as e:
        print(f"[stream] Failed to update MJPEG frame: {e}")



# ---------------------------------------------------------------------------
# Helpers (main process)
# ---------------------------------------------------------------------------

nlp = spacy.load("en_core_web_sm")


def now_iso_for_filename() -> str:
    # Dashboard/browser friendly timestamp: no ':' characters.
    return datetime.now(timezone.utc).isoformat().replace(":", "-").replace("+", "_")


def safe_event_name(caption_text: str) -> str:
    text = str(caption_text or "").lower()
    if "fire extingusher" in text or "fire safty" in text or "fire exit" in text or "fire door" in text :
        return "normal_activity"
    if "fire" in text or "smoke" in text or "burn" in text:
        return "smoke"
    if "fall" in text:
        return "fall"
    if "weapon" in text or "knife" in text:
        return "weapon"

    return "normal_activity"


def determine_severity(caption_text: str, event_name: str) -> str:
    text = str(caption_text or "").lower()

    # Your cardboard box rule
    if "fist" in text or "fists" in text:
        return "high"

    if event_name in {"smoke", "weapon", "fall"}:
        return "critical"

    if any(word in text for word in [
        "danger",
        "fight",
        "intruder"
    ]):
        return "high"

    return "safe"


def get_hotwords(text):
    pos_tag = ["PROPN", "ADJ", "NOUN"]
    doc = nlp(str(text or "").lower())
    result = [
        token.text for token in doc
        if token.text not in nlp.Defaults.stop_words
        and token.text not in punctuation
        and token.pos_ in pos_tag
    ]
    return [item[0] for item in Counter(set(result)).most_common(5)]


def light_level(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return round(gray.mean() / 255.0, 2)


def build_clip_paths(event_name: str):
    camera_id = config["camera"]
    filename = f"{camera_id}-{event_name}-{now_iso_for_filename()}.mp4"
    relative_video_path = f"{camera_id}/{filename}"

    local_path = Path(config["snippet_root"]) / camera_id / filename
    local_path.parent.mkdir(parents=True, exist_ok=True)

    return relative_video_path, local_path


def write_clip_from_buffer(buffer_frames, local_path: Path, fallback_fps: int):
    """
    Save the rolling 5-second buffer as an MP4 clip.

    This follows the same idea as opencv_test(11).py:
    - keep a rolling buffer of frames
    - when inference finishes, save the buffer that belongs to the snapshot
    - convert to browser-safe H.264 if ffmpeg exists
    """
    frames = list(buffer_frames)
    if not frames:
        raise RuntimeError("No frames available to write clip")

    height, width = frames[0].shape[:2]
    write_fps = max(5, int(fallback_fps or 15))

    tmp_path = local_path.with_name(local_path.stem + "_tmp.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(tmp_path), fourcc, write_fps, (width, height))

    if not writer.isOpened():
        raise RuntimeError(f"Could not open VideoWriter for {tmp_path}")

    for frame in frames:
        writer.write(frame)
    writer.release()

    if shutil.which("ffmpeg"):
        cmd = [
            "ffmpeg", "-y",
            "-i", str(tmp_path),
            "-map", "0:v:0",
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-profile:v", "baseline",
            "-level", "3.0",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            "-an",
            str(local_path),
        ]
        print("Converting clip to browser-safe H.264:")
        print(" ".join(cmd))
        subprocess.run(cmd, check=True)
        tmp_path.unlink(missing_ok=True)
    else:
        tmp_path.replace(local_path)

    return local_path


def send_msg(caption, frame, fps, buffer_frames):
    """
    Simple dashboard send function.

    It creates the 5-second clip, then calls kafkaCamera.send(msg).
    kafkaCamera handles:
    - Kafka metadata send
    - HTTP video upload if severity is high/critical
    - local video indexing for later dashboard request
    """
    event_name = safe_event_name(caption)
    severity = determine_severity(caption, event_name)
    hotwords = get_hotwords(caption)

    relative_video_path, local_clip_path = build_clip_paths(event_name)
    write_clip_from_buffer(buffer_frames, local_clip_path, fps)

    msg = {
        "building_name": config["building_name"],
        "camera_id": config["camera"],
        "location": config["location"],
        "date_time": datetime.now(timezone.utc).isoformat(),

        "event": event_name,
        "severity": severity,
        "caption": caption,
        "hot_words": " ".join(hotwords),
        "hotwords": hotwords,

        "confidence_level": 0.0,
        "light_level": light_level(frame),
        "fps": int(fps or 0),

        # Dashboard uses this relative path.
        "video_path": relative_video_path,

        # kafkaCamera uses this local file path to copy/convert/upload/index video.
        "video_file": str(local_clip_path),

        "local_snippet_recorded": True,
        "send_video_immediately": severity in {"high", "critical"},
    }

    kafkaCamera.send(msg)
    print("Sent event through kafkaCamera.send:")
    print(json.dumps({k: v for k, v in msg.items() if k != "video_file"}, indent=2))
    print(f"Local video_file: {local_clip_path}")

    return msg



def update_dashboard_frame_state(frame, caption_text, fps, is_inferencing, input_mode, prompt_text, max_tokens, model_name, caption_is_partial=False):
    """Write latest frame + caption to separate folders for live and demo tabs."""
    try:
        mode = "demo" if str(input_mode).lower() == "demo" else "live"
        output_dir = LIVE_OUTPUT_DIRS[mode]
        output_dir.mkdir(parents=True, exist_ok=True)

        frame_path = output_dir / "latest.jpg"
        state_path = output_dir / "latest.json"

        tmp_frame_path = output_dir / "latest_tmp.jpg"
        ok = cv2.imwrite(str(tmp_frame_path), frame)
        if ok:
            tmp_frame_path.replace(frame_path)

        # No separate DETR result image is displayed anymore.
        # DETR boxes are drawn directly into the MJPEG live feed.
        detr_result_available = False
        detr_result_updated_at = None
        detr_result_age_seconds = None

        state = {
            "camera_id": config["camera"],
            "building_name": config["building_name"],
            "location": config["location"],
            "caption": str(caption_text or ""),
            "caption_is_partial": bool(caption_is_partial),
            "prompt": str(prompt_text or DEFAULT_VLM_PROMPT),
            "max_tokens": clamp_max_tokens(max_tokens),
            "model": str(model_name or DEFAULT_MODEL),
            "fps": int(fps or 0),
            "is_inferencing": bool(is_inferencing),
            "input_mode": mode,
            "demo_video_path": config.get("demo_video_path", ""),
            "detr_result_available": detr_result_available,
            "detr_result_updated_at": detr_result_updated_at,
            "detr_result_age_seconds": detr_result_age_seconds,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "status": mode,
        }

        tmp_state_path = output_dir / "latest_tmp.json"
        tmp_state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        tmp_state_path.replace(state_path)
    except Exception as e:
        print(f"Failed to update dashboard frame/state: {e}")

def wrap_text(text, font, font_scale, thickness, max_width):
    """Break `text` into lines that each fit within max_width pixels."""
    words = str(text or "").split()
    lines, current = [], ""
    for word in words:
        test = (current + " " + word).strip()
        (w, _), _ = cv2.getTextSize(test, font, font_scale, thickness)
        if w <= max_width:
            current = test
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines if lines else [""]


def letterbox(frame, size=480):
    """Resize frame to a square canvas without distorting aspect ratio."""
    h, w = frame.shape[:2]
    scale = size / max(h, w)
    nh, nw = int(h * scale), int(w * scale)
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    y0 = (size - nh) // 2
    x0 = (size - nw) // 2
    canvas[y0:y0+nh, x0:x0+nw] = resized
    return canvas



def save_visual_encoding(visual_encoding, caption_text, prompt_text, source_mode, msg=None, frame_image=None):
    """Save one InternVL3 visual encoding with searchable metadata and snapshot image.

    Files created:
      visual_encodings/Camera01/YYYYMMDD/<timestamp>.npz
      visual_encodings/Camera01/YYYYMMDD/<timestamp>.jpg

    The .jpg path is stored as metadata["image_path"], so the search agent can
    re-open the exact inference frame and ask InternVL3 to verify it.
    """
    if visual_encoding is None:
        return None

    try:
        camera_id = config["camera"]
        now_dt = datetime.now(timezone.utc)
        day_dir = VISUAL_ENCODING_ROOT / camera_id / now_dt.strftime("%Y%m%d")
        day_dir.mkdir(parents=True, exist_ok=True)

        stem = f"{camera_id}-{now_dt.strftime('%Y%m%d_%H%M%S_%f')}"
        save_path = day_dir / f"{stem}.npz"
        image_path = day_dir / f"{stem}.jpg"

        image_path_text = ""
        if frame_image is not None:
            try:
                ok = cv2.imwrite(str(image_path), frame_image)
                if ok:
                    image_path_text = str(image_path)
                    print(f"[encoding] Saved inference snapshot: {image_path}")
                else:
                    print(f"[encoding] Failed to write snapshot image: {image_path}")
            except Exception as e:
                print(f"[encoding] Failed to save snapshot image: {e}")

        msg = msg or {}
        visual_encoding_arr = np.ascontiguousarray(visual_encoding, dtype=np.float32)

        # Mean-pooled single vector for faster similarity search.
        if visual_encoding_arr.ndim == 3:
            visual_embedding = visual_encoding_arr.mean(axis=(0, 1)).astype(np.float32)
        elif visual_encoding_arr.ndim == 2:
            visual_embedding = visual_encoding_arr.mean(axis=0).astype(np.float32)
        else:
            visual_embedding = visual_encoding_arr.reshape(-1).astype(np.float32)

        metadata = {
            "camera_id": camera_id,
            "building_name": config.get("building_name", ""),
            "location": config.get("location", ""),
            "source_mode": str(source_mode or ""),
            "timestamp": now_dt.isoformat(),
            "caption": str(caption_text or ""),
            "prompt": str(prompt_text or ""),
            "event": str(msg.get("event", "")),
            "severity": str(msg.get("severity", "")),
            "video_path": str(msg.get("video_path", "")),
            "video_file": str(msg.get("video_file", "")),
            "image_path": image_path_text,
            "frame_path": image_path_text,
        }

        np.savez_compressed(
            save_path,
            visual_encoding=visual_encoding_arr,
            visual_embedding=visual_embedding,
            metadata=json.dumps(metadata, ensure_ascii=False),
            camera_id=metadata["camera_id"],
            timestamp=metadata["timestamp"],
            caption=metadata["caption"],
            prompt=metadata["prompt"],
            event=metadata["event"],
            severity=metadata["severity"],
            video_path=metadata["video_path"],
            video_file=metadata["video_file"],
            image_path=metadata["image_path"],
            frame_path=metadata["frame_path"],
        )

        print(f"[encoding] Saved InternVL3 visual encoding: {save_path}")
        return save_path
    except Exception as e:
        print(f"[encoding] Failed to save visual encoding: {e}")
        return None


# ---------------------------------------------------------------------------
# DETR helper path
# ---------------------------------------------------------------------------

_detr_module = None
_detr_predictor = None
_detr_model_flags = None


def _load_detr_module():
    """Load DETR inference code.

    Put the DETR file in this folder as:
        detr_demo_model.py

    This avoids accidentally loading the InternVL demo_model.py, which has a
    different run_inference() signature and causes:
        run_inference() missing 1 required positional argument: 'model_flags'
    """
    global _detr_module
    if _detr_module is not None:
        return _detr_module

    candidates = [
        Path(__file__).with_name("detr_demo_model.py"),
        Path("detr_demo_model.py"),
        Path(__file__).with_name("demo_model.py"),
        Path("demo_model.py"),
    ]

    module_path = None
    for candidate in candidates:
        if candidate.exists():
            module_path = candidate
            break

    if module_path is None:
        raise RuntimeError(
            "Could not find DETR inference file. Rename the DETR demo_model.py "
            "to detr_demo_model.py and place it beside opencv_test_2.py."
        )

    print(f"[detr] Loading DETR module from: {module_path}")

    spec = importlib.util.spec_from_file_location("detr_demo_model", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load DETR module from {module_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    # Safety check: the DETR demo_model.py should accept:
    #   run_inference(image, predictor, model_flags)
    import inspect as _inspect
    sig = _inspect.signature(module.run_inference)
    if len(sig.parameters) < 3:
        raise RuntimeError(
            f"{module_path} does not look like the DETR demo_model.py. "
            f"run_inference signature is {sig}, expected at least "
            "(image, predictor, model_flags)."
        )

    _detr_module = module
    return module


def _get_detr_predictor():
    """Lazy-load DETR only when the dashboard switches to DETR."""
    global _detr_predictor, _detr_model_flags
    if _detr_predictor is not None:
        return _detr_predictor, _detr_model_flags

    detr_model = _load_detr_module()
    model_path = Path(DETR_MODEL_PATH)
    model_flags = DETR_MODEL_FLAGS

    if model_path.suffix == ".onnx":
        import onnxruntime
        print("[detr] running inference on ONNX runtime...")
        model_flags += ",onnx=1"
        predictor = onnxruntime.InferenceSession(str(model_path))
    else:
        import mera
        from mera_models.utils import get_target, get_device_target
        print(f"[detr] running inference on MERA {DETR_TARGET}...")
        ip1 = mera.load_mera_deployment(str(model_path), target=get_target(DETR_TARGET))
        predictor = ip1.get_runner(
            device_target=get_device_target(DETR_DEVICE),
            device_ids=DETR_DEVICE_IDS,
        )

    _detr_predictor = predictor
    _detr_model_flags = model_flags
    print("[detr] DETR model loaded and ready.")
    return _detr_predictor, _detr_model_flags


def _parse_model_flags(flags_text):
    result = {}
    for part in str(flags_text or "").split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            result[k.strip()] = v.strip()
    return result


def _save_detr_overlay(inference_frame, output_path, result_queue):
    """Run DETR on one frame and return boxes/classes to the main process.

    The main process draws these detections onto the live MJPEG feed. This
    avoids showing a separate result image and keeps the video feed live.
    """
    try:
        detr_model = _load_detr_module()
        predictor, model_flags = _get_detr_predictor()

        rgb = cv2.cvtColor(inference_frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        if hasattr(detr_model, "make_square_image"):
            pil_img = detr_model.make_square_image(pil_img)

        flags = _parse_model_flags(model_flags)
        is_onnx = bool(int(flags.get("onnx", 0)))
        input_height = int(flags.get("input_height", 320))
        input_width = int(flags.get("input_width", 320))

        orig_w, orig_h = pil_img.size
        input_data = detr_model.pre_processing(pil_img, input_height, input_width)

        t0 = time()
        if is_onnx:
            pred = predictor.run(
                ["output.logits", "output.boxes"],
                {"input.1": input_data},
            )
        else:
            runner = predictor.set_input(input_data).run()
            pred = runner.get_outputs()

        logits, boxes = pred
        keep_probs, bboxes_scaled = detr_model.post_processing(
            logits,
            boxes,
            orig_w,
            orig_h,
            conf_threshold=0.7,
        )

        detections = []
        boxes_list = bboxes_scaled.tolist()
        for prob, box in zip(keep_probs, boxes_list):
            class_index = int(prob.argmax())
            score = float(prob[class_index])
            label = detr_model.DETR_COCO_CLASSES[class_index]
            detections.append({
                "label": label,
                "score": round(score, 3),
                "box": [float(x) for x in box],
            })
            xmin, ymin, xmax, ymax = box
            print(f"[detr] {label}: {score:.2f} {xmin:.0f} {ymin:.0f} {xmax:.0f} {ymax:.0f}")

        meta = {
            "status": "ok",
            "message": "DETR detections updated.",
            "latency_seconds": round(time() - t0, 2),
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "detections": detections,
            "detection_frame_size": [orig_w, orig_h],
        }

        print(f"[detr] DETR inference completed in {time() - t0:.2f}s with {len(detections)} detections")
        try:
            while not result_queue.empty():
                try:
                    result_queue.get_nowait()
                except queue.Empty:
                    break
            result_queue.put_nowait(meta)
        except Exception:
            pass

    except Exception as e:
        msg = f"[detr] DETR inference error: {e}"
        print(msg)
        try:
            result_queue.put_nowait({
                "status": "error",
                "message": msg,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            })
        except Exception:
            pass


def _detr_worker_loop(frame_queue, result_queue):
    """Persistent DETR worker.

    DETR loads once when switching to DETR mode. The main camera loop sends it
    one fresh snapshot every DETR_INTERVAL seconds. When switching back to
    InternVL3, the main process terminates this worker so the NPU memory is freed.
    """
    print("[detr] Persistent DETR worker starting...")
    # Force model load once here so later snapshots do not pay the load cost.
    _get_detr_predictor()
    print("[detr] Persistent DETR worker ready.")

    while True:
        try:
            item = frame_queue.get(timeout=2)
        except queue.Empty:
            continue

        if item is None:
            break

        # Keep only the newest frame if the queue somehow built up.
        latest_frame = item
        while True:
            try:
                newer = frame_queue.get_nowait()
                if newer is None:
                    return
                latest_frame = newer
            except queue.Empty:
                break

        _save_detr_overlay(latest_frame, DETR_RESULT_IMAGE, result_queue)


def start_detr_worker():
    """Start persistent DETR worker and return process/input queue/result queue."""
    frame_q = mp.Queue(maxsize=1)
    result_q = mp.Queue(maxsize=1)
    proc = mp.Process(target=_detr_worker_loop, args=(frame_q, result_q), daemon=True)
    proc.start()
    return proc, frame_q, result_q


def stop_detr_worker(proc, frame_q):
    """Stop persistent DETR worker and release NPU before InternVL3 restarts."""
    if proc is None:
        return

    try:
        if frame_q is not None:
            frame_q.put_nowait(None)
    except Exception:
        pass

    proc.join(timeout=3)
    if proc.is_alive():
        proc.terminate()
        proc.join(timeout=3)


def submit_detr_snapshot(frame_q, inference_frame):
    """Send the freshest snapshot to the DETR worker."""
    if frame_q is None:
        return False

    try:
        if frame_q.full():
            try:
                frame_q.get_nowait()
            except queue.Empty:
                pass
        frame_q.put_nowait(inference_frame.copy())
        return True
    except queue.Full:
        return False


def collect_detr_result(proc, q):
    """Collect a DETR worker result if one is ready."""
    if proc is None or q is None:
        return None

    if not proc.is_alive():
        return {
            "status": "error",
            "message": "DETR worker stopped unexpectedly.",
        }

    try:
        return q.get_nowait()
    except queue.Empty:
        return None


def draw_detr_detections(frame, detections):
    """Draw latest DETR boxes on a BGR frame for the live MJPEG stream."""
    if not detections:
        return frame

    output = frame.copy()
    for det in detections:
        try:
            xmin, ymin, xmax, ymax = [int(round(v)) for v in det.get("box", [])]
            label = str(det.get("label", "object"))
            score = float(det.get("score", 0.0))
        except Exception:
            continue

        xmin = max(0, min(xmin, output.shape[1] - 1))
        xmax = max(0, min(xmax, output.shape[1] - 1))
        ymin = max(0, min(ymin, output.shape[0] - 1))
        ymax = max(0, min(ymax, output.shape[0] - 1))

        cv2.rectangle(output, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)

        text = f"{label}: {score:.2f}"
        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        label_y = max(0, ymin - th - baseline - 4)
        cv2.rectangle(output, (xmin, label_y), (min(xmin + tw + 6, output.shape[1] - 1), label_y + th + baseline + 4), (0, 255, 0), -1)
        cv2.putText(output, text, (xmin + 3, label_y + th + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

    return output




# ---------------------------------------------------------------------------
# DINOv3 helper path
# ---------------------------------------------------------------------------

_dino_module = None
_dino_predictor = None
_dino_input_hw = None


def _resolve_dino_model_path():
    """Find the deployed DINOv3 model directory."""
    candidates = [
        Path(DINO_MODEL_PATH),
        Path("./Dinov3_demo/deploy_dinov3-vitb"),
        Path("./deploy_dino_v3-vitb"),
        Path("./deploy_dinov3-vitb"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return Path(DINO_MODEL_PATH)


def _dino_preprocess_image(image, size):
    """DINOv3 preprocessing compatible with webcam_highlight.py.

    This removes the missing ./Dinov3_demo/demo_model.py dependency. Your folder
    only needs the deployed DINO model directory.
    """
    width, height = size
    if isinstance(image, Image.Image):
        rgb = np.array(image.convert("RGB"))
    else:
        # OpenCV frames are BGR.
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    resized = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_LINEAR)
    arr = resized.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
    arr = (arr - mean) / std
    return np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)


def _get_dino_input_size(model_path, fallback_h=480, fallback_w=480):
    """Same as webcam_highlight.py: read H/W from MERA input_desc.json if available."""
    desc = Path(model_path) / "model" / "input_desc.json"
    if desc.exists():
        data = json.loads(desc.read_text(encoding="utf-8"))
        shape = data["pixel_values"][0]
        return int(shape[2]), int(shape[3])
    return fallback_h, fallback_w


def _get_dino_predictor():
    """Lazy-load DINO without requiring Dinov3_demo/demo_model.py."""
    global _dino_predictor, _dino_input_hw
    if _dino_predictor is not None:
        return _dino_predictor, _dino_input_hw

    model_path = _resolve_dino_model_path()
    if not model_path.exists():
        raise RuntimeError(f"DINO model path not found: {model_path}")

    print(f"[dino] running inference on MERA {DINO_TARGET} using {model_path}...")
    if model_path.suffix == ".onnx":
        import onnxruntime
        predictor = onnxruntime.InferenceSession(str(model_path))
    else:
        import mera
        from mera_models.utils import get_target, get_device_target
        ip1 = mera.load_mera_deployment(str(model_path), target=get_target(DINO_TARGET))
        predictor = ip1.get_runner(
            device_target=get_device_target(DINO_DEVICE),
            device_ids=DINO_DEVICE_IDS,
        )

    height, width = _get_dino_input_size(model_path)
    _dino_predictor = predictor
    _dino_input_hw = (height, width)
    print(f"[dino] DINO model loaded and ready. input={width}x{height}")
    return _dino_predictor, _dino_input_hw


def _dino_run_model(image, predictor, height, width):
    """Same logic as webcam_highlight.py run_model(), with local preprocessing."""
    pixel_values = _dino_preprocess_image(image, (width, height))
    if predictor.__class__.__name__ == "InferenceSession":
        return predictor.run(None, {"pixel_values": pixel_values})[0]
    runner = predictor.set_input(pixel_values).run()
    return runner.get_outputs()[0]


def _dino_get_patch_tokens(outputs):
    """Same as webcam_highlight.py: skip CLS + 4 register tokens."""
    tokens = outputs[0, 5:, :]
    norms = np.linalg.norm(tokens, axis=1, keepdims=True) + 1e-8
    return tokens / norms


def _dino_build_query_embedding(query_img, predictor, height, width):
    outputs = _dino_run_model(query_img, predictor, height, width)
    patch_tokens = _dino_get_patch_tokens(outputs)
    mean_vec = patch_tokens.mean(axis=0)
    return mean_vec / (np.linalg.norm(mean_vec) + 1e-8)


def _dino_process_frame(frame, query_vec, predictor, height, width, threshold, min_sim, show_heatmap=True):
    """Same as webcam_highlight.py process_frame()."""
    orig_h, orig_w = frame.shape[:2]
    outputs = _dino_run_model(frame, predictor, height, width)
    patch_tokens = _dino_get_patch_tokens(outputs)

    num_patches = int(patch_tokens.shape[0] ** 0.5)
    sim = patch_tokens @ query_vec
    sim_map = sim.reshape(num_patches, num_patches)
    raw_max = float(sim_map.max())

    if raw_max < min_sim:
        return None, None, raw_max

    sim_norm = (sim_map - sim_map.min()) / (sim_map.max() - sim_map.min() + 1e-8)
    sim_resized = cv2.resize(sim_norm, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

    heatmap = None
    if show_heatmap:
        heatmap = cv2.applyColorMap((sim_resized * 255).astype(np.uint8), cv2.COLORMAP_JET)

    bbox = None
    mask = (sim_resized >= threshold).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) > 100:
            x, y, w, h = cv2.boundingRect(largest)
            bbox = [int(x), int(y), int(w), int(h)]

    return heatmap, bbox, raw_max


def _dino_worker_loop(frame_queue, result_queue):
    """Persistent DINO worker matching webcam_highlight.py behavior.

    It does NOT auto-capture the first frame. The main OpenCV loop sends:
      - {"cmd": "capture_query", "frame": frame} when SPACE/R is pressed
      - {"cmd": "infer", "frame": frame, "threshold": ..., "min_sim": ..., "heatmap": ...}

    This matches webcam_highlight.py where SPACE captures the query, then later
    frames are compared against that query; R captures a new query.
    """
    print("[dino] Persistent DINO worker starting...")
    predictor, (height, width) = _get_dino_predictor()
    query_vec = None
    query_thumb = None
    print("[dino] Persistent DINO worker ready. Press SPACE in the OpenCV window to capture a query object.")

    while True:
        try:
            item = frame_queue.get(timeout=2)
        except queue.Empty:
            continue

        if item is None:
            break

        latest_item = item
        while True:
            try:
                newer = frame_queue.get_nowait()
                if newer is None:
                    return
                latest_item = newer
            except queue.Empty:
                break

        try:
            if isinstance(latest_item, dict):
                cmd = str(latest_item.get("cmd", "infer"))
                frame = latest_item.get("frame")
                threshold = float(latest_item.get("threshold", DINO_THRESHOLD))
                min_sim = float(latest_item.get("min_sim", DINO_MIN_SIM))
                show_heatmap = bool(latest_item.get("heatmap", DINO_SHOW_HEATMAP))
            else:
                # Backward compatibility, but do not auto-capture.
                cmd = "infer"
                frame = latest_item
                threshold = DINO_THRESHOLD
                min_sim = DINO_MIN_SIM
                show_heatmap = DINO_SHOW_HEATMAP

            t0 = time()

            if cmd == "upload_query":
                query_image_path = str(latest_item.get("query_image_path", "")).strip()
                if not query_image_path:
                    raise RuntimeError("DINO upload_query command missing query_image_path.")

                query_img = cv2.imread(query_image_path)
                if query_img is None:
                    raise RuntimeError(f"Cannot read uploaded DINO query image: {query_image_path}")

                query_vec = _dino_build_query_embedding(query_img, predictor, height, width)
                query_thumb = cv2.resize(query_img, (80, 80))
                meta = {
                    "status": "ok",
                    "message": f"DINO query image loaded: {Path(query_image_path).name}. Now highlighting similar patches.",
                    "query_ready": True,
                    "query_thumb": query_thumb,
                    "heatmap": None,
                    "bbox": None,
                    "max_sim": 0.0,
                    "latency_seconds": round(time() - t0, 2),
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                }
            elif frame is None:
                continue
            elif cmd in {"capture_query", "recapture_query"}:
                query_vec = _dino_build_query_embedding(frame, predictor, height, width)
                query_thumb = cv2.resize(frame, (80, 80))
                meta = {
                    "status": "ok",
                    "message": "DINO query captured. Now highlighting similar patches. Press R to re-capture.",
                    "query_ready": True,
                    "query_thumb": query_thumb,
                    "heatmap": None,
                    "bbox": None,
                    "max_sim": 0.0,
                    "latency_seconds": round(time() - t0, 2),
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                }
            elif query_vec is None:
                meta = {
                    "status": "ok",
                    "message": "DINO waiting for query. Point camera at object and press SPACE.",
                    "query_ready": False,
                    "query_thumb": None,
                    "heatmap": None,
                    "bbox": None,
                    "max_sim": 0.0,
                    "latency_seconds": round(time() - t0, 2),
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                }
            else:
                heatmap, bbox, max_sim = _dino_process_frame(
                    frame, query_vec, predictor, height, width, threshold, min_sim, show_heatmap
                )
                meta = {
                    "status": "ok",
                    "message": f"DINO similarity updated. max_sim={max_sim:.3f}",
                    "query_ready": True,
                    "query_thumb": query_thumb,
                    "heatmap": heatmap,
                    "bbox": bbox,
                    "max_sim": round(float(max_sim), 3),
                    "latency_seconds": round(time() - t0, 2),
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                }

            while not result_queue.empty():
                try:
                    result_queue.get_nowait()
                except queue.Empty:
                    break
            result_queue.put_nowait(meta)
        except Exception as e:
            msg = f"[dino] DINO inference error: {e}"
            print(msg)
            try:
                result_queue.put_nowait({
                    "status": "error",
                    "message": msg,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                })
            except Exception:
                pass


def start_dino_worker():
    frame_q = mp.Queue(maxsize=1)
    result_q = mp.Queue(maxsize=1)
    proc = mp.Process(target=_dino_worker_loop, args=(frame_q, result_q), daemon=True)
    proc.start()
    return proc, frame_q, result_q


def stop_dino_worker(proc, frame_q):
    stop_detr_worker(proc, frame_q)


def submit_dino_command(frame_q, cmd, inference_frame=None, threshold=None, min_sim=None, heatmap=None, query_image_path=None):
    """Send latest DINO command to the worker, dropping stale work."""
    if frame_q is None:
        return False
    payload = {
        "cmd": cmd,
        "frame": inference_frame.copy() if inference_frame is not None else None,
        "threshold": DINO_THRESHOLD if threshold is None else float(threshold),
        "min_sim": DINO_MIN_SIM if min_sim is None else float(min_sim),
        "heatmap": DINO_SHOW_HEATMAP if heatmap is None else bool(heatmap),
    }
    if query_image_path:
        payload["query_image_path"] = str(query_image_path)
    try:
        if frame_q.full():
            try:
                frame_q.get_nowait()
            except queue.Empty:
                pass
        frame_q.put_nowait(payload)
        return True
    except queue.Full:
        return False


def collect_dino_result(proc, q):
    return collect_detr_result(proc, q)


def draw_dino_overlay(frame, heatmap=None, bbox=None, max_sim=None, query_thumb=None, query_ready=False, threshold=DINO_THRESHOLD):
    """Draw DINO output exactly like webcam_highlight.py: heatmap, bbox, query thumb, HUD."""
    output = frame.copy()

    if heatmap is not None and getattr(heatmap, "shape", None) is not None and heatmap.shape[:2] == output.shape[:2]:
        cv2.addWeighted(output, 0.55, heatmap, 0.45, 0, dst=output)

    if bbox is not None:
        try:
            x, y, w, h = [int(v) for v in bbox]
            cv2.rectangle(output, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(output, "MATCH", (x, max(18, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        except Exception:
            pass

    h, w = output.shape[:2]
    if query_thumb is not None:
        try:
            thumb = cv2.resize(query_thumb, (80, 80))
            output[8:88, w - 88:w - 8] = thumb
            cv2.rectangle(output, (w - 88, 8), (w - 8, 88), (255, 255, 255), 1)
            cv2.putText(output, "query", (w - 88, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        except Exception:
            pass

    if query_ready:
        sim_value = 0.0 if max_sim is None else float(max_sim)
        hud = f"DINOv3 sim={sim_value:.3f}  thr={threshold:.2f}  [+/-]  [R] recapture"
    else:
        hud = "DINOv3: point camera at object and press SPACE to capture query"
    cv2.putText(output, hud, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 1)
    return output



# ---------------------------------------------------------------------------
# VideoMAE helper path
# ---------------------------------------------------------------------------

_videomae_predictor = None
_videomae_classes = None
_videomae_input_size = None


def _resolve_videomae_model_path():
    """Find the deployed VideoMAE model directory."""
    candidates = [
        Path(VIDEOMAE_MODEL_PATH),
        Path("./VideoMAE/deploy_finetuned"),
        Path("./videomae/deploy_finetuned"),
        Path("./deploy_videomae"),
        Path("./deploy_finetuned"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return Path(VIDEOMAE_MODEL_PATH)


def _resolve_videomae_labels_path():
    """Find VideoMAE labels.json robustly.

    Important: this script may be launched from a different working directory,
    so check both CWD-relative paths and paths relative to this opencv file.
    """
    script_dir = Path(__file__).resolve().parent
    candidates = []

    configured = Path(VIDEOMAE_CLASS_LABELS)
    candidates.append(configured)
    if not configured.is_absolute():
        candidates.append(script_dir / configured)

    candidates.extend([
        Path("./VideoMAE/fine_tuned/labels.json"),
        script_dir / "VideoMAE" / "fine_tuned" / "labels.json",
        Path("./videomae/fine_tuned/labels.json"),
        script_dir / "videomae" / "fine_tuned" / "labels.json",
        Path("./fine_tuned/labels.json"),
        script_dir / "fine_tuned" / "labels.json",
        Path("./labels.json"),
        script_dir / "labels.json",
    ])

    seen = set()
    for candidate in candidates:
        try:
            candidate = candidate.expanduser().resolve()
        except Exception:
            candidate = Path(candidate)
        if str(candidate) in seen:
            continue
        seen.add(str(candidate))
        if candidate.exists():
            print(f"[videomae] Using labels file: {candidate}")
            return candidate

    print("[videomae] Tried these label paths:")
    for candidate in candidates:
        print(f"  - {candidate}")
    return None


def _read_videomae_classes():
    """Read class names from labels.json.

    Supports:
      {"0": "normal", "1": "falling"}
      ["normal", "falling"]
      {"id2label": {"0": "normal", "1": "falling"}}
      {"label2id": {"normal": 0, "falling": 1}}
    """
    labels_path = _resolve_videomae_labels_path()
    if labels_path is None:
        print("[videomae] No labels.json found; class names will use class_0, class_1, ...")
        return None

    try:
        raw = json.loads(labels_path.read_text(encoding="utf-8"))

        # HuggingFace/checkpoint style: {"id2label": {"0": "normal", ...}}
        if isinstance(raw, dict) and isinstance(raw.get("id2label"), dict):
            raw = raw["id2label"]

        if isinstance(raw, dict) and isinstance(raw.get("label2id"), dict):
            label2id = raw["label2id"]
            pairs = sorted(label2id.items(), key=lambda kv: int(kv[1]))
            classes = [str(label) for label, _idx in pairs]
            print(f"[videomae] Loaded {len(classes)} labels from label2id: {classes}")
            return classes

        if isinstance(raw, dict):
            # Supports {"0": "falling", ...}
            numeric_keys = [k for k in raw.keys() if str(k).isdigit()]
            if numeric_keys:
                keys = sorted(numeric_keys, key=lambda x: int(x))
                classes = [str(raw[k]) for k in keys]
                print(f"[videomae] Loaded {len(classes)} labels: {classes}")
                return classes

            # Supports {"normal": 0, "falling": 1}
            if all(isinstance(v, int) or str(v).isdigit() for v in raw.values()):
                pairs = sorted(raw.items(), key=lambda kv: int(kv[1]))
                classes = [str(label) for label, _idx in pairs]
                print(f"[videomae] Loaded {len(classes)} labels from name->id mapping: {classes}")
                return classes

        if isinstance(raw, list):
            classes = [str(x) for x in raw]
            print(f"[videomae] Loaded {len(classes)} labels: {classes}")
            return classes

        print(f"[videomae] Unsupported labels.json format in {labels_path}: {type(raw)}")
    except Exception as e:
        print(f"[videomae] Failed to read labels file {labels_path}: {e}")

    return None


def _get_videomae_input_size(model_path, fallback=VIDEOMAE_INPUT_SIZE):
    """Read H/W from MERA input_desc.json if available."""
    desc = Path(model_path) / "model" / "input_desc.json"
    if desc.exists():
        try:
            data = json.loads(desc.read_text(encoding="utf-8"))
            # Common key used by VideoMAE deployments.
            for key in ("pixel_values", "input", "input.1"):
                if key in data:
                    shape = data[key][0]
                    # Usually [T, C, H, W] or [1, T, C, H, W]
                    return int(shape[-2]), int(shape[-1])
        except Exception as e:
            print(f"[videomae] Could not parse input_desc.json: {e}")
    return fallback, fallback


def _get_videomae_predictor():
    """Lazy-load a MERA-deployed VideoMAE model."""
    global _videomae_predictor, _videomae_classes, _videomae_input_size
    if _videomae_predictor is not None:
        return _videomae_predictor, _videomae_classes, _videomae_input_size

    model_path = _resolve_videomae_model_path()
    if not model_path.exists():
        raise RuntimeError(f"VideoMAE model path not found: {model_path}")

    import mera
    from mera_models.utils import get_target, get_device_target

    print(f"[videomae] running inference on MERA {VIDEOMAE_TARGET} using {model_path}...")
    ip1 = mera.load_mera_deployment(str(model_path), target=get_target(VIDEOMAE_TARGET))
    predictor = ip1.get_runner(
        device_target=get_device_target(VIDEOMAE_DEVICE),
        device_ids=VIDEOMAE_DEVICE_IDS,
    )

    classes = _read_videomae_classes()
    input_size = _get_videomae_input_size(model_path)
    _videomae_predictor = predictor
    _videomae_classes = classes
    _videomae_input_size = input_size
    print(f"[videomae] VideoMAE model loaded and ready. input={input_size[1]}x{input_size[0]} num_frames={VIDEOMAE_NUM_FRAMES}")
    return _videomae_predictor, _videomae_classes, _videomae_input_size


def _videomae_preprocess_frames(frames, input_size):
    """BGR frames -> VideoMAE tensor, matching webcam.py preprocessing closely."""
    height, width = input_size
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
    processed = []
    for frame in frames:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        norm = (resized - mean) / std
        chw = np.transpose(norm, (2, 0, 1)).astype(np.float32)
        processed.append(chw)
    return np.stack(processed, axis=0).astype(np.float32)


def _videomae_predict(frames, predictor, classes, input_size):
    inp = _videomae_preprocess_frames(frames, input_size)
    runner = predictor.set_input(inp).run()
    logits = runner.get_outputs()[0]
    arr = np.array(logits).astype(np.float32)
    if arr.ndim == 2:
        arr = arr[0]
    arr = arr.reshape(-1)
    arr = arr - float(np.max(arr))
    probs = np.exp(arr)
    probs = probs / (float(np.sum(probs)) + 1e-8)
    k = min(VIDEOMAE_TOP_K, probs.shape[0])
    indices = np.argsort(-probs)[:k]

    # Do not throw away valid labels just because the model has more outputs
    # than labels.json. Use custom labels where available and class_i only for
    # missing indices.
    labels = []
    for i in range(probs.shape[0]):
        if classes is not None and i < len(classes):
            labels.append(str(classes[i]))
        else:
            labels.append(f"class_{i}")

    return [(labels[int(i)], float(probs[int(i)])) for i in indices]


def draw_videomae_overlay(frame, preds=None, latency_ms=0.0, buffered=0, needed=VIDEOMAE_NUM_FRAMES, loading=False):
    """Overlay VideoMAE top predictions on the live frame, based on webcam.py."""
    preds = preds or []
    h, w = frame.shape[:2]
    panel = frame.copy()
    panel_h = 40 + 28 * max(len(preds), 1)
    cv2.rectangle(panel, (0, 0), (w, panel_h), (0, 0, 0), -1)
    out = cv2.addWeighted(panel, 0.55, frame, 0.45, 0)

    if loading:
        status = "VideoMAE loading model..."
    elif buffered < needed:
        status = f"VideoMAE buffering {buffered}/{needed} frames"
    else:
        status = f"VideoMAE inference: {latency_ms:.0f} ms"
    cv2.putText(out, status, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 1, cv2.LINE_AA)

    bar_y = 48
    for rank, (label, score) in enumerate(preds):
        color = (0, 200, 80) if rank == 0 else (80, 140, 210)
        bar_w = int(max(0.0, min(1.0, float(score))) * (w // 2))
        cv2.rectangle(out, (8, bar_y), (8 + bar_w, bar_y + 18), color, -1)
        cv2.putText(out, f"{label}  {score:.1%}", (8 + bar_w + 6, bar_y + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
        bar_y += 28
    return out


def _videomae_worker_loop(frame_queue, result_queue):
    print("[videomae] Persistent VideoMAE worker starting...")
    try:
        predictor, classes, input_size = _get_videomae_predictor()
    except Exception as e:
        msg = f"[videomae] VideoMAE load error: {e}"
        print(msg)
        try:
            result_queue.put_nowait({"status": "error", "message": msg})
        except Exception:
            pass
        return

    print("[videomae] Persistent VideoMAE worker ready.")
    while True:
        try:
            item = frame_queue.get(timeout=2)
        except queue.Empty:
            continue

        if item is None:
            break

        latest_item = item
        while True:
            try:
                newer = frame_queue.get_nowait()
                if newer is None:
                    return
                latest_item = newer
            except queue.Empty:
                break

        try:
            frames = latest_item.get("frames", []) if isinstance(latest_item, dict) else latest_item
            buffered = len(frames)
            if buffered < VIDEOMAE_NUM_FRAMES:
                meta = {
                    "status": "ok",
                    "message": f"VideoMAE buffering {buffered}/{VIDEOMAE_NUM_FRAMES} frames",
                    "preds": [],
                    "latency_ms": 0.0,
                    "buffered": buffered,
                    "needed": VIDEOMAE_NUM_FRAMES,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                }
            else:
                t0 = time()
                preds = _videomae_predict(frames[-VIDEOMAE_NUM_FRAMES:], predictor, classes, input_size)
                latency_ms = (time() - t0) * 1000.0
                top_label, top_score = preds[0] if preds else ("unknown", 0.0)
                meta = {
                    "status": "ok",
                    "message": f"VideoMAE: {top_label} {top_score:.1%}",
                    "preds": preds,
                    "latency_ms": round(float(latency_ms), 1),
                    "buffered": buffered,
                    "needed": VIDEOMAE_NUM_FRAMES,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                }
            while not result_queue.empty():
                try:
                    result_queue.get_nowait()
                except queue.Empty:
                    break
            result_queue.put_nowait(meta)
        except Exception as e:
            msg = f"[videomae] VideoMAE inference error: {e}"
            print(msg)
            try:
                result_queue.put_nowait({"status": "error", "message": msg, "updated_at": datetime.now(timezone.utc).isoformat()})
            except Exception:
                pass


def start_videomae_worker():
    frame_q = mp.Queue(maxsize=1)
    result_q = mp.Queue(maxsize=1)
    proc = mp.Process(target=_videomae_worker_loop, args=(frame_q, result_q), daemon=True)
    proc.start()
    return proc, frame_q, result_q


def stop_videomae_worker(proc, frame_q):
    stop_detr_worker(proc, frame_q)


def submit_videomae_clip(frame_q, frames):
    if frame_q is None:
        return False
    payload = {"frames": [f.copy() for f in frames[-VIDEOMAE_NUM_FRAMES:]]}
    try:
        if frame_q.full():
            try:
                frame_q.get_nowait()
            except queue.Empty:
                pass
        frame_q.put_nowait(payload)
        return True
    except queue.Full:
        return False


def collect_videomae_result(proc, q):
    return collect_detr_result(proc, q)

# ---------------------------------------------------------------------------
# Inference worker process
# ---------------------------------------------------------------------------

def _inference_worker(frame_queue: mp.Queue, result_queue: mp.Queue, partial_queue: mp.Queue, heartbeat: mp.Value, max_tokens: int):
    """
    Worker receives:
      (source_mode, prompt_text, inference_frame, original_frame, buffer_frames)

    Worker returns final result through result_queue:
      (source_mode, caption, original_frame, buffer_frames, visual_encoding)

    Worker also streams partial captions through partial_queue:
      (source_mode, partial_caption)
    """
    max_tokens = clamp_max_tokens(max_tokens)
    print(f"[worker] Initializing VLM with max_tokens={max_tokens}")
    demo_model.initialize(**build_model_kwargs(max_tokens))

    import inference_2 as _m

    _orig_post = _m._post_process_logits
    _orig_sig  = inspect.signature(_orig_post)
    _orig_temp_default = _orig_sig.parameters["temperature"].default

    def _heartbeat_post(logits, temperature=_orig_temp_default):
        with heartbeat.get_lock():
            heartbeat.value = time()
        return _orig_post(logits, temperature)

    _m._post_process_logits = _heartbeat_post

    while True:
        try:
            item = frame_queue.get(timeout=2)
        except queue.Empty:
            continue

        if item is None:
            break

        source_mode, prompt_text, inference_frame, original_frame, buffer_frames = item

        with heartbeat.get_lock():
            heartbeat.value = time()

        t0 = time()
        visual_encoding = None

        def _send_partial(partial_caption):
            with heartbeat.get_lock():
                heartbeat.value = time()
            payload = (source_mode, str(partial_caption or ""))
            try:
                # Keep the newest partial caption only. The live page polls state,
                # so old partials are not useful.
                while not partial_queue.empty():
                    try:
                        partial_queue.get_nowait()
                    except queue.Empty:
                        break
                partial_queue.put_nowait(payload)
            except Exception:
                pass

        try:
            result = demo_model.run_inference(
                inference_frame,
                prompt_text,
                return_visual_encoding=True,
                token_callback=_send_partial,
            )
            caption, visual_encoding = result
        except Exception as e:
            caption = f"[error: {e}]"
            print(f"Worker inference error: {e}")

        print(f"Caption : {caption}")
        print(f"Latency : {time() - t0:.2f}s")

        payload = (source_mode, caption, original_frame, buffer_frames, visual_encoding)
        try:
            result_queue.put_nowait(payload)
        except queue.Full:
            try:
                result_queue.get_nowait()
            except queue.Empty:
                pass
            result_queue.put_nowait(payload)


def _restart_worker(frame_queue, result_queue, partial_queue, heartbeat, max_tokens):
    max_tokens = clamp_max_tokens(max_tokens)
    print(f"[main] Restarting inference worker with max_tokens={max_tokens}...")
    w = mp.Process(
        target=_inference_worker,
        args=(frame_queue, result_queue, partial_queue, heartbeat, max_tokens),
        daemon=True,
    )
    w.start()
    return w


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main():
    frame_queue  = mp.Queue(maxsize=1)
    result_queue = mp.Queue(maxsize=1)
    partial_queue = mp.Queue(maxsize=8)
    heartbeat    = mp.Value("d", time())

    stream_server = start_mjpeg_stream_server()

    current_settings = read_requested_settings()
    current_prompt = current_settings["prompt"]
    current_max_tokens = current_settings["max_tokens"]
    current_model = read_requested_model()
    worker = None
    detr_proc = None
    detr_frame_queue = None
    detr_result_queue = None
    dino_proc = None
    dino_frame_queue = None
    dino_result_queue = None
    videomae_proc = None
    videomae_frame_queue = None
    videomae_result_queue = None

    if current_model == "internvl3":
        worker = _restart_worker(frame_queue, result_queue, partial_queue, heartbeat, current_max_tokens)
    elif current_model == "detr":
        detr_proc, detr_frame_queue, detr_result_queue = start_detr_worker()
    elif current_model == "dino":
        dino_proc, dino_frame_queue, dino_result_queue = start_dino_worker()
    elif current_model == "videomae":
        videomae_proc, videomae_frame_queue, videomae_result_queue = start_videomae_worker()

    input_mode = read_requested_input_mode()
    try:
        cap, input_mode, video_source, window_title = open_capture_for_mode(input_mode)
        configure_capture_for_model(cap, current_model)
        minimise_opencv_window(window_title, force=True)
    except Exception as e:
        print(f"Error: {e}")
        if worker is not None:
            worker.terminate()
        return

    fps, frame_buffer = reset_runtime_for_new_source(cap)
    current_video_source = str(video_source)

    caption        = ""
    is_inferencing = False
    last_sent      = time()
    frame_count    = 0
    fps_timer      = time()
    last_live_write = 0.0
    latest_detr_detections = []  # Latest DETR boxes drawn onto the live stream
    latest_dino_heatmap = None
    latest_dino_bbox = None
    latest_dino_max_sim = None
    latest_dino_query_thumb = None
    dino_query_ready = False
    dino_threshold = DINO_THRESHOLD
    dino_show_heatmap = DINO_SHOW_HEATMAP
    last_dino_frame_time = 0.0
    last_stream_time = 0.0
    videomae_clip_buffer = deque(maxlen=VIDEOMAE_NUM_FRAMES)
    latest_videomae_preds = []
    latest_videomae_latency_ms = 0.0
    videomae_frame_i = 0

    while True:
        current_settings = read_requested_settings()
        current_prompt = current_settings["prompt"]
        requested_max_tokens = current_settings["max_tokens"]

        if requested_max_tokens != current_max_tokens:
            print(f"[main] max_tokens changed: {current_max_tokens} -> {requested_max_tokens}")
            print("[main] Stopping current inference worker immediately so the new max_tokens takes effect.")

            # Drop queued work/results from the old token setting.
            while not frame_queue.empty():
                try:
                    frame_queue.get_nowait()
                except queue.Empty:
                    break
            while not result_queue.empty():
                try:
                    result_queue.get_nowait()
                except queue.Empty:
                    break
            while not partial_queue.empty():
                try:
                    partial_queue.get_nowait()
                except queue.Empty:
                    break

            # Kill the old worker even if it is currently inferencing.
            # Otherwise the old max_tokens value can keep running until the old inference finishes.
            if worker is not None:
                worker.terminate()
                worker.join(timeout=3)

            current_max_tokens = requested_max_tokens
            worker = _restart_worker(frame_queue, result_queue, partial_queue, heartbeat, current_max_tokens) if current_model == "internvl3" else None

            is_inferencing = False
            caption = f"Max tokens updated to {current_max_tokens}. Waiting for next inference..."
            configure_capture_for_model(cap, current_model)
            last_sent = 0.0
            with heartbeat.get_lock():
                heartbeat.value = time()


        requested_model = read_requested_model()
        if requested_model != current_model:
            print(f"[main] Switching inference model: {current_model} -> {requested_model}")

            is_inferencing = False
            while not frame_queue.empty():
                try:
                    frame_queue.get_nowait()
                except queue.Empty:
                    break
            while not result_queue.empty():
                try:
                    result_queue.get_nowait()
                except queue.Empty:
                    break
            while not partial_queue.empty():
                try:
                    partial_queue.get_nowait()
                except queue.Empty:
                    break

            if worker is not None:
                worker.terminate()
                worker.join(timeout=3)
                worker = None

            stop_detr_worker(detr_proc, detr_frame_queue)
            stop_dino_worker(dino_proc, dino_frame_queue)
            stop_videomae_worker(videomae_proc, videomae_frame_queue)
            detr_proc = None
            detr_frame_queue = None
            detr_result_queue = None
            dino_proc = None
            dino_frame_queue = None
            dino_result_queue = None
            videomae_proc = None
            videomae_frame_queue = None
            videomae_result_queue = None
            latest_detr_detections = []
            latest_dino_heatmap = None
            latest_dino_bbox = None
            latest_dino_max_sim = None
            latest_dino_query_thumb = None
            dino_query_ready = False
            dino_threshold = DINO_THRESHOLD
            dino_show_heatmap = DINO_SHOW_HEATMAP
            last_dino_frame_time = 0.0
            last_stream_time = 0.0
            videomae_clip_buffer.clear()
            latest_videomae_preds = []
            latest_videomae_latency_ms = 0.0
            videomae_frame_i = 0

            current_model = requested_model
            if current_model == "internvl3":
                worker = _restart_worker(frame_queue, result_queue, partial_queue, heartbeat, current_max_tokens)
                caption = "Switched to InternVL3. Waiting for next inference..."
            elif current_model == "detr":
                detr_proc, detr_frame_queue, detr_result_queue = start_detr_worker()
                caption = ""
            elif current_model == "dino":
                dino_proc, dino_frame_queue, dino_result_queue = start_dino_worker()
                caption = "Switched to DINOv3. Point camera at object and press SPACE to capture query."
            elif current_model == "videomae":
                videomae_proc, videomae_frame_queue, videomae_result_queue = start_videomae_worker()
                caption = f"Switched to VideoMAE. Buffering {VIDEOMAE_NUM_FRAMES} frames..."
            configure_capture_for_model(cap, current_model)
            last_sent = 0.0
            with heartbeat.get_lock():
                heartbeat.value = time()

        # Dashboard tab switching controls this file:
        #   /, /live  -> live webcam
        #   /demo-video -> stored fire demo video
        requested_mode = read_requested_input_mode()
        requested_video_source = read_requested_demo_video_path() if requested_mode == "demo" else str(config.get("webcam_index", 0))

        if requested_mode != input_mode or str(requested_video_source) != str(current_video_source):
            print(f"[main] Switching source: {input_mode}/{current_video_source} -> {requested_mode}/{requested_video_source}")

            # Drop any stale inference result from the old source.
            is_inferencing = False
            while not frame_queue.empty():
                try:
                    frame_queue.get_nowait()
                except queue.Empty:
                    break
            while not result_queue.empty():
                try:
                    result_queue.get_nowait()
                except queue.Empty:
                    break
            while not partial_queue.empty():
                try:
                    partial_queue.get_nowait()
                except queue.Empty:
                    break

            # Stop any inference currently running on the old source.
            if worker is not None:
                worker.terminate()
                worker.join(timeout=3)
            stop_detr_worker(detr_proc, detr_frame_queue)
            stop_dino_worker(dino_proc, dino_frame_queue)
            stop_videomae_worker(videomae_proc, videomae_frame_queue)
            detr_proc = None
            detr_frame_queue = None
            detr_result_queue = None
            dino_proc = None
            dino_frame_queue = None
            dino_result_queue = None
            videomae_proc = None
            videomae_frame_queue = None
            videomae_result_queue = None
            latest_detr_detections = []
            latest_dino_heatmap = None
            latest_dino_bbox = None
            latest_dino_max_sim = None
            latest_dino_query_thumb = None
            dino_query_ready = False
            dino_threshold = DINO_THRESHOLD
            dino_show_heatmap = DINO_SHOW_HEATMAP
            last_dino_frame_time = 0.0
            last_stream_time = 0.0
            worker = _restart_worker(frame_queue, result_queue, partial_queue, heartbeat, current_max_tokens) if current_model == "internvl3" else None
            if current_model == "detr":
                detr_proc, detr_frame_queue, detr_result_queue = start_detr_worker()
            elif current_model == "dino":
                dino_proc, dino_frame_queue, dino_result_queue = start_dino_worker()
            elif current_model == "videomae":
                videomae_proc, videomae_frame_queue, videomae_result_queue = start_videomae_worker()

            cap.release()
            try:
                cv2.destroyWindow(window_title)
            except Exception:
                pass
            try:
                cap, input_mode, video_source, window_title = open_capture_for_mode(requested_mode)
                configure_capture_for_model(cap, current_model)
                minimise_opencv_window(window_title, force=True)
                current_video_source = str(video_source)
                fps, frame_buffer = reset_runtime_for_new_source(cap)
                caption = ""
                last_sent = time()
                frame_count = 0
                fps_timer = time()
            except Exception as e:
                print(f"Error switching source: {e}")
                # If demo fails, fall back to live webcam.
                cap, input_mode, video_source, window_title = open_capture_for_mode("live")
                configure_capture_for_model(cap, current_model)
                minimise_opencv_window(window_title, force=True)
                current_video_source = str(video_source)
                fps, frame_buffer = reset_runtime_for_new_source(cap)
                caption = ""

        # In DINO mode, throttle BOTH live camera and demo video processing to 15 FPS.
        # This keeps the raw video, DINO inference snapshots, overlay drawing, and
        # dashboard MJPEG stream on the same cadence, reducing overlay lag.
        if current_model == "dino":
            elapsed = time() - last_dino_frame_time
            if elapsed < DINO_FRAME_PERIOD:
                sleep(DINO_FRAME_PERIOD - elapsed)
            last_dino_frame_time = time()

        ret, frame = cap.read()

        if input_mode == "demo" and current_model != "dino":
            video_fps = cap.get(cv2.CAP_PROP_FPS)

            if video_fps and video_fps > 1:
                sleep(1.0 / video_fps)

        if not ret:
            if input_mode == "demo":
                # Loop video forever
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = cap.read()

                if not ret:
                    print("Error: Demo video ended and could not restart.")
                    break
            else:
                print("Error: Can't receive frame. Exiting ...")
                break

        now = time()
        frame_buffer.append(frame.copy())
        if current_model == "videomae":
            videomae_clip_buffer.append(frame.copy())

        # --- update MJPEG stream frame for /video_feed
        # This is what actually feeds http://127.0.0.1:9001/video_feed.
        # Without this, curl/browser connects but waits forever because no JPEG frame is available.
        # In DETR mode, draw the latest boxes directly on the current live frame.
        # Detection happens every DETR_INTERVAL seconds, but the video itself stays live.
        stream_frame = frame
        if current_model == "detr":
            stream_frame = letterbox(frame.copy(), size=480)
            stream_frame = draw_detr_detections(stream_frame, latest_detr_detections)
        elif current_model == "dino":
            # Do NOT letterbox DINO frames. Letterboxing adds black bars to the
            # query/inference image, which can confuse DINO similarity matching.
            stream_frame = frame.copy()
            stream_frame = draw_dino_overlay(
                stream_frame, latest_dino_heatmap if dino_show_heatmap else None, latest_dino_bbox, latest_dino_max_sim,
                latest_dino_query_thumb, dino_query_ready, dino_threshold
            )
        elif current_model == "videomae":
            stream_frame = draw_videomae_overlay(
                frame.copy(), latest_videomae_preds, latest_videomae_latency_ms,
                len(videomae_clip_buffer), VIDEOMAE_NUM_FRAMES,
                loading=(videomae_proc is not None and not latest_videomae_preds and len(videomae_clip_buffer) == 0),
            )

        if current_model == "dino":
            # Cap the dashboard stream to the same 15 FPS as the DINO processing loop.
            # The browser keeps displaying the latest frame between updates.
            if now - last_stream_time >= DINO_FRAME_PERIOD:
                update_mjpeg_stream_frame(stream_frame)
                last_stream_time = now
        else:
            update_mjpeg_stream_frame(stream_frame)

        # --- FPS counter
        frame_count += 1
        if now - fps_timer >= 1.0:
            fps = int(frame_count / (now - fps_timer))
            frame_count = 0
            fps_timer = now

            # Resize rolling buffer if FPS estimate changes a lot.
            target_len = int(max(5, fps or 15) * config["clip_seconds"])
            if target_len != frame_buffer.maxlen:
                old_frames = list(frame_buffer)[-target_len:]
                frame_buffer = deque(old_frames, maxlen=target_len)

        # --- collect partial InternVL3 tokens while the worker is still generating
        try:
            while True:
                partial_mode, partial_caption = partial_queue.get_nowait()

                # Ignore stale partials from previous live/demo source.
                if partial_mode != input_mode or current_model != "internvl3":
                    continue

                caption = str(partial_caption or "")
                update_dashboard_frame_state(
                    frame, caption, fps, is_inferencing,
                    input_mode, current_prompt, current_max_tokens, current_model,
                    caption_is_partial=True,
                )
                last_live_write = time()
        except queue.Empty:
            pass
        except Exception as e:
            print(f"[main] Partial caption handling error: {e}")

        # --- collect result if InternVL3 worker finished
        try:
            result_mode, new_caption, captioned_frame, caption_buffer, visual_encoding = result_queue.get_nowait()
            is_inferencing = False

            # Ignore stale result from the old source after switching live/demo.
            if result_mode != input_mode:
                print(f"[main] Ignoring stale {result_mode} inference result while current mode is {input_mode}")
            else:
                caption = str(new_caption or "No caption returned.")
                print(f"[main] InternVL3 caption ready for dashboard: {caption}")

                # Update live caption immediately, before slower Kafka/video work.
                update_dashboard_frame_state(
                    frame, caption, fps, is_inferencing,
                    input_mode, current_prompt, current_max_tokens, current_model,
                    caption_is_partial=False,
                )
                last_live_write = time()

                msg = None
                try:
                    msg = send_msg(caption, captioned_frame, fps, caption_buffer)
                except Exception as e:
                    print(f"Failed to send message/video, but live caption was kept: {e}")

                # Save the InternVL3 visual encoding even if Kafka/video upload fails.
                save_visual_encoding(
                    visual_encoding,
                    caption,
                    current_prompt,
                    input_mode,
                    msg=msg,
                    frame_image=captioned_frame,
                )
        except queue.Empty:
            pass
        except Exception as e:
            is_inferencing = False
            caption = f"InternVL3 result handling error: {e}"
            print(caption)

        # --- if the InternVL3 worker died, do not leave the dashboard stuck on "inferencing"
        if current_model == "internvl3" and is_inferencing and worker is not None and not worker.is_alive():
            is_inferencing = False
            caption = "InternVL3 worker stopped before returning a caption. Restarting on next snapshot..."
            print(f"[main] {caption}")
            worker.join(timeout=1)
            worker = None
            last_sent = 0.0

        # --- collect DETR result if the DETR child process finished
        if current_model == "detr" and detr_proc is not None:
            result = collect_detr_result(detr_proc, detr_result_queue)
            if result is not None:
                is_inferencing = False

                if result.get("status") == "ok":
                    caption = ""
                    latest_detr_detections = result.get("detections", []) or []
                else:
                    caption = result.get("message", "DETR inference failed or timed out. Check the camera terminal.")
                    latest_detr_detections = []

                update_dashboard_frame_state(
                    frame, caption, fps, is_inferencing,
                    input_mode, current_prompt, current_max_tokens, current_model
                )
                last_live_write = time()

        # --- collect DINO result if the DINO child process finished
        if current_model == "dino" and dino_proc is not None:
            result = collect_dino_result(dino_proc, dino_result_queue)
            if result is not None:
                is_inferencing = False

                if result.get("status") == "ok":
                    latest_dino_heatmap = result.get("heatmap")
                    latest_dino_bbox = result.get("bbox")
                    latest_dino_max_sim = result.get("max_sim")
                    if result.get("query_thumb") is not None:
                        latest_dino_query_thumb = result.get("query_thumb")
                    dino_query_ready = bool(result.get("query_ready", dino_query_ready))
                    caption = result.get("message", "DINOv3 similarity updated.")
                else:
                    caption = result.get("message", "DINO inference failed or timed out. Check the camera terminal.")
                    latest_dino_heatmap = None
                    latest_dino_bbox = None
                    latest_dino_max_sim = None
                    latest_dino_query_thumb = None
                    dino_query_ready = False

                update_dashboard_frame_state(
                    frame, caption, fps, is_inferencing,
                    input_mode, current_prompt, current_max_tokens, current_model
                )
                last_live_write = time()

        # --- collect VideoMAE result if the VideoMAE child process finished
        if current_model == "videomae" and videomae_proc is not None:
            result = collect_videomae_result(videomae_proc, videomae_result_queue)
            if result is not None:
                is_inferencing = False
                if result.get("status") == "ok":
                    latest_videomae_preds = result.get("preds", []) or []
                    latest_videomae_latency_ms = float(result.get("latency_ms", 0.0) or 0.0)
                    caption = result.get("message", "VideoMAE updated.")
                else:
                    latest_videomae_preds = []
                    latest_videomae_latency_ms = 0.0
                    caption = result.get("message", "VideoMAE inference failed or timed out. Check the camera terminal.")

                update_dashboard_frame_state(
                    frame, caption, fps, is_inferencing,
                    input_mode, current_prompt, current_max_tokens, current_model
                )
                last_live_write = time()

        # --- DINO controls from Chrome dashboard (SPACE, R, upload, +, - equivalent)
        if current_model == "dino":
            dino_control = read_dino_control_command()
            dino_cmd = dino_control.get("cmd") if isinstance(dino_control, dict) else dino_control

            if dino_cmd in {"capture_query", "recapture_query"}:
                if dino_proc is None or not dino_proc.is_alive():
                    dino_proc, dino_frame_queue, dino_result_queue = start_dino_worker()
                # Use the raw frame for DINO query capture. No letterbox / black bars.
                dino_inference_frame = frame.copy()
                if submit_dino_command(
                    dino_frame_queue, "capture_query", dino_inference_frame,
                    threshold=dino_threshold, min_sim=DINO_MIN_SIM, heatmap=dino_show_heatmap,
                ):
                    latest_dino_heatmap = None
                    latest_dino_bbox = None
                    latest_dino_max_sim = None
                    dino_query_ready = False
                    caption = "Building DINO query embedding from captured frame..."
                    is_inferencing = True
                    last_sent = time()
                    with heartbeat.get_lock():
                        heartbeat.value = time()
            elif dino_cmd == "upload_query":
                if dino_proc is None or not dino_proc.is_alive():
                    dino_proc, dino_frame_queue, dino_result_queue = start_dino_worker()
                query_image_path = dino_control.get("query_image_path", "") if isinstance(dino_control, dict) else ""
                if submit_dino_command(
                    dino_frame_queue, "upload_query", None,
                    threshold=dino_threshold, min_sim=DINO_MIN_SIM, heatmap=dino_show_heatmap,
                    query_image_path=query_image_path,
                ):
                    latest_dino_heatmap = None
                    latest_dino_bbox = None
                    latest_dino_max_sim = None
                    dino_query_ready = False
                    caption = "Building DINO query embedding from uploaded image..."
                    is_inferencing = True
                    last_sent = time()
                    with heartbeat.get_lock():
                        heartbeat.value = time()
            elif dino_cmd == "threshold_up":
                dino_threshold = min(dino_threshold + 0.02, 0.99)
                caption = f"DINO threshold increased to {dino_threshold:.2f}"
            elif dino_cmd == "threshold_down":
                dino_threshold = max(dino_threshold - 0.02, 0.01)
                caption = f"DINO threshold decreased to {dino_threshold:.2f}"
            elif dino_cmd == "toggle_heatmap":
                dino_show_heatmap = not dino_show_heatmap
                if not dino_show_heatmap:
                    latest_dino_heatmap = None
                caption = f"DINO heatmap {'ON' if dino_show_heatmap else 'OFF'}"

        # --- watchdog
        if is_inferencing:
            with heartbeat.get_lock():
                last_beat = heartbeat.value
            if now - last_beat > INFERENCE_TIMEOUT:
                print(f"[main] Worker stalled for {INFERENCE_TIMEOUT}s — restarting")
                if worker is not None:
                    worker.terminate()
                    worker.join(timeout=3)
                for q in (frame_queue, result_queue, partial_queue):
                    while not q.empty():
                        try:
                            q.get_nowait()
                        except queue.Empty:
                            break
                worker = _restart_worker(frame_queue, result_queue, partial_queue, heartbeat, current_max_tokens) if current_model == "internvl3" else None
                is_inferencing = False
                caption = "Worker restarted..."

        # --- dispatch a new snapshot every INFERENCE_INTERVAL seconds
        # The VLM gets one snapshot, but the dashboard gets the 5-second clip that contains it.
        current_interval = DETR_INTERVAL if current_model == "detr" else (DINO_INTERVAL if current_model == "dino" else (0.0 if current_model == "videomae" else INFERENCE_INTERVAL))
        if not is_inferencing and (now - last_sent) >= current_interval:
            try:
                if frame_queue.full():
                    frame_queue.get_nowait()

                inference_frame = letterbox(frame.copy(), size=480)
                buffer_copy = list(frame_buffer)

                if current_model == "internvl3":
                    if worker is None or not worker.is_alive():
                        worker = _restart_worker(frame_queue, result_queue, partial_queue, heartbeat, current_max_tokens)

                    frame_queue.put_nowait((input_mode, current_prompt, inference_frame, frame.copy(), buffer_copy))
                    is_inferencing = True
                    # Keep the previous real caption visible while the next InternVL3 inference runs.
                    # The right-side status already shows "inferencing".
                    if caption in {"", "Switched to InternVL3. Waiting for next inference..."}:
                        caption = ""
                    with heartbeat.get_lock():
                        heartbeat.value = now

                elif current_model == "detr":
                    # Start DETR on the exact same snapshot variable used by InternVL3,
                    # but do NOT block the main camera loop. This keeps /video_feed live.
                    if detr_proc is None or not detr_proc.is_alive():
                        detr_proc, detr_frame_queue, detr_result_queue = start_detr_worker()

                    submitted = submit_detr_snapshot(detr_frame_queue, inference_frame)
                    if submitted:
                        caption = ""
                        is_inferencing = True
                        with heartbeat.get_lock():
                            heartbeat.value = now

                elif current_model == "dino":
                    # Match webcam_highlight.py behavior: do not auto-capture query.
                    # SPACE/R captures query; only then do we run similarity search.
                    if dino_proc is None or not dino_proc.is_alive():
                        dino_proc, dino_frame_queue, dino_result_queue = start_dino_worker()

                    if dino_query_ready:
                        # Use the raw frame for DINO matching. No letterbox / black bars.
                        dino_inference_frame = frame.copy()
                        submitted = submit_dino_command(
                            dino_frame_queue, "infer", dino_inference_frame,
                            threshold=dino_threshold, min_sim=DINO_MIN_SIM, heatmap=dino_show_heatmap,
                        )
                        if submitted:
                            caption = "DINOv3 extracting visual similarity..."
                            is_inferencing = True
                            with heartbeat.get_lock():
                                heartbeat.value = now
                    else:
                        caption = "DINO waiting for query. Point camera at object and press SPACE."

                elif current_model == "videomae":
                    if videomae_proc is None or not videomae_proc.is_alive():
                        videomae_proc, videomae_frame_queue, videomae_result_queue = start_videomae_worker()

                    if len(videomae_clip_buffer) < VIDEOMAE_NUM_FRAMES:
                        caption = f"VideoMAE buffering {len(videomae_clip_buffer)}/{VIDEOMAE_NUM_FRAMES} frames"
                    else:
                        videomae_frame_i += 1
                        if videomae_frame_i % VIDEOMAE_STRIDE == 0:
                            submitted = submit_videomae_clip(videomae_frame_queue, list(videomae_clip_buffer))
                            if submitted:
                                caption = "VideoMAE running action recognition..."
                                is_inferencing = True
                                with heartbeat.get_lock():
                                    heartbeat.value = now

                last_sent = now
            except queue.Full:
                pass

        # --- update dashboard live view without reopening the webcam in FastAPI
        if now - last_live_write >= LIVE_WRITE_INTERVAL:
            update_dashboard_frame_state(
                frame, caption, fps, is_inferencing, input_mode,
                current_prompt, current_max_tokens, current_model,
                caption_is_partial=(current_model == "internvl3" and is_inferencing),
            )
            last_live_write = now

        # --- headless mode
        # No local OpenCV GUI is opened. The dashboard receives the stream through
        # http://127.0.0.1:9001/video_feed, and DINO commands come from the
        # dashboard keyboard/buttons via /tmp/agentic_camera_control/dino_control.json.

    try:
        frame_queue.put(None, timeout=2)
    except queue.Full:
        pass

    if worker is not None:
        worker.join(timeout=5)
    stop_detr_worker(detr_proc, detr_frame_queue)
    stop_dino_worker(dino_proc, dino_frame_queue)
    stop_videomae_worker(videomae_proc, videomae_frame_queue)
    cap.release()
    if stream_server is not None:
        stream_server.shutdown()
        stream_server.server_close()


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
