import base64
import json
import os
import shutil
import subprocess
import threading
import time
import urllib.request
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# Must be set before transformers/huggingface_hub are imported anywhere below
# (siglip_verifier.py) -- huggingface_hub reads these into module-level
# constants at import time, so setting them later has no effect. Forces
# AutoModel/AutoProcessor.from_pretrained() to resolve purely from this
# service's own models/ folder, never the network -- mirrors npu_handler's
# main.py, so the whole system is portable by copying models/ folders around,
# not by depending on a host-wide ~/.cache/huggingface.
os.environ.setdefault("HF_HUB_CACHE", "/app/models")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import cv2
import numpy as np

from unattended_object_algo import UnattendedObjectDetector, DetectorConfig
from siglip_verifier import SiglipVerifier, SiglipVerifierConfig
from config_loader import CONFIG

_cam_cfg = CONFIG["camera"]

CAPTURE_INTERVAL_SEC = float(os.environ.get("CAPTURE_INTERVAL_SEC", _cam_cfg.get("capture_interval_sec")))
CAMERA_DEVICE = os.environ.get("CAMERA_DEVICE", _cam_cfg.get("camera_device"))
TEST_MODE = os.environ.get("CAMERA_TEST_MODE", _cam_cfg.get("test_mode")).lower() in {"1", "true", "yes", "on"}
TEST_VIDEO_PATH = os.environ.get("TEST_VIDEO_PATH", _cam_cfg.get("test_video_path"))
SERVICE_PORT = int(os.environ.get("SERVICE_PORT", _cam_cfg.get("service_port")))
OVERLAY_STREAM_PORT = int(os.environ.get("OVERLAY_STREAM_PORT", _cam_cfg.get("overlay_stream_port")))
EVENT_HANDLER_URL = os.environ.get("EVENT_HANDLER_URL", _cam_cfg.get("event_handler_url"))
EVENT_HANDLER_CLIPS_URL = os.environ.get("EVENT_HANDLER_CLIPS_URL", _cam_cfg.get("event_handler_clips_url"))
NPU_HANDLER_URL = os.environ.get("NPU_HANDLER_URL", _cam_cfg.get("npu_handler_url"))
NPU_VIDEOMAE_URL = os.environ.get("NPU_VIDEOMAE_URL", _cam_cfg.get("npu_videomae_url"))
CLIPS_DIR = os.environ.get("CLIPS_DIR", _cam_cfg.get("clips_dir"))
OVERLAY_CLIPS_DIR = os.environ.get("OVERLAY_CLIPS_DIR", _cam_cfg.get("overlay_clips_dir"))
CLIP_FPS = float(os.environ.get("CLIP_FPS", _cam_cfg.get("clip_fps")))
CLIP_DURATION_SEC = float(os.environ.get("CLIP_DURATION_SEC", _cam_cfg.get("clip_duration_sec")))
CAPTURE_DELAY_SEC = float(os.environ.get("CAPTURE_DELAY_SEC", _cam_cfg.get("capture_delay_sec")))
CLIP_RETENTION_DAYS = float(os.environ.get("CLIP_RETENTION_DAYS", _cam_cfg.get("clip_retention_days")))
CAMERA_ID = os.environ.get("CAMERA_ID", "Camera02")
UPLOAD_TO_DASHBOARD = os.environ.get("UPLOAD_TO_DASHBOARD", "true").lower() in {"1", "true", "yes", "on"}
DASHBOARD_API_BASE_URL = os.environ.get("DASHBOARD_API_BASE_URL", "http://192.168.0.100/api").rstrip("/")
CAMERA_API_KEY = os.environ.get("CAMERA_API_KEY", "")
WARMUP_FRAMES = 5

_state_lock = threading.Lock()
_state = {"status": "starting", "last_update": None, "detail": {}}

_latest_frame_lock = threading.Lock()
_latest_frame_jpg = None

_latest_overlay_lock = threading.Lock()
_latest_overlay_clip_path = None

# TEST_MODE only: how far into TEST_VIDEO_PATH's own audio track the
# simulated live feed has "played", so each saved clip's muxed-in audio
# window advances in step with the looping video instead of always starting
# from 0:00 -- see mux_test_clip_audio / _probe_test_video_duration below.
_test_audio_cursor_sec = 0.0
_test_video_duration_sec = None

_det_cfg = CONFIG["detector"]
_clip_cfg = CONFIG["siglip_verifier"]
_verifier = None
if _clip_cfg.getboolean("enabled"):
    _verifier = SiglipVerifier(SiglipVerifierConfig(
        device=_clip_cfg.get("device"),
        model_name=_clip_cfg.get("model_name"),
        context_padding=_clip_cfg.getint("context_padding"),
        accept_threshold=_clip_cfg.getfloat("accept_threshold"),
    ))

_unattended_detector = UnattendedObjectDetector(DetectorConfig(
    kernel_size=_det_cfg.getint("kernel_size"),
    morph_iterations=_det_cfg.getint("morph_iterations"),
    canny_low=_det_cfg.getint("canny_low"),
    canny_high=_det_cfg.getint("canny_high"),
    diff_threshold=_det_cfg.getint("diff_threshold"),
    warmup_frames=_det_cfg.getint("warmup_frames"),
    offsets=tuple(int(x) for x in _det_cfg.get("offsets").split(",")),
    min_object_area=_det_cfg.getint("min_object_area"),
    max_object_area=_det_cfg.getint("max_object_area"),
    confirm_frames=_det_cfg.getint("confirm_frames"),
    centroid_tolerance=_det_cfg.getfloat("centroid_tolerance"),
    border_margin=_det_cfg.getint("border_margin"),
    max_aspect_ratio=_det_cfg.getfloat("max_aspect_ratio"),
    edge_close_kernel_size=_det_cfg.getint("edge_close_kernel_size"),
), verifier=_verifier)


def set_status(status: str, **detail):
    with _state_lock:
        _state["status"] = status
        _state["last_update"] = time.time()
        _state["detail"] = detail


def set_latest_frame(frame):
    """Stash the most recently captured frame (as jpg bytes) for /stream."""
    global _latest_frame_jpg
    ok, buf = cv2.imencode(".jpg", frame)
    if ok:
        with _latest_frame_lock:
            _latest_frame_jpg = buf.tobytes()


def save_overlay_clip(frames):
    """Assemble annotated frames (from event_handler's /overlay POST) into an
    mp4 and atomically swap it in as the file OVERLAY_STREAM_PORT's /stream
    serves for download -- kept separate from the raw live feed's
    SERVICE_PORT/stream so this bursty, clip-delayed content never interrupts
    the live view.
    """
    global _latest_overlay_clip_path
    if not frames:
        return
    os.makedirs(OVERLAY_CLIPS_DIR, exist_ok=True)
    # cv2.VideoWriter picks its muxer from the file extension, so the temp
    # name must still end in .mp4 -- a .tmp suffix makes it silently fail to
    # open (no exception, just no file), which then breaks the os.replace below.
    tmp_path = os.path.join(OVERLAY_CLIPS_DIR, "latest.tmp.mp4")
    final_path = os.path.join(OVERLAY_CLIPS_DIR, "latest.mp4")

    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(tmp_path, cv2.VideoWriter_fourcc(*"mp4v"), CLIP_FPS, (w, h))
    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()

    os.replace(tmp_path, final_path)  # atomic, so a concurrent GET never sees a partial file
    with _latest_overlay_lock:
        _latest_overlay_clip_path = final_path


def open_camera():
    if TEST_MODE:
        if not os.path.isfile(TEST_VIDEO_PATH):
            raise RuntimeError(f"CAMERA_TEST_MODE is on but no video found at {TEST_VIDEO_PATH}")
        cap = cv2.VideoCapture(TEST_VIDEO_PATH)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open test video at {TEST_VIDEO_PATH}")
        return cap

    cap = cv2.VideoCapture(CAMERA_DEVICE)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open camera at {CAMERA_DEVICE}")
    return cap


def capture_image(cap):
    ret, frame = cap.read()
    if not ret and TEST_MODE:
        # hit end of file -- loop back to the start so the file simulates a
        # continuous live feed instead of ending after one pass
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ret, frame = cap.read()
    if not ret:
        raise RuntimeError("Failed to read frame from camera")
    return frame


def warm_up_camera(cap):
    if TEST_MODE:
        return  # no auto-exposure to settle when reading from a file
    for _ in range(WARMUP_FRAMES):
        capture_image(cap)
        time.sleep(0.1)  # let auto-exposure settle


def _probe_test_video_duration():
    """ffprobe TEST_VIDEO_PATH's duration once, cached module-wide -- needed
    to know when the audio cursor should wrap back to 0 in step with the
    looping video (capture_image already loops the frames independently).
    """
    global _test_video_duration_sec
    if _test_video_duration_sec is not None:
        return _test_video_duration_sec
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", TEST_VIDEO_PATH],
        capture_output=True, timeout=10,
    )
    _test_video_duration_sec = float(result.stdout.strip())
    return _test_video_duration_sec


def mux_test_clip_audio(video_path, duration_sec):
    """TEST_MODE only: cv2.VideoWriter (used by save_clips) is video-only, so
    a clip built from TEST_VIDEO_PATH never carries its audio track even
    though the source file has one. Mux in the audio window starting at the
    current test-audio cursor, advance the cursor, and wrap via
    -stream_loop -1 on the audio input so a window crossing the end of the
    source file just continues from its start -- mirrors how capture_image
    loops the video frames for the same simulated live feed.
    """
    global _test_audio_cursor_sec
    start_sec = _test_audio_cursor_sec
    duration = _probe_test_video_duration()
    _test_audio_cursor_sec = (start_sec + duration_sec) % duration

    tmp_path = video_path + ".withaudio.tmp.mp4"
    try:
        result = subprocess.run(
            [
                "ffmpeg", "-v", "error", "-y",
                "-i", video_path,
                "-stream_loop", "-1", "-ss", str(start_sec), "-i", TEST_VIDEO_PATH,
                "-t", str(duration_sec),
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "copy", "-c:a", "aac", "-shortest",
                tmp_path,
            ],
            capture_output=True, timeout=30,
        )
        if result.returncode != 0:
            print(f"[camera] failed to mux test audio into clip: {result.stderr.decode(errors='replace')}")
            return
        os.replace(tmp_path, video_path)
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"[camera] failed to mux test audio into clip: {exc}")
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def save_clips(frames, prefix="clip", fps=None):
    """Write a sequence of frames to disk as a single mp4 clip. Returns the
    saved file path, or None if there are no frames to write.

    `fps` should be the *actual* rate the frames were captured at (real
    elapsed wall-clock seconds / frame count), not the configured CLIP_FPS --
    capture_loop's inner loop runs at whatever rate CAPTURE_INTERVAL_SEC's
    sleep actually achieves, which doesn't match CLIP_FPS, so stamping the
    container at CLIP_FPS made every saved clip play back in slow motion
    relative to how long the capture window really was. Falls back to
    CLIP_FPS only if the caller doesn't know the real rate.
    """
    if not frames:
        return None
    if not fps or fps <= 0:
        fps = CLIP_FPS
    date = time.strftime("%d_%m_%Y", time.localtime())
    os.makedirs(CLIPS_DIR + "/" + date, exist_ok=True)
    path = os.path.join(CLIPS_DIR, date, f"{prefix}_{int(time.time())}.mp4")


    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()

    if TEST_MODE:
        mux_test_clip_audio(path, len(frames) / fps)

    return path


def _encode_image_b64(image):
    ok, buf = cv2.imencode(".jpg", image)
    if not ok:
        raise RuntimeError("failed to encode image")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _post_json(url, payload, timeout=5):
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def send_frame_to_event_handler(frame, timeout=5):
    """POST a single captured frame to event_handler, which republishes it
    to Kafka and runs downstream detection.
    """
    return _post_json(EVENT_HANDLER_URL, {"image_b64": _encode_image_b64(frame)}, timeout=timeout)


def send_clip_to_event_handler(clip_path, timeout=10):
    """POST a saved MP4 clip to the local event_handler service."""
    with open(clip_path, "rb") as f:
        clip_b64 = base64.b64encode(f.read()).decode("ascii")
    return _post_json(
        EVENT_HANDLER_CLIPS_URL,
        {"clip_b64": clip_b64, "camera_id": CAMERA_ID},
        timeout=timeout,
    )


def upload_clip_to_dashboard(clip_path, event_id, recorded_at, timeout=30):
    """Upload an MP4 clip directly to the dashboard's GridFS ingest endpoint."""
    if not UPLOAD_TO_DASHBOARD:
        return {"status": "disabled"}
    if not CAMERA_API_KEY or CAMERA_API_KEY.startswith("REPLACE_WITH"):
        raise RuntimeError(
            "CAMERA_API_KEY is not configured. It must match "
            "CAMERA_INGEST_API_KEY on the dashboard computer."
        )

    boundary = f"----AgenticCameraBoundary{uuid.uuid4().hex}"
    filename = os.path.basename(clip_path)
    with open(clip_path, "rb") as f:
        clip_bytes = f.read()

    fields = {
        "camera_id": CAMERA_ID,
        "event_id": event_id,
        "recorded_at": recorded_at,
        "duration_seconds": str(CLIP_DURATION_SEC),
    }
    body = bytearray()
    for name, value in fields.items():
        body.extend(f"--{boundary}\r\n".encode())
        body.extend(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode())
        body.extend(str(value).encode())
        body.extend(b"\r\n")

    body.extend(f"--{boundary}\r\n".encode())
    body.extend(
        f'Content-Disposition: form-data; name="clip"; filename="{filename}"\r\n'.encode()
    )
    body.extend(b"Content-Type: video/mp4\r\n\r\n")
    body.extend(clip_bytes)
    body.extend(b"\r\n")
    body.extend(f"--{boundary}--\r\n".encode())

    request = urllib.request.Request(
        f"{DASHBOARD_API_BASE_URL}/ingest/clips",
        data=bytes(body),
        headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "X-Camera-Key": CAMERA_API_KEY,
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def send_image_to_npu(image, timeout=5):
    """Manual/debug helper: POST a frame straight to npu_handler instead of
    going through event_handler.
    """
    try:
        return _post_json(NPU_HANDLER_URL, {"image_b64": _encode_image_b64(image)}, timeout=timeout)
    except Exception as exc:
        return {"status": "error", "message": str(exc)}


def send_clip_to_npu(frames, timeout=5):
    """Manual/debug helper: POST a sequence of frames to npu_handler's
    clip-based route (VideoMAE action recognition).
    """
    try:
        frames_b64 = [_encode_image_b64(frame) for frame in frames]
        return _post_json(NPU_VIDEOMAE_URL, {"frames_b64": frames_b64}, timeout=timeout)
    except Exception as exc:
        return {"status": "error", "message": str(exc)}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            self._serve_health()
        elif self.path == "/stream":
            self._serve_stream()
        else:
            self.send_response(404)
            self.end_headers()

    def _serve_health(self):
        with _state_lock:
            body = json.dumps(_state).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _serve_stream(self):
        """MJPEG stream, viewable by pointing a browser at /stream."""
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        try:
            while True:
                with _latest_frame_lock:
                    jpg = _latest_frame_jpg
                if jpg is not None:
                    self.wfile.write(b"--frame\r\n")
                    self.wfile.write(b"Content-Type: image/jpeg\r\n")
                    self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii"))
                    self.wfile.write(jpg)
                    self.wfile.write(b"\r\n")
                time.sleep(max(CAPTURE_INTERVAL_SEC, 0.05))
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, *args):
        pass


class OverlayHandler(BaseHTTPRequestHandler):
    """Separate server (OVERLAY_STREAM_PORT) dedicated to the annotated
    clip frames npu_handler/event_handler push back -- kept off SERVICE_PORT
    so this bursty, clip-delayed feed never interrupts the raw live /stream.
    """

    def do_GET(self):
        if self.path != "/stream":
            self.send_response(404)
            self.end_headers()
            return

        with _latest_overlay_lock:
            path = _latest_overlay_clip_path
        if path is None or not os.path.exists(path):
            self.send_response(404)
            self.end_headers()
            return

        with open(path, "rb") as f:
            body = f.read()
        self.send_response(200)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Content-Disposition", 'attachment; filename="overlay_clip.mp4"')
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path != "/overlay":
            self.send_response(404)
            self.end_headers()
            return

        length = int(self.headers.get("Content-Length", 0))
        try:
            payload = json.loads(self.rfile.read(length))
            frames = []
            for frame_b64 in payload["frames_b64"]:
                buf = np.frombuffer(base64.b64decode(frame_b64), dtype=np.uint8)
                frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                if frame is not None:
                    frames.append(frame)
            save_overlay_clip(frames)
            print(f"[camera] received {len(frames)} overlay frames, saved to {OVERLAY_CLIPS_DIR}/latest.mp4")
            response = {"status": "success"}
            status_code = 200
        except Exception as exc:
            print(f"[camera] /overlay failed: {exc}")
            response = {"status": "error", "message": str(exc)}
            status_code = 400

        body = json.dumps(response).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def serve_http():
    server = ThreadingHTTPServer(("0.0.0.0", SERVICE_PORT), Handler)
    server.daemon_threads = True  # don't let a lingering /stream connection block shutdown
    print(f"[camera] listening on :{SERVICE_PORT} (GET /health, GET /stream)")
    server.serve_forever()


def serve_overlay_http():
    server = ThreadingHTTPServer(("0.0.0.0", OVERLAY_STREAM_PORT), OverlayHandler)
    server.daemon_threads = True
    print(f"[camera] overlay listening on :{OVERLAY_STREAM_PORT} (GET /stream, POST /overlay)")
    server.serve_forever()


def prune_old_clips(max_age_days=CLIP_RETENTION_DAYS):
    """Remove date folders (named %d_%m_%Y) under CLIPS_DIR older than max_age_days."""
    if not os.path.isdir(CLIPS_DIR):
        return
    cutoff = time.time() - max_age_days * 86400
    for folder in os.listdir(CLIPS_DIR):
        folder_path = os.path.join(CLIPS_DIR, folder)
        if not os.path.isdir(folder_path):
            continue
        try:
            folder_date = time.mktime(time.strptime(folder, "%d_%m_%Y"))
        except ValueError:
            continue
        if folder_date < cutoff:
            shutil.rmtree(folder_path)
            print(f"[camera] removed {folder_path} (older than {max_age_days} days)")


def capture_loop(cap):
    clips_saved = 0
    start_time = time.time()
    while True:
        frames = []
        clip_start = time.time()
        try:
            while time.time() - clip_start < CLIP_DURATION_SEC:
                frame = capture_image(cap)
                frames.append(frame)
                annotated, _unattended = _unattended_detector.process_frame(frame)
                set_latest_frame(annotated)
                time.sleep(CAPTURE_INTERVAL_SEC)

            elapsed = time.time() - clip_start
            actual_fps = len(frames) / elapsed if elapsed > 0 else CLIP_FPS
            path = save_clips(frames, prefix="clip", fps=actual_fps)
            event_id = f"{CAMERA_ID}-{int(time.time() * 1000)}"
            recorded_at = datetime.now(timezone.utc).isoformat()

            send_clip_to_event_handler(path)
            try:
                upload_result = upload_clip_to_dashboard(
                    path,
                    event_id=event_id,
                    recorded_at=recorded_at,
                )
                print(f"[camera] dashboard upload: {upload_result.get('status')}")
            except Exception as upload_exc:
                print(f"[camera] dashboard upload failed: {upload_exc}")

            clips_saved += 1
            set_status("running", clips_saved=clips_saved, last_clip=path, last_capture_at=time.time())
            print(f"[camera] saved {CLIP_DURATION_SEC}s clip to {path}")
            if time.time() - start_time > 24 * 3600:  # only prune once per day
                start_time = time.time()
                prune_old_clips()

        except Exception as exc:
            set_status("degraded", reason=str(exc))
            print(f"[camera] capture error: {exc}")

        if CAPTURE_DELAY_SEC > 0:
            # Keep the live /stream updating during the gap between clips --
            # these frames are shown and run through the unattended-object
            # detector like any other, just not accumulated into a clip.
            delay_start = time.time()
            while time.time() - delay_start < CAPTURE_DELAY_SEC:
                frame = capture_image(cap)
                annotated, _unattended = _unattended_detector.process_frame(frame)
                set_latest_frame(annotated)
                time.sleep(CAPTURE_INTERVAL_SEC)


def main():
    threading.Thread(target=serve_http, daemon=True).start()
    threading.Thread(target=serve_overlay_http, daemon=True).start()

    cap = open_camera()
    warm_up_camera(cap)
    if TEST_MODE:
        print(f"[camera] TEST_MODE: looping {TEST_VIDEO_PATH} as a simulated live feed")
    print(f"[camera] warmed up, capturing {CLIP_DURATION_SEC}s clips to {CLIPS_DIR} every {CAPTURE_INTERVAL_SEC}s per frame")

    try:
        capture_loop(cap)
    finally:
        cap.release()


if __name__ == "__main__":
    main()
