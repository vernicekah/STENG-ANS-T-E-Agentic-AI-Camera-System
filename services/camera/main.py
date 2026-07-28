import base64
import json
import os
import shutil
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

import cv2

from unattended_object_algo import UnattendedObjectDetector, DetectorConfig
from config_loader import CONFIG

CAPTURE_INTERVAL_SEC = float(os.environ.get("CAPTURE_INTERVAL_SEC", "1"))
CAMERA_DEVICE = os.environ.get("CAMERA_DEVICE", "/dev/video0")
SERVICE_PORT = int(os.environ.get("SERVICE_PORT", "8081"))
EVENT_HANDLER_URL = os.environ.get("EVENT_HANDLER_URL", "http://event_handler:8082/frames")
EVENT_HANDLER_CLIPS_URL = os.environ.get("EVENT_HANDLER_CLIPS_URL", "http://event_handler:8082/clips")
NPU_HANDLER_URL = os.environ.get("NPU_HANDLER_URL", "http://npu_handler:8084/infer/dino")
NPU_VIDEOMAE_URL = os.environ.get("NPU_VIDEOMAE_URL", "http://npu_handler:8084/infer/videomae")
CLIPS_DIR = os.environ.get("CLIPS_DIR", "/app/clips")
CLIP_FPS = float(os.environ.get("CLIP_FPS", "10"))
CLIP_DURATION_SEC = float(os.environ.get("CLIP_DURATION_SEC", "5"))
CLIP_RETENTION_DAYS = float(os.environ.get("CLIP_RETENTION_DAYS", "7"))
WARMUP_FRAMES = 5

_state_lock = threading.Lock()
_state = {"status": "starting", "last_update": None, "detail": {}}

_latest_frame_lock = threading.Lock()
_latest_frame_jpg = None

_det_cfg = CONFIG["detector"]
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
))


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


def open_camera():
    cap = cv2.VideoCapture(CAMERA_DEVICE)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open camera at {CAMERA_DEVICE}")
    return cap


def capture_image(cap):
    ret, frame = cap.read()
    if not ret:
        raise RuntimeError("Failed to read frame from camera")
    return frame


def warm_up_camera(cap):
    for _ in range(WARMUP_FRAMES):
        capture_image(cap)
        time.sleep(0.1)  # let auto-exposure settle


def save_clips(frames, prefix="clip"):
    """Write a sequence of frames to disk as a single mp4 clip. Returns the
    saved file path, or None if there are no frames to write.
    """
    if not frames:
        return None
    date = time.strftime("%d_%m_%Y", time.localtime())
    os.makedirs(CLIPS_DIR + "/" + date, exist_ok=True)
    path = os.path.join(CLIPS_DIR, date, f"{prefix}_{int(time.time())}.mp4")
    

    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), CLIP_FPS, (w, h))
    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()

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
    """POST a saved mp4 clip (as produced by save_clips) to event_handler,
    which republishes it to Kafka's clips topic.
    """
    with open(clip_path, "rb") as f:
        clip_b64 = base64.b64encode(f.read()).decode("ascii")
    return _post_json(EVENT_HANDLER_CLIPS_URL, {"clip_b64": clip_b64}, timeout=timeout)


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


def serve_http():
    server = HTTPServer(("0.0.0.0", SERVICE_PORT), Handler)
    print(f"[camera] listening on :{SERVICE_PORT} (GET /health, GET /stream)")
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

            path = save_clips(frames, prefix="clip")
            send_clip_to_event_handler(path)
            clips_saved += 1
            set_status("running", clips_saved=clips_saved, last_clip=path, last_capture_at=time.time())
            print(f"[camera] saved {CLIP_DURATION_SEC}s clip to {path}")
            if time.time() - start_time > 24 * 3600:  # only prune once per day
                start_time = time.time()
                prune_old_clips()

        except Exception as exc:
            set_status("degraded", reason=str(exc))
            print(f"[camera] capture error: {exc}")


def main():
    threading.Thread(target=serve_http, daemon=True).start()

    cap = open_camera()
    warm_up_camera(cap)
    print(f"[camera] warmed up, capturing {CLIP_DURATION_SEC}s clips to {CLIPS_DIR} every {CAPTURE_INTERVAL_SEC}s per frame")

    try:
        capture_loop(cap)
    finally:
        cap.release()


if __name__ == "__main__":
    main()
