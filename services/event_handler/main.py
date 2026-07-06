import base64
import json
import os
import signal
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

import cv2
from kafka import KafkaProducer

CAMERA_TOPIC = os.environ.get("CAMERA_TOPIC", "camera.frames")
CLIPS_TOPIC = os.environ.get("CLIPS_TOPIC", "camera.clips")
EVENTS_TOPIC = os.environ.get("EVENTS_TOPIC", "events.detected")
KAFKA_BOOTSTRAP_SERVERS = os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "event_broker:9092")
SERVICE_PORT = int(os.environ.get("SERVICE_PORT", "8082"))
NPU_HANDLER_URL = os.environ.get("NPU_HANDLER_URL", "http://npu_handler:8084/infer/dino")
NPU_REQUEST_TIMEOUT = float(os.environ.get("NPU_REQUEST_TIMEOUT", "10"))

_state_lock = threading.Lock()
_state = {"status": "starting", "last_update": None, "detail": {}}

buffer_queue = []
_buffer_lock = threading.Lock()

def set_status(status: str, **detail):
    with _state_lock:
        _state["status"] = status
        _state["last_update"] = time.time()
        _state["detail"] = detail

def add_to_internal_buffer(data, kind="frame"):
    """Add data to the internal buffer for processing."""
    with _buffer_lock:
        buffer_queue.append((kind, data))


class Handler(BaseHTTPRequestHandler):
    producer: KafkaProducer = None

    def do_GET(self):
        if self.path != "/health":
            self.send_response(404)
            self.end_headers()
            return
        with _state_lock:
            body = json.dumps(_state).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        routes = {
            "/frames": ("image_b64", "frame"),
            "/clips": ("clip_b64", "clip"),
        }
        route = routes.get(self.path)
        if route is None:
            self.send_response(404)
            self.end_headers()
            return
        field, kind = route

        length = int(self.headers.get("Content-Length", 0))
        try:
            payload = json.loads(self.rfile.read(length))
            data = base64.b64decode(payload[field])

            add_to_internal_buffer(data, kind=kind) # kind = "clip" or "frame" depend on the route received from camera
            set_status("running", **{f"last_{kind}_at": time.time()})
            response = {"status": "success"}
            status_code = 200
        except Exception as exc:
            set_status("degraded", reason=str(exc))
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


def _extract_clip_frames_b64(clip_bytes):
    """Decode an mp4 clip into its frames, each re-encoded as a jpg base64
    string, so they can be sent as `frames_b64` to npu_handler.
    """
    with tempfile.NamedTemporaryFile(suffix=".mp4") as tmp:
        tmp.write(clip_bytes)
        tmp.flush()
        cap = cv2.VideoCapture(tmp.name)
        try:
            frames_b64 = []
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                ok, buf = cv2.imencode(".jpg", frame)
                if not ok:
                    raise RuntimeError("failed to encode clip frame")
                frames_b64.append(base64.b64encode(buf.tobytes()).decode("ascii"))
        finally:
            cap.release()
    if not frames_b64:
        raise ValueError("clip contained no readable frames")
    return frames_b64


def send_to_npu(data, kind="frame"):
    """Send data to the NPU_handler/dino via http.

    Single frames go through the image_b64 field (DinoEngine.infer); clips
    are decoded into their constituent frames and sent via frames_b64 so
    npu_handler dispatches to DinoEngine.infer_clip instead.
    """
    try:
        if kind == "clip":
            body = {"frames_b64": _extract_clip_frames_b64(data)}
        else:
            body = {"image_b64": base64.b64encode(data).decode("ascii")}

        payload = json.dumps(body).encode("utf-8")
        request = urllib.request.Request(
            NPU_HANDLER_URL,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=NPU_REQUEST_TIMEOUT) as response:
            return json.loads(response.read())
    except Exception as exc:
        set_status("degraded", reason=f"Failed to send to NPU: {exc}")
        print(f"[event_handler] Failed to send to NPU: {exc}")



_shutdown_event = threading.Event()

def determine_event_type(npu_result):
    """Determine the event type based on the NPU result."""
    pass
    if 
    

def npu_worker():
    while not _shutdown_event.is_set():
        with _buffer_lock:
            item = buffer_queue.pop(0) if buffer_queue else None
        if item is None:
            _shutdown_event.wait(0.1)
            continue
        kind, data = item
        result = send_to_npu(data, kind=kind)
        print(f"[event_handler] republished {kind} to '{CAMERA_TOPIC}'")
        if result is not None:
            print(f"[event_handler] npu result for {kind}: mode={result.get('mode')} latency_ms={result.get('latency_ms')}")
            event_type = determine_event_type(result)
def main():
    Handler.producer = KafkaProducer(bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS)
    set_status("running")

    worker = threading.Thread(target=npu_worker, daemon=True)
    worker.start()

    server = HTTPServer(("0.0.0.0", SERVICE_PORT), Handler)

    def handle_signal(signum, frame):
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    print(f"[event_handler] listening on :{SERVICE_PORT} (POST /frames, POST /clips, GET /health)")
    print(f"[event_handler] republishing frames -> '{CAMERA_TOPIC}', clips -> '{CLIPS_TOPIC}'")
    try:
        server.serve_forever()
    finally:
        print("[event_handler] shutting down...")
        _shutdown_event.set()
        worker.join(timeout=5)
        server.server_close()
        Handler.producer.close()
        set_status("stopped")
        print("[event_handler] shutdown complete")

if __name__ == "__main__":
    main()
