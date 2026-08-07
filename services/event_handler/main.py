import base64
import json
import os
import queue
import signal
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from kafka import KafkaProducer

from video_helper import extract_clip_frames_b64
from config_loader import CONFIG

CAMERA_TOPIC = os.environ.get("CAMERA_TOPIC", CONFIG.get("kafka", "camera_topic"))
CLIPS_TOPIC = os.environ.get("CLIPS_TOPIC", CONFIG.get("kafka", "clips_topic"))
EVENTS_TOPIC = os.environ.get("EVENTS_TOPIC", CONFIG.get("kafka", "events_topic"))
KAFKA_BOOTSTRAP_SERVERS = os.environ.get("KAFKA_BOOTSTRAP_SERVERS", CONFIG.get("kafka", "bootstrap_servers"))
SERVICE_PORT = int(os.environ.get("SERVICE_PORT", CONFIG.get("server", "service_port")))
NPU_HANDLER_URL = os.environ.get("NPU_HANDLER_URL", CONFIG.get("npu", "handler_url"))
# videomae/xclip only make sense for clips (both need >= 8 frames), so
# npu_worker only calls these for kind == "clip", never for single frames.
NPU_VIDEOMAE_URL = os.environ.get("NPU_VIDEOMAE_URL", CONFIG.get("npu", "videomae_url"))
NPU_XCLIP_URL = os.environ.get("NPU_XCLIP_URL", CONFIG.get("npu", "xclip_url"))
NPU_REQUEST_TIMEOUT = float(os.environ.get("NPU_REQUEST_TIMEOUT", CONFIG.get("npu", "request_timeout")))
CAMERA_OVERLAY_URL = os.environ.get("CAMERA_OVERLAY_URL", CONFIG.get("camera", "overlay_url"))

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


_activity_subscribers_lock = threading.Lock()
_activity_subscribers = set()


def publish_activity(direction: str, **fields):
    """Broadcast an in/out traffic event to any /activity/stream listeners.

    `direction` is "in" or "out"; extra fields (kind, bytes, mode, etc.) ride
    along as-is. Subscribers with a full queue are dropped rather than
    blocking the caller (npu_worker/do_POST), since this is best-effort
    observability, not a delivery-guaranteed channel.
    """
    event = {"ts": time.time(), "direction": direction, **fields}
    with _activity_subscribers_lock:
        subscribers = list(_activity_subscribers)
    for subscriber in subscribers:
        try:
            subscriber.put_nowait(event)
        except queue.Full:
            with _activity_subscribers_lock:
                _activity_subscribers.discard(subscriber)


class Handler(BaseHTTPRequestHandler):
    producer: KafkaProducer = None

    def do_GET(self):
        if self.path == "/health":
            self._serve_health()
        elif self.path == "/activity/stream":
            self._serve_activity_stream()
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

    def _serve_activity_stream(self):
        """SSE feed of every in/out event (received frame/clip, sent to npu,
        npu result, determined event type) as it happens.
        """
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()

        subscriber = queue.Queue(maxsize=100)
        with _activity_subscribers_lock:
            _activity_subscribers.add(subscriber)
        try:
            while True:
                event = subscriber.get()
                self.wfile.write(f"data: {json.dumps(event)}\n\n".encode("utf-8"))
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            with _activity_subscribers_lock:
                _activity_subscribers.discard(subscriber)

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
            publish_activity("in", source="camera", kind=kind, bytes=len(data))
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


def send_to_npu(data, kind="frame", url=None, engine="yoloe"):
    """POST data to one of npu_handler's /infer/* routes.

    Single frames go through the image_b64 field; clips are decoded into
    their constituent frames and sent via frames_b64 so npu_handler
    dispatches to the engine's infer_clip() instead of infer().

    `url` defaults to NPU_HANDLER_URL (yoloe, the route the live camera
    pipeline has always called); pass NPU_VIDEOMAE_URL/NPU_XCLIP_URL to hit
    those engines instead -- both require frames_b64, so only call them with
    kind="clip".
    """
    url = url or NPU_HANDLER_URL
    try:
        if kind == "clip":
            body = {"frames_b64": extract_clip_frames_b64(data)}
        else:
            body = {"image_b64": base64.b64encode(data).decode("ascii")}

        payload = json.dumps(body).encode("utf-8")
        publish_activity("out", target="npu_handler", engine=engine, kind=kind, bytes=len(payload))
        request = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=NPU_REQUEST_TIMEOUT) as response:
            result = json.loads(response.read())
            publish_activity(
                "in", source="npu_handler", engine=engine, kind=kind,
                mode=result.get("mode"), latency_ms=result.get("latency_ms"),
            )
            return result
    except Exception as exc:
        set_status("degraded", reason=f"Failed to send to NPU ({engine}): {exc}")
        publish_activity("in", source="npu_handler", engine=engine, kind=kind, error=str(exc))
        print(f"[event_handler] Failed to send to NPU ({engine}): {exc}")



def send_overlay_clip_to_camera(frames_b64, timeout=10):
    """POST a clip's worth of annotated (jpg-b64) frames back to camera's
    /overlay route in one request; camera assembles them into an mp4 that
    its OVERLAY_STREAM_PORT/stream then serves as a download.
    """
    try:
        payload = json.dumps({"frames_b64": frames_b64}).encode("utf-8")
        request = urllib.request.Request(
            CAMERA_OVERLAY_URL,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=timeout):
            pass
    except Exception as exc:
        print(f"[event_handler] Failed to send overlay clip to camera: {exc}")


_shutdown_event = threading.Event()

def determine_event_type(kind, videomae_result, xclip_result):
    """Determine the event type for a clip from the two action-recognition
    engines' results. videomae is the fine-tuned classifier (closed 5-class
    vocabulary matching this project's threat prompts) so it wins when it
    loaded a real model; xclip (zero-shot, no training needed to add/change
    classes) is the fallback when videomae is unavailable.

    Only clips carry enough frames for either engine; single frames return
    None.
    """
    if kind != "clip":
        return None

    if videomae_result and videomae_result.get("mode") == "videomae":
        predictions = videomae_result.get("outputs", {}).get("predictions") or []
        if predictions:
            return predictions[0]["label"]

    if xclip_result and xclip_result.get("mode") == "xclip":
        label = xclip_result.get("outputs", {}).get("label")
        if label:
            return label

    return None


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
            if result.get("mode") == "yoloe_clip":
                per_frame_modes = [fr.get("mode") for fr in result.get("frames", [])]
                overlay_frames = [
                    fr["overlay_b64"] for fr in result.get("frames", []) if fr.get("overlay_b64")
                ]
                print(f"[event_handler] yoloe_clip: {len(overlay_frames)}/{len(per_frame_modes)} frames had overlays, per-frame modes={set(per_frame_modes)}")
                if overlay_frames:
                    send_overlay_clip_to_camera(overlay_frames)
                    publish_activity("out", target="camera", kind=kind, frames=len(overlay_frames))

        videomae_result = xclip_result = None
        if kind == "clip":
            videomae_result = send_to_npu(data, kind=kind, url=NPU_VIDEOMAE_URL, engine="videomae")
            if videomae_result is not None:
                print(f"[event_handler] videomae result: mode={videomae_result.get('mode')} "
                      f"predictions={videomae_result.get('outputs', {}).get('predictions')}")

            xclip_result = send_to_npu(data, kind=kind, url=NPU_XCLIP_URL, engine="xclip")
            if xclip_result is not None:
                print(f"[event_handler] xclip result: mode={xclip_result.get('mode')} "
                      f"label={xclip_result.get('outputs', {}).get('label')}")

        event_type = determine_event_type(kind, videomae_result, xclip_result)
        if event_type is not None:
            publish_activity("out", target="events", kind=kind, event_type=event_type)
            print(f"[event_handler] event_type={event_type}")
def main():
    Handler.producer = KafkaProducer(bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS)
    set_status("running")

    worker = threading.Thread(target=npu_worker, daemon=True)
    worker.start()

    server = ThreadingHTTPServer(("0.0.0.0", SERVICE_PORT), Handler)
    server.daemon_threads = True  # don't let a lingering /activity/stream connection block shutdown

    def handle_signal(signum, frame):
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    print(f"[event_handler] listening on :{SERVICE_PORT} (POST /frames, POST /clips, GET /health, GET /activity/stream)")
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
