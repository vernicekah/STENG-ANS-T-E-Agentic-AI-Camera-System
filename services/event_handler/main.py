import base64
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

from kafka import KafkaProducer

CAMERA_TOPIC = os.environ.get("CAMERA_TOPIC", "camera.frames")
CLIPS_TOPIC = os.environ.get("CLIPS_TOPIC", "camera.clips")
EVENTS_TOPIC = os.environ.get("EVENTS_TOPIC", "events.detected")
KAFKA_BOOTSTRAP_SERVERS = os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "event_broker:9092")
SERVICE_PORT = int(os.environ.get("SERVICE_PORT", "8082"))

_state_lock = threading.Lock()
_state = {"status": "starting", "last_update": None, "detail": {}}


def set_status(status: str, **detail):
    with _state_lock:
        _state["status"] = status
        _state["last_update"] = time.time()
        _state["detail"] = detail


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
            "/frames": ("image_b64", CAMERA_TOPIC, "frame"),
            "/clips": ("clip_b64", CLIPS_TOPIC, "clip"),
        }
        route = routes.get(self.path)
        if route is None:
            self.send_response(404)
            self.end_headers()
            return
        field, topic, kind = route

        length = int(self.headers.get("Content-Length", 0))
        try:
            payload = json.loads(self.rfile.read(length))
            data = base64.b64decode(payload[field])

            Handler.producer.send(topic, data)
            Handler.producer.flush()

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


def main():
    Handler.producer = KafkaProducer(bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS)
    set_status("running")

    server = HTTPServer(("0.0.0.0", SERVICE_PORT), Handler)
    print(f"[event_handler] listening on :{SERVICE_PORT} (POST /frames, POST /clips, GET /health)")
    print(f"[event_handler] republishing frames -> '{CAMERA_TOPIC}', clips -> '{CLIPS_TOPIC}'")
    server.serve_forever()


if __name__ == "__main__":
    main()
