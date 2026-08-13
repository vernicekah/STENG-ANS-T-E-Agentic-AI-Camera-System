"""ai_agent: consumes events.detected, decides which npu_handler engine can
add the most useful second look at the flagged frame, calls it, and
publishes the combined result to agent.results.

Deliberately not an LLM agent -- "agentic" here means the perceive
(consume event) -> decide (routing table below) -> act (call an
npu_handler engine) -> report (publish result) loop, not natural-language
reasoning. Everything runs locally against npu_handler; no cloud API, no
API key. See ROUTING's docstring for why each event_type maps where it does.
"""

import json
import os
import threading
import time
import signal
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from kafka import KafkaConsumer, KafkaProducer
from kafka.errors import KafkaError

KAFKA_BOOTSTRAP_SERVERS = os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "192.168.0.109:9092")
EVENTS_TOPIC = os.environ.get("EVENTS_TOPIC", "events.detected")
RESULTS_TOPIC = os.environ.get("RESULTS_TOPIC", "agent.results")
NPU_HANDLER_BASE_URL = os.environ.get("NPU_HANDLER_BASE_URL", "http://npu_handler:8084")
NPU_REQUEST_TIMEOUT = float(os.environ.get("NPU_REQUEST_TIMEOUT", 30))
SERVICE_PORT = int(os.environ.get("SERVICE_PORT", "8083"))

# event_type (from event_handler's videomae/xclip classifiers) -> which
# npu_handler engine gets a second look at the flagged frame, and why:
#   fight/shoot/throw -- weapon-adjacent; yoloe's DEFAULT_CLASSES already
#     include knife/gun/person, so object detection can corroborate or
#     locate what's actually in frame.
#   fall -- no object class captures "person on the ground"; a free-form
#     VQA description (internvl) fits better than a fixed detector.
#   run -- the least visually distinctive of the five classes; fusion's
#     DINOv3-augmented detector is a deliberately different second opinion
#     rather than yoloe again.
# Falls back to yoloe for anything outside this project's known vocabulary.
ROUTING = {
    "fight": "/infer/yoloe",
    "shoot": "/infer/yoloe",
    "throw": "/infer/yoloe",
    "fall": "/infer/internvl",
    "run": "/infer/fusion",
}
DEFAULT_ROUTE = "/infer/yoloe"

_state_lock = threading.Lock()
_state = {"status": "starting", "last_update": None, "detail": {}}


def set_status(status: str, **detail):
    with _state_lock:
        _state["status"] = status
        _state["last_update"] = time.time()
        _state["detail"] = detail


def decide_route(event_type: str) -> str:
    return ROUTING.get(event_type, DEFAULT_ROUTE)


def call_npu_handler(route: str, frame_b64: str) -> dict:
    body = {"image_b64": frame_b64}
    if route == "/infer/internvl":
        body["text"] = "Describe what is happening in this image in one sentence."

    payload = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(
        NPU_HANDLER_BASE_URL.rstrip("/") + route,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=NPU_REQUEST_TIMEOUT) as response:
        return json.loads(response.read())


def publish_result(producer, event, route, npu_result, error=None):
    result = {
        "ts": time.time(),
        "event_ts": event.get("ts"),
        "event_type": event.get("event_type"),
        "route": route,
        "npu_result": npu_result,
        "error": error,
    }
    try:
        producer.send(RESULTS_TOPIC, value=json.dumps(result).encode("utf-8"))
    except Exception as exc:
        print(f"[ai_agent] failed to publish to '{RESULTS_TOPIC}': {exc}")


def handle_event(producer, event: dict):
    event_type = event.get("event_type")
    frame_b64 = event.get("frame_b64")
    if not frame_b64:
        print(f"[ai_agent] event_type={event_type} has no frame_b64, skipping")
        return

    route = decide_route(event_type)
    print(f"[ai_agent] event_type={event_type} -> {route}")
    try:
        npu_result = call_npu_handler(route, frame_b64)
        print(f"[ai_agent] {route} mode={npu_result.get('mode')} latency_ms={npu_result.get('latency_ms')}")
        publish_result(producer, event, route, npu_result)
        set_status("running", last_event_type=event_type, last_route=route, last_mode=npu_result.get("mode"))
    except Exception as exc:
        print(f"[ai_agent] {route} call failed: {exc}")
        publish_result(producer, event, route, None, error=str(exc))
        set_status("degraded", reason=str(exc))


_shutdown_event = threading.Event()


def consumer_loop():
    """Background thread: connect to Kafka (both the consumer and the
    producer -- constructing either synchronously in main() raises
    kafka.errors.NoBrokersAvailable and crash-loops the whole service if
    the broker isn't up yet, found by actually starting ai_agent against an
    unreachable broker) and then consume events.detected, acting on each
    one. Retries with backoff on connect failure, same reasoning as
    npu_handler's yoloe_model_consumer -- an unhandled connect failure here
    would silently kill this thread once and leave ai_agent running but
    doing nothing, forever, with no sign of it in /health.
    """
    backoff = 5
    consumer = producer = None
    while consumer is None and not _shutdown_event.is_set():
        try:
            producer = KafkaProducer(bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS)
            consumer = KafkaConsumer(
                EVENTS_TOPIC,
                bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
                group_id="ai_agent",
            )
        except Exception as exc:
            print(f"[ai_agent] broker unreachable ({exc}), retrying in {backoff}s")
            set_status("degraded", reason=f"Kafka broker unreachable: {exc}")
            _shutdown_event.wait(backoff)
            backoff = min(backoff * 2, 60)

    if _shutdown_event.is_set():
        return

    print(f"[ai_agent] consuming '{EVENTS_TOPIC}', publishing to '{RESULTS_TOPIC}'")
    set_status("running")

    while not _shutdown_event.is_set():
        try:
            for message in consumer:
                if _shutdown_event.is_set():
                    break
                try:
                    event = json.loads(message.value)
                    handle_event(producer, event)
                except Exception as exc:
                    print(f"[ai_agent] failed to process event: {exc}")
        except KafkaError as exc:
            print(f"[ai_agent] lost connection to broker ({exc}), reconnecting in 5s")
            _shutdown_event.wait(5)
            try:
                consumer.close()
            except Exception:
                pass
            try:
                consumer = KafkaConsumer(EVENTS_TOPIC, bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS, group_id="ai_agent")
            except KafkaError:
                consumer = None


class Handler(BaseHTTPRequestHandler):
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

    def log_message(self, *args):
        pass


def main():
    set_status("starting")

    # Kafka connect (both consumer and producer) happens inside this thread,
    # not here -- so an unreachable broker delays event processing, not the
    # HTTP server (GET /health has to work regardless of Kafka's state).
    worker = threading.Thread(target=consumer_loop, daemon=True)
    worker.start()

    server = ThreadingHTTPServer(("0.0.0.0", SERVICE_PORT), Handler)
    server.daemon_threads = True

    def handle_signal(signum, frame):
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    print(f"[ai_agent] listening on :{SERVICE_PORT} (GET /health)")
    try:
        server.serve_forever()
    finally:
        print("[ai_agent] shutting down...")
        _shutdown_event.set()
        worker.join(timeout=5)  # daemon thread; its Kafka clients close with the process either way
        server.server_close()
        set_status("stopped")
        print("[ai_agent] shutdown complete")


if __name__ == "__main__":
    main()
