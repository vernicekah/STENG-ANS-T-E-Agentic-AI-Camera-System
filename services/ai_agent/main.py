"""ai_agent: front of the pipeline now (camera -> ai_agent -> event_handler).

Holds the active deployment domain (construction / road / street), switchable
live via a message on AGENT_DOMAIN_TOPIC ("agent.domain" by default, same
mechanism as before). Every /frames and /clips call from camera passes
straight through to event_handler, with the current domain's config
(yoloe classes, internvl prompt) attached -- so event_handler's own
npu_handler calls (still where the actual second-look inference happens) are
parameterized by domain without event_handler needing to know about domains
itself.

Deliberately not an LLM agent, same reasoning as before: "agentic" here is
perceive (camera's request) -> decide (which domain config applies) -> act
(forward to event_handler with that config) -> report (proxy the response
back to camera), not natural-language reasoning.
"""

import json
import os
import queue
import threading
import time
import signal
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from kafka import KafkaConsumer
from kafka.errors import KafkaError

from config_loader import CONFIG

AGENT_DOMAIN_TOPIC = os.environ.get("AGENT_DOMAIN_TOPIC", "agent.domain")
KAFKA_BOOTSTRAP_SERVERS = os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "192.168.0.109:9092")
EVENT_HANDLER_FRAMES_URL = os.environ.get("EVENT_HANDLER_FRAMES_URL", "http://event_handler:8082/frames")
EVENT_HANDLER_CLIPS_URL = os.environ.get("EVENT_HANDLER_CLIPS_URL", "http://event_handler:8082/clips")
# event_handler's /frames and /clips buffer the payload and ack right away, so
# this covers upload + that ack, not the downstream NPU/InternVL/Whisper chain
# (which _forward_in_background waits on off the request thread anyway). Kept as
# headroom for a slow link or large clip body.
EVENT_HANDLER_TIMEOUT = float(os.environ.get("EVENT_HANDLER_TIMEOUT", 60))
SERVICE_PORT = int(os.environ.get("SERVICE_PORT", "8083"))

# A misconfigured env var (e.g. two services' compose blocks accidentally
# sharing one host-level ${VAR} name) can point one of these back at this
# same service's own port, turning every request into an unbounded
# self-forwarding loop -- fail loudly at startup instead of silently
# spinning up connections until the container falls over.
for _name, _url in (("EVENT_HANDLER_FRAMES_URL", EVENT_HANDLER_FRAMES_URL), ("EVENT_HANDLER_CLIPS_URL", EVENT_HANDLER_CLIPS_URL)):
    if urllib.parse.urlparse(_url).port == SERVICE_PORT:
        raise RuntimeError(
            f"{_name}={_url!r} points at this service's own SERVICE_PORT "
            f"({SERVICE_PORT}) -- would forward every request back to itself"
        )

# Per-domain npu_handler parameters -- event_type isn't known yet at this
# point in the pipeline (event_handler's own videomae/xclip/yamnet
# classifiers, downstream, are what produce it), so config here is keyed by
# domain alone, not domain+event_type like the old per-event routing table.
DOMAIN_YOLOE_CLASSES = {
    # matches yoloe.DEFAULT_CLASSES -- listed explicitly (not left to
    # npu_handler's own default) so switching back to "street" after another
    # domain reliably restores it.
    "street": ["person", "backpack", "bag", "handbag", "suitcase", "knife", "gun", "phone"],
    "construction": ["person", "helmet", "hard hat", "vest", "safety vest", "knife", "gun"],
    "road": ["person", "car", "truck", "motorcycle", "bicycle", "bus"],
}
DOMAIN_INTERNVL_PROMPTS = {
    "construction": "Describe any safety hazards, PPE violations, or falls in this construction site image in one sentence.",
    "road": "Describe what is happening in this roadway image in one sentence, noting any collision or traffic hazard.",
}
DEFAULT_INTERNVL_PROMPT = "Describe what is happening in this image in one sentence."
DEFAULT_DOMAIN = "street"
KNOWN_DOMAINS = set(DOMAIN_YOLOE_CLASSES)
STARTUP_DOMAIN = os.environ.get("AGENT_DOMAIN", CONFIG.get("agent", "domain", fallback=DEFAULT_DOMAIN))

_state_lock = threading.Lock()
_state = {"status": "starting", "last_update": None, "detail": {}}

_domain_lock = threading.Lock()
_domain = STARTUP_DOMAIN if STARTUP_DOMAIN in KNOWN_DOMAINS else DEFAULT_DOMAIN
if STARTUP_DOMAIN not in KNOWN_DOMAINS:
    print(f"[ai_agent] AGENT_DOMAIN={STARTUP_DOMAIN!r} not recognized (known: {sorted(KNOWN_DOMAINS)}), defaulting to {DEFAULT_DOMAIN!r}")


def get_domain() -> str:
    with _domain_lock:
        return _domain


def set_domain(domain: str) -> bool:
    """Swap the active domain. Returns False (and leaves the current domain
    untouched) for an unrecognized name, so a typo'd Kafka message can't
    silently blackhole routing decisions.
    """
    global _domain
    if domain not in KNOWN_DOMAINS:
        return False
    with _domain_lock:
        _domain = domain
    return True


def domain_config(domain: str) -> dict:
    return {
        "domain": domain,
        "yoloe_classes": DOMAIN_YOLOE_CLASSES.get(domain),
        "internvl_prompt": DOMAIN_INTERNVL_PROMPTS.get(domain, DEFAULT_INTERNVL_PROMPT),
    }


def set_status(status: str, **detail):
    with _state_lock:
        _state["status"] = status
        _state["last_update"] = time.time()
        _state["detail"] = detail


_activity_subscribers_lock = threading.Lock()
_activity_subscribers = set()


def publish_activity(stage: str, **fields):
    event = {"ts": time.time(), "stage": stage, **fields}
    with _activity_subscribers_lock:
        subscribers = list(_activity_subscribers)
    for subscriber in subscribers:
        try:
            subscriber.put_nowait(event)
        except queue.Full:
            with _activity_subscribers_lock:
                _activity_subscribers.discard(subscriber)


def forward_to_event_handler(url: str, payload: dict) -> tuple[int, bytes]:
    """POST payload (camera's original body + this request's domain_config)
    to event_handler, and return its raw (status_code, body).
    """
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=EVENT_HANDLER_TIMEOUT) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def _forward_in_background(target_url: str, payload: dict, domain: str):
    """Runs the actual event_handler call (which blocks on npu_handler/
    InternVL inference) off the request thread -- camera has already been
    ack'd by the time this finishes, so there's no client left waiting on
    the result. Kept only for /health's last_forward_to and the activity
    stream, and to log failures that camera will never see.
    """
    try:
        status_code, _body = forward_to_event_handler(target_url, payload)
        publish_activity("report", target="event_handler", status=status_code)
        set_status("running", domain=domain, last_forward_to=target_url)
    except Exception as exc:
        set_status("degraded", reason=str(exc))
        publish_activity("error", error=str(exc))


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            self._serve_health()
        elif self.path == "/activity/stream":
            self._serve_activity_stream()
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        routes = {"/frames": EVENT_HANDLER_FRAMES_URL, "/clips": EVENT_HANDLER_CLIPS_URL}
        target_url = routes.get(self.path)
        if target_url is None:
            self.send_response(404)
            self.end_headers()
            return

        length = int(self.headers.get("Content-Length", 0))
        domain = get_domain()
        try:
            payload = json.loads(self.rfile.read(length))
            publish_activity("perceive", kind=self.path.strip("/"), domain=domain)

            payload["domain_config"] = domain_config(domain)
            publish_activity("decide", domain=domain, domain_config=payload["domain_config"])

            # Fire-and-forget: ack camera as soon as the payload is parsed
            # and handed off, instead of blocking the connection on
            # event_handler's NPU/InternVL inference chain. camera doesn't
            # read this response body, it only needs the POST to succeed.
            publish_activity("act", target="event_handler", url=target_url)
            threading.Thread(
                target=_forward_in_background,
                args=(target_url, payload, domain),
                daemon=True,
            ).start()

            body = json.dumps({"status": "accepted"}).encode("utf-8")
            status_code = 202
        except Exception as exc:
            set_status("degraded", reason=str(exc))
            publish_activity("error", error=str(exc))
            body = json.dumps({"status": "error", "message": str(exc)}).encode("utf-8")
            status_code = 400

        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _serve_health(self):
        with _state_lock:
            body = json.dumps(_state).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _serve_activity_stream(self):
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

    def log_message(self, *args):
        pass


_shutdown_event = threading.Event()


def handle_domain_change(raw_value: bytes):
    domain = raw_value.decode("utf-8").strip().lower()
    if set_domain(domain):
        print(f"[ai_agent] domain switched -> {domain}")
        publish_activity("domain_change", domain=domain)
        set_status("running", domain=domain)
    else:
        print(f"[ai_agent] ignoring unknown domain {domain!r} (known: {sorted(KNOWN_DOMAINS)})")
        publish_activity("domain_change", domain=domain, error="unknown domain, ignored")


def domain_switch_worker():
    """Background thread: watch AGENT_DOMAIN_TOPIC for live domain swaps.
    Retries with backoff on connect failure so an unreachable broker doesn't
    kill this thread once and silently leave ai_agent stuck on its startup
    domain forever.
    """
    backoff = 5
    consumer = None
    while consumer is None and not _shutdown_event.is_set():
        try:
            consumer = KafkaConsumer(
                AGENT_DOMAIN_TOPIC, bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS, group_id="ai_agent",
            )
        except Exception as exc:
            print(f"[ai_agent] broker unreachable ({exc}), retrying in {backoff}s")
            _shutdown_event.wait(backoff)
            backoff = min(backoff * 2, 60)

    if _shutdown_event.is_set():
        return

    print(f"[ai_agent] watching '{AGENT_DOMAIN_TOPIC}' for domain switches, domain={get_domain()}")

    while not _shutdown_event.is_set():
        try:
            for message in consumer:
                if _shutdown_event.is_set():
                    break
                try:
                    handle_domain_change(message.value)
                except Exception as exc:
                    print(f"[ai_agent] failed to process domain change: {exc}")
        except KafkaError as exc:
            print(f"[ai_agent] lost connection to broker ({exc}), reconnecting in 5s")
            _shutdown_event.wait(5)
            try:
                consumer.close()
            except Exception:
                pass
            try:
                consumer = KafkaConsumer(
                    AGENT_DOMAIN_TOPIC, bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS, group_id="ai_agent",
                )
            except KafkaError:
                consumer = None


def main():
    set_status("starting", domain=get_domain())

    # domain_switch_worker (live domain swap via Kafka topic agent.domain) is
    # OFF for now -- its KafkaConsumer retry loop was found to leak file
    # descriptors against an unreachable broker until the process couldn't
    # open any socket at all, including its own HTTP forwarding to
    # event_handler (see the smoke test that found this). AGENT_DOMAIN at
    # startup is the only way to set the domain until this is re-enabled
    # with the leak fixed.
    # worker = threading.Thread(target=domain_switch_worker, daemon=True)
    # worker.start()

    server = ThreadingHTTPServer(("0.0.0.0", SERVICE_PORT), Handler)
    server.daemon_threads = True

    def handle_signal(signum, frame):
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    set_status("running", domain=get_domain())
    print(f"[ai_agent] listening on :{SERVICE_PORT} (POST /frames, POST /clips, GET /health, GET /activity/stream), domain={get_domain()}")
    try:
        server.serve_forever()
    finally:
        print("[ai_agent] shutting down...")
        _shutdown_event.set()
        server.server_close()
        set_status("stopped")
        print("[ai_agent] shutdown complete")


if __name__ == "__main__":
    main()
