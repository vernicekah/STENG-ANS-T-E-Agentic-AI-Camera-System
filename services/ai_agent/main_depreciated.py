"""ai_agent: consumes events.detected, decides which npu_handler engine can
add the most useful second look at the flagged frame, calls it, and
publishes the combined result to agent.results.

Deliberately not an LLM agent -- "agentic" here means the perceive
(consume event) -> decide (routing table below) -> act (call an
npu_handler engine) -> report (publish result) loop, not natural-language
reasoning. Everything runs locally against npu_handler; no cloud API, no
API key. See DOMAIN_ROUTING's docstring for why each event_type maps where
it does, per domain.

The routing table is picked by a "domain" (construction / road / street),
switchable live: a message on AGENT_DOMAIN_TOPIC ("agent.domain" by
default), value the plain domain name, swaps it -- same shape as
npu_handler's models.yoloe hot-swap, but simpler since it's a name lookup
rather than a checkpoint to load.
"""

import json
import os
import queue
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
AGENT_DOMAIN_TOPIC = os.environ.get("AGENT_DOMAIN_TOPIC", "agent.domain")
NPU_HANDLER_BASE_URL = os.environ.get("NPU_HANDLER_BASE_URL", "http://host.docker.internal:8084")
NPU_REQUEST_TIMEOUT = float(os.environ.get("NPU_REQUEST_TIMEOUT", 30))
SERVICE_PORT = int(os.environ.get("SERVICE_PORT", "8083"))

# event_type (from event_handler's videomae/xclip/yamnet classifiers) ->
# which npu_handler engine gets a second look at the flagged frame, paired
# with the reason -- both surfaced together in the "decide" step of the
# chain-of-thought log below (see publish_activity / /activity/stream).
# videomaeV2's checkpoint is the 8-class arson/explosion/fall/fight/normal/
# roadaccidents/run/shoot set ("throw" was in the previous 5-class
# checkpoint and is gone; "normal" is the no-event class and isn't routed
# anywhere). One table per deployment domain, since what's worth a second
# look (and with what engine) differs by site:
#   street -- the original general-purpose table. fight/shoot are
#     weapon-adjacent, so yoloe's default classes (knife/gun/person)
#     corroborate or locate what's in frame; fall/arson/explosion have no
#     object class, so a free-form VQA description (internvl) fits better
#     than a fixed detector; street's yoloe classes have no vehicle
#     entries, so roadaccidents also goes to internvl; run is the least
#     visually distinctive class, so fusion's DINOv3-augmented detector is
#     a deliberately different second opinion.
#   construction -- fall is the priority (fall-from-height / struck-by, not
#     a scuffle), so it gets internvl's free-form description, same as
#     arson/explosion (fire/blast hazards, no object class) and
#     roadaccidents (construction's yoloe classes have no vehicles either);
#     run near machinery/site hazards is worth a yoloe pass to see what's
#     actually in frame rather than fusion's more general-purpose second
#     opinion.
#   road -- fall/arson/explosion keep the "no object class fits" internvl
#     routing; roadaccidents is the one place a vehicle detector actually
#     helps, since road's yoloe classes include car/truck/motorcycle/
#     bicycle/bus; run (a pedestrian entering the roadway) keeps fusion's
#     second opinion since it's the same "least distinctive" case as the
#     street domain.
DOMAIN_ROUTING = {
    "street": {
        "fight": ("/infer/yoloe", "weapon-adjacent; yoloe's default classes (knife/gun/person) can corroborate or locate what's in frame"),
        "shoot": ("/infer/yoloe", "weapon-adjacent; yoloe's default classes (knife/gun/person) can corroborate or locate what's in frame"),
        "fall": ("/infer/internvl", 'no object class captures "person on the ground"; free-form VQA fits better than a fixed detector'),
        "arson": ("/infer/internvl", "no object class captures fire/burning; free-form VQA fits better than a fixed detector"),
        "explosion": ("/infer/internvl", "no object class captures a blast; free-form VQA fits better than a fixed detector"),
        "roadaccidents": ("/infer/internvl", "street's yoloe classes have no vehicles to corroborate with; free-form VQA over a fixed detector"),
        "run": ("/infer/fusion", "least visually distinctive class; DINOv3-augmented detector is a deliberately different second opinion"),
    },
    "construction": {
        "fight": ("/infer/yoloe", "weapon-adjacent; yoloe's default classes (knife/gun/person) can corroborate or locate what's in frame"),
        "shoot": ("/infer/yoloe", "weapon-adjacent; yoloe's default classes (knife/gun/person) can corroborate or locate what's in frame"),
        "fall": ("/infer/internvl", "fall-from-height / struck-by on a construction site; free-form VQA over a fixed detector"),
        "arson": ("/infer/internvl", "fire hazard on a construction site; free-form VQA over a fixed detector"),
        "explosion": ("/infer/internvl", "blast hazard on a construction site; free-form VQA over a fixed detector"),
        "roadaccidents": ("/infer/internvl", "construction's yoloe classes have no vehicles to corroborate with; free-form VQA over a fixed detector"),
        "run": ("/infer/yoloe", "running near equipment/site hazards; check what's actually in frame"),
    },
    "road": {
        "fight": ("/infer/yoloe", "weapon-adjacent; yoloe's default classes (knife/gun/person) can corroborate or locate what's in frame"),
        "shoot": ("/infer/yoloe", "weapon-adjacent; yoloe's default classes (knife/gun/person) can corroborate or locate what's in frame"),
        "fall": ("/infer/internvl", "possible pedestrian/vehicle collision; free-form VQA over a fixed detector"),
        "arson": ("/infer/internvl", "no object class captures fire/burning; free-form VQA fits better than a fixed detector"),
        "explosion": ("/infer/internvl", "no object class captures a blast; free-form VQA fits better than a fixed detector"),
        "roadaccidents": ("/infer/yoloe", "road's yoloe classes include car/truck/motorcycle/bicycle/bus, a direct corroboration for a vehicle collision"),
        "run": ("/infer/fusion", "pedestrian entering the roadway; DINOv3-augmented detector as a second opinion"),
    },
}
DEFAULT_DOMAIN = "street"
STARTUP_DOMAIN = os.environ.get("AGENT_DOMAIN", DEFAULT_DOMAIN)
DEFAULT_ROUTE = ("/infer/yoloe", "event_type outside this domain's known vocabulary; defaulting to yoloe")

# Domain-specific parameters merged into the npu_handler call itself, on top
# of picking which route to hit -- routing alone doesn't help if yoloe is
# still only looking for street-vocabulary classes on a construction site.
# Missing a domain here just means the route runs with whatever npu_handler
# already has loaded (yoloe.DEFAULT_CLASSES, internvl's default prompt).
DOMAIN_YOLOE_CLASSES = {
    # matches yoloe.DEFAULT_CLASSES -- listed explicitly (not left to
    # npu_handler's own default) so switching back to "street" after another
    # domain reliably restores it via push_yoloe_classes(), same as any
    # other domain switch.
    "street": ["person", "backpack", "bag", "handbag", "suitcase", "knife", "gun", "phone"],
    "construction": ["person", "helmet", "hard hat", "vest", "safety vest", "knife", "gun"],
    "road": ["person", "car", "truck", "motorcycle", "bicycle", "bus"],
}
DOMAIN_INTERNVL_PROMPTS = {
    "construction": """You are an Objective Surveillance Scene Observer reporting camera footage.
     
               Strict Rules:
               Focus strictly on physical evidence visible in the video frames.
               Task: Analyse the video frames and describe the primary subject (focus/event/activity),
               Condition (physical state) and environment (background setting).
               Output strictly valid XML. Do not include markdown code fences (```), introductory text, or concluding remarks.
               Strictly keep the output under 150 tokens.
     
               Output Schema:
               <description>Description of the primary subject (focus/event/activity), condition (physical state) and environment (background setting).</description>""",
    "road": """You are an Objective Surveillance Scene Observer reporting camera footage.
     
               Strict Rules:
               Focus strictly on physical evidence visible in the video frames.
               Task: Analyse the video frames and describe the primary subject (focus/event/activity),
               Condition (physical state) and environment (background setting).
               Output strictly valid XML. Do not include markdown code fences (```), introductory text, or concluding remarks.
               Strictly keep the output under 150 tokens.
     
               Output Schema:
               <description>Description of the primary subject (focus/event/activity), condition (physical state) and environment (background setting).</description>""",
}
DEFAULT_INTERNVL_PROMPT = "Describe what is happening in this image in one sentence."

_state_lock = threading.Lock()
_state = {"status": "starting", "last_update": None, "detail": {}}

_domain_lock = threading.Lock()
_domain = STARTUP_DOMAIN if STARTUP_DOMAIN in DOMAIN_ROUTING else DEFAULT_DOMAIN
if STARTUP_DOMAIN not in DOMAIN_ROUTING:
    print(f"[ai_agent] AGENT_DOMAIN={STARTUP_DOMAIN!r} not recognized (known: {sorted(DOMAIN_ROUTING)}), defaulting to {DEFAULT_DOMAIN!r}")


def get_domain() -> str:
    with _domain_lock:
        return _domain


def set_domain(domain: str) -> bool:
    """Swap the active routing domain. Returns False (and leaves the
    current domain untouched) for an unrecognized name, so a typo'd Kafka
    message can't silently blackhole routing decisions.
    """
    global _domain
    if domain not in DOMAIN_ROUTING:
        return False
    with _domain_lock:
        _domain = domain
    return True


def set_status(status: str, **detail):
    with _state_lock:
        _state["status"] = status
        _state["last_update"] = time.time()
        _state["detail"] = detail


_activity_subscribers_lock = threading.Lock()
_activity_subscribers = set()


def publish_activity(stage: str, **fields):
    """Broadcast one step of the perceive -> decide -> act -> report loop
    (see module docstring) to any /activity/stream listeners -- this
    service's "chain of thought" for the event currently being handled.
    Best-effort, same as event_handler's publish_activity: a subscriber
    with a full queue is dropped rather than blocking handle_event.
    """
    event = {"ts": time.time(), "stage": stage, **fields}
    with _activity_subscribers_lock:
        subscribers = list(_activity_subscribers)
    for subscriber in subscribers:
        try:
            subscriber.put_nowait(event)
        except queue.Full:
            with _activity_subscribers_lock:
                _activity_subscribers.discard(subscriber)


def decide_route(event_type: str, domain: str) -> tuple[str, str]:
    return DOMAIN_ROUTING.get(domain, DOMAIN_ROUTING[DEFAULT_DOMAIN]).get(event_type, DEFAULT_ROUTE)


def build_domain_body(route: str, domain: str) -> dict:
    """Domain-specific extras merged into the npu_handler POST body for
    `route`, on top of image_b64 -- e.g. yoloe needs "helmet"/"vest" in its
    classes to have any chance of catching a PPE violation on a
    construction site; the street domain's default classes never would.
    """
    if route == "/infer/yoloe":
        classes = DOMAIN_YOLOE_CLASSES.get(domain)
        return {"classes": classes} if classes else {}

    if route == "/infer/internvl":
        return {"text": DOMAIN_INTERNVL_PROMPTS.get(domain, DEFAULT_INTERNVL_PROMPT)}

    return {}


def push_yoloe_classes(domain: str):
    """Push this domain's yoloe classes to npu_handler immediately, config-
    only (no image_b64/frames_b64 -- do_POST's early-return branch for a
    classes-only body, see main.py's do_POST). Without this, npu_handler's
    yoloe engine only picks up a domain's classes the next time ai_agent
    happens to route an event to /infer/yoloe -- and since that engine is
    shared, single-instance state (set_classes() persists across requests),
    event_handler's own per-frame/-clip yoloe calls (which never send
    "classes") silently keep detecting whatever the last domain set. Calling
    this on every domain switch (and once at startup) keeps that shared
    state in sync with the active domain instead of trailing behind it.
    """
    classes = DOMAIN_YOLOE_CLASSES.get(domain)
    if not classes:
        return
    try:
        payload = json.dumps({"classes": classes}).encode("utf-8")
        request = urllib.request.Request(
            NPU_HANDLER_BASE_URL.rstrip("/") + "/infer/yoloe",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=NPU_REQUEST_TIMEOUT) as response:
            result = json.loads(response.read())
        print(f"[ai_agent] pushed yoloe classes for domain={domain}: {result.get('classes')}")
        publish_activity("yoloe_classes_pushed", domain=domain, classes=result.get("classes"))
    except Exception as exc:
        print(f"[ai_agent] failed to push yoloe classes for domain={domain}: {exc}")
        publish_activity("yoloe_classes_pushed", domain=domain, error=str(exc))


def call_npu_handler(route: str, frame_b64: str, domain: str) -> dict:
    body = {"image_b64": frame_b64, **build_domain_body(route, domain)}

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
    """Runs the perceive -> decide -> act -> report loop for one Kafka
    message, logging each step (print, for `docker logs`, plus
    publish_activity for GET /activity/stream) so the routing decision and
    its reasoning are visible without reading the ROUTING table.
    """
    event_type = event.get("event_type")
    frame_b64 = event.get("frame_b64")
    domain = get_domain()

    print(f"[ai_agent] perceive event_type={event_type} kind={event.get('kind')} domain={domain}")
    publish_activity("perceive", event_type=event_type, kind=event.get("kind"), domain=domain, has_frame=bool(frame_b64))

    if not frame_b64:
        print(f"[ai_agent] event_type={event_type} has no frame_b64, skipping")
        publish_activity("skip", event_type=event_type, reason="no frame_b64")
        return

    route, reason = decide_route(event_type, domain)
    print(f"[ai_agent] decide domain={domain} event_type={event_type} -> {route} ({reason})")
    publish_activity("decide", event_type=event_type, domain=domain, route=route, reason=reason)

    domain_body = build_domain_body(route, domain)
    print(f"[ai_agent] act calling {route} domain_extras={domain_body}")
    publish_activity("act", event_type=event_type, route=route, domain=domain, domain_extras=domain_body)
    try:
        npu_result = call_npu_handler(route, frame_b64, domain)
        print(f"[ai_agent] {route} mode={npu_result.get('mode')} latency_ms={npu_result.get('latency_ms')}")
        publish_activity(
            "act_result", event_type=event_type, route=route,
            mode=npu_result.get("mode"), latency_ms=npu_result.get("latency_ms"),
        )

        publish_result(producer, event, route, npu_result)
        print(f"[ai_agent] report published to '{RESULTS_TOPIC}'")
        publish_activity("report", event_type=event_type, route=route, topic=RESULTS_TOPIC)

        set_status("running", last_event_type=event_type, last_route=route, last_mode=npu_result.get("mode"))
    except Exception as exc:
        print(f"[ai_agent] {route} call failed: {exc}")
        publish_activity("error", event_type=event_type, route=route, error=str(exc))

        publish_result(producer, event, route, None, error=str(exc))
        publish_activity("report", event_type=event_type, route=route, topic=RESULTS_TOPIC, error=str(exc))

        set_status("degraded", reason=str(exc))


_shutdown_event = threading.Event()


def handle_domain_change(raw_value: bytes):
    """AGENT_DOMAIN_TOPIC message -> live routing-domain swap. Value is the
    plain domain name (no JSON envelope needed for a single string), same
    live-switch shape as npu_handler's models.yoloe checkpoint hot-swap.
    """
    domain = raw_value.decode("utf-8").strip().lower()
    if set_domain(domain):
        print(f"[ai_agent] domain switched -> {domain}")
        publish_activity("domain_change", domain=domain)
        set_status("running", domain=domain)
        push_yoloe_classes(domain)
    else:
        print(f"[ai_agent] ignoring unknown domain {domain!r} (known: {sorted(DOMAIN_ROUTING)})")
        publish_activity("domain_change", domain=domain, error="unknown domain, ignored")


def _connect_kafka():
    producer = KafkaProducer(bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS)
    consumer = KafkaConsumer(
        EVENTS_TOPIC,
        AGENT_DOMAIN_TOPIC,
        bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
        group_id="ai_agent",
    )
    return consumer, producer


def consumer_loop():
    """Background thread: connect to Kafka (both the consumer and the
    producer -- constructing either synchronously in main() raises
    kafka.errors.NoBrokersAvailable and crash-loops the whole service if
    the broker isn't up yet, found by actually starting ai_agent against an
    unreachable broker) and then consume events.detected (acting on each
    event) and agent.domain (swapping the live routing domain) off the same
    consumer -- one group, two topics, rather than a second Kafka
    connection just to watch for domain changes. Retries with backoff on
    connect failure, same reasoning as npu_handler's yoloe_model_consumer --
    an unhandled connect failure here would silently kill this thread once
    and leave ai_agent running but doing nothing, forever, with no sign of
    it in /health.
    """
    # Only an HTTP call to npu_handler, no Kafka involved -- do this first,
    # not gated behind the connect loop below, so the starting domain's
    # yoloe classes reach npu_handler immediately even when Kafka is
    # unreachable (found by testing with AGENT_DOMAIN=construction against
    # an unreachable broker: the push never ran because it was sitting
    # after an infinite Kafka-connect retry loop).
    push_yoloe_classes(get_domain())

    backoff = 5
    consumer = producer = None
    while consumer is None and not _shutdown_event.is_set():
        try:
            consumer, producer = _connect_kafka()
        except Exception as exc:
            print(f"[ai_agent] broker unreachable ({exc}), retrying in {backoff}s")
            set_status("degraded", reason=f"Kafka broker unreachable: {exc}")
            _shutdown_event.wait(backoff)
            backoff = min(backoff * 2, 60)

    if _shutdown_event.is_set():
        return

    print(f"[ai_agent] consuming '{EVENTS_TOPIC}' + '{AGENT_DOMAIN_TOPIC}', publishing to '{RESULTS_TOPIC}', domain={get_domain()}")
    set_status("running", domain=get_domain())

    while not _shutdown_event.is_set():
        try:
            for message in consumer:
                if _shutdown_event.is_set():
                    break
                try:
                    if message.topic == AGENT_DOMAIN_TOPIC:
                        handle_domain_change(message.value)
                    else:
                        event = json.loads(message.value)
                        handle_event(producer, event)
                except Exception as exc:
                    print(f"[ai_agent] failed to process message on '{message.topic}': {exc}")
        except KafkaError as exc:
            print(f"[ai_agent] lost connection to broker ({exc}), reconnecting in 5s")
            _shutdown_event.wait(5)
            try:
                consumer.close()
            except Exception:
                pass
            try:
                consumer = KafkaConsumer(
                    EVENTS_TOPIC, AGENT_DOMAIN_TOPIC,
                    bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS, group_id="ai_agent",
                )
            except KafkaError:
                consumer = None


class Handler(BaseHTTPRequestHandler):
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
        """SSE feed of the perceive/decide/act/report chain-of-thought for
        every event this service handles, as it happens.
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

    print(f"[ai_agent] listening on :{SERVICE_PORT} (GET /health, GET /activity/stream)")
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
