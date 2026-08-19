import base64
import json
import os
import queue
import signal
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
from kafka import KafkaConsumer, KafkaProducer

from video_helper import decode_clip_frames, extract_clip_frames_b64
from audio_helper import clip_has_audio, extract_clip_audio_f32
import severity
from config_loader import CONFIG

CAMERA_TOPIC = os.environ.get("CAMERA_TOPIC", CONFIG.get("kafka", "camera_topic"))
CLIPS_TOPIC = os.environ.get("CLIPS_TOPIC", CONFIG.get("kafka", "clips_topic"))
EVENTS_TOPIC = os.environ.get("EVENTS_TOPIC", CONFIG.get("kafka", "events_topic"))
ALERTS_TOPIC = os.environ.get("ALERTS_TOPIC", CONFIG.get("kafka", "alerts_topic"))
# a human operator's ignore/claimed decision on an unattended-object report,
# published by whatever reviews camera's /activity/stream (dashboard, etc.)
# -- see operator_decisions_worker() below
OPERATOR_DECISIONS_TOPIC = os.environ.get(
    "OPERATOR_DECISIONS_TOPIC", CONFIG.get("kafka", "operator_decisions_topic")
)
KAFKA_BOOTSTRAP_SERVERS = os.environ.get("KAFKA_BOOTSTRAP_SERVERS", CONFIG.get("kafka", "bootstrap_servers"))
SERVICE_PORT = int(os.environ.get("SERVICE_PORT", CONFIG.get("server", "service_port")))
NPU_HANDLER_URL = os.environ.get("NPU_HANDLER_URL", CONFIG.get("npu", "handler_url"))
# videomae/xclip only make sense for clips (both need >= 8 frames), so
# npu_worker only calls these for kind == "clip", never for single frames.
NPU_VIDEOMAE_URL = os.environ.get("NPU_VIDEOMAE_URL", CONFIG.get("npu", "videomae_url"))
NPU_XCLIP_URL = os.environ.get("NPU_XCLIP_URL", CONFIG.get("npu", "xclip_url"))
NPU_YAMNET_URL = os.environ.get("NPU_YAMNET_URL", CONFIG.get("npu", "yamnet_url"))
NPU_REQUEST_TIMEOUT = float(os.environ.get("NPU_REQUEST_TIMEOUT", CONFIG.get("npu", "request_timeout")))
CAMERA_OVERLAY_URL = os.environ.get("CAMERA_OVERLAY_URL", CONFIG.get("camera", "overlay_url"))
CAMERA_UNATTENDED_VERDICT_URL = os.environ.get(
    "CAMERA_UNATTENDED_VERDICT_URL", CONFIG.get("camera", "unattended_verdict_url")
)
# raw clip bytes published to CLIPS_TOPIC routinely exceed Kafka's 1MB
# default message size; must be raised together with the broker's own
# message.max.bytes (see main()).
MAX_KAFKA_MESSAGE_BYTES = int(os.environ.get("MAX_KAFKA_MESSAGE_BYTES", 20 * 1024 * 1024))
# npu_worker processes one item at a time (yoloe, then for clips also
# videomae/xclip/yamnet sequentially -- see npu_worker()) at ~40s/item, while
# camera posts roughly every 5s -- so ~8 items arrive per drain cycle
# regardless of buffer size. Rather than just keeping the newest arrivals
# (a plain sliding window), the buffer is ranked by score -- see
# add_to_internal_buffer() -- so an unattended-object report or a frame that
# looks meaningfully different from what's already buffered can outlive
# fresher-but-redundant arrivals.
BUFFER_QUEUE_MAXSIZE = int(os.environ.get("BUFFER_QUEUE_MAXSIZE", 8))
# how many frames to sample (evenly across the clip's duration) when hashing
# a clip for buffer novelty scoring -- decode_clip_frames() already decodes
# every frame just to reach the last one, so sampling several instead of one
# is free; it just means novelty reflects what happens across the whole
# clip, not only its final moment.
BUFFER_HASH_FRAMES = int(os.environ.get("BUFFER_HASH_FRAMES", 8))

_state_lock = threading.Lock()
_state = {"status": "starting", "last_update": None, "detail": {}}

_buffer_lock = threading.Lock()
_buffer_items = []  # list of {"kind", "data", "dhashes", "score"}, capped at BUFFER_QUEUE_MAXSIZE


def set_status(status: str, **detail):
    with _state_lock:
        _state["status"] = status
        _state["last_update"] = time.time()
        _state["detail"] = detail


def _dhash(gray_frame):
    """8x8 difference-hash of a grayscale frame -- cheap and stable enough to
    tell "basically the same scene" from "something changed", which is all
    the buffer's novelty scoring needs. Not a rigorous perceptual hash.
    """
    small = cv2.resize(gray_frame, (9, 8), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    bits = 0
    for bit in diff.flatten():
        bits = (bits << 1) | int(bit)
    return bits


def _uniform_sample(items, n):
    if len(items) <= n:
        return items
    return [items[i] for i in np.linspace(0, len(items) - 1, n, dtype=int)]


def _representative_dhashes(data, kind):
    """dHashes representing a frame/clip payload -- one hash for a single
    frame, or up to BUFFER_HASH_FRAMES hashes evenly sampled across a clip's
    duration, so novelty scoring reflects the whole clip rather than one
    moment in it. Returns None if decoding fails, in which case novelty
    falls back to 1.0 (treated as unlike anything already buffered) rather
    than blocking the buffer on a bad payload.
    """
    try:
        if kind == "clip":
            frames = _uniform_sample(decode_clip_frames(data), BUFFER_HASH_FRAMES)
        else:
            frames = [cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)]
        hashes = [_dhash(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)) for f in frames if f is not None]
        return hashes or None
    except Exception:
        return None


def _similarity(hashes_a, hashes_b):
    """Average per-frame similarity between two hash sequences, paired by
    index -- both sides are sampled the same way, so index i lands at
    roughly the same point in each clip's timeline. A single-frame payload
    (kind="frame") is just a length-1 sequence, so this also covers frames.
    """
    pairs = list(zip(hashes_a, hashes_b))
    if not pairs:
        return 0.0
    return sum(1.0 - bin(a ^ b).count("1") / 64 for a, b in pairs) / len(pairs)


def add_to_internal_buffer(data, kind="frame", unattended=False):
    """Add data to the scored internal buffer (max BUFFER_QUEUE_MAXSIZE
    items). Score = unattended flag (0/1, from camera's unattended_keys) +
    novelty (1 - max similarity to whatever else is buffered, via
    _representative_dhashes; 1.0 if the buffer is empty or hashing failed).

    When full, the lowest-scoring item among {current occupants, incoming
    item} is the one that doesn't survive -- so a redundant new frame can
    itself be the one dropped, leaving the buffer unchanged.
    """
    dhashes = _representative_dhashes(data, kind)

    with _buffer_lock:
        if _buffer_items and dhashes:
            novelty = 1.0 - max(_similarity(dhashes, item["dhashes"]) for item in _buffer_items if item["dhashes"])
        else:
            novelty = 1.0
        score = (1.0 if unattended else 0.0) + novelty
        candidate = {"kind": kind, "data": data, "dhashes": dhashes, "score": score}

        if len(_buffer_items) < BUFFER_QUEUE_MAXSIZE:
            _buffer_items.append(candidate)
            return

        weakest_idx = min(range(len(_buffer_items)), key=lambda i: _buffer_items[i]["score"])
        if _buffer_items[weakest_idx]["score"] >= score:
            dropped, dropped_reason = candidate, "incoming"
        else:
            dropped, dropped_reason = _buffer_items[weakest_idx], "buffered"
            _buffer_items[weakest_idx] = candidate

    print(
        f"[event_handler] buffer full (maxsize={BUFFER_QUEUE_MAXSIZE}), dropped {dropped_reason} "
        f"{dropped['kind']} (score={dropped['score']:.2f}) for incoming {kind} (score={score:.2f})"
    )
    publish_activity(
        "in", source="camera", kind=kind, dropped=dropped["kind"],
        dropped_reason=dropped_reason, buffer_full=True,
    )


def pop_best_buffered():
    """Remove and return the highest-scoring (kind, data) item, or None if
    the buffer is empty. See add_to_internal_buffer() for scoring.
    """
    with _buffer_lock:
        if not _buffer_items:
            return None
        best_idx = max(range(len(_buffer_items)), key=lambda i: _buffer_items[i]["score"])
        item = _buffer_items.pop(best_idx)
    return item["kind"], item["data"]


def publish_to_kafka(producer, topic, value, key=None):
    """Fire-and-forget send with an errback for logging -- never blocks the
    caller (do_POST/npu_worker) waiting on the broker, and a down/unreachable
    broker degrades to "logged and dropped" rather than taking the caller
    down with it.
    """
    if producer is None:
        return
    try:
        future = producer.send(topic, value=value, key=key)
        future.add_errback(
            lambda exc: print(f"[event_handler] failed to publish to '{topic}': {exc}")
        )
    except Exception as exc:
        print(f"[event_handler] failed to publish to '{topic}': {exc}")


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
            "/frames": ("image_b64", "frame", CAMERA_TOPIC),
            "/clips": ("clip_b64", "clip", CLIPS_TOPIC),
        }
        route = routes.get(self.path)
        if route is None:
            self.send_response(404)
            self.end_headers()
            return
        field, kind, topic = route

        length = int(self.headers.get("Content-Length", 0))
        try:
            payload = json.loads(self.rfile.read(length))
            data = base64.b64decode(payload[field])
            camera_id = payload.get("camera_id")
            # present only on /frames, when camera is reporting a
            # newly-confirmed unattended object -- surfaced here so whatever
            # reviews /activity/stream has the key to reference when it
            # publishes an ignore/claimed verdict to OPERATOR_DECISIONS_TOPIC
            unattended_keys = payload.get("unattended_keys")

            add_to_internal_buffer(data, kind=kind, unattended=bool(unattended_keys)) # kind = "clip" or "frame" depend on the route received from camera
            publish_activity(
                "in", source="camera", kind=kind, bytes=len(data),
                **({"unattended_keys": unattended_keys} if unattended_keys else {}),
            )
            # raw frame/clip bytes go straight onto Kafka too, decoupled from
            # the npu inference path below -- camera_id (when the camera
            # sends one, currently only /clips does) keys the message so a
            # consumer partitioned by camera sees one camera's clips in order
            publish_to_kafka(
                self.producer, topic, data,
                key=camera_id.encode("utf-8") if camera_id else None,
            )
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



def send_audio_to_npu(clip_bytes):
    """Extract the clip's audio track and POST it to npu_handler's
    /infer/yamnet route (a single batch inference over the whole ~5s clip,
    not the live mic loop behind GET /audio/yamnet). Returns None if the
    clip has no audio track, extraction fails, or the request fails.
    """
    if not clip_has_audio(clip_bytes):
        return None

    waveform_bytes = extract_clip_audio_f32(clip_bytes)
    if waveform_bytes is None:
        return None

    try:
        body = {"audio_b64": base64.b64encode(waveform_bytes).decode("ascii")}
        payload = json.dumps(body).encode("utf-8")
        publish_activity("out", target="npu_handler", engine="yamnet", kind="clip", bytes=len(payload))
        request = urllib.request.Request(
            NPU_YAMNET_URL,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=NPU_REQUEST_TIMEOUT) as response:
            result = json.loads(response.read())
            publish_activity(
                "in", source="npu_handler", engine="yamnet", kind="clip",
                mode=result.get("mode"), latency_ms=result.get("latency_ms"),
            )
            return result
    except Exception as exc:
        publish_activity("in", source="npu_handler", engine="yamnet", kind="clip", error=str(exc))
        print(f"[event_handler] Failed to send to NPU (yamnet): {exc}")
        return None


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


def send_unattended_verdict_to_camera(key, verdict, timeout=5):
    """POST an operator's ignore/claimed decision back to camera's
    /unattended/verdict route, keyed by the same (grid_x, grid_y) tuple
    camera used when it first reported the object. "ignore" makes camera
    suppress that spot for good; "claimed" clears it so a later object in
    the same spot can flag again.
    """
    try:
        payload = json.dumps({"key": list(key), "verdict": verdict}).encode("utf-8")
        request = urllib.request.Request(
            CAMERA_UNATTENDED_VERDICT_URL,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=timeout):
            pass
    except Exception as exc:
        print(f"[event_handler] Failed to send unattended verdict to camera: {exc}")


def raise_severity_alerts(kind, videomae_result, xclip_result):
    """Run severity.check_severity() over this clip's videomae+xclip results
    and publish anything at warning/alert level to ALERTS_TOPIC immediately
    -- independent of determine_event_type(), which only publishes
    videomae's *or* xclip's winning label to events.detected, so a
    severity-worthy label from the losing engine wouldn't otherwise surface.
    """
    verdict = severity.check_severity(videomae_result, xclip_result)
    if verdict["level"] is None:
        return

    print(
        f"[event_handler] severity {verdict['level']}: "
        f"videomae={verdict['videomae_label']} xclip={verdict['xclip_label']}"
    )
    publish_activity(
        "out", target="alerts", kind=kind, level=verdict["level"], source="severity",
        videomae_label=verdict["videomae_label"], xclip_label=verdict["xclip_label"],
    )
    alert_payload = {
        "ts": time.time(),
        "kind": kind,
        "level": verdict["level"],
        "source": "severity",
        "videomae_label": verdict["videomae_label"],
        "xclip_label": verdict["xclip_label"],
    }
    publish_to_kafka(Handler.producer, ALERTS_TOPIC, json.dumps(alert_payload).encode("utf-8"))


def raise_ppe_warning(kind, yoloe_result):
    """Run severity.check_ppe() over this frame/clip's yoloe detections and
    publish a warning to ALERTS_TOPIC if any tracked person is missing a
    helmet or vest. Requires "helmet"/"vest" in npu_handler's yoloe classes
    (see YOLOE_CLASSES in npu_handler/config.cfg) -- without them, yoloe
    never detects either and every person comes back non-compliant, see
    severity.check_ppe's docstring.
    """
    verdict = severity.check_ppe(yoloe_result)
    if verdict["compliant"] or verdict["person_count"] == 0:
        return

    print(f"[event_handler] severity warning: ppe violations={len(verdict['violations'])} of {verdict['person_count']} people")
    publish_activity(
        "out", target="alerts", kind=kind, level="warning", source="ppe",
        person_count=verdict["person_count"], violation_count=len(verdict["violations"]),
    )
    alert_payload = {
        "ts": time.time(),
        "kind": kind,
        "level": "warning",
        "source": "ppe",
        "person_count": verdict["person_count"],
        "violations": verdict["violations"],
    }
    publish_to_kafka(Handler.producer, ALERTS_TOPIC, json.dumps(alert_payload).encode("utf-8"))


_shutdown_event = threading.Event()

def determine_event_type(kind, videomae_result, xclip_result, yamnet_result):
    """Determine the event type for a clip from the two action-recognition
    engines' results, falling back to audio when neither has one. videomae is
    the fine-tuned classifier (closed 8-class vocabulary matching this
    project's threat prompts) so it wins when it loaded a real model; xclip
    (zero-shot, no training needed to add/change classes) is next; yamnet
    (audio) only wins when the clip had no usable video-based verdict at all,
    e.g. a gunshot or scream just off-camera.

    Only clips carry enough frames for either video engine; single frames
    return None.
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

    if yamnet_result and yamnet_result.get("mode") == "yamnet_clip":
        detections = yamnet_result.get("detections") or []
        if detections:
            return f"audio:{detections[0].get('category', detections[0].get('class_name'))}"

    return None


def npu_worker():
    while not _shutdown_event.is_set():
        item = pop_best_buffered()
        if item is None:
            _shutdown_event.wait(0.1)
            continue
        kind, data = item
        result = send_to_npu(data, kind=kind)
        if result is not None:
            print(f"[event_handler] npu result for {kind}: mode={result.get('mode')} latency_ms={result.get('latency_ms')}")
            raise_ppe_warning(kind, result)
            if result.get("mode") == "yoloe_clip":
                per_frame_modes = [fr.get("mode") for fr in result.get("frames", [])]
                overlay_frames = [
                    fr["overlay_b64"] for fr in result.get("frames", []) if fr.get("overlay_b64")
                ]
                print(f"[event_handler] yoloe_clip: {len(overlay_frames)}/{len(per_frame_modes)} frames had overlays, per-frame modes={set(per_frame_modes)}")
                if overlay_frames:
                    send_overlay_clip_to_camera(overlay_frames)
                    publish_activity("out", target="camera", kind=kind, frames=len(overlay_frames))

        videomae_result = xclip_result = yamnet_result = None
        if kind == "clip":
            videomae_result = send_to_npu(data, kind=kind, url=NPU_VIDEOMAE_URL, engine="videomae")
            if videomae_result is not None:
                print(f"[event_handler] videomae result: mode={videomae_result.get('mode')} "
                      f"predictions={videomae_result.get('outputs', {}).get('predictions')}")

            xclip_result = send_to_npu(data, kind=kind, url=NPU_XCLIP_URL, engine="xclip")
            if xclip_result is not None:
                print(f"[event_handler] xclip result: mode={xclip_result.get('mode')} "
                      f"label={xclip_result.get('outputs', {}).get('label')}")

            yamnet_result = send_audio_to_npu(data)
            if yamnet_result is not None:
                print(f"[event_handler] yamnet result: mode={yamnet_result.get('mode')} "
                      f"detections={[d.get('class_name') for d in yamnet_result.get('detections', [])]}")

            raise_severity_alerts(kind, videomae_result, xclip_result)

        event_type = determine_event_type(kind, videomae_result, xclip_result, yamnet_result)
        if event_type is not None:
            publish_activity("out", target="events", kind=kind, event_type=event_type)
            print(f"[event_handler] event_type={event_type}")
            # last frame of the clip, so a consumer (ai_agent) can act on the
            # event without needing to separately fetch/correlate the clip
            # from camera.clips -- everything it needs is in one message
            try:
                frame_b64 = extract_clip_frames_b64(data)[-1]
            except Exception:
                frame_b64 = None
            event_payload = {
                "ts": time.time(),
                "kind": kind,
                "event_type": event_type,
                "frame_b64": frame_b64,
                "videomae": {
                    "mode": videomae_result.get("mode"),
                    "predictions": videomae_result.get("outputs", {}).get("predictions"),
                } if videomae_result else None,
                "xclip": {
                    "mode": xclip_result.get("mode"),
                    "label": xclip_result.get("outputs", {}).get("label"),
                } if xclip_result else None,
                "yamnet": {
                    "mode": yamnet_result.get("mode"),
                    "speech_detected": yamnet_result.get("speech_detected"),
                    "call_whisper": yamnet_result.get("call_whisper"),
                    "high_priority_detected": yamnet_result.get("high_priority_detected"),
                    "detections": yamnet_result.get("detections"),
                } if yamnet_result else None,
            }
            publish_to_kafka(Handler.producer, EVENTS_TOPIC, json.dumps(event_payload).encode("utf-8"))


def kafka_connect_worker():
    """KafkaProducer(...) raises synchronously (kafka.errors.NoBrokersAvailable)
    if the broker isn't reachable at construction time. Run off the main
    thread and retry with backoff instead of letting that crash-loop the
    whole service -- ingest (POST /frames, POST /clips -> npu_handler) and
    Kafka publishing are meant to be independent (publish_to_kafka() already
    no-ops while Handler.producer is None), so a slow/unreachable broker at
    startup shouldn't block the HTTP server or npu_worker from coming up at
    all. Found by actually starting event_handler against an unreachable
    broker, not by reading the code.
    """
    backoff = 5
    while not _shutdown_event.is_set():
        try:
            # max_request_size raised well past kafka-python's 1MB default --
            # clips (CLIP_DURATION_SEC * CLIP_FPS frames of mp4) routinely
            # exceed that. The broker's own message.max.bytes (and, if
            # replicated, replica.fetch.max.bytes) must be raised to match
            # or these sends get accepted locally and rejected server-side.
            Handler.producer = KafkaProducer(
                bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
                max_request_size=MAX_KAFKA_MESSAGE_BYTES,
                buffer_memory=max(MAX_KAFKA_MESSAGE_BYTES * 4, 33554432),
            )
            print("[event_handler] connected to Kafka")
            return
        except Exception as exc:
            print(f"[event_handler] Kafka broker unreachable ({exc}), retrying in {backoff}s")
            _shutdown_event.wait(backoff)
            backoff = min(backoff * 2, 60)


def operator_decisions_worker():
    """Consume OPERATOR_DECISIONS_TOPIC (a human reviewer's ignore/claimed
    call on an unattended-object report, published by whatever reads
    /activity/stream) and relay each verdict to camera. Same
    connect-with-backoff shape as kafka_connect_worker, since KafkaConsumer(
    ...) also raises synchronously against an unreachable broker.

    Each message is expected to be JSON: {"key": [grid_x, grid_y],
    "verdict": "ignore" | "claimed"}.
    """
    backoff = 5
    consumer = None
    while not _shutdown_event.is_set():
        try:
            if consumer is None:
                consumer = KafkaConsumer(
                    OPERATOR_DECISIONS_TOPIC,
                    bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
                    auto_offset_reset="latest",
                    group_id="event_handler",
                    consumer_timeout_ms=1000,  # so the loop can re-check _shutdown_event
                )
                print(f"[event_handler] consuming operator decisions from '{OPERATOR_DECISIONS_TOPIC}'")
            for message in consumer:
                try:
                    decision = json.loads(message.value)
                    key = decision["key"]
                    verdict = decision["verdict"]
                except (KeyError, ValueError, TypeError) as exc:
                    print(f"[event_handler] malformed operator decision, dropping: {exc}")
                    continue
                print(f"[event_handler] operator verdict key={key} verdict={verdict}")
                send_unattended_verdict_to_camera(key, verdict)
                if _shutdown_event.is_set():
                    break
            backoff = 5  # consumer loop exited cleanly (just the 1s poll timeout) -- reset backoff
        except Exception as exc:
            print(f"[event_handler] operator decisions consumer error ({exc}), reconnecting in {backoff}s")
            consumer = None
            _shutdown_event.wait(backoff)
            backoff = min(backoff * 2, 60)
    if consumer is not None:
        consumer.close()


def main():
    set_status("running")

    threading.Thread(target=kafka_connect_worker, daemon=True).start()

    worker = threading.Thread(target=npu_worker, daemon=True)
    worker.start()

    decisions_worker = threading.Thread(target=operator_decisions_worker, daemon=True)
    decisions_worker.start()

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
        decisions_worker.join(timeout=5)
        server.server_close()
        if Handler.producer is not None:
            Handler.producer.close()
        set_status("stopped")
        print("[event_handler] shutdown complete")

if __name__ == "__main__":
    main()
