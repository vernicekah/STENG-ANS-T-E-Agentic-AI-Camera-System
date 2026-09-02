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
from typing import Any

from video_helper import decode_clip_frames, extract_clip_frames_b64, motion_centered_frames_b64
from audio_helper import extract_clip_audio_f32
from ppe_tracking import track_frames, track_violations
import severity
from action_fusion import EQUIV as FUSION_EQUIV, get_fusion
from intern_alert import classify_internvl_text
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
# lets an operator flip the internal buffer's strategy live (see
# set_buffer_mode()/get_buffer_mode() and buffer_mode_worker() below) without
# restarting event_handler.
BUFFER_MODE_TOPIC = os.environ.get("BUFFER_MODE_TOPIC", CONFIG.get("kafka", "buffer_mode_topic"))
MODEL_CONFIG_TOPIC = os.environ.get(
    "MODEL_CONFIG_TOPIC",
    CONFIG.get("kafka", "model_config_topic", fallback="model.config"),
)
UNATTENDED_TOPIC = os.environ.get(
    "UNATTENDED_TOPIC",
    CONFIG.get("kafka", "unattended_topic", fallback="unattended.detected"),
)
CAMERA_ID = os.environ.get("CAMERA_ID", "Camera01")
KAFKA_BOOTSTRAP_SERVERS = os.environ.get("KAFKA_BOOTSTRAP_SERVERS", CONFIG.get("kafka", "bootstrap_servers"))
SERVICE_PORT = int(os.environ.get("SERVICE_PORT", CONFIG.get("server", "service_port")))
NPU_HANDLER_URL = os.environ.get("NPU_HANDLER_URL", CONFIG.get("npu", "handler_url"))
# videomae/xclip only make sense for clips (both need >= 8 frames), so
# npu_worker only calls these for kind == "clip", never for single frames.
NPU_VIDEOMAE_URL = os.environ.get("NPU_VIDEOMAE_URL", CONFIG.get("npu", "videomae_url"))
NPU_XCLIP_URL = os.environ.get("NPU_XCLIP_URL", CONFIG.get("npu", "xclip_url"))
NPU_YAMNET_URL = os.environ.get("NPU_YAMNET_URL", CONFIG.get("npu", "yamnet_url"))
NPU_WHISPER_URL = os.environ.get("NPU_WHISPER_URL", CONFIG.get("npu", "whisper_url"))
NPU_INTERNVL_URL = os.environ.get("NPU_INTERNVL_URL", CONFIG.get("npu", "internvl_url"))
NPU_FUSION_URL = os.environ.get(
    "NPU_FUSION_URL",
    CONFIG.get("npu", "fusion_url", fallback="http://host.docker.internal:8084/infer/fusion"),
)
NPU_AGGREGATOR_URL = os.environ.get(
    "NPU_AGGREGATOR_URL",
    CONFIG.get("npu", "aggregator_url", fallback="http://host.docker.internal:8084/infer/aggregator"),
)
DEFAULT_INTERNVL_PROMPT = "Describe what is happening in this image in one sentence."
NPU_REQUEST_TIMEOUT = float(os.environ.get("NPU_REQUEST_TIMEOUT", CONFIG.get("npu", "request_timeout")))
AGGREGATOR_REQUEST_TIMEOUT = float(os.environ.get("AGGREGATOR_REQUEST_TIMEOUT", NPU_REQUEST_TIMEOUT))
# Whisper transcription is bounded on the npu_handler side now (WHISPER_MAX_NEW_TOKENS
# etc.) but a cold or NPU-contended run can still outlast the shared 30s budget --
# give it its own, longer ceiling. The whole clip pipeline is fire-and-forget
# (do_POST acks camera immediately, npu_worker runs this on a background thread),
# so a longer whisper wait costs nothing upstream; it just means the transcript
# lands instead of being dropped.
WHISPER_REQUEST_TIMEOUT = float(os.environ.get("WHISPER_REQUEST_TIMEOUT", max(NPU_REQUEST_TIMEOUT, 60.0)))
CAMERA_OVERLAY_URL = os.environ.get("CAMERA_OVERLAY_URL", CONFIG.get("camera", "overlay_url"))
CAMERA_UNATTENDED_VERDICT_URL = os.environ.get(
    "CAMERA_UNATTENDED_VERDICT_URL", CONFIG.get("camera", "unattended_verdict_url")
)
# raw clip bytes published to CLIPS_TOPIC routinely exceed Kafka's 1MB
# default message size; must be raised together with the broker's own
# message.max.bytes (see main()).
MAX_KAFKA_MESSAGE_BYTES = int(os.environ.get("MAX_KAFKA_MESSAGE_BYTES", 20 * 1024 * 1024))
PUBLISH_RAW_MEDIA_TO_KAFKA = os.environ.get(
    "PUBLISH_RAW_MEDIA_TO_KAFKA", "true"
).lower() in {"1", "true", "yes", "on"}
# npu_worker only runs yoloe while reviewing recorded footage in the
# construction domain -- i.e. buffer mode "scored" AND the active domain is
# "construction" (see yoloe_enabled_for_current_state()). In "single" (live
# webcam) mode yoloe never runs, and in "scored" mode for any other domain it
# never runs either. Skipping the yoloe call also skips everything downstream
# of it: PPE warnings (raise_ppe_warning), weapon alerts (raise_weapon_alert),
# the annotated overlay clip pushed back to the camera, and the yoloe
# detections in the event's primary_visual / aggregator evidence.
YOLOE_DOMAIN = os.environ.get("YOLOE_DOMAIN", "construction").strip().lower()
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

# JSON event outputs are buffered while Kafka is temporarily unavailable.
# This avoids losing a completed inference result just because Wi-Fi/broker
# connectivity was down at the moment the model finished.
_kafka_outbox_lock = threading.Lock()
_kafka_outbox = []
KAFKA_OUTBOX_MAX_RECORDS = max(1, int(os.environ.get("KAFKA_OUTBOX_MAX_RECORDS", "1000")))

_buffer_lock = threading.Lock()
_buffer_items = []  # list of {"kind", "data", "metadata", "dhashes", "score"}

# Buffering strategy, switchable at runtime via set_buffer_mode() (e.g. from a
# future admin hook) rather than fixed at startup like the other BUFFER_*
# settings above -- "scored" is add_to_internal_buffer()'s existing
# novelty/unattended ranking; "single" drops all of that and just keeps the
# most recent item (capacity 1, always overwrite, no hashing).
_buffer_mode_lock = threading.Lock()
_buffer_mode = "scored"


def set_buffer_mode(mode: str):
    if mode not in ("scored", "single"):
        raise ValueError(f"unknown buffer mode: {mode!r}")
    with _buffer_mode_lock:
        global _buffer_mode
        _buffer_mode = mode


def get_buffer_mode() -> str:
    with _buffer_mode_lock:
        return _buffer_mode

# Latest domain config handed down by ai_agent (now the front of the
# pipeline -- see /frames, /clips) on every request: which yoloe classes and
# internvl prompt fit the currently-active domain (construction/road/street).
# One shared value, not per-buffered-item, since the domain changes rarely
# (a live agent.domain switch) relative to per-frame traffic -- same
# assumption ai_agent's old push_yoloe_classes() made about npu_handler's
# yoloe engine being shared, single-instance state.
_domain_config_lock = threading.Lock()
_domain_config = {"domain": None, "yoloe_classes": None, "internvl_prompt": None}


def set_domain_config(config: dict):
    with _domain_config_lock:
        _domain_config.update(config or {})


def get_domain_config() -> dict:
    with _domain_config_lock:
        return dict(_domain_config)


# Global operator-managed model configuration delivered by the dashboard on
# Kafka model.config.  The domain config from ai_agent remains the fallback,
# but Management Console values take precedence when present.
_management_config_lock = threading.Lock()
_management_config = {
    "revision": 0,
    "internvl_prompt": None,
    "internvl_max_tokens": 200,
    "yoloe_items": None,
    # Additive metadata only for operator-added YOLOE items. Existing
    # domain/PPE classes have no entry and keep their original behavior.
    "yoloe_item_settings": None,
    "xclip_actions": None,
}


def set_management_config(config: dict):
    with _management_config_lock:
        incoming_revision = int((config or {}).get("revision") or 0)
        current_revision = int(_management_config.get("revision") or 0)
        if incoming_revision < current_revision:
            return False

        prompt = str((config or {}).get("internvl_prompt") or "").strip() or None
        try:
            internvl_max_tokens = int((config or {}).get("internvl_max_tokens", 200))
        except (TypeError, ValueError):
            internvl_max_tokens = 200
        internvl_max_tokens = max(50, min(500, internvl_max_tokens))

        raw_yoloe = (config or {}).get("yoloe_items")
        yoloe_items = None
        if isinstance(raw_yoloe, list):
            yoloe_items = []
            seen = set()
            for value in raw_yoloe:
                item = str(value or "").strip()
                key = item.casefold()
                if item and key not in seen:
                    seen.add(key)
                    yoloe_items.append(item)
            if not yoloe_items:
                yoloe_items = None

        raw_yoloe_settings = (config or {}).get("yoloe_item_settings")
        yoloe_item_settings = None
        if isinstance(raw_yoloe_settings, list):
            yoloe_item_settings = []
            seen = set()
            for value in raw_yoloe_settings:
                if not isinstance(value, dict):
                    continue
                item = str(value.get("item") or "").strip()
                category = str(value.get("category") or "").strip().lower()
                selected_severity = str(value.get("severity") or "").strip().lower()
                key = item.casefold()
                if (
                    item
                    and category in {"object", "person", "safety", "weapon", "ppe", "vehicle"}
                    and selected_severity in {"normal", "medium", "critical"}
                    and key not in seen
                ):
                    seen.add(key)
                    yoloe_item_settings.append({
                        "item": item,
                        "category": category,
                        "severity": selected_severity,
                    })
            if not yoloe_item_settings:
                yoloe_item_settings = None

        raw_actions = (config or {}).get("xclip_actions")
        xclip_actions = None
        if isinstance(raw_actions, list):
            xclip_actions = []
            seen = set()
            for value in raw_actions:
                if not isinstance(value, dict):
                    continue
                action = str(value.get("action") or "").strip()
                description = str(value.get("description") or "").strip()
                key = action.casefold()
                if action and description and key not in seen:
                    seen.add(key)
                    action_config = {
                        "action": action,
                        "description": description,
                    }
                    selected_severity = str(value.get("severity") or "").strip().lower()
                    if selected_severity in {"normal", "medium", "critical"}:
                        action_config["severity"] = selected_severity
                    xclip_actions.append(action_config)
            if not xclip_actions:
                xclip_actions = None

        _management_config.update({
            "revision": incoming_revision,
            "internvl_prompt": prompt,
            "internvl_max_tokens": internvl_max_tokens,
            "yoloe_items": yoloe_items,
            "yoloe_item_settings": yoloe_item_settings,
            "xclip_actions": xclip_actions,
        })
        return True


def get_management_config() -> dict:
    with _management_config_lock:
        return {
            "revision": _management_config.get("revision", 0),
            "internvl_prompt": _management_config.get("internvl_prompt"),
            "internvl_max_tokens": int(_management_config.get("internvl_max_tokens") or 200),
            "yoloe_items": list(_management_config["yoloe_items"])
            if _management_config.get("yoloe_items") else None,
            "yoloe_item_settings": [dict(item) for item in _management_config["yoloe_item_settings"]]
            if _management_config.get("yoloe_item_settings") else None,
            "xclip_actions": [dict(item) for item in _management_config["xclip_actions"]]
            if _management_config.get("xclip_actions") else None,
        }


def get_active_yoloe_classes():
    managed = get_management_config().get("yoloe_items")
    return managed or get_domain_config().get("yoloe_classes")


def yoloe_enabled_for_current_state():
    """yoloe (and everything gated on its detections -- PPE warnings, weapon
    alerts, the overlay clip pushed to the camera, yoloe evidence in the
    event/aggregator) runs only while reviewing recorded test footage in the
    construction domain: buffer mode "scored" AND the active domain is
    YOLOE_DOMAIN ("construction"). In live ("single") mode it never runs; in
    "scored" mode for any other domain it never runs.
    """
    if get_buffer_mode() != "scored":
        return False
    domain = str(get_domain_config().get("domain") or "").strip().lower()
    return domain == YOLOE_DOMAIN


def get_active_xclip_prompts():
    actions = get_management_config().get("xclip_actions")
    if not actions:
        return None
    return {
        item["action"]: item["description"]
        for item in actions
        if item.get("action") and item.get("description")
    } or None


def get_custom_yoloe_settings():
    """Return only operator-added YOLOE metadata. Built-in/domain items do
    not have settings entries, which is how the original PPE/domain logic is
    kept completely separate from this custom severity feature.
    """
    return get_management_config().get("yoloe_item_settings") or []


def get_custom_xclip_severity():
    """Map operator-added actions carrying explicit Management Console severity.
    Built-in actions omit this field and continue through severity.py. Normal
    is kept as metadata (but does not publish an alert).
    """
    return {
        str(item.get("action") or "").strip().casefold(): str(item.get("severity") or "").strip().lower()
        for item in (get_management_config().get("xclip_actions") or [])
        if str(item.get("severity") or "").strip().lower() in {"normal", "medium", "critical"}
    }


def is_custom_xclip_action(label: str | None) -> bool:
    """True only for actions added through Management Console.

    Built-in actions have no severity field. This lets a newly-added XCLIP
    class surface as the event type without changing VideoMAE priority for
    the existing trained action set.
    """
    key = str(label or "").strip().casefold()
    return bool(key and key in get_custom_xclip_severity())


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


def add_to_internal_buffer(data, kind="frame", unattended=False, metadata=None, has_audio=False):
    """Add data to the internal buffer, per the current buffer mode (see
    set_buffer_mode()/get_buffer_mode()):

    - "scored" (default): max BUFFER_QUEUE_MAXSIZE items, ranked by score =
      unattended flag (0/1, from camera's unattended_keys) + novelty (1 - max
      similarity to whatever else is buffered, via _representative_dhashes;
      1.0 if the buffer is empty or hashing failed). When full, the
      lowest-scoring item among {current occupants, incoming item} is the one
      that doesn't survive -- so a redundant new frame can itself be the one
      dropped, leaving the buffer unchanged.
    - "single": capacity 1, no scoring/hashing -- the incoming item always
      replaces whatever's buffered.

    `has_audio` (only meaningful for kind="clip") rides along so npu_worker
    knows whether to bother calling YAMNet at all, per camera's report.

    `metadata` carries the correlation fields (camera_id, event_id,
    recorded_at, location, building_name, region) camera attached to this
    /frames or /clips request, so npu_worker can stamp them onto
    events.detected once inference finishes.
    """
    if get_buffer_mode() == "single":
        candidate = {
            "kind": kind,
            "data": data,
            "metadata": dict(metadata or {}),
            "dhashes": None,
            "score": 0.0,
            "has_audio": has_audio,
        }
        with _buffer_lock:
            dropped = _buffer_items[0] if _buffer_items else None
            _buffer_items[:] = [candidate]
        if dropped is not None:
            print(f"[event_handler] buffer mode=single, replaced buffered {dropped['kind']} with incoming {kind}")
            publish_activity(
                "in", source="camera", kind=kind, dropped=dropped["kind"],
                dropped_reason="buffered", buffer_full=True,
            )
        return

    dhashes = _representative_dhashes(data, kind)

    with _buffer_lock:
        if _buffer_items and dhashes:
            novelty = 1.0 - max(_similarity(dhashes, item["dhashes"]) for item in _buffer_items if item["dhashes"])
        else:
            novelty = 1.0
        score = (1.0 if unattended else 0.0) + novelty
        candidate = {
            "kind": kind,
            "data": data,
            "metadata": dict(metadata or {}),
            "dhashes": dhashes,
            "score": score,
            "has_audio": has_audio,
        }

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
    """Remove and return the highest-scoring (kind, data, metadata, has_audio)
    item, or None if the buffer is empty. See add_to_internal_buffer() for
    scoring.
    """
    with _buffer_lock:
        if not _buffer_items:
            return None
        best_idx = max(range(len(_buffer_items)), key=lambda i: _buffer_items[i]["score"])
        item = _buffer_items.pop(best_idx)
    return item["kind"], item["data"], item.get("metadata", {}), item["has_audio"]


def _queue_kafka_record(topic, value, key=None):
    record = {"topic": topic, "value": value, "key": key}
    with _kafka_outbox_lock:
        if len(_kafka_outbox) >= KAFKA_OUTBOX_MAX_RECORDS:
            dropped = _kafka_outbox.pop(0)
            print(
                f"[event_handler] Kafka outbox full; dropped oldest "
                f"topic={dropped['topic']!r}"
            )
        _kafka_outbox.append(record)
        size = len(_kafka_outbox)
    print(
        f"[event_handler] queued Kafka record topic={topic!r} "
        f"while broker is unavailable (outbox={size})"
    )


def _send_kafka_record(producer, record, *, requeue_on_error=True):
    try:
        future = producer.send(
            record["topic"],
            value=record["value"],
            key=record.get("key"),
        )
        if requeue_on_error:
            def _on_error(exc, failed_record=record):
                print(
                    f"[event_handler] failed to publish to "
                    f"{failed_record['topic']!r}: {exc}; re-queued"
                )
                _queue_kafka_record(
                    failed_record["topic"],
                    failed_record["value"],
                    failed_record.get("key"),
                )
            future.add_errback(_on_error)
        return True
    except Exception as exc:
        print(
            f"[event_handler] failed to publish to {record['topic']!r}: {exc}"
        )
        if requeue_on_error:
            _queue_kafka_record(
                record["topic"],
                record["value"],
                record.get("key"),
            )
        return False


def publish_to_kafka(producer, topic, value, key=None):
    """Publish a Kafka record, buffering it if the broker is unavailable."""
    if producer is None:
        _queue_kafka_record(topic, value, key)
        return
    _send_kafka_record(
        producer,
        {"topic": topic, "value": value, "key": key},
        requeue_on_error=True,
    )


def flush_kafka_outbox(producer):
    with _kafka_outbox_lock:
        pending = list(_kafka_outbox)
        _kafka_outbox.clear()

    if not pending:
        return

    print(f"[event_handler] flushing {len(pending)} queued Kafka record(s)")
    for record in pending:
        _send_kafka_record(producer, record, requeue_on_error=True)


_activity_subscribers_lock = threading.Lock()
_activity_subscribers = set()

_prediction_subscribers_lock = threading.Lock()
_prediction_subscribers = set()


def publish_prediction(engine: str, kind: str, result: dict):
    """Broadcast one model's full raw result to any /predictions/stream
    listeners, right after it comes back from npu_handler.

    Unlike /activity/stream (which only carries mode/latency_ms for the same
    calls, for traffic observability), this carries the actual prediction
    content -- labels, detections, transcript, internvl text, etc. -- so an
    external live-monitor script can show what every model actually said, in
    real time, without needing to consume Kafka.
    """
    if result is None:
        return
    event = {"ts": time.time(), "engine": engine, "kind": kind, "result": result}
    with _prediction_subscribers_lock:
        subscribers = list(_prediction_subscribers)
    for subscriber in subscribers:
        try:
            subscriber.put_nowait(event)
        except queue.Full:
            with _prediction_subscribers_lock:
                _prediction_subscribers.discard(subscriber)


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
        elif self.path == "/predictions/stream":
            self._serve_predictions_stream()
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

    def _serve_predictions_stream(self):
        """SSE feed of every model's raw result (internvl, yoloe, videomae,
        xclip, yamnet, whisper) as soon as it comes back -- see
        publish_prediction(). Separate from /activity/stream so a monitor
        that only cares about "what did the models say" isn't drowned out by
        traffic bookkeeping events (buffer drops, overlay sends, etc.).
        """
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()

        subscriber = queue.Queue(maxsize=100)
        with _prediction_subscribers_lock:
            _prediction_subscribers.add(subscriber)
        try:
            while True:
                event = subscriber.get()
                self.wfile.write(f"data: {json.dumps(event)}\n\n".encode("utf-8"))
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            with _prediction_subscribers_lock:
                _prediction_subscribers.discard(subscriber)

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
            metadata = {
                "camera_id": camera_id,
                "event_id": payload.get("event_id"),
                "recorded_at": payload.get("recorded_at"),
                "location": payload.get("location"),
                "building_name": payload.get("building_name"),
                "region": payload.get("region"),
            }
            # present only on /frames, when camera is reporting a
            # newly-confirmed unattended object -- surfaced here so whatever
            # reviews /activity/stream has the key to reference when it
            # publishes an ignore/claimed verdict to OPERATOR_DECISIONS_TOPIC
            unattended_keys = payload.get("unattended_keys")
            # present only on /clips -- camera already knows whether this
            # clip has a muxed-in audio track (see save_clips/mux_test_clip_audio),
            # so npu_worker trusts this instead of ffprobe'ing the clip itself.
            has_audio = bool(payload.get("audio"))
            # ai_agent (now in front of event_handler) attaches its current
            # domain's yoloe classes / internvl prompt to every request --
            # see set_domain_config() and npu_worker()'s send_to_npu call.
            domain_config = payload.get("domain_config")
            if domain_config:
                set_domain_config(domain_config)

            add_to_internal_buffer(
                data, kind=kind, unattended=bool(unattended_keys),
                metadata=metadata, has_audio=has_audio,
            )  # kind = "clip" or "frame" depend on the route received from camera
            publish_activity(
                "in", source="camera", kind=kind, bytes=len(data),
                **({"unattended_keys": unattended_keys} if unattended_keys else {}),
            )
            if unattended_keys:
                detected_ts = time.time()
                effective_camera_id = str(camera_id or CAMERA_ID or "unknown")
                detection_id = (
                    f"{effective_camera_id}-unattended-{int(detected_ts * 1000)}"
                )
                unattended_payload = {
                    "detection_id": detection_id,
                    "ts": detected_ts,
                    "kind": "unattended_object",
                    "camera_id": effective_camera_id,
                    "location": metadata.get("location"),
                    "building_name": metadata.get("building_name"),
                    "region": metadata.get("region"),
                    "unattended_keys": unattended_keys,
                    "count": len(unattended_keys),
                }
                publish_to_kafka(
                    self.producer,
                    UNATTENDED_TOPIC,
                    json.dumps(unattended_payload).encode("utf-8"),
                    key=effective_camera_id.encode("utf-8"),
                )
                print(
                    f"[event_handler] unattended notification ready "
                    f"topic='{UNATTENDED_TOPIC}' camera_id={effective_camera_id} "
                    f"count={len(unattended_keys)}"
                )
            # Preserve the original Kafka wire contract:
            #   camera.frames -> raw JPEG bytes, no JSON envelope, no key
            #   camera.clips  -> raw MP4 bytes, key=camera_id when present
            # HTTP upload to the dashboard still runs independently for local
            # media storage / snapshot Voyage embedding.
            if PUBLISH_RAW_MEDIA_TO_KAFKA:
                media_key = (
                    camera_id.encode("utf-8")
                    if kind == "clip" and camera_id
                    else None
                )
                publish_to_kafka(self.producer, topic, data, key=media_key)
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


def send_to_npu(data, kind="frame", url=None, engine="yoloe", motion_centered=False, classes=None, prompts=None):
    """POST data to one of npu_handler's /infer/* routes.

    Single frames go through the image_b64 field; clips are decoded into
    their constituent frames and sent via frames_b64 so npu_handler
    dispatches to the engine's infer_clip() instead of infer().

    `url` defaults to NPU_HANDLER_URL (yoloe, the route the live camera
    pipeline has always called); pass NPU_VIDEOMAE_URL/NPU_XCLIP_URL to hit
    those engines instead -- both require frames_b64, so only call them with
    kind="clip".

    `motion_centered=True` sends only the clip's highest-motion window (see
    video_helper.motion_centered_frames_b64) instead of every decoded frame
    -- pass this for videomae/xclip, whose action classification cares about
    the moment something happens, not the whole clip. Leave it False for
    yoloe: PPE tracking (ppe_tracking.track_frames) needs every frame for
    frame-to-frame continuity when tracking people across the clip.

    `classes` (yoloe only): explicitly set on every call from the domain
    config ai_agent attached to this request (see get_domain_config()),
    rather than relying on npu_handler's yoloe engine keeping whatever
    classes the last caller set -- avoids that shared state trailing behind
    the currently-active domain.
    """
    url = url or NPU_HANDLER_URL
    try:
        if kind == "clip":
            frames_b64 = motion_centered_frames_b64(data) if motion_centered else extract_clip_frames_b64(data)
            body = {"frames_b64": frames_b64}
        else:
            body = {"image_b64": base64.b64encode(data).decode("ascii")}
        if classes:
            body["classes"] = classes
        if prompts:
            body["prompts"] = prompts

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
            publish_prediction(engine, kind, result)
            return result
    except Exception as exc:
        set_status("degraded", reason=f"Failed to send to NPU ({engine}): {exc}")
        publish_activity("in", source="npu_handler", engine=engine, kind=kind, error=str(exc))
        print(f"[event_handler] Failed to send to NPU ({engine}): {exc}")



def call_internvl(data, kind="frame"):
    """POST a single representative frame to npu_handler's /infer/internvl,
    prompted with the active domain's internvl_prompt (see
    get_domain_config(), set by ai_agent -- now the front of the pipeline --
    on every /frames, /clips request). Called first, ahead of every other
    engine, so a free-form description of the scene is available before
    yoloe/videomae/xclip/yamnet run, regardless of which domain is active.

    A clip's own last frame stands in for the whole clip -- same choice
    npu_worker() already makes when building event_payload's frame_b64 --
    rather than InternVL's infer_clip, which runs the model once per frame
    and would be far too slow for a ~50-frame clip.
    """
    try:
        if kind == "clip":
            frame_b64 = extract_clip_frames_b64(data)[-1]
        else:
            frame_b64 = base64.b64encode(data).decode("ascii")
    except Exception as exc:
        print(f"[event_handler] internvl: failed to extract a frame from {kind}: {exc}")
        return None

    managed = get_management_config()
    prompt = (
        managed.get("internvl_prompt")
        or get_domain_config().get("internvl_prompt")
        or DEFAULT_INTERNVL_PROMPT
    )
    max_tokens = max(50, min(500, int(managed.get("internvl_max_tokens") or 200)))
    print(
        f"[event_handler] InternVL prompt revision={managed.get('revision', 0)} "
        f"max_tokens={max_tokens} prompt={prompt!r}"
    )

    try:
        body = {
            "image_b64": frame_b64,
            "text": prompt,
            "model_flags": f"max_tokens={max_tokens}",
        }
        payload = json.dumps(body).encode("utf-8")
        publish_activity("out", target="npu_handler", engine="internvl", kind=kind, bytes=len(payload))
        request = urllib.request.Request(
            NPU_INTERNVL_URL, data=payload, headers={"Content-Type": "application/json"}, method="POST",
        )
        with urllib.request.urlopen(request, timeout=NPU_REQUEST_TIMEOUT) as response:
            result = json.loads(response.read())
            publish_activity(
                "in", source="npu_handler", engine="internvl", kind=kind,
                mode=result.get("mode"), latency_ms=result.get("latency_ms"),
            )
            publish_prediction("internvl", kind, result)
            return result
    except Exception as exc:
        publish_activity("in", source="npu_handler", engine="internvl", kind=kind, error=str(exc))
        print(f"[event_handler] Failed to send to NPU (internvl): {exc}")
        return None


def _post_waveform_to_npu(url, waveform_bytes, engine, timeout=None):
    """Shared POST for npu_handler's raw-waveform routes (/infer/yamnet,
    /infer/whisper) -- both take {"audio_b64": ...} and return a JSON dict,
    unlike the image/frame routes send_to_npu handles.
    """
    if timeout is None:
        timeout = NPU_REQUEST_TIMEOUT
    try:
        body = {"audio_b64": base64.b64encode(waveform_bytes).decode("ascii")}
        payload = json.dumps(body).encode("utf-8")
        publish_activity("out", target="npu_handler", engine=engine, kind="clip", bytes=len(payload))
        request = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read())
            publish_activity(
                "in", source="npu_handler", engine=engine, kind="clip",
                mode=result.get("mode"), latency_ms=result.get("latency_ms"),
            )
            publish_prediction(engine, "clip", result)
            return result
    except Exception as exc:
        publish_activity("in", source="npu_handler", engine=engine, kind="clip", error=str(exc))
        print(f"[event_handler] Failed to send to NPU ({engine}): {exc}")
        return None


def send_audio_to_npu(clip_bytes):
    """Extract the clip's audio track and POST it to npu_handler's
    /infer/yamnet route (a single batch inference over the whole ~5s clip,
    not the live mic loop behind GET /audio/yamnet). Only called when
    camera's own "audio" flag on /clips said this clip has an audio track
    (see do_POST) -- no ffprobe here, camera already knows (it's the one
    that muxed the audio in, in TEST_MODE, or didn't). Returns (result,
    waveform_bytes) so a call-site that gets call_whisper=True back can hand
    the same already-extracted waveform to send_audio_to_whisper() without
    re-running ffmpeg. Returns (None, None) if extraction fails or the
    request fails.
    """
    waveform_bytes = extract_clip_audio_f32(clip_bytes)
    if waveform_bytes is None:
        return None, None

    result = _post_waveform_to_npu(NPU_YAMNET_URL, waveform_bytes, "yamnet")
    return result, waveform_bytes


def send_audio_to_whisper(waveform_bytes):
    """POST an already-extracted clip waveform to npu_handler's
    /infer/whisper route for one-shot transcription -- called only when the
    matching yamnet result came back call_whisper=True, so silent/no-speech
    clips never pay for a Whisper call.
    """
    return _post_waveform_to_npu(
        NPU_WHISPER_URL, waveform_bytes, "whisper", timeout=WHISPER_REQUEST_TIMEOUT
    )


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


SEVERE_ALERT_COOLDOWN_SEC = float(os.environ.get("SEVERE_ALERT_COOLDOWN_SEC", "15"))
_severe_alert_lock = threading.Lock()
_severe_alert_last_ts = 0.0


def _severe_alert_allowed(now=None):
    """Shared throttle for page-worthy alerts published to alerts.severity.

    Warning-level alerts are not throttled here.  Alert-level VideoMAE/X-CLIP
    severity messages and high-priority YAMNet messages use the same cooldown,
    matching the original alerts.severity contract.
    """
    global _severe_alert_last_ts
    now = float(now if now is not None else time.time())
    with _severe_alert_lock:
        if now - _severe_alert_last_ts < SEVERE_ALERT_COOLDOWN_SEC:
            return False
        _severe_alert_last_ts = now
        return True


_CUSTOM_SEVERITY_LEVEL = {"medium": "warning", "critical": "alert"}
_CUSTOM_LEVEL_RANK = {None: 0, "warning": 1, "alert": 2}


def _iter_yoloe_detections(yoloe_result):
    """Flatten YOLOE frame/clip result shapes without changing PPE logic."""
    if not isinstance(yoloe_result, dict):
        return []
    if yoloe_result.get("mode") == "yoloe_clip":
        detections = []
        for frame in yoloe_result.get("frames") or []:
            if not isinstance(frame, dict):
                continue
            outputs = frame.get("outputs") if isinstance(frame.get("outputs"), dict) else {}
            detections.extend(outputs.get("detections") or [])
        return detections
    outputs = yoloe_result.get("outputs") if isinstance(yoloe_result.get("outputs"), dict) else {}
    return outputs.get("detections") or []


def build_custom_management_severity(yoloe_result, xclip_result):
    """Evaluate only operator-added YOLOE/X-CLIP entries.

    This is deliberately separate from severity.py and raise_ppe_warning():
    built-in classes/actions have no explicit Management Console severity, so
    all three existing domain behaviors (including person + missing helmet /
    vest PPE checks) continue exactly as before.
    """
    yolo_settings = {
        str(item.get("item") or "").strip().casefold(): item
        for item in get_custom_yoloe_settings()
        if item.get("item")
    }

    yolo_hits_by_label = {}
    for detection in _iter_yoloe_detections(yoloe_result):
        if not isinstance(detection, dict):
            continue
        label = str(detection.get("class_name") or "").strip()
        setting = yolo_settings.get(label.casefold())
        if not label or not setting:
            continue
        try:
            confidence = float(detection.get("confidence") or 0.0)
        except (TypeError, ValueError):
            confidence = 0.0
        previous = yolo_hits_by_label.get(label.casefold())
        if previous is None or confidence > previous["confidence"]:
            yolo_hits_by_label[label.casefold()] = {
                "label": label,
                "category": setting.get("category"),
                "severity": setting.get("severity"),
                "confidence": confidence,
            }

    custom_xclip = None
    xclip_severity = get_custom_xclip_severity()
    if isinstance(xclip_result, dict):
        outputs = xclip_result.get("outputs") if isinstance(xclip_result.get("outputs"), dict) else {}
        label = str(outputs.get("label") or "").strip()
        selected = xclip_severity.get(label.casefold())
        if label and selected:
            score = (outputs.get("scores") or {}).get(outputs.get("label"))
            try:
                confidence = float(score or 0.0)
            except (TypeError, ValueError):
                confidence = 0.0
            custom_xclip = {
                "label": label,
                "severity": selected,
                "confidence": confidence,
            }

    yolo_hits = list(yolo_hits_by_label.values())
    strongest = None
    for hit in yolo_hits:
        level = _CUSTOM_SEVERITY_LEVEL.get(str(hit.get("severity") or "").lower())
        if _CUSTOM_LEVEL_RANK.get(level, 0) > _CUSTOM_LEVEL_RANK.get(strongest, 0):
            strongest = level
    if custom_xclip:
        level = _CUSTOM_SEVERITY_LEVEL.get(str(custom_xclip.get("severity") or "").lower())
        if _CUSTOM_LEVEL_RANK.get(level, 0) > _CUSTOM_LEVEL_RANK.get(strongest, 0):
            strongest = level

    if strongest is None:
        return None
    return {
        "level": strongest,
        "custom_yoloe": yolo_hits,
        "custom_xclip": custom_xclip,
    }


def publish_custom_management_severity(kind, event_ts, verdict):
    """Publish one custom severity signal timestamped to events.detected.

    Using the same producer timestamp gives the dashboard's existing
    alerts.severity correlation an exact match without altering that logic.
    """
    if not verdict:
        return
    alert_payload = {
        "ts": event_ts,
        "kind": kind,
        "level": verdict["level"],
        "source": "management_custom",
        "custom_yoloe": verdict.get("custom_yoloe") or [],
        "custom_xclip": verdict.get("custom_xclip"),
    }
    print(
        f"[event_handler] management custom severity {verdict['level']}: "
        f"yoloe={[item.get('label') for item in alert_payload['custom_yoloe']]} "
        f"xclip={(alert_payload.get('custom_xclip') or {}).get('label')}"
    )
    publish_activity(
        "out", target="alerts", kind=kind, level=verdict["level"],
        source="management_custom",
    )
    publish_to_kafka(
        Handler.producer, ALERTS_TOPIC, json.dumps(alert_payload).encode("utf-8")
    )


def raise_severity_alerts(kind, videomae_result, xclip_result, already_alerted=False, event_ts=None, fusion_verdict=None):
    """Run severity.check_severity() over this clip's videomae+xclip results
    and publish anything at warning/alert level to ALERTS_TOPIC immediately
    -- independent of determine_event_type(), which publishes a single
    fused label to events.detected, so a severity-worthy label from an
    engine that lost the fusion wouldn't otherwise surface.

    `fusion_verdict`: when the calibrated ActionFusion verdict for this clip
    is "normal", no severity alert is raised at all -- fusion is authoritative
    for clips, so a lone videomae/xclip raw argmax (e.g. a spurious "fall")
    must not page anyone. The clip is still recorded to events.detected as a
    "normal" event by determine_event_type().

    `already_alerted`: True if raise_yamnet_alert already published an
    alert-level entry for this same clip. Suppresses only this call's own
    alert-level publish (a "warning"-level verdict still always publishes)
    so one clip with both a P1 sound and an alert-worthy video verdict --
    likely the same incident -- doesn't produce two alert-level Kafka
    messages. Scoped to this one clip; the next clip is unaffected.

    `event_ts`: the shared per-clip timestamp also stamped on this clip's
    events.detected record. The dashboard has no event_id on alerts.severity
    and correlates the two purely by producer ts within a ~3s window
    (repository.apply_severity_alert), so a fresh time.time() here -- seconds
    before events.detected is published, after the aggregator summary runs --
    would fall outside that window and the alert would be dropped.
    """
    if event_ts is None:
        event_ts = time.time()
    if fusion_verdict and fusion_verdict.get("predicted_class") == "normal":
        return
    verdict = severity.check_severity(videomae_result, xclip_result)
    if verdict["level"] is None:
        return
    if verdict["level"] == "alert" and already_alerted:
        print(f"[event_handler] severity alert suppressed (already alerted this clip via yamnet): videomae={verdict['videomae_label']} xclip={verdict['xclip_label']} (confidence={verdict['xclip_confidence']})")
        return

    if verdict["level"] == "alert" and not _severe_alert_allowed():
        print(
            f"[event_handler] severity alert suppressed by cooldown: "
            f"videomae={verdict['videomae_label']} xclip={verdict['xclip_label']} (confidence={verdict['xclip_confidence']})"
        )
        return

    print(
        f"[event_handler] severity {verdict['level']}: "
        f"videomae={verdict['videomae_label']} xclip={verdict['xclip_label']} (confidence={verdict['xclip_confidence']})"
    )
    publish_activity(
        "out", target="alerts", kind=kind, level=verdict["level"], source="severity",
        videomae_label=verdict["videomae_label"], xclip_label=verdict["xclip_label"],
        xclip_confidence=verdict["xclip_confidence"],
    )
    alert_payload = {
        "ts": event_ts,
        "kind": kind,
        "level": verdict["level"],
        "source": "severity",
        "videomae_label": verdict["videomae_label"],
        "xclip_label": verdict["xclip_label"],
        "xclip_confidence": verdict["xclip_confidence"],
    }
    publish_to_kafka(Handler.producer, ALERTS_TOPIC, json.dumps(alert_payload).encode("utf-8"))


def raise_yamnet_alert(kind, yamnet_result, whisper_result=None, event_ts=None):
    """Publish to ALERTS_TOPIC when this clip's yamnet_clip result flagged a
    P1 (highest-priority) sound class -- e.g. a gunshot or scream -- same
    immediate-publish reasoning as raise_severity_alerts/raise_ppe_warning:
    determine_event_type() only surfaces yamnet's audio:<category> label
    when the video verdict came back "normal", so a P1 sound alongside a
    non-normal video label would otherwise never reach ALERTS_TOPIC.

    Attaches whisper_result's transcript/classification when present (i.e.
    yamnet also flagged call_whisper and Whisper ran), so an operator gets
    the P1 sound alert with whatever speech was captured around it, in one
    message.

    Throttled by the same _severe_alert_allowed() cooldown as
    raise_severity_alerts, so a burst of high-priority sound detections
    doesn't flood ALERTS_TOPIC.

    Returns True if an alert-level entry was actually published, so the
    caller can pass that along to raise_severity_alerts (as
    `already_alerted`) to suppress a second alert-level publish for the
    same clip; False if nothing was published.

    `event_ts`: shared per-clip timestamp -- see raise_severity_alerts.
    """
    if event_ts is None:
        event_ts = time.time()
    if not isinstance(yamnet_result, dict) or not yamnet_result.get("high_priority_detected"):
        return False

    detections = yamnet_result.get("detections") or []
    if not detections:
        return False
    if not _severe_alert_allowed():
        print("[event_handler] yamnet alert suppressed by cooldown")
        return False

    print(f"[event_handler] severity alert: yamnet high-priority detections={[d.get('class_name') for d in detections]}")
    alert_payload = {
        "ts": event_ts,
        "kind": kind,
        "level": "alert",
        "source": "yamnet",
        "detections": _without_binary_media(detections),
        "whisper": _without_binary_media(whisper_result) if whisper_result else None,
    }
    publish_activity(
        "out",
        target="alerts",
        kind=kind,
        level="alert",
        source="yamnet",
        detection_count=len(detections),
    )
    publish_to_kafka(
        Handler.producer,
        ALERTS_TOPIC,
        json.dumps(alert_payload).encode("utf-8"),
    )
    return True


# how long a PPE violation flagged at roughly the same spot stays suppressed
# before it's allowed to re-warn -- see _dedupe_ppe_violations().
PPE_COOLDOWN_SEC = float(os.environ.get("PPE_COOLDOWN_SEC", 300))
# bbox-center bucket size (px) used to decide "roughly the same spot" --
# cheap position heuristic, not real re-identification, so two different
# people crossing paths near the same spot within the cooldown can still be
# conflated into one.
PPE_GRID_SIZE_PX = float(os.environ.get("PPE_GRID_SIZE_PX", 150))

_ppe_last_flagged = {}  # (grid_x, grid_y) -> last-flagged ts; only touched by npu_worker's thread, no lock needed


def _ppe_grid_key(bbox):
    x, y, w, h = bbox
    cx, cy = x + w / 2, y + h / 2
    return (int(cx // PPE_GRID_SIZE_PX), int(cy // PPE_GRID_SIZE_PX))


def _dedupe_ppe_violations(violations, now):
    """Drop violations whose bbox center falls in a grid cell already
    flagged within the last PPE_COOLDOWN_SEC, so the same lingering
    violator doesn't re-warn on every subsequent processed frame/clip while
    still in view.
    """
    stale_before = now - 2 * PPE_COOLDOWN_SEC
    for key in [k for k, ts in _ppe_last_flagged.items() if ts < stale_before]:
        del _ppe_last_flagged[key]

    kept = []
    for violation in violations:
        key = _ppe_grid_key(violation["bbox"])
        last_ts = _ppe_last_flagged.get(key)
        if last_ts is not None and now - last_ts < PPE_COOLDOWN_SEC:
            continue
        _ppe_last_flagged[key] = now
        kept.append(violation)
    return kept


def _frame_ppe_violations(detections):
    """One frame's yoloe detections -> [{"bbox", "missing"}] for each
    non-compliant person -- the single-frame equivalent of ppe_tracking's
    per-clip track_violations(), used when yoloe_result has no frame
    sequence to track across (kind="frame").
    """
    violations = []
    for person in severity.compute_frame_compliance(detections):
        if person["compliant"]:
            continue
        missing = []
        if not person["has_helmet"]:
            missing.append("helmet")
        if not person["has_vest"]:
            missing.append("vest")
        violations.append({"bbox": person["bbox"], "missing": missing})
    return violations


def raise_ppe_warning(kind, yoloe_result, event_ts=None):
    """Check this frame/clip's yoloe detections for PPE non-compliance and
    publish a warning to ALERTS_TOPIC for violations not already flagged
    recently. Only reached when yoloe ran -- npu_worker limits that to
    recorded-footage review (buffer mode "scored" + construction domain, see
    yoloe_enabled_for_current_state()). Requires "helmet"/"vest" in
    npu_handler's yoloe classes (see
    YOLOE_CLASSES in npu_handler/config.cfg) -- without them, yoloe never
    detects either and every person comes back missing both.

    Two dedupe layers:
      - within a clip: ppe_tracking.track_frames()'s IoU tracking + streak
        lock collapses the same person seen across many frames of one clip
        into a single per-track verdict (see track_violations()), instead
        of one violation per frame.
      - across separate frames/clips: _dedupe_ppe_violations() suppresses
        re-warning about a violation in roughly the same spot within
        PPE_COOLDOWN_SEC.

    `event_ts`: shared per-clip timestamp -- see raise_severity_alerts.
    """
    if event_ts is None:
        event_ts = time.time()
    if not yoloe_result:
        return

    if yoloe_result.get("mode") == "yoloe_clip":
        frames = [
            {"frame_index": i, "detections": f.get("outputs", {}).get("detections", [])}
            for i, f in enumerate(yoloe_result.get("frames", []))
        ]
        annotated_frames, tracks = track_frames(frames)
        violations = track_violations(annotated_frames, tracks)
    else:
        violations = _frame_ppe_violations(yoloe_result.get("outputs", {}).get("detections", []))

    if not violations:
        return
    violations = _dedupe_ppe_violations(violations, time.time())
    if not violations:
        return

    print(f"[event_handler] severity warning: ppe violations={len(violations)} (post-dedupe)")
    publish_activity("out", target="alerts", kind=kind, level="warning", source="ppe", violation_count=len(violations))
    alert_payload = {
        "ts": event_ts,
        "kind": kind,
        "level": "warning",
        "source": "ppe",
        "violations": violations,
    }
    publish_to_kafka(Handler.producer, ALERTS_TOPIC, json.dumps(alert_payload).encode("utf-8"))


# how long a weapon flagged at roughly the same spot stays suppressed before
# it's allowed to re-alert -- mirrors the PPE dedupe (_dedupe_ppe_violations),
# keyed on the same bbox-center grid (_ppe_grid_key). Shorter than
# PPE_COOLDOWN_SEC: a weapon lingering in frame is worth re-surfacing sooner
# than a missing helmet.
WEAPON_COOLDOWN_SEC = float(os.environ.get("WEAPON_COOLDOWN_SEC", 60))

_weapon_last_flagged = {}  # (grid_x, grid_y) -> last-flagged ts; only touched by npu_worker's thread, no lock needed


def _dedupe_weapon_detections(weapons, now):
    """Drop weapon detections whose bbox center falls in a grid cell already
    flagged within the last WEAPON_COOLDOWN_SEC, so the same weapon held in
    view across successive processed clips doesn't re-page every time.
    Detections with no bbox share one fallback key rather than each slipping
    past the dedupe.
    """
    stale_before = now - 2 * WEAPON_COOLDOWN_SEC
    for key in [k for k, ts in _weapon_last_flagged.items() if ts < stale_before]:
        del _weapon_last_flagged[key]

    kept = []
    for weapon in weapons:
        bbox = weapon.get("bbox")
        key = _ppe_grid_key(bbox) if bbox else ("nobbox", "nobbox")
        last_ts = _weapon_last_flagged.get(key)
        if last_ts is not None and now - last_ts < WEAPON_COOLDOWN_SEC:
            continue
        _weapon_last_flagged[key] = now
        kept.append(weapon)
    return kept


def raise_weapon_alert(kind, yoloe_result, event_ts=None):
    """Publish a warning to ALERTS_TOPIC when this frame/clip's yoloe
    detections include a visible weapon (knife/gun -- see
    severity.check_weapons / WEAPON_ALIASES).

    Same immediate-publish reasoning as raise_ppe_warning: determine_event_type()
    publishes a single fused action label to events.detected and never
    surfaces a yoloe object class, so a weapon in frame would otherwise never
    reach ALERTS_TOPIC. Kept at "warning" level (not "alert"), consistent
    with this codebase treating weapon-related events -- e.g. videomae's
    "shoot" -- as warn-not-page.

    Requires a weapon class in npu_handler's yoloe classes; yoloe.DEFAULT_CLASSES
    and config.cfg's [yoloe] classes already include "knife"/"gun". Deduped
    per bbox-center grid cell within WEAPON_COOLDOWN_SEC.

    `event_ts`: shared per-clip timestamp -- see raise_severity_alerts.
    """
    if event_ts is None:
        event_ts = time.time()
    if not yoloe_result:
        return

    verdict = severity.check_weapons(yoloe_result)
    if not verdict["detected"]:
        return

    weapons = _dedupe_weapon_detections(verdict["weapons"], time.time())
    if not weapons:
        return

    classes = sorted({w["class_name"] for w in weapons})
    print(f"[event_handler] severity warning: weapon detected classes={classes} count={len(weapons)}")
    publish_activity("out", target="alerts", kind=kind, level="warning", source="weapon", weapon_count=len(weapons))
    alert_payload = {
        "ts": event_ts,
        "kind": kind,
        "level": "warning",
        "source": "weapon",
        "weapon_classes": classes,
        "weapons": weapons,
    }
    publish_to_kafka(Handler.producer, ALERTS_TOPIC, json.dumps(alert_payload).encode("utf-8"))


# Severity level published to alerts.severity per InternVL-derived event_type
# (see raise_internvl_alert). "fall" stays at "warning" -- a one-frame VLM
# read of someone on the ground is worth a look but not a page on its own,
# matching severity.VIDEOMAE_WARNING_LABELS putting "fall" below "alert"
# until two engines agree. A visible weapon/fight or fire/explosion pages.
INTERNVL_ALERT_LEVEL = {"fire": "alert", "fight": "alert", "fall": "warning"}
# Per-event-type re-alert cooldown. Longer than SEVERE_ALERT_COOLDOWN_SEC
# because a live condition (someone staying down, a fire still burning) sits
# in view across many processed frames and InternVL will keep describing it.
# Kept independent of _severe_alert_allowed() so a lingering live-mode
# InternVL alert never eats the cooldown a real clip's severity alert needs.
INTERNVL_ALERT_COOLDOWN_SEC = float(os.environ.get("INTERNVL_ALERT_COOLDOWN_SEC", "30"))
_internvl_alert_last = {}  # event_type -> last-alerted ts; only npu_worker's thread touches it


def _internvl_alert_allowed(event_type, now):
    last_ts = _internvl_alert_last.get(event_type)
    if last_ts is not None and now - last_ts < INTERNVL_ALERT_COOLDOWN_SEC:
        return False
    _internvl_alert_last[event_type] = now
    return True


def raise_internvl_alert(kind, event_type, matched_phrase, internvl_text, event_ts=None):
    """Publish to ALERTS_TOPIC when InternVL's scene description matched one
    of intern_alert.PHRASE_GROUPS (fall / weapon->fight / fire).

    Only called by npu_worker while the buffer is in "single" (live) mode --
    a live webcam frame carries too few frames for the videomae/xclip/
    action_fusion severity path, so InternVL's caption is the only signal
    that can surface an obvious emergency in the live view. Same
    immediate-publish reasoning as raise_weapon_alert/raise_ppe_warning:
    determine_event_type() would otherwise return None for a single frame
    and nothing would reach an operator.

    Deduped per event_type within INTERNVL_ALERT_COOLDOWN_SEC.

    Returns True if an alert was published, so npu_worker can promote the
    same event_type onto events.detected.

    `event_ts`: shared per-item timestamp -- see raise_severity_alerts.
    """
    if event_ts is None:
        event_ts = time.time()
    if not _internvl_alert_allowed(event_type, time.time()):
        print(f"[event_handler] internvl alert suppressed by cooldown: event_type={event_type}")
        return False

    level = INTERNVL_ALERT_LEVEL.get(event_type, "warning")
    print(
        f"[event_handler] severity {level}: internvl event_type={event_type} "
        f"matched={matched_phrase!r}"
    )
    publish_activity(
        "out", target="alerts", kind=kind, level=level, source="internvl",
        event_type=event_type, matched_phrase=matched_phrase,
    )
    alert_payload = {
        "ts": event_ts,
        "kind": kind,
        "level": level,
        "source": "internvl",
        "event_type": event_type,
        "matched_phrase": matched_phrase,
        "internvl_text": internvl_text,
    }
    publish_to_kafka(Handler.producer, ALERTS_TOPIC, json.dumps(alert_payload).encode("utf-8"))
    return True


_shutdown_event = threading.Event()

# A fusion verdict comes back in action_fusion's collapsed taxonomy
# (fire_explosion/crash/...); events.detected keeps videomae's raw 8-class
# vocabulary, so map the collapsed class to a representative raw label when
# this clip's own videomae label can't stand in for it.
_FUSION_TO_RAW = {
    "fire_explosion": "explosion",
    "crash": "roadaccidents",
    "fight": "fight",
    "fall": "fall",
    "run": "run",
    "shoot": "shoot",
    "normal": "normal",
}


def _yamnet_p1_detection(yamnet_result):
    """This clip's first P1 (highest-priority) YAMNet detection, or None."""
    if not yamnet_result or yamnet_result.get("mode") != "yamnet_clip":
        return None
    if not yamnet_result.get("high_priority_detected"):
        return None
    for detection in yamnet_result.get("detections") or []:
        if detection.get("priority") == "P1":
            return detection
    return None


def determine_event_type(kind, videomae_result, xclip_result, yamnet_result, fusion_verdict=None):
    """Decide a clip's event_type from the calibrated ActionFusion verdict
    (action_fusion.py -- per-class gates + a trailing window, tuned to <=2%
    FPR on a 617-clip holdout). For clips the fusion verdict is authoritative:
    if it fired for a class that's the event_type, if it came back "normal"
    the clip is "normal" -- the individual engines' raw argmax is never
    consulted (it runs on every clip, so steps 3/4 below are the non-clip /
    fusion-errored fallback path only).

    Order:
      1. non-clip -> None (single frames carry too few frames to classify)
      2. fusion verdict != "normal" -> that class, mapped back to a raw label
      3. fusion verdict == "normal" but videomae/xclip's raw argmax still
         flagged something -> type "normal", source "fusion" (published to
         events.detected so the dashboard keeps the clip + evidence, but no
         alert -- raise_severity_alerts is gated on the same verdict)
      4. no fusion verdict at all -> this clip's videomae top label (the
         engine already collapses anything below its 0.3 alert_threshold to
         "normal") if not "normal"; then, if videomae produced nothing,
         this clip's xclip label if not "normal"
      5. a YAMNet P1 sound (siren/gunshot/scream/alarm) -> "audio:<category>"
         -- lets an audible emergency escape an otherwise-"normal" verdict
      6. "normal" if any engine ran, else None

    Returns {"type": str|None, "source": str, "confidence": float|None}.
    `type` is None only for non-clips and clips where nothing ran; a clip
    that ran but looks calm still returns "normal" (source "fallback", not
    published).
    """
    none_result = {"type": None, "source": "none", "confidence": None}
    if kind != "clip":
        return none_result

    ran_any = False

    vm_predictions = []
    if videomae_result and videomae_result.get("mode") == "videomae":
        ran_any = True
        vm_predictions = videomae_result.get("outputs", {}).get("predictions") or []
    vm_top_label = vm_predictions[0]["label"] if vm_predictions else None
    vm_top_score = vm_predictions[0].get("score") if vm_predictions else None

    xc_outputs = (
        xclip_result.get("outputs", {})
        if xclip_result and xclip_result.get("mode") == "xclip"
        else {}
    )
    if xc_outputs:
        ran_any = True
    xc_label = xc_outputs.get("label")
    xc_score = xc_outputs.get("scores", {}).get(xc_label) if xc_label else None

    # 0. a Management Console-added X-CLIP action that won this clip's X-CLIP
    #    scoring. It's outside VideoMAE's closed vocabulary and outside the
    #    calibrated fusion taxonomy, so neither can represent it -- surface it
    #    directly, ahead of fusion/videomae. Built-in X-CLIP labels (no
    #    operator severity) fall through to the normal fusion-first path.
    if xc_label and is_custom_xclip_action(xc_label):
        return {"type": xc_label, "source": "xclip", "confidence": xc_score}

    # 1. calibrated fusion verdict
    if fusion_verdict:
        ran_any = True
        predicted = fusion_verdict.get("predicted_class")
        if predicted and predicted != "normal":
            if vm_top_label and FUSION_EQUIV.get(str(vm_top_label).lower()) == predicted:
                raw = vm_top_label  # keep this clip's own (more specific) label
            else:
                raw = _FUSION_TO_RAW.get(predicted, predicted)
            return {
                "type": raw,
                "source": "fusion",
                "confidence": (fusion_verdict.get("scores") or {}).get(predicted),
            }

        # fusion says "normal" but an individual engine's raw argmax still
        # flagged something (e.g. xclip's "fall" bias): record the clip so
        # the dashboard keeps it + its evidence for review, but label it
        # "normal" and don't alert (raise_severity_alerts is gated the same
        # way). A fully calm clip (no raw flag) falls through to the
        # ran_any -> "normal"/fallback path and is not published.
        if predicted == "normal":
            raw_flagged = (vm_top_label and vm_top_label != "normal") or (
                xc_label and str(xc_label).lower() != "normal"
            )
            if raw_flagged:
                return {"type": "normal", "source": "fusion", "confidence": None}

    # 2/3. no fusion verdict (non-clip path, or fusion errored) -- fall back
    #      to the individual engines' raw argmax: videomae first, xclip only
    #      when videomae produced nothing. For a normal clip run fusion_verdict
    #      is always set, so this block is skipped and a fusion "normal"
    #      verdict stands (handled by the ran_any fallback below).
    if not fusion_verdict:
        if vm_predictions:
            if vm_top_label and vm_top_label != "normal":
                return {"type": vm_top_label, "source": "videomae", "confidence": vm_top_score}
        elif xc_label and str(xc_label).lower() != "normal":
            return {"type": xc_label, "source": "xclip", "confidence": xc_score}

    # 5. an audible P1 emergency, when the fusion verdict came back "normal"
    p1 = _yamnet_p1_detection(yamnet_result)
    if p1:
        ran_any = True
        return {
            "type": f"audio:{p1.get('category') or p1.get('class_name')}",
            "source": "yamnet",
            "confidence": p1.get("score"),
        }
    if yamnet_result and yamnet_result.get("mode") == "yamnet_clip":
        ran_any = True

    if ran_any:
        return {"type": "normal", "source": "fallback", "confidence": vm_top_score}
    return none_result


def _without_binary_media(value):
    """Return JSON-safe model output while excluding encoded image/audio bytes."""
    if isinstance(value, dict):
        cleaned = {}
        for key, item in value.items():
            if key in {"overlay_b64", "image_b64", "frame_b64", "frames_b64", "audio_b64"}:
                continue
            cleaned[key] = _without_binary_media(item)
        return cleaned
    if isinstance(value, list):
        return [_without_binary_media(item) for item in value]
    if isinstance(value, tuple):
        return [_without_binary_media(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _primary_visual_payload(result):
    if not isinstance(result, dict):
        return None

    mode = str(result.get("mode") or "")
    if mode.startswith("yoloe"):
        model = "YOLOE"
    elif "dino" in mode.lower() or "fusion" in mode.lower():
        model = "DINO-YOLO"
    else:
        model = mode or "Primary visual model"

    detections = []
    direct = result.get("outputs") if isinstance(result.get("outputs"), dict) else {}
    if isinstance(direct.get("detections"), list):
        detections.extend(direct["detections"])

    frames = result.get("frames")
    if isinstance(frames, list):
        for frame_result in frames:
            if not isinstance(frame_result, dict):
                continue
            outputs = frame_result.get("outputs")
            if isinstance(outputs, dict) and isinstance(outputs.get("detections"), list):
                detections.extend(outputs["detections"])

    return {
        "model": model,
        "available": True,
        "mode": mode,
        "latency_ms": result.get("latency_ms"),
        "detections": _without_binary_media(detections),
    }


def _event_confidence(primary_visual, videomae_result, xclip_result, yamnet_result):
    scores = [0.0]
    if isinstance(primary_visual, dict):
        for detection in primary_visual.get("detections") or []:
            if isinstance(detection, dict):
                try:
                    scores.append(float(detection.get("confidence") or 0.0))
                except (TypeError, ValueError):
                    pass
    if isinstance(videomae_result, dict):
        for pred in (videomae_result.get("outputs") or {}).get("predictions") or []:
            if isinstance(pred, dict):
                try:
                    scores.append(float(pred.get("score") or 0.0))
                except (TypeError, ValueError):
                    pass
    if isinstance(xclip_result, dict):
        for score in ((xclip_result.get("outputs") or {}).get("scores") or {}).values():
            try:
                scores.append(float(score or 0.0))
            except (TypeError, ValueError):
                pass
    if isinstance(yamnet_result, dict):
        for detection in yamnet_result.get("detections") or []:
            if isinstance(detection, dict):
                try:
                    scores.append(float(detection.get("confidence", detection.get("score", 0.0)) or 0.0))
                except (TypeError, ValueError):
                    pass
    return max(0.0, min(1.0, max(scores)))


def _clean_summary_text(value):
    return " ".join(str(value or "").split())


def _collect_yoloe_pairs(result, limit=8):
    if not isinstance(result, dict):
        return []

    detections = []
    outputs = result.get("outputs")
    if isinstance(outputs, dict) and isinstance(outputs.get("detections"), list):
        detections.extend(outputs["detections"])

    frames = result.get("frames")
    if isinstance(frames, list):
        for frame in frames:
            if not isinstance(frame, dict):
                continue
            frame_outputs = frame.get("outputs")
            if isinstance(frame_outputs, dict) and isinstance(frame_outputs.get("detections"), list):
                detections.extend(frame_outputs["detections"])

    detections = [d for d in detections if isinstance(d, dict)]
    detections.sort(key=lambda item: float(item.get("confidence") or 0.0), reverse=True)
    pairs = []
    for item in detections[:limit]:
        label = str(item.get("class_name") or item.get("class") or item.get("label") or "unknown")
        try:
            score = float(item.get("confidence") or 0.0)
        except (TypeError, ValueError):
            score = 0.0
        pairs.append({"label": label, "score": score})
    return pairs


def _collect_videomae_pairs(videomae_result, limit=5):
    predictions = ((videomae_result or {}).get("outputs") or {}).get("predictions") or []
    pairs = []
    for item in predictions[:limit]:
        if not isinstance(item, dict):
            continue
        label = str(item.get("label") or "unknown")
        try:
            score = float(item.get("score") or 0.0)
        except (TypeError, ValueError):
            score = 0.0
        pairs.append({"label": label, "score": score})
    return pairs


def _collect_xclip_pairs(xclip_result, limit=1):
    outputs = (xclip_result or {}).get("outputs") or {}
    scores = outputs.get("scores") or {}
    if not isinstance(scores, dict) or not scores:
        return []
    ranked = sorted(scores.items(), key=lambda item: float(item[1] or 0.0), reverse=True)
    pairs = []
    for label, score in ranked[:limit]:
        try:
            s = float(score or 0.0)
        except (TypeError, ValueError):
            s = 0.0
        pairs.append({"label": str(label), "score": s})
    return pairs


def _collect_yamnet_pairs(yamnet_result, limit=5):
    detections = (yamnet_result or {}).get("detections") or []
    pairs = []
    for item in detections[:limit]:
        if not isinstance(item, dict):
            continue
        label = item.get("class_name") or item.get("category") or "unknown"
        try:
            score = float(item.get("confidence", item.get("score", 0.0)) or 0.0)
        except (TypeError, ValueError):
            score = 0.0
        pairs.append({"label": str(label), "score": score})
    return pairs


def _collect_distilbert_pairs(whisper_result):
    classification = (whisper_result or {}).get("classification") or {}
    label = classification.get("label")
    confidence = classification.get("confidence")
    if label is None or confidence is None:
        return []
    try:
        return [{"label": str(label), "score": float(confidence)}]
    except (TypeError, ValueError):
        return []


def build_aggregator_raw_model_output(
    internvl_result,
    primary_visual_result,
    videomae_result,
    xclip_result,
    yamnet_result,
    whisper_result,
    fusion_result=None,
):
    """Build a structured JSON-ready dict of per-model outputs for the aggregator.

    Previously this function returned a single concatenated text blob. To send
    structured data to `npu_handler`, return a dict where each model's outputs
    are represented as simple primitives or lists. The NPU side will convert
    this back into the text form expected by the summarizer if necessary.
    """
    internvl_text = _clean_summary_text(((internvl_result or {}).get("outputs") or {}).get("text"))
    whisper_text = _clean_summary_text((whisper_result or {}).get("transcript"))

    return {
        "internvl_text": internvl_text,
        "yoloe_pairs": _collect_yoloe_pairs(primary_visual_result),
        "yolo_dino_pairs": _collect_yoloe_pairs(fusion_result),
        "videomae_pairs": _collect_videomae_pairs(videomae_result),
        "xclip_pairs": _collect_xclip_pairs(xclip_result),
        "yamnet_pairs": _collect_yamnet_pairs(yamnet_result),
        "whisper_transcript": whisper_text,
        "distilbert_pairs": _collect_distilbert_pairs(whisper_result),
    }


def call_aggregator_summary(raw_model_output: Any):
    try:
        payload = json.dumps({"raw_model_output": raw_model_output}).encode("utf-8")
        publish_activity("out", target="npu_handler", engine="aggregator", kind="summary", bytes=len(payload))
        request = urllib.request.Request(
            NPU_AGGREGATOR_URL,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=AGGREGATOR_REQUEST_TIMEOUT) as response:
            result = json.loads(response.read())
            publish_activity(
                "in", source="npu_handler", engine="aggregator", kind="summary",
                mode=result.get("mode"), latency_ms=result.get("latency_ms"), status=result.get("status"),
            )
            return result
    except Exception as exc:
        publish_activity("in", source="npu_handler", engine="aggregator", kind="summary", error=str(exc))
        print(f"[event_handler] Failed to send to NPU (aggregator): {exc}")
        return {"status": "error", "mode": "aggregator", "summary": None, "message": str(exc)}


def npu_worker():
    while not _shutdown_event.is_set():
        item = pop_best_buffered()
        if item is None:
            _shutdown_event.wait(0.1)
            continue
        kind, data, metadata, has_audio = item

        # One timestamp for this clip, shared by every alerts.severity publish
        # below and by the events.detected record at the end of the loop. The
        # dashboard correlates the two topics purely by producer ts within a
        # ~3s window (no event_id on alerts.severity), and the gap between the
        # first alert and events.detected -- InternVL + all engines + the
        # aggregator summary -- routinely runs 5-20s, so a per-call
        # time.time() drops the alert. Keep both ends on this value.
        event_ts = time.time()

        internvl_result = call_internvl(data, kind=kind)
        internvl_text = None
        if internvl_result is not None:
            internvl_text = (internvl_result.get("outputs") or {}).get("text")
            print(f"[event_handler] internvl result: mode={internvl_result.get('mode')} "
                  f"text={internvl_text}")

        # Live-mode InternVL keyword alert. Only in "single" (live webcam)
        # mode: a single frame never reaches the videomae/xclip/action_fusion
        # severity path (determine_event_type() returns None for kind !=
        # "clip"), so InternVL's caption is the only chance to catch a fall,
        # a visible weapon, or fire/explosion in the live view. classify_
        # internvl_text() -> "fall" | "fight" | "fire" | None; a hit both
        # pages an alert now (raise_internvl_alert) and is promoted onto
        # this item's events.detected event_type below.
        internvl_event = None
        internvl_event_alerted = False
        if get_buffer_mode() == "single":
            internvl_event, internvl_phrase = classify_internvl_text(internvl_text)
            if internvl_event:
                print(f"[event_handler] internvl live match: event_type={internvl_event} "
                      f"phrase={internvl_phrase!r}")
                internvl_event_alerted = raise_internvl_alert(
                    kind, internvl_event, internvl_phrase, internvl_text, event_ts=event_ts,
                )

        # yoloe runs only when reviewing recorded footage in the construction
        # domain (buffer mode "scored" + domain "construction") -- never on the
        # live feed. Skipping it also skips PPE warnings, weapon alerts, the
        # overlay clip, and the yoloe evidence downstream. See
        # yoloe_enabled_for_current_state().
        result = None
        if yoloe_enabled_for_current_state():
            result = send_to_npu(data, kind=kind, classes=get_active_yoloe_classes())
        else:
            print(f"[event_handler] yoloe skipped ({kind}): buffer_mode={get_buffer_mode()} "
                  f"domain={get_domain_config().get('domain')!r} (needs scored + {YOLOE_DOMAIN})")
        if result is not None:
            print(f"[event_handler] npu result for {kind}: mode={result.get('mode')} latency_ms={result.get('latency_ms')}")
            # What yoloe actually saw this frame/clip: "<class>x<count>@<max conf>"
            # per class, so a weapon/PPE alert (or its absence) can be traced
            # back to the raw detections. Handles both the single-frame and
            # clip result shapes via severity's normalizer.
            _dets = severity._detections_from_yoloe_result(result)
            if _dets:
                _by_class = {}
                for _d in _dets:
                    _name = str(_d.get("class_name", "?")).strip().lower()
                    _conf = float(_d.get("confidence", 0.0) or 0.0)
                    _cnt, _mx = _by_class.get(_name, (0, 0.0))
                    _by_class[_name] = (_cnt + 1, max(_mx, _conf))
                _summary = ", ".join(
                    f"{_n}x{_c}@{_m:.2f}"
                    for _n, (_c, _m) in sorted(_by_class.items(), key=lambda kv: -kv[1][0])
                )
                print(f"[event_handler] yoloe detected ({len(_dets)}): {_summary}")
            else:
                print("[event_handler] yoloe detected nothing")
            # PPE compliance + weapon checks run whenever yoloe ran at all --
            # which yoloe_enabled_for_current_state() has already limited to
            # "scored" mode in the construction domain (recorded-footage review).
            raise_ppe_warning(kind, result, event_ts=event_ts)
            raise_weapon_alert(kind, result, event_ts=event_ts)
            if result.get("mode") == "yoloe_clip":
                per_frame_modes = [fr.get("mode") for fr in result.get("frames", [])]
                overlay_frames = [
                    fr["overlay_b64"] for fr in result.get("frames", []) if fr.get("overlay_b64")
                ]
                print(f"[event_handler] yoloe_clip: {len(overlay_frames)}/{len(per_frame_modes)} frames had overlays, per-frame modes={set(per_frame_modes)}")
                if overlay_frames:
                    send_overlay_clip_to_camera(overlay_frames)
                    publish_activity("out", target="camera", kind=kind, frames=len(overlay_frames))

        # DINOv3-YOLO fusion detector -- runs right after yoloe on the same
        # input so its detections join the event evidence. Clips are sent
        # motion-centered (like videomae/xclip) to cap the per-frame DINOv3
        # NPU passes rather than running every decoded frame.
        fusion_result = send_to_npu(
            data, kind=kind, url=NPU_FUSION_URL, engine="fusion",
            motion_centered=(kind == "clip"),
        )
        if fusion_result is not None:
            print(f"[event_handler] fusion result: mode={fusion_result.get('mode')} "
                  f"detections={[p['label'] for p in _collect_yoloe_pairs(fusion_result)]}")

        videomae_result = xclip_result = yamnet_result = whisper_result = None
        fusion_verdict = None
        if kind == "clip":
            videomae_result = send_to_npu(data, kind=kind, url=NPU_VIDEOMAE_URL, engine="videomae", motion_centered=True)
            if videomae_result is not None:
                print(f"[event_handler] videomae result: mode={videomae_result.get('mode')} "
                      f"predictions={videomae_result.get('outputs', {}).get('predictions')}")

            xclip_result = send_to_npu(
                data,
                kind=kind,
                url=NPU_XCLIP_URL,
                engine="xclip",
                motion_centered=True,
                prompts=get_active_xclip_prompts(),
            )
            if xclip_result is not None:
                xclip_outputs = xclip_result.get("outputs", {})
                xclip_label = xclip_outputs.get("label")
                xclip_confidence = xclip_outputs.get("scores", {}).get(xclip_label)
                print(f"[event_handler] xclip result: mode={xclip_result.get('mode')} "
                      f"label={xclip_label} confidence={xclip_confidence}")

            yamnet_result, waveform_bytes = send_audio_to_npu(data) if has_audio else (None, None)
            whisper_result = None
            yamnet_alerted = False
            if yamnet_result is not None:
                print(f"[event_handler] yamnet result: mode={yamnet_result.get('mode')} "
                      f"detections={[d.get('class_name') for d in yamnet_result.get('detections', [])]}")

                if yamnet_result.get("call_whisper"):
                    whisper_result = send_audio_to_whisper(waveform_bytes)
                    if whisper_result is not None:
                        print(f"[event_handler] whisper result: status={whisper_result.get('status')} "
                              f"transcript={whisper_result.get('transcript')!r}")

                yamnet_alerted = raise_yamnet_alert(kind, yamnet_result, whisper_result, event_ts=event_ts)

            fusion_verdict = get_fusion().update(videomae_result, xclip_result)
            print(f"[event_handler] action_fusion: predicted={fusion_verdict['predicted_class']} "
                  f"scores={ {k: round(v, 3) for k, v in fusion_verdict['scores'].items()} } "
                  f"window={fusion_verdict['window_size']}")
            publish_activity(
                "out", target="action_fusion", kind=kind,
                predicted_class=fusion_verdict["predicted_class"], scores=fusion_verdict["scores"],
            )

            # Gated on the fusion verdict: when fusion says "normal" the clip
            # is treated as normal end-to-end -- no severity alert even if
            # videomae/xclip's raw argmax flagged something (that clip is
            # still recorded to events.detected, labelled "normal", by
            # determine_event_type()).
            raise_severity_alerts(
                kind, videomae_result, xclip_result,
                already_alerted=yamnet_alerted, event_ts=event_ts,
                fusion_verdict=fusion_verdict,
            )

        event_verdict = determine_event_type(
            kind, videomae_result, xclip_result, yamnet_result, fusion_verdict
        )
        event_type = event_verdict["type"]
        event_source = event_verdict["source"]
        event_type_confidence = event_verdict["confidence"]

        # Live ("single") mode: a single frame produces no fusion verdict, so
        # determine_event_type() returned type=None. When InternVL's caption
        # matched a phrase group (fall / weapon->fight / fire) and we alerted
        # on it above, promote that as the event_type so the frame is
        # recorded to events.detected with its evidence. A real clip verdict
        # (event_type already set) is never overridden.
        if event_type is None and internvl_event_alerted:
            event_type = internvl_event
            event_source = "internvl"
            event_type_confidence = None

        # A calm clip (nothing tripped any detector) comes back as the
        # "fallback"/"normal" verdict -- don't publish an events.detected
        # record for it, matching the pre-fusion behaviour where
        # determine_event_type() returned None and the dashboard only saw
        # noteworthy clips.
        if event_type is not None and event_source != "fallback":
            publish_activity(
                "out", target="events", kind=kind,
                event_type=event_type, event_source=event_source,
            )
            print(
                f"[event_handler] event_type={event_type} "
                f"(source={event_source} confidence={event_type_confidence})"
            )

            camera_id = str(metadata.get("camera_id") or "unknown")
            event_id = str(metadata.get("event_id") or "").strip()
            if not event_id:
                event_id = f"{camera_id}-{int(time.time() * 1000)}"
            recorded_at = metadata.get("recorded_at")

            primary_visual = _primary_visual_payload(result)
            xclip_outputs = (
                xclip_result.get("outputs", {})
                if isinstance(xclip_result, dict)
                else {}
            )
            internvl_outputs = (
                internvl_result.get("outputs", {})
                if isinstance(internvl_result, dict)
                else {}
            )
            videomae_outputs = (
                videomae_result.get("outputs", {})
                if isinstance(videomae_result, dict)
                else {}
            )

            # Kafka carries the complete JSON model evidence, not MP4/JPEG
            # bytes. The raw structures are preserved under model_outputs
            # with only base64 media fields removed.
            model_outputs = {
                "internvl": _without_binary_media(internvl_result),
                "primary_visual": _without_binary_media(result),
                "yolo_dino": _without_binary_media(fusion_result),
                "videomae": _without_binary_media(videomae_result),
                "xclip": _without_binary_media(xclip_result),
                "yamnet": _without_binary_media(yamnet_result),
                "whisper": _without_binary_media(whisper_result),
                "action_fusion": _without_binary_media(fusion_verdict),
            }

            # events.detected keeps the original model-message shape.
            # Correlation fields (event_id/camera_id/recorded_at/location) are
            # additive extensions used by the dashboard to join the Kafka
            # model result with the independently uploaded MP4/JPEG.
            try:
                frame_b64 = extract_clip_frames_b64(data)[-1] if kind == "clip" else base64.b64encode(data).decode("ascii")
            except Exception as exc:
                print(f"[event_handler] failed to extract events.detected frame_b64: {exc}")
                frame_b64 = None

            raw_model_output = build_aggregator_raw_model_output(
                internvl_result=internvl_result,
                primary_visual_result=result,
                videomae_result=videomae_result,
                xclip_result=xclip_result,
                yamnet_result=yamnet_result,
                whisper_result=whisper_result,
                fusion_result=fusion_result,
            )
            summary_result = call_aggregator_summary(raw_model_output)


            # Custom Management Console severity is additive -- it only fires
            # for operator-added YOLOE items / X-CLIP actions carrying explicit
            # Management Console severity metadata; built-in classes are
            # untouched (they still go through severity.py / raise_ppe_warning).
            custom_management_verdict = build_custom_management_severity(result, xclip_result)

            # Add the event summary to the event payload
            event_payload = {
                # Same value the alerts.severity publishes above used -- the
                # dashboard joins the two topics on this ts (see event_ts note
                # at the top of npu_worker).
                "ts": event_ts,
                "kind": kind,
                "event_type": event_type,
                "event_source": event_source,
                "event_type_confidence": event_type_confidence,
                "frame_b64": frame_b64,
                "internvl": {
                    "mode": internvl_result.get("mode"),
                    "text": internvl_outputs.get("text"),
                } if internvl_result else None,
                "videomae": {
                    "mode": videomae_result.get("mode"),
                    "predictions": videomae_outputs.get("predictions") or [],
                } if videomae_result else None,
                "xclip": {
                    "mode": xclip_result.get("mode"),
                    "label": xclip_outputs.get("label"),
                    "confidence": xclip_outputs.get("scores", {}).get(xclip_outputs.get("label")),
                } if xclip_result else None,
                "yamnet": {
                    "mode": "yamnet_clip",
                    "speech_detected": bool(yamnet_result.get("speech_detected")),
                    "call_whisper": bool(yamnet_result.get("call_whisper")),
                    "high_priority_detected": bool(yamnet_result.get("high_priority_detected")),
                    "detections": _without_binary_media(yamnet_result.get("detections") or []),
                } if yamnet_result else None,
                "whisper": {
                    "status": whisper_result.get("status"),
                    "transcript": whisper_result.get("transcript"),
                    "classification": whisper_result.get("classification"),
                } if whisper_result else None,

                # Dashboard correlation extensions.  They do not change the
                # original model fields above and are required because media
                # is stored over HTTP rather than embedded in Mongo/Kafka.
                "event_id": event_id,
                "camera_id": camera_id,
                "recorded_at": recorded_at,
                "time_of_event": recorded_at,
                "location": metadata.get("location") or "Unknown Location",
                "building_name": metadata.get("building_name") or "Unknown Building",
                "region": metadata.get("region") or "Unknown Region",
                "confidence": _event_confidence(
                    primary_visual,
                    videomae_result,
                    xclip_result,
                    yamnet_result,
                ),

                # Extra specialist evidence used by the current dashboard.
                # This preserves YOLOE/action-fusion while the required
                # events.detected fields above remain in the requested shape.
                "primary_visual": primary_visual,
                "model_outputs": model_outputs,
                "event_summary": summary_result.get("summary") if isinstance(summary_result, dict) else None,
            }
            publish_to_kafka(
                Handler.producer,
                EVENTS_TOPIC,
                json.dumps(event_payload).encode("utf-8"),
            )
            publish_custom_management_severity(kind, event_ts, custom_management_verdict)
            print(
                f"[event_handler] Kafka event ready topic={EVENTS_TOPIC!r} "
                f"event_id={event_id} camera_id={camera_id}"
            )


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
                retries=5,
                acks="all",
            )
            print(f"[event_handler] connected to Kafka at {KAFKA_BOOTSTRAP_SERVERS}")
            flush_kafka_outbox(Handler.producer)
            return
        except Exception as exc:
            print(f"[event_handler] Kafka broker unreachable ({exc}), retrying in {backoff}s")
            _shutdown_event.wait(backoff)
            backoff = min(backoff * 2, 60)


def kafka_outbox_flush_worker():
    """Retry queued event JSON periodically after Wi-Fi/Kafka recovers."""
    while not _shutdown_event.is_set():
        _shutdown_event.wait(5)
        producer = Handler.producer
        if producer is not None:
            flush_kafka_outbox(producer)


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


def buffer_mode_worker():
    """Consume BUFFER_MODE_TOPIC to switch the internal buffer's strategy
    live -- see set_buffer_mode()/get_buffer_mode() -- without restarting
    event_handler. Same connect-with-backoff shape as
    operator_decisions_worker.

    Each message is expected to be JSON: {"mode": "scored" | "single"}.
    """
    backoff = 5
    consumer = None
    while not _shutdown_event.is_set():
        try:
            if consumer is None:
                consumer = KafkaConsumer(
                    BUFFER_MODE_TOPIC,
                    bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
                    auto_offset_reset="latest",
                    group_id="event_handler",
                    consumer_timeout_ms=1000,  # so the loop can re-check _shutdown_event
                )
                print(f"[event_handler] consuming buffer mode switches from '{BUFFER_MODE_TOPIC}'")
            for message in consumer:
                try:
                    mode = json.loads(message.value)["mode"]
                    set_buffer_mode(mode)
                except (KeyError, ValueError, TypeError) as exc:
                    print(f"[event_handler] malformed buffer mode message, dropping: {exc}")
                    continue
                print(f"[event_handler] buffer mode switched to '{mode}'")
                if _shutdown_event.is_set():
                    break
            backoff = 5  # consumer loop exited cleanly (just the 1s poll timeout) -- reset backoff
        except Exception as exc:
            print(f"[event_handler] buffer mode consumer error ({exc}), reconnecting in {backoff}s")
            consumer = None
            _shutdown_event.wait(backoff)
            backoff = min(backoff * 2, 60)
    if consumer is not None:
        consumer.close()



def model_config_worker():
    """Receive the dashboard Management Console configuration over Kafka.

    Each physical camera uses its own consumer group so model.config is
    broadcast to every camera rather than load-balanced between cameras.
    The topic is replayed from the beginning for a new camera group; revision
    numbers ensure the newest configuration wins.
    """
    backoff = 5
    consumer = None
    group_id = f"event-handler-model-config-{CAMERA_ID}"

    while not _shutdown_event.is_set():
        try:
            if consumer is None:
                consumer = KafkaConsumer(
                    MODEL_CONFIG_TOPIC,
                    bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
                    auto_offset_reset="earliest",
                    group_id=group_id,
                    consumer_timeout_ms=1000,
                )
                print(
                    f"[event_handler] consuming Management Console config "
                    f"from '{MODEL_CONFIG_TOPIC}' for camera_id={CAMERA_ID} "
                    f"group_id={group_id}"
                )

            for message in consumer:
                try:
                    config = json.loads(message.value)
                    if not isinstance(config, dict):
                        raise ValueError("payload must be a JSON object")
                    if config.get("type") not in (None, "model_config"):
                        continue

                    scope = config.get("scope", "global")
                    target_camera_id = config.get("camera_id")
                    if scope not in ("global", CAMERA_ID) and target_camera_id not in (None, CAMERA_ID):
                        continue

                    applied = set_management_config(config)
                    if applied:
                        active = get_management_config()
                        print(
                            f"[event_handler] applied model config "
                            f"revision={active.get('revision')} "
                            f"internvl_prompt={active.get('internvl_prompt')!r} "
                            f"internvl_max_tokens={active.get('internvl_max_tokens')} "
                            f"yoloe_items={len(active.get('yoloe_items') or [])} "
                            f"custom_yoloe_settings={len(active.get('yoloe_item_settings') or [])} "
                            f"xclip_actions={len(active.get('xclip_actions') or [])}"
                        )
                except (ValueError, TypeError, json.JSONDecodeError) as exc:
                    print(
                        f"[event_handler] malformed model.config message, "
                        f"dropping: {exc}"
                    )
                    continue

                if _shutdown_event.is_set():
                    break

            backoff = 5
        except Exception as exc:
            print(
                f"[event_handler] model config consumer error ({exc}), "
                f"reconnecting in {backoff}s"
            )
            consumer = None
            _shutdown_event.wait(backoff)
            backoff = min(backoff * 2, 60)

    if consumer is not None:
        consumer.close()


def main():
    set_status("running")

    threading.Thread(target=kafka_connect_worker, daemon=True).start()
    threading.Thread(target=kafka_outbox_flush_worker, daemon=True).start()

    worker = threading.Thread(target=npu_worker, daemon=True)
    worker.start()

    decisions_worker = threading.Thread(target=operator_decisions_worker, daemon=True)
    decisions_worker.start()

    threading.Thread(target=buffer_mode_worker, daemon=True).start()
    threading.Thread(target=model_config_worker, daemon=True).start()

    server = ThreadingHTTPServer(("0.0.0.0", SERVICE_PORT), Handler)
    server.daemon_threads = True  # don't let a lingering /activity/stream connection block shutdown

    def handle_signal(signum, frame):
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    print(f"[event_handler] listening on :{SERVICE_PORT} (POST /frames, POST /clips, GET /health, GET /activity/stream, GET /predictions/stream)")
    print(
        f"[event_handler] Kafka topics: raw JPEG -> '{CAMERA_TOPIC}', "
        f"raw MP4 -> '{CLIPS_TOPIC}', event JSON -> '{EVENTS_TOPIC}', "
        f"severity JSON -> '{ALERTS_TOPIC}'; dashboard HTTP ingest remains "
        "the authoritative local media-storage path"
    )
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
