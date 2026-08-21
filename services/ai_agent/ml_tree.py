"""ai_agent: model-calling specialist router for the camera pipeline.

This is the service integration of the supplied standalone model-calling
main.py. It keeps the existing camcode ai_agent service/Kafka contract:

    consume  events.detected
    publish  agent.results
    serve    GET /health
    serve    GET /activity/stream

Pipeline:
    InternVL caption + visual_embedding from event_handler
      -> LightGBM router
      -> selected YOLOE / X-CLIP / DINO-YOLO (through host npu_handler)
      -> evidence normalizer
      -> zero-shot DistilBERT final event classifier
      -> deterministic rule-based evidence splicer
      -> final operator classification + caption

ai_agent does not load InternVL again. The first-stage InternVL result already
arrives in events.detected and its pooled 2560-D embedding drives the router.
"""

from __future__ import annotations

import json
import os
import queue
import signal
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from kafka import KafkaConsumer, KafkaProducer
from kafka.errors import KafkaError

from final_classifier.evidence_normalizer import (
    normalize_event,
    strip_internvl_description_tags,
)
from final_classifier.final_event_classifier_all_models import FinalEventClassifier
from final_classifier.evidence_splicer import RuleBasedEvidenceSplicer


BASE_DIR = Path(__file__).resolve().parent

KAFKA_BOOTSTRAP_SERVERS = os.environ.get(
    "KAFKA_BOOTSTRAP_SERVERS",
    "dashboard.local:9092",
)
EVENTS_TOPIC = os.environ.get("EVENTS_TOPIC", "events.detected")
RESULTS_TOPIC = os.environ.get("RESULTS_TOPIC", "agent.results")
NPU_HANDLER_BASE_URL = os.environ.get(
    "NPU_HANDLER_BASE_URL",
    "http://host.docker.internal:8084",
).rstrip("/")
NPU_REQUEST_TIMEOUT = float(
    os.environ.get("NPU_REQUEST_TIMEOUT", "60")
)
CAMERA_COMPLETION_URL = os.environ.get(
    "CAMERA_COMPLETION_URL",
    "http://camera:8081/agent-complete",
)
CAMERA_COMPLETION_TIMEOUT = float(
    os.environ.get("CAMERA_COMPLETION_TIMEOUT", "5")
)
CAMERA_COMPLETION_RETRIES = max(
    1,
    int(os.environ.get("CAMERA_COMPLETION_RETRIES", "10")),
)
CAMERA_COMPLETION_RETRY_DELAY_SEC = float(
    os.environ.get("CAMERA_COMPLETION_RETRY_DELAY_SEC", "1")
)
MAX_EVENT_AGE_SEC = float(
    os.environ.get("MAX_EVENT_AGE_SEC", "60")
)
SERVICE_PORT = int(os.environ.get("SERVICE_PORT", "8083"))

ROUTER_DIR = Path(
    os.environ.get(
        "ROUTER_DIR",
        str(BASE_DIR / "router_model"),
    )
).resolve()

CLASSIFIER_MODEL = os.environ.get(
    "CLASSIFIER_MODEL",
    str(BASE_DIR / "models" / "distilbert"),
)
CLASSIFIER_DEVICE = os.environ.get(
    "CLASSIFIER_DEVICE",
    "cpu",
)
CLASSIFIER_INCLUDE_CONFIDENCE = (
    os.environ.get(
        "CLASSIFIER_INCLUDE_CONFIDENCE",
        "true",
    ).lower()
    in {"1", "true", "yes", "on"}
)

DANGER_THRESHOLD = float(
    os.environ.get("DANGER_THRESHOLD", "0.50")
)
NORMAL_SUPPRESS_THRESHOLD = float(
    os.environ.get(
        "NORMAL_SUPPRESS_THRESHOLD",
        "0.90",
    )
)
SUPPRESS_DANGER_CEILING = float(
    os.environ.get(
        "SUPPRESS_DANGER_CEILING",
        "0.30",
    )
)

XCLIP_ROUTER_CALL_THRESHOLD = float(
    os.environ.get(
        "XCLIP_ROUTER_CALL_THRESHOLD",
        "0.20",
    )
)
XCLIP_ACCEPT_SCORE = float(
    os.environ.get("XCLIP_ACCEPT_SCORE", "0.30")
)
YOLOE_CONF = float(
    os.environ.get("YOLOE_CONF", "0.30")
)
DINO_YOLO_CONF = float(
    os.environ.get("DINO_YOLO_CONF", "0.30")
)

ROUTER_TARGETS = (
    "yoloe_useful",
    "xclip_useful",
    "dino_yolo_useful",
)
ROUTER_DISPLAY_NAMES = {
    "yoloe_useful": "YOLOE",
    "xclip_useful": "X-CLIP",
    "dino_yolo_useful": "DINO-YOLO",
}
EXPECTED_ROUTER_FEATURE_DIM = 2560

YOLOE_CLASSES = [
    "person",
    "knife",
    "gun",
    "bat",
    "rope",
    "fire",
    "lighter",
    "gas can",
    "debris",
    "chair",
    "car",
    "guardrail",
]

XCLIP_PROMPTS = {
    "restraining": "restraining another person",
    "dragging": "dragging another person",
    "lighting_fire": "lighting or setting an object on fire",
    "throwing_incendiary_object": "throwing an incendiary object",
    "striking_with_object": "striking with an object",
    "knocking_down": "knocking another person down",
    "explosion_occurring": "an explosion occurring",
    "rapid_evacuation": "rapid evacuation or fleeing from sudden danger",
    "punching": "punching repeatedly",
    "kicking": "kicking repeatedly",
    "vehicle_collision": "a vehicle colliding with another vehicle or object",
    "vehicle_rollover": "a vehicle rolling over",
    "firing_gun": "firing a gun",
    "taking_cover": "taking cover from danger or gunfire",
}

_state_lock = threading.Lock()
_state = {
    "status": "starting",
    "last_update": None,
    "detail": {},
}
_activity_subscribers_lock = threading.Lock()
_activity_subscribers: set[queue.Queue] = set()
_shutdown_event = threading.Event()

router = None
classifier = None
splicer = None
component_errors: dict[str, str] = {}


def set_status(status: str, **detail):
    with _state_lock:
        _state["status"] = status
        _state["last_update"] = time.time()
        _state["detail"] = detail


def publish_activity(step: str, **detail):
    event = {
        "ts": time.time(),
        "step": step,
        **detail,
    }
    with _activity_subscribers_lock:
        subscribers = list(_activity_subscribers)
    for subscriber in subscribers:
        try:
            subscriber.put_nowait(event)
        except queue.Full:
            try:
                subscriber.get_nowait()
                subscriber.put_nowait(event)
            except Exception:
                pass


class LightGBMSpecialistRouter:
    """Three independent usefulness classifiers from the supplied agent."""

    def __init__(self, router_dir: Path):
        self.router_dir = Path(router_dir).resolve()
        self.models_dir = self.router_dir / "models"
        self.models = {}
        self.thresholds = {}

        thresholds_path = self.router_dir / "thresholds.json"
        if not thresholds_path.exists():
            raise FileNotFoundError(
                f"Missing router thresholds: {thresholds_path}"
            )

        with thresholds_path.open(
            "r",
            encoding="utf-8",
        ) as f:
            raw_thresholds = json.load(f)

        for target in ROUTER_TARGETS:
            model_path = (
                self.models_dir
                / f"{target}.joblib"
            )
            if not model_path.exists():
                raise FileNotFoundError(
                    f"Missing router model: {model_path}"
                )
            if target not in raw_thresholds:
                raise KeyError(
                    f"{target!r} missing from "
                    f"{thresholds_path}"
                )

            model = joblib.load(model_path)
            threshold = float(
                raw_thresholds[target]
            )

            # Preserve the supplied standalone agent's more aggressive
            # X-CLIP router call threshold.
            if target == "xclip_useful":
                threshold = (
                    XCLIP_ROUTER_CALL_THRESHOLD
                )

            n_features = getattr(
                model,
                "n_features_in_",
                None,
            )
            if (
                n_features is not None
                and int(n_features)
                != EXPECTED_ROUTER_FEATURE_DIM
            ):
                raise ValueError(
                    f"{target} expects "
                    f"{n_features} features; expected "
                    f"{EXPECTED_ROUTER_FEATURE_DIM}"
                )

            self.models[target] = model
            self.thresholds[target] = threshold

        print(
            f"[ai_agent] LightGBM router loaded "
            f"from {self.router_dir}"
        )
        for target in ROUTER_TARGETS:
            print(
                f"[ai_agent] "
                f"{ROUTER_DISPLAY_NAMES[target]} "
                f"threshold="
                f"{self.thresholds[target]:.4f}"
            )

    def predict(
        self,
        feature_vector: np.ndarray,
    ) -> dict:
        x = np.asarray(
            feature_vector,
            dtype=np.float32,
        ).reshape(1, -1)

        if x.shape != (
            1,
            EXPECTED_ROUTER_FEATURE_DIM,
        ):
            raise ValueError(
                f"router feature shape {x.shape}; "
                f"expected "
                f"(1, {EXPECTED_ROUTER_FEATURE_DIM})"
            )

        decisions = {}
        selected = []

        for target in ROUTER_TARGETS:
            probability = float(
                self.models[target]
                .predict_proba(x)[0, 1]
            )
            threshold = self.thresholds[target]
            call_model = probability >= threshold
            specialist = ROUTER_DISPLAY_NAMES[
                target
            ]

            decisions[target] = {
                "specialist": specialist,
                "probability": probability,
                "threshold": threshold,
                "call": bool(call_model),
            }

            if call_model:
                selected.append(specialist)

        return {
            "selected_specialists": selected,
            "num_selected": len(selected),
            "decisions": decisions,
        }


def router_feature_from_event(
    event: dict,
) -> np.ndarray:
    """Read the router-ready InternVL embedding from events.detected.

    event_handler's separated InternVL engine already mean-pools
    (1, 256, 2560) over the 256 visual tokens, so the normal live shape is
    simply (2560,). Token-level arrays are accepted too for compatibility.
    """
    internvl = event.get("internvl") or {}
    value = internvl.get(
        "visual_embedding"
    )

    if value is None:
        raise ValueError(
            "events.detected has no InternVL "
            "visual_embedding"
        )

    arr = np.asarray(
        value,
        dtype=np.float32,
    )

    if arr.ndim == 1:
        feature = arr
    elif (
        arr.ndim >= 2
        and arr.shape[-1]
        == EXPECTED_ROUTER_FEATURE_DIM
    ):
        feature = arr.reshape(
            -1,
            arr.shape[-1],
        ).mean(axis=0)
    else:
        raise ValueError(
            f"unsupported InternVL embedding "
            f"shape {arr.shape}"
        )

    if feature.shape != (
        EXPECTED_ROUTER_FEATURE_DIM,
    ):
        raise ValueError(
            f"router feature shape "
            f"{feature.shape}; expected "
            f"({EXPECTED_ROUTER_FEATURE_DIM},)"
        )

    if not np.all(np.isfinite(feature)):
        raise ValueError(
            "InternVL router embedding "
            "contains NaN/inf"
        )

    return feature.astype(
        np.float32,
        copy=False,
    )


def _http_json(
    route: str,
    payload: dict,
) -> dict:
    data = json.dumps(payload).encode(
        "utf-8"
    )

    publish_activity(
        "act",
        route=route,
        payload_keys=sorted(payload.keys()),
    )

    request = urllib.request.Request(
        NPU_HANDLER_BASE_URL + route,
        data=data,
        headers={
            "Content-Type": "application/json"
        },
        method="POST",
    )

    with urllib.request.urlopen(
        request,
        timeout=NPU_REQUEST_TIMEOUT,
    ) as response:
        result = json.loads(
            response.read().decode("utf-8")
        )

    publish_activity(
        "act_result",
        route=route,
        mode=result.get("mode"),
        latency_ms=result.get("latency_ms"),
    )
    return result


def _safe_result(value):
    """Drop large frame/overlay fields before publishing agent.results."""
    if isinstance(value, dict):
        return {
            str(k): _safe_result(v)
            for k, v in value.items()
            if str(k) not in {
                "overlay_b64",
                "image_b64",
                "frame_b64",
                "frames_b64",
                "ai_agent_frames_b64",
            }
        }

    if isinstance(value, list):
        return [
            _safe_result(v)
            for v in value
        ]

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(
        value,
        (np.integer, np.floating),
    ):
        return value.item()

    return value


def _clip_or_frame_payload(
    event: dict,
    extra: dict | None = None,
) -> dict:
    frames = (
        event.get("ai_agent_frames_b64")
        or []
    )

    if frames:
        payload = {
            "frames_b64": frames
        }
    elif event.get("frame_b64"):
        payload = {
            "image_b64": event["frame_b64"]
        }
    else:
        raise ValueError(
            "event has no specialist frames"
        )

    if extra:
        payload.update(extra)

    return payload


def _aggregate_detector_response(
    response: dict,
    specialist: str,
) -> dict:
    detections = []
    mode = str(
        response.get("mode") or ""
    )

    if mode.endswith("_clip"):
        for frame_index, frame_result in enumerate(
            response.get("frames") or []
        ):
            frame_outputs = (
                frame_result.get("outputs")
                or {}
            )
            for detection in (
                frame_outputs.get("detections")
                or []
            ):
                item = dict(detection)
                item["frame_index"] = (
                    frame_index
                )
                detections.append(item)
    else:
        for detection in (
            response.get("outputs", {})
            .get("detections")
            or []
        ):
            detections.append(
                dict(detection)
            )

    label_max_confidence = {}

    for detection in detections:
        label = str(
            detection.get("class_name")
            or detection.get("label")
            or detection.get("class_id")
            or ""
        ).strip()

        if not label:
            continue

        try:
            confidence = float(
                detection.get(
                    "confidence",
                    detection.get(
                        "score",
                        0.0,
                    ),
                )
            )
        except (TypeError, ValueError):
            confidence = 0.0

        label_max_confidence[label] = max(
            label_max_confidence.get(
                label,
                0.0,
            ),
            confidence,
        )

    return {
        "status": "ok",
        "specialist": specialist,
        "npu_mode": mode,
        "latency_ms": response.get(
            "latency_ms"
        ),
        "labels": sorted(
            label_max_confidence
        ),
        "label_max_confidence": (
            label_max_confidence
        ),
        "num_detections": len(
            detections
        ),
        "detections": _safe_result(
            detections
        ),
    }


def run_yoloe(event: dict) -> dict:
    response = _http_json(
        "/infer/yoloe",
        _clip_or_frame_payload(
            event,
            {
                "classes": YOLOE_CLASSES,
                "conf": YOLOE_CONF,
            },
        ),
    )
    return _aggregate_detector_response(
        response,
        "YOLOE",
    )


def run_xclip(event: dict) -> dict:
    frames = (
        event.get("ai_agent_frames_b64")
        or []
    )
    if not frames:
        raise ValueError(
            "X-CLIP requires clip frames"
        )

    response = _http_json(
        "/infer/xclip",
        {
            "frames_b64": frames,
            "prompts": XCLIP_PROMPTS,
        },
    )

    outputs = (
        response.get("outputs")
        or {}
    )
    scores = {
        str(label): float(score)
        for label, score in (
            outputs.get("scores")
            or {}
        ).items()
    }

    ranked = sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True,
    )

    accepted = [
        (label, score)
        for label, score in ranked
        if score >= XCLIP_ACCEPT_SCORE
    ]

    if accepted:
        top_action, top_score = (
            accepted[0]
        )
    else:
        top_action = (
            "none_above_threshold"
        )
        top_score = (
            ranked[0][1]
            if ranked
            else 0.0
        )

    return {
        "status": "ok",
        "specialist": "X-CLIP",
        "npu_mode": response.get("mode"),
        "latency_ms": response.get(
            "latency_ms"
        ),
        "accept_threshold": (
            XCLIP_ACCEPT_SCORE
        ),
        "top_action": top_action,
        "top_score": top_score,
        "accepted_actions": [
            {
                "action": label,
                "score": score,
            }
            for label, score in accepted
        ],
        "top_5": [
            {
                "action": label,
                "score": score,
            }
            for label, score in ranked[:5]
        ],
        "scores": scores,
    }


def run_dino_yolo(event: dict) -> dict:
    response = _http_json(
        "/infer/fusion",
        _clip_or_frame_payload(
            event,
            {
                "conf": (
                    DINO_YOLO_CONF
                )
            },
        ),
    )

    result = (
        _aggregate_detector_response(
            response,
            "DINO-YOLO",
        )
    )
    result["backend"] = (
        "npu_handler:/infer/fusion"
    )
    return result


def execute_specialists(
    event: dict,
    router_result: dict,
) -> dict:
    outputs = {}

    runners = {
        "yoloe_useful": run_yoloe,
        "xclip_useful": run_xclip,
        "dino_yolo_useful": (
            run_dino_yolo
        ),
    }

    decisions = (
        router_result.get("decisions")
        or {}
    )

    for target in ROUTER_TARGETS:
        decision = decisions.get(
            target,
            {},
        )
        name = ROUTER_DISPLAY_NAMES[
            target
        ]

        if not bool(
            decision.get("call", False)
        ):
            outputs[target] = {
                "status": (
                    "skipped_by_router"
                ),
                "specialist": name,
            }
            print(
                f"[ai_agent] {name}: SKIP"
            )
            publish_activity(
                "specialist_skip",
                specialist=name,
            )
            continue

        print(
            f"[ai_agent] {name}: CALL"
        )
        publish_activity(
            "specialist_call",
            specialist=name,
        )

        started = time.perf_counter()

        try:
            result = runners[target](
                event
            )
            result[
                "total_call_seconds"
            ] = (
                time.perf_counter()
                - started
            )
            outputs[target] = (
                _safe_result(result)
            )
            npu_seconds = float(result.get("latency_ms") or 0.0) / 1000.0
            print(
                f"[ai_agent] {name}: OK "
                f"wall={result['total_call_seconds']:.3f}s "
                f"npu={npu_seconds:.3f}s"
            )
        except Exception as exc:
            outputs[target] = {
                "status": "error",
                "specialist": name,
                "error": str(exc),
                "total_call_seconds": (
                    time.perf_counter()
                    - started
                ),
            }
            print(
                f"[ai_agent] {name}: "
                f"ERROR {exc}"
            )
            publish_activity(
                "specialist_error",
                specialist=name,
                error=str(exc),
            )

    return outputs


def _detector_for_normalizer(
    output: dict,
) -> dict | None:
    if (
        not isinstance(output, dict)
        or output.get("status") != "ok"
    ):
        return None

    confidences = (
        output.get(
            "label_max_confidence"
        )
        or {}
    )

    if confidences:
        return {
            "detections": [
                {
                    "class_name": str(
                        label
                    ),
                    "confidence": float(
                        confidence
                    ),
                }
                for label, confidence
                in confidences.items()
            ]
        }

    detections = (
        output.get("detections")
        or []
    )
    if detections:
        return {
            "detections": detections
        }

    return None


def _xclip_for_normalizer(
    output: dict,
) -> dict | None:
    if (
        not isinstance(output, dict)
        or output.get("status") != "ok"
    ):
        return None

    predictions = []

    for item in (
        output.get(
            "accepted_actions"
        )
        or []
    ):
        label = (
            item.get("action")
            or item.get("label")
        )
        if not label:
            continue

        predictions.append(
            {
                "label": str(label),
                "score": float(
                    item.get(
                        "score",
                        0.0,
                    )
                ),
            }
        )

    if not predictions:
        top = str(
            output.get("top_action")
            or ""
        )
        if (
            top
            and top
            != "none_above_threshold"
        ):
            predictions.append(
                {
                    "label": top,
                    "score": float(
                        output.get(
                            "top_score",
                            0.0,
                        )
                    ),
                }
            )

    if predictions:
        return {
            "predictions": predictions
        }

    return None


def build_raw_event(
    event: dict,
    specialist_outputs: dict,
) -> dict:
    """Build the exact evidence family used by the supplied model-calling main.

    The old event_handler VideoMAE/X-CLIP/YAMNet results are deliberately not
    treated as final-agent evidence here. The final classification is based on
    InternVL plus only the specialists selected by the LightGBM router.
    """
    raw = {}

    internvl = (
        event.get("internvl")
        or {}
    )
    caption = (
        strip_internvl_description_tags(
            internvl.get("text")
        )
    )

    if caption:
        raw["internvl3"] = {
            "outputs": {
                "text": caption
            }
        }

    yoloe = _detector_for_normalizer(
        specialist_outputs.get(
            "yoloe_useful",
            {},
        )
    )
    if yoloe:
        raw["yoloe"] = yoloe

    dino = _detector_for_normalizer(
        specialist_outputs.get(
            "dino_yolo_useful",
            {},
        )
    )
    if dino:
        raw[
            "dino_yolo_fusion"
        ] = dino

    xclip = _xclip_for_normalizer(
        specialist_outputs.get(
            "xclip_useful",
            {},
        )
    )
    if xclip:
        raw["xclip"] = xclip

    return raw


def run_final_pipeline(
    event: dict,
    specialist_outputs: dict,
) -> dict:
    final_started = time.perf_counter()

    normalize_started = time.perf_counter()
    raw_event = build_raw_event(
        event,
        specialist_outputs,
    )
    normalized = normalize_event(
        raw_event,
        include_confidence_in_text=True,
    )
    normalize_seconds = time.perf_counter() - normalize_started

    classifier_started = time.perf_counter()
    if classifier is None:
        classification = {
            "primary_event": "unknown",
            "decision": "review",
            "reason": (
                component_errors.get(
                    "classifier",
                    "classifier unavailable",
                )
            ),
        }
        classifier_evidence_text = normalized.get(
            "evidence_text"
        )
    else:
        classifier_result = classifier.classify_event(
            normalized,
            danger_threshold=DANGER_THRESHOLD,
            normal_suppress_threshold=NORMAL_SUPPRESS_THRESHOLD,
            suppress_danger_ceiling=SUPPRESS_DANGER_CEILING,
        )
        classification = classifier_result[
            "classification"
        ]
        classifier_evidence_text = classifier_result[
            "classifier_evidence_text"
        ]
    distilbert_seconds = time.perf_counter() - classifier_started

    splicer_started = time.perf_counter()
    if splicer is not None:
        splice_result = splicer.splice(normalized)
        final_caption = splice_result["final_caption"]
        splicer_method = splice_result.get(
            "method",
            "rule_based",
        )
    else:
        final_caption = (
            strip_internvl_description_tags(
                (event.get("internvl") or {}).get("text")
            )
            or "No usable event evidence was available."
        )
        splicer_method = "internvl_fallback"
    splicer_seconds = time.perf_counter() - splicer_started

    final_total_seconds = time.perf_counter() - final_started

    return {
        "raw_event": _safe_result(raw_event),
        "normalized_evidence": _safe_result(
            normalized.get("structured_evidence")
        ),
        "classifier_evidence_text": classifier_evidence_text,
        "classification": _safe_result(classification),
        "final_caption": final_caption,
        "splicer_method": splicer_method,
        "timing": {
            "evidence_normalizer_seconds": normalize_seconds,
            "distilbert_seconds": distilbert_seconds,
            "splicer_seconds": splicer_seconds,
            "final_pipeline_total_seconds": final_total_seconds,
            "distilbert_loaded": classifier is not None,
        },
    }


def process_event(
    event: dict,
) -> dict:
    started = time.perf_counter()

    event_id = event.get("event_id")
    camera_id = event.get("camera_id")

    print(
        f"[ai_agent] perceive "
        f"event_id={event_id} "
        f"input_event_type={event.get('event_type')}"
    )
    publish_activity(
        "perceive",
        event_id=event_id,
        camera_id=camera_id,
        input_event_type=event.get("event_type"),
        internvl_mode=(event.get("internvl") or {}).get("mode"),
    )

    if router is None:
        raise RuntimeError(
            component_errors.get(
                "router",
                "LightGBM router unavailable",
            )
        )

    feature_started = time.perf_counter()
    feature = router_feature_from_event(event)
    feature_seconds = time.perf_counter() - feature_started

    router_started = time.perf_counter()
    router_result = router.predict(feature)
    router_seconds = time.perf_counter() - router_started

    selected = router_result["selected_specialists"]

    print(
        f"[ai_agent] router selected={selected} "
        f"feature_prep={feature_seconds:.4f}s "
        f"router={router_seconds:.4f}s"
    )
    publish_activity(
        "router",
        event_id=event_id,
        selected=selected,
        decisions=router_result.get("decisions"),
    )

    specialist_outputs = execute_specialists(
        event,
        router_result,
    )

    final_pipeline = run_final_pipeline(
        event,
        specialist_outputs,
    )

    classification = (
        final_pipeline.get("classification")
        or {}
    )

    operator_output = {
        "primary_event": classification.get(
            "primary_event",
            "unknown",
        ),
        "decision": classification.get(
            "decision",
            "review",
        ),
        "caption": final_pipeline.get(
            "final_caption",
            "",
        ),
    }

    total_agent_seconds = time.perf_counter() - started

    upstream_timing = (
        event.get("timing")
        if isinstance(event.get("timing"), dict)
        else {}
    )
    final_timing = (
        final_pipeline.get("timing")
        if isinstance(final_pipeline.get("timing"), dict)
        else {}
    )

    specialist_timing = {}
    for target, output in specialist_outputs.items():
        if not isinstance(output, dict):
            continue
        specialist_timing[target] = {
            "status": output.get("status"),
            "wall_seconds": float(
                output.get("total_call_seconds") or 0.0
            ),
            "npu_seconds": float(
                output.get("latency_ms") or 0.0
            ) / 1000.0,
        }

    timing = {
        **upstream_timing,
        "router_feature_prep_seconds": feature_seconds,
        "router_seconds": router_seconds,
        "specialists": specialist_timing,
        **final_timing,
        "agent_total_seconds": total_agent_seconds,
    }

    result = {
        "ts": time.time(),
        "event_ts": event.get("ts"),
        "event_id": event_id,
        "camera_id": camera_id,
        "recorded_at": event.get("recorded_at"),
        "duration_seconds": event.get("duration_seconds"),
        "filename": event.get("filename"),
        "kind": event.get("kind"),
        "event_type": operator_output["primary_event"],
        "input_event_type": event.get("event_type"),
        "route": "/agentic/router",
        "internvl": _safe_result(event.get("internvl")),
        "router": _safe_result(router_result),
        "specialists": _safe_result(specialist_outputs),
        "final_pipeline": _safe_result(final_pipeline),
        "operator_output": _safe_result(operator_output),
        "timing": _safe_result(timing),
        "npu_result": {
            "mode": "agentic_router",
            "router": _safe_result(router_result),
            "specialists": _safe_result(specialist_outputs),
            "final_pipeline": _safe_result(final_pipeline),
            "operator_output": _safe_result(operator_output),
            "timing": _safe_result(timing),
        },
        "error": None,
        "total_agent_seconds": total_agent_seconds,
    }

    yolo_t = specialist_timing.get("yoloe_useful", {})
    xclip_t = specialist_timing.get("xclip_useful", {})
    dino_t = specialist_timing.get("dino_yolo_useful", {})

    print(
        f"[ai_agent] final="
        f"{operator_output['primary_event']} "
        f"decision={operator_output['decision']} "
        f"caption={operator_output['caption'][:140]}"
    )
    print(
        f"[timing] models event_id={event_id} "
        f"InternVL={float(upstream_timing.get('internvl_wall_seconds') or 0.0):.3f}s "
        f"snapshot+Voyage={float(upstream_timing.get('snapshot_voyage_store_seconds') or 0.0):.3f}s "
        f"router={router_seconds:.4f}s "
        f"YOLOE={float(yolo_t.get('wall_seconds') or 0.0):.3f}s[{yolo_t.get('status','n/a')}] "
        f"XCLIP={float(xclip_t.get('wall_seconds') or 0.0):.3f}s[{xclip_t.get('status','n/a')}] "
        f"YOLO-DINO={float(dino_t.get('wall_seconds') or 0.0):.3f}s[{dino_t.get('status','n/a')}] "
        f"DistilBERT={float(final_timing.get('distilbert_seconds') or 0.0):.3f}s "
        f"Splicer={float(final_timing.get('splicer_seconds') or 0.0):.3f}s "
        f"AGENT_TOTAL={total_agent_seconds:.3f}s"
    )

    publish_activity(
        "final",
        event_id=event_id,
        operator_output=operator_output,
        total_agent_seconds=total_agent_seconds,
    )

    return result


def initialise_components():
    global router, classifier, splicer

    component_errors.clear()

    try:
        router = (
            LightGBMSpecialistRouter(
                ROUTER_DIR
            )
        )
    except Exception as exc:
        router = None
        component_errors[
            "router"
        ] = str(exc)
        print(
            f"[ai_agent] router load "
            f"failed: {exc}"
        )

    try:
        classifier = (
            FinalEventClassifier(
                model_name=(
                    CLASSIFIER_MODEL
                ),
                device=(
                    CLASSIFIER_DEVICE
                ),
                include_confidence=(
                    CLASSIFIER_INCLUDE_CONFIDENCE
                ),
            )
        )
    except Exception as exc:
        classifier = None
        component_errors[
            "classifier"
        ] = str(exc)
        print(
            f"[ai_agent] final "
            f"DistilBERT unavailable: "
            f"{exc}"
        )

    try:
        splicer = (
            RuleBasedEvidenceSplicer()
        )
    except Exception as exc:
        splicer = None
        component_errors[
            "splicer"
        ] = str(exc)
        print(
            f"[ai_agent] splicer "
            f"unavailable: {exc}"
        )

    if router is None:
        status = "degraded"
    elif classifier is None:
        status = "degraded"
    else:
        status = "running"

    set_status(
        status,
        router_loaded=(
            router is not None
        ),
        classifier_loaded=(
            classifier is not None
        ),
        splicer_loaded=(
            splicer is not None
        ),
        errors=component_errors,
    )


def notify_camera_complete(
    result: dict,
    *,
    report_published: bool,
    publish_error: str | None = None,
):
    """Release the camera only after the complete model-calling cycle.

    Retry the callback so a brief camera-container restart/network hiccup does
    not strand a strict cycle forever.
    """
    event_id = str(result.get("event_id") or "").strip()
    if not event_id:
        return

    payload = {
        "event_id": event_id,
        "camera_id": result.get("camera_id"),
        "status": "done" if not result.get("error") else "agent_error",
        "report_published": bool(report_published),
        "publish_error": publish_error,
        "agent_error": result.get("error"),
        "completed_at": time.time(),
        "total_agent_seconds": result.get("total_agent_seconds"),
        "operator_output": result.get("operator_output"),
        "timing": result.get("timing"),
    }

    last_error = None
    for attempt in range(1, CAMERA_COMPLETION_RETRIES + 1):
        try:
            request = urllib.request.Request(
                CAMERA_COMPLETION_URL,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(
                request,
                timeout=CAMERA_COMPLETION_TIMEOUT,
            ) as response:
                response.read()
            print(
                f"[ai_agent] camera completion callback "
                f"event_id={event_id} published={report_published} "
                f"attempt={attempt}"
            )
            return
        except Exception as exc:
            last_error = exc
            print(
                f"[ai_agent] camera completion callback failed "
                f"event_id={event_id} attempt={attempt}/"
                f"{CAMERA_COMPLETION_RETRIES}: {exc}"
            )
            if attempt < CAMERA_COMPLETION_RETRIES:
                _shutdown_event.wait(
                    max(0.2, CAMERA_COMPLETION_RETRY_DELAY_SEC)
                )

    print(
        f"[ai_agent] ERROR unable to release camera "
        f"event_id={event_id}: {last_error}"
    )


def _is_stale_event(event: dict) -> tuple[bool, float]:
    """Skip historical backlog instead of spending NPU time minutes behind."""
    if MAX_EVENT_AGE_SEC <= 0:
        return False, 0.0

    try:
        event_ts = float(event.get("ts"))
    except (TypeError, ValueError):
        return False, 0.0

    age = max(0.0, time.time() - event_ts)
    return age > MAX_EVENT_AGE_SEC, age


def publish_result(
    producer: KafkaProducer,
    result: dict,
):
    payload = json.dumps(
        result
    ).encode("utf-8")

    future = producer.send(
        RESULTS_TOPIC,
        value=payload,
        key=(
            str(
                result.get(
                    "event_id"
                )
            ).encode("utf-8")
            if result.get("event_id")
            else None
        ),
    )
    future.get(timeout=15)


def consumer_loop():
    """Consume events.detected and publish one final agent.results per event."""
    backoff = 5

    while not _shutdown_event.is_set():
        consumer = None
        producer = None

        try:
            consumer = KafkaConsumer(
                EVENTS_TOPIC,
                bootstrap_servers=(
                    KAFKA_BOOTSTRAP_SERVERS
                ),
                group_id=(
                    "ai-agent-lightgbm-router"
                ),
                auto_offset_reset="earliest",
                enable_auto_commit=True,
                consumer_timeout_ms=1000,
                fetch_max_bytes=(
                    50 * 1024 * 1024
                ),
                max_partition_fetch_bytes=(
                    20 * 1024 * 1024
                ),
            )

            producer = KafkaProducer(
                bootstrap_servers=(
                    KAFKA_BOOTSTRAP_SERVERS
                ),
                max_request_size=(
                    20 * 1024 * 1024
                ),
            )

            print(
                f"[ai_agent] consuming "
                f"'{EVENTS_TOPIC}' and "
                f"publishing "
                f"'{RESULTS_TOPIC}' "
                f"via "
                f"{KAFKA_BOOTSTRAP_SERVERS}"
            )
            backoff = 5

            while not (
                _shutdown_event.is_set()
            ):
                got_message = False

                for message in consumer:
                    got_message = True
                    event = None

                    try:
                        event = json.loads(
                            message.value
                            .decode("utf-8")
                        )

                        stale, age_seconds = _is_stale_event(event)
                        if stale:
                            print(
                                f"[ai_agent] dropping stale queued event "
                                f"event_id={event.get('event_id')} "
                                f"age={age_seconds:.1f}s "
                                f"(MAX_EVENT_AGE_SEC={MAX_EVENT_AGE_SEC:.0f})"
                            )
                            # If the camera happens to still be waiting on this
                            # stale ID, release it rather than forcing the full
                            # completion timeout.
                            notify_camera_complete(
                                {
                                    "event_id": event.get("event_id"),
                                    "camera_id": event.get("camera_id"),
                                    "error": "stale_event_dropped",
                                },
                                report_published=False,
                                publish_error="stale_event_dropped",
                            )
                            continue

                        result = (
                            process_event(
                                event
                            )
                        )
                    except Exception as exc:
                        print(
                            f"[ai_agent] event "
                            f"processing error: "
                            f"{exc}"
                        )

                        publish_activity(
                            "error",
                            event_id=(
                                event.get(
                                    "event_id"
                                )
                                if isinstance(
                                    event,
                                    dict,
                                )
                                else None
                            ),
                            error=str(exc),
                        )

                        result = {
                            "ts": time.time(),
                            "event_id": (
                                event.get(
                                    "event_id"
                                )
                                if isinstance(
                                    event,
                                    dict,
                                )
                                else None
                            ),
                            "camera_id": (
                                event.get(
                                    "camera_id"
                                )
                                if isinstance(
                                    event,
                                    dict,
                                )
                                else None
                            ),
                            "route": (
                                "/agentic/router"
                            ),
                            "npu_result": {
                                "mode": (
                                    "agentic_router"
                                ),
                                "status": "error",
                                "message": (
                                    str(exc)
                                ),
                            },
                            "error": str(exc),
                        }

                    report_published = False
                    publish_error = None
                    try:
                        result_publish_started = time.perf_counter()
                        publish_result(
                            producer,
                            result,
                        )
                        result_publish_seconds = (
                            time.perf_counter() - result_publish_started
                        )
                        report_published = True
                        if isinstance(result.get("timing"), dict):
                            result["timing"][
                                "agent_results_kafka_publish_seconds"
                            ] = result_publish_seconds
                        print(
                            f"[ai_agent] report "
                            f"published "
                            f"event_id="
                            f"{result.get('event_id')} "
                            f"to "
                            f"'{RESULTS_TOPIC}' "
                            f"in {result_publish_seconds:.3f}s"
                        )
                        publish_activity(
                            "report",
                            event_id=(
                                result.get(
                                    "event_id"
                                )
                            ),
                            topic=(
                                RESULTS_TOPIC
                            ),
                        )
                    except Exception as exc:
                        publish_error = str(exc)
                        print(
                            f"[ai_agent] result "
                            f"publish failed: "
                            f"{exc}"
                        )
                    finally:
                        # Completion is the end of the whole model-calling
                        # cycle, not merely the end of InternVL. This releases
                        # the camera to capture the next event only now.
                        notify_camera_complete(
                            result,
                            report_published=report_published,
                            publish_error=publish_error,
                        )

                    if (
                        _shutdown_event
                        .is_set()
                    ):
                        break

                if not got_message:
                    continue

        except (
            KafkaError,
            Exception,
        ) as exc:
            print(
                f"[ai_agent] Kafka error "
                f"({exc}); retrying in "
                f"{backoff}s"
            )
            _shutdown_event.wait(
                backoff
            )
            backoff = min(
                backoff * 2,
                60,
            )
        finally:
            if consumer is not None:
                try:
                    consumer.close()
                except Exception:
                    pass

            if producer is not None:
                try:
                    producer.close()
                except Exception:
                    pass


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
        # Local debugging endpoint: feed one complete events.detected JSON
        # through the same model-calling path without Kafka.
        if self.path != "/process":
            self.send_response(404)
            self.end_headers()
            return

        length = int(
            self.headers.get(
                "Content-Length",
                "0",
            )
        )

        try:
            event = json.loads(
                self.rfile.read(length)
            )
            result = process_event(
                event
            )
            status = 200
        except Exception as exc:
            result = {
                "status": "error",
                "message": str(exc),
            }
            status = 400

        body = json.dumps(
            result
        ).encode("utf-8")

        self.send_response(status)
        self.send_header(
            "Content-Type",
            "application/json",
        )
        self.send_header(
            "Content-Length",
            str(len(body)),
        )
        self.end_headers()
        self.wfile.write(body)

    def _serve_health(self):
        with _state_lock:
            body = json.dumps(
                _state
            ).encode("utf-8")

        self.send_response(200)
        self.send_header(
            "Content-Type",
            "application/json",
        )
        self.send_header(
            "Content-Length",
            str(len(body)),
        )
        self.end_headers()
        self.wfile.write(body)

    def _serve_activity_stream(self):
        self.send_response(200)
        self.send_header(
            "Content-Type",
            "text/event-stream",
        )
        self.send_header(
            "Cache-Control",
            "no-cache",
        )
        self.send_header(
            "Connection",
            "keep-alive",
        )
        self.end_headers()

        subscriber = queue.Queue(
            maxsize=100
        )

        with (
            _activity_subscribers_lock
        ):
            _activity_subscribers.add(
                subscriber
            )

        try:
            while True:
                event = subscriber.get()
                self.wfile.write(
                    (
                        f"data: "
                        f"{json.dumps(event)}"
                        f"\n\n"
                    ).encode("utf-8")
                )
                self.wfile.flush()
        except (
            BrokenPipeError,
            ConnectionResetError,
        ):
            pass
        finally:
            with (
                _activity_subscribers_lock
            ):
                _activity_subscribers.discard(
                    subscriber
                )

    def log_message(self, *args):
        pass


def main():
    print(
        "[ai_agent] initialising "
        "model-calling agent..."
    )

    initialise_components()

    worker = threading.Thread(
        target=consumer_loop,
        name="ai-agent-kafka",
        daemon=True,
    )
    worker.start()

    server = ThreadingHTTPServer(
        ("0.0.0.0", SERVICE_PORT),
        Handler,
    )
    server.daemon_threads = True

    def handle_signal(
        signum,
        frame,
    ):
        _shutdown_event.set()
        threading.Thread(
            target=server.shutdown,
            daemon=True,
        ).start()

    signal.signal(
        signal.SIGTERM,
        handle_signal,
    )
    signal.signal(
        signal.SIGINT,
        handle_signal,
    )

    print(
        f"[ai_agent] listening on "
        f":{SERVICE_PORT} "
        "(GET /health, "
        "GET /activity/stream, "
        "POST /process)"
    )

    try:
        server.serve_forever()
    finally:
        print(
            "[ai_agent] shutting down..."
        )
        _shutdown_event.set()
        worker.join(timeout=5)
        server.server_close()
        set_status("stopped")
        print(
            "[ai_agent] shutdown complete"
        )


if __name__ == "__main__":
    main()
