import base64
import json
import os
import threading
import time
from abc import ABC, abstractmethod
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# This process runs directly on the host (no container, no /app WORKDIR) --
# every path default below is resolved against this file's own directory so
# it works regardless of the caller's cwd.
BASE_DIR = Path(__file__).resolve().parent

# Must be set before transformers/huggingface_hub are imported anywhere below
# (xclip_engine.py, videomae_engine.py) -- huggingface_hub reads these into
# module-level constants at import time, so setting them later has no effect.
# Forces XCLIPModel/VideoMAEImageProcessor.from_pretrained() to resolve
# purely from the local models/ folder's cached snapshots, never the network.
os.environ.setdefault("HF_HUB_CACHE", str(BASE_DIR / "models"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

# torch, tensorflow, and onnxruntime are all loaded in this one process, and
# each defaults to spinning up a worker thread per CPU core for its own math
# kernels. Left uncapped that's 3x oversubscription on every core -- three
# frameworks all fighting for all cores at once -- which is what pegs the
# host at 300%+ CPU even under light load. Must be set before torch is
# imported anywhere below (xclip_engine.py, fusion_engine.py) since it reads
# these at import time.
NPU_HANDLER_THREADS = int(os.environ.get("NPU_HANDLER_THREADS", "4"))
for _env_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_var, str(NPU_HANDLER_THREADS))

import cv2
import numpy as np
import onnxruntime as ort

cv2.setNumThreads(NPU_HANDLER_THREADS)


def ort_session_options() -> ort.SessionOptions:
    """Shared thread cap for every onnxruntime session this process opens --
    see the NPU_HANDLER_THREADS comment above."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = NPU_HANDLER_THREADS
    options.inter_op_num_threads = NPU_HANDLER_THREADS
    return options

from PIL import Image
from tokenizers import Tokenizer
from transformers import AutoFeatureExtractor, AutoTokenizer

import mera
from mera_models.hf.auto import load_auto_model, load_auto_pipeline
from mera_models.utils import flags_to_dict, get_target, get_device_target, set_seeds

from yoloe import YOLOEEngine
from xclip_engine import XClipEngine
from videomae_engine import VideoMAECpuEngine
from fusion_engine import FusionEngine
from aggregator import AggregatorEngine
from config_loader import CONFIG

from collections import deque
import tensorflow as tf

tf.config.threading.set_intra_op_parallelism_threads(NPU_HANDLER_THREADS)
tf.config.threading.set_inter_op_parallelism_threads(NPU_HANDLER_THREADS)

from live_audio import AudioSettings, LiveAudioInput
from yamnet_utils import (
    Detection,
    find_detections,
    load_audio_lookup,
    load_class_names,
    load_yaml,
    validate_aggregation_methods,
    validate_lookup_classes,
)
from whisper_utils import audio_level, load_whisper_settings, parse_device_ids
from distilbert_utils import DistilBertTextClassifier

def _resolve(path):
    """Resolve a config.cfg path (relative to BASE_DIR) or return None unchanged."""
    if not path:
        return path
    p = Path(path)
    return str(p if p.is_absolute() else BASE_DIR / p)


SERVICE_PORT = int(os.environ.get("SERVICE_PORT", "8084"))
MODEL_PATH = os.environ.get("MODEL_PATH", str(BASE_DIR / "models" / "model.onnx"))
DINO_MODEL_PATH = os.environ.get("DINO_MODEL_PATH", str(BASE_DIR / "models" / "deploy_dino3-vitb"))
DINO_TARGET = os.environ.get("DINO_TARGET", "ip")
DINO_DEVICE = os.environ.get("DINO_DEVICE", "sakura2")

VISION_MODEL_PATH = os.environ.get("VISION_MODEL_PATH", str(BASE_DIR / "models" / "internvl" / "vision_model.onnx"))
EMBED_MODEL_PATH = os.environ.get("EMBED_MODEL_PATH", str(BASE_DIR / "models" / "internvl" / "deploy_internvl3_5-4B_embed"))
MLP_MODEL_PATH = os.environ.get("MLP_MODEL_PATH", str(BASE_DIR / "models" / "internvl" / "deploy_internvl3_5-4B_mlp"))
LANGUAGE_MODEL_PATH = os.environ.get("LANGUAGE_MODEL_PATH", str(BASE_DIR / "models" / "internvl" / "deploy_internvl3_5-4B_finetuned_language_sl16_kv1024"))
INTERNVL_TARGET = os.environ.get("INTERNVL_TARGET", "ip")
INTERNVL_DEVICE = os.environ.get("INTERNVL_DEVICE", "sakura2")

# VideoMAE runs CPU-only (ONNX Runtime) -- the NPU deployment was removed:
# its patch embedding is a rank-5 Conv3d tensor and MERA's Sakura II compiler
# can only handle 4D, so it can't be deployed there at all (hard frontend
# crash, not just an accuracy bug). See videomae_engine.py's docstring.
_videomae_cfg = CONFIG["videomae"]
VIDEOMAE_MODEL_PATH = os.environ.get("VIDEOMAE_MODEL_PATH", _resolve(_videomae_cfg.get("model_path")))
VIDEOMAE_CLASSES_PATH = os.environ.get("VIDEOMAE_CLASSES_PATH", _resolve(_videomae_cfg.get("classes_path")))
# Below this confidence, the top predicted action is reported as "normal"
# instead -- see VideoMAECpuEngine.infer_clip.
VIDEOMAE_ALERT_THRESHOLD = float(os.environ.get("VIDEOMAE_ALERT_THRESHOLD", _videomae_cfg.get("alert_threshold", 0.3)))

_yoloe_cfg = CONFIG["yoloe"]
YOLOE_MODEL_PATH = os.environ.get("YOLOE_MODEL_PATH", _resolve(_yoloe_cfg.get("model_path")))
# Runtime model_path swaps (POST /infer/yoloe {"model_path": ...}) are
# resolved against this directory and rejected if they'd escape it -- the
# request body is otherwise-untrusted input and this process can read any
# file it's handed, so keep it scoped to the models dir.
YOLOE_MODELS_DIR = Path(os.environ.get("YOLOE_MODELS_DIR", str(BASE_DIR / "models"))).resolve()
# Separate directory for POST /models/yoloe uploads, kept apart from the
# baked-in checkpoints in YOLOE_MODELS_DIR, merged into the resolver's
# search path alongside it.
YOLOE_UPLOAD_DIR = Path(os.environ.get("YOLOE_UPLOAD_DIR", str(BASE_DIR / "models_uploaded"))).resolve()
YOLOE_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
MAX_YOLOE_UPLOAD_BYTES = int(os.environ.get("MAX_YOLOE_UPLOAD_BYTES", 500 * 1024 * 1024))
# checkpoints can also arrive over Kafka instead of POST /models/yoloe --
# see yoloe_model_consumer() below.
KAFKA_BOOTSTRAP_SERVERS = os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "dashboard.local:9092")
YOLOE_MODEL_TOPIC = os.environ.get("YOLOE_MODEL_TOPIC", "models.yoloe")
YOLOE_CONF = float(os.environ.get("YOLOE_CONF", _yoloe_cfg.get("conf")))
# comma-separated; falls back to yoloe.DEFAULT_CLASSES if unset in both env and config
YOLOE_CLASSES = os.environ.get("YOLOE_CLASSES", _yoloe_cfg.get("classes", fallback=""))

_xclip_cfg = CONFIG["xclip"]
XCLIP_MODEL_ID = os.environ.get("XCLIP_MODEL_ID", _xclip_cfg.get("model_id"))
XCLIP_DEVICE = os.environ.get("XCLIP_DEVICE", _xclip_cfg.get("device"))
# label -> prompt; falls back to xclip_engine.DEFAULT_PROMPTS if the section is absent/empty
XCLIP_PROMPTS = dict(CONFIG["xclip.prompts"]) if CONFIG.has_section("xclip.prompts") and CONFIG["xclip.prompts"] else None

_fusion_cfg = CONFIG["fusion"]
FUSION_DINO_DIR = os.environ.get("FUSION_DINO_DIR", _resolve(_fusion_cfg.get("dino_dir")))
FUSION_INJECTOR_DIR = os.environ.get("FUSION_INJECTOR_DIR", _resolve(_fusion_cfg.get("injector_dir")))
FUSION_STEM_DIR = os.environ.get("FUSION_STEM_DIR", _resolve(_fusion_cfg.get("stem_dir")))
FUSION_NECK_DIR = os.environ.get("FUSION_NECK_DIR", _resolve(_fusion_cfg.get("neck_dir")))
FUSION_YOLO_CHECKPOINT = os.environ.get("FUSION_YOLO_CHECKPOINT", _resolve(_fusion_cfg.get("yolo_checkpoint")))
FUSION_YOLO_WEIGHTS = os.environ.get("FUSION_YOLO_WEIGHTS", _resolve(_fusion_cfg.get("yolo_weights")))
FUSION_TARGET = os.environ.get("FUSION_TARGET", _fusion_cfg.get("target"))
FUSION_DEVICE = os.environ.get("FUSION_DEVICE", _fusion_cfg.get("device"))
FUSION_CONF = float(os.environ.get("FUSION_CONF", _fusion_cfg.get("conf")))
FUSION_IOU = float(os.environ.get("FUSION_IOU", _fusion_cfg.get("iou")))
FUSION_CLASSES = os.environ.get("FUSION_CLASSES", _fusion_cfg.get("classes", fallback=""))
FUSION_DINO_HIDDEN_SIZE = int(os.environ.get("FUSION_DINO_HIDDEN_SIZE", _fusion_cfg.get("dino_hidden_size", fallback="384")))
# DINOv3 teacher input size and patch grid -- 640/40 for stage1_s_vits_td640,
# 224/14 for the earlier l_vitb / v8 builds. Keep the two consistent
# (grid == teacher_imgsz // 16).
FUSION_TEACHER_IMGSZ = int(os.environ.get("FUSION_TEACHER_IMGSZ", _fusion_cfg.get("teacher_imgsz", fallback="640")))
FUSION_DINO_GRID = int(os.environ.get("FUSION_DINO_GRID", _fusion_cfg.get("dino_grid", fallback="40")))
# The fusion engine is constructed eagerly with every other engine below, and
# past deployments (stage1_l_vitb_personfix) have hung indefinitely mid-load
# (DINOv3 CPU-fallback / yolo_stem stall) -- which blocks the whole process
# from ever reaching main()/serve_forever(), taking every other route down
# with it. The stage1_s_vits_td640_personfix deployment now wired in has not
# been run on hardware yet either, so this stays off by default; flip
# FUSION_ENABLED=1 (env or [fusion] enabled) to try it.
FUSION_ENABLED = os.environ.get(
    "FUSION_ENABLED", _fusion_cfg.get("enabled", fallback="false")
).strip().lower() in {"1", "true", "yes", "on"}

YAMNET_MODEL_PATH = os.environ.get("YAMNET_MODEL_PATH", str(BASE_DIR / "models" / "yamnet"))
YAMNET_CLASS_MAP_PATH = os.environ.get("YAMNET_CLASS_MAP_PATH", str(BASE_DIR / "models" / "yamnet_class_map.csv"))
YAMNET_LOOKUP_PATH = os.environ.get("YAMNET_LOOKUP_PATH", str(BASE_DIR / "config" / "audio_lookup.yaml"))
YAMNET_CONFIG_PATH = os.environ.get("YAMNET_CONFIG_PATH", str(BASE_DIR / "config" / "live_config.yaml"))

WHISPER_MODEL_PATH = os.environ.get("WHISPER_MODEL_PATH", str(BASE_DIR / "models" / "deploy_whisper_base_en"))
WHISPER_TARGET = os.environ.get("WHISPER_TARGET", "ip")
WHISPER_DEVICE = os.environ.get("WHISPER_DEVICE", "sakura2")
WHISPER_DEVICE_IDS = os.environ.get("WHISPER_DEVICE_IDS")
WHISPER_FLAGS = os.environ.get("WHISPER_FLAGS", "multi=False")
WHISPER_CONFIG_PATH = os.environ.get("WHISPER_CONFIG_PATH", str(BASE_DIR / "config" / "live_config.yaml"))
WHISPER_WARMUP = os.environ.get("WHISPER_WARMUP", "true").lower() != "false"
WHISPER_WARMUP_DURATION_S = float(os.environ.get("WHISPER_WARMUP_DURATION_S", "1.0"))
# Bounds on the one-shot clip transcription (transcribe_clip_audio). Without a
# max_new_tokens cap whisper-base can fall into a repetition loop on non-speech
# audio and generate the full ~448 tokens of "you you you..." -- slow enough on
# the NPU to blow event_handler's per-call timeout. no_repeat_ngram_size kills
# the loop outright; the waveform clamp caps worst-case decode length for a clip
# whose muxed audio window came out longer than expected.
WHISPER_MAX_NEW_TOKENS = int(os.environ.get("WHISPER_MAX_NEW_TOKENS", "128"))
WHISPER_NO_REPEAT_NGRAM_SIZE = int(os.environ.get("WHISPER_NO_REPEAT_NGRAM_SIZE", "3"))
WHISPER_MAX_CLIP_S = float(os.environ.get("WHISPER_MAX_CLIP_S", "12.0"))

DISTILBERT_MODEL_PATH = os.environ.get("DISTILBERT_MODEL_PATH", str(BASE_DIR / "models" / "distilbert-finetuned"))
DISTILBERT_MAX_LENGTH = int(os.environ.get("DISTILBERT_MAX_LENGTH", "128"))
DISTILBERT_ALERT_THRESHOLD = float(os.environ.get("DISTILBERT_ALERT_THRESHOLD", "0.80"))
DISTILBERT_DEVICE = os.environ.get("DISTILBERT_DEVICE")

_aggregator_cfg = CONFIG["aggregator"] if CONFIG.has_section("aggregator") else {}
AGGREGATOR_MODEL_PATH = os.environ.get(
    "AGGREGATOR_MODEL_PATH",
    _resolve(_aggregator_cfg.get("model_path", "models/aggregator")),
)
AGGREGATOR_TARGET = os.environ.get("AGGREGATOR_TARGET", _aggregator_cfg.get("target", "ip"))
AGGREGATOR_DEVICE = os.environ.get("AGGREGATOR_DEVICE", _aggregator_cfg.get("device", "sakura2"))
AGGREGATOR_DEVICE_IDS = os.environ.get("AGGREGATOR_DEVICE_IDS", _aggregator_cfg.get("device_ids"))
AGGREGATOR_FLAGS = os.environ.get(
    "AGGREGATOR_FLAGS",
    _aggregator_cfg.get("model_flags", "max_new_tokens=350,temperature=0.2,do_sample=0,template=1"),
)

_state_lock = threading.Lock()
_state = {"status": "starting", "last_update": None, "detail": {}}


def set_status(status: str, **detail):
    with _state_lock:
        _state["status"] = status
        _state["last_update"] = time.time()
        _state["detail"] = detail


class InferenceBackend(ABC):
    """Common interface every /infer* route dispatches through."""

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        ...

    @abstractmethod
    def infer(self, image_bgr: np.ndarray) -> dict:
        ...

    def infer_clip(self, frames_bgr: list, **kwargs) -> dict:
        """Handle a multi-frame clip (POST body has "frames_b64" instead of
        "image_b64"). Default strategy: single-frame models just run on the
        most recent frame. Engines that need the whole clip (e.g. VideoMAE)
        or a different per-frame strategy (e.g. Dino) override this.
        """
        if not frames_bgr:
            raise ValueError("empty clip")
        return self.infer(frames_bgr[-1], **kwargs)

class LiveAudioBackend(ABC):
    """Common interface for continuously running audio engines."""

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        ...

    @property
    @abstractmethod
    def is_running(self) -> bool:
        ...

    @abstractmethod
    def start(self) -> None:
        ...

    @abstractmethod
    def stop(self) -> None:
        ...

    @abstractmethod
    def get_latest_result(self) -> dict:
        ...


class FailedEngine(InferenceBackend):
    """Stand-in for a route whose engine raised during construction (bad
    model file, missing hardware/driver, etc). Without this, one broken
    engine takes the whole process down at import time -- before the HTTP
    server even starts -- and every other (working) route goes with it.
    """

    def __init__(self, error: Exception):
        self.error = error

    @property
    def is_loaded(self) -> bool:
        return False

    def infer(self, image_bgr: np.ndarray) -> dict:
        return {"mode": "placeholder", "outputs": {"error": str(self.error)}}

    def infer_clip(self, frames_bgr: list, **kwargs) -> dict:
        return {"mode": "placeholder", "outputs": {"error": str(self.error)}}


def _build_engine(route: str, factory) -> InferenceBackend:
    try:
        return factory()
    except Exception as exc:
        print(f"[npu_handler] {route} engine failed to load ({exc!r}), running in placeholder mode")
        return FailedEngine(exc)


class DinoEngine(InferenceBackend):
    """DINO-style patch-similarity model, served either via a compiled MERA
    deployment (model_path is a directory) or a plain ONNX Runtime session
    (model_path is a file). Falls back to a placeholder if nothing is mounted.

    Two inference modes, chosen by which argument infer()/infer_clip() gets:
      - point mode (default): pass `point=(x, y)`; every patch in the frame
        is compared against the patch under that point.
      - query-image mode: pass `query_image_bgr`, a separate reference image
        whose mean-pooled, normalized patch embedding is compared against
        every patch in the target frame -- i.e. "find this object anywhere
        in the frame" instead of "what does this pixel match".
    """

    DEFAULT_INPUT_SIZE = (686, 518)  # (width, height)
    NUM_PREFIX_TOKENS = 5  # CLS + 4 register tokens
    DEFAULT_QUERY_THRESHOLD = 0.75

    def __init__(self, model_path: str, target_str: str = "ip", device_str: str = "sakura2"):
        self.target_str = target_str
        self.device_str = device_str
        self.predictor = None

        resolved = Path(model_path)
        if resolved.exists():
            self.predictor = self._load_model(resolved, target_str, device_str)
            print(f"[npu_handler] loaded dino model from {resolved.resolve()}")
        else:
            print(f"[npu_handler] no dino model at {resolved}, running in placeholder mode")

    @property
    def is_loaded(self) -> bool:
        return self.predictor is not None

    def _load_model(self, model_path: Path,target_str: str = "ip", device_str: str = "sakura2"):
        model_path = model_path.resolve()
        if model_path.is_dir():
            print(f"[npu_handler] running dino inference on MERA {target_str}...")
            deployment = mera.load_mera_deployment(model_path, target=get_target(target_str))
            return deployment.get_runner(device_target=get_device_target(device_str))

        print("[npu_handler] running dino inference on ONNX runtime...")
        return ort.InferenceSession(str(model_path), sess_options=ort_session_options())

    @staticmethod
    def _preprocess_image(image_bgr: np.ndarray, size) -> np.ndarray:
        img = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        img = img / 255.0
        img = cv2.resize(img, size, interpolation=cv2.INTER_CUBIC)
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])

        img = (img - mean) / std
        img = img.transpose(2, 0, 1)[None]

        return img.astype(np.float32)

    def _run_model(self, image_bgr: np.ndarray, size) -> np.ndarray:
        pixel_values = self._preprocess_image(image_bgr, size)
        if isinstance(self.predictor, ort.InferenceSession):
            return self.predictor.run(None, {"pixel_values": pixel_values})[0]
        return self.predictor.set_input(pixel_values).run().get_outputs()[0]

    @classmethod
    def _get_patch_tokens(cls, outputs: np.ndarray) -> np.ndarray:
        tokens = outputs[0, cls.NUM_PREFIX_TOKENS:, :]
        norms = np.linalg.norm(tokens, axis=1, keepdims=True) + 1e-8
        return tokens / norms

    def _build_query_embedding(self, query_image_bgr: np.ndarray, size) -> np.ndarray:
        outputs = self._run_model(query_image_bgr, size)
        patch_tokens = self._get_patch_tokens(outputs)
        mean_vec = patch_tokens.mean(axis=0)
        return mean_vec / (np.linalg.norm(mean_vec) + 1e-8)

    @classmethod  # overlay the similarity map on the original image and draw the query point
    def _postprocess_query_point(cls, outputs: np.ndarray, image_bgr: np.ndarray, point) -> np.ndarray:
        patch_tokens = cls._get_patch_tokens(outputs)
        num_patches = int(patch_tokens.shape[0] ** 0.5)

        orig_h, orig_w = image_bgr.shape[:2]
        px, py = point

        # Map point from original image coords to patch grid
        patch_x = int(np.clip(px * num_patches / orig_w, 0, num_patches - 1))
        patch_y = int(np.clip(py * num_patches / orig_h, 0, num_patches - 1))
        patch_idx = patch_y * num_patches + patch_x

        # Cosine similarity between the query patch and all patch tokens
        # (patch_tokens is already L2-normalized by _get_patch_tokens)
        query = patch_tokens[patch_idx]
        similarity = patch_tokens @ query  # (num_patches^2,)

        # Reshape, normalize, resize back to original image size
        sim_map = similarity.reshape(num_patches, num_patches)
        sim_map = (sim_map - sim_map.min()) / (sim_map.max() - sim_map.min() + 1e-8)
        sim_map_resized = cv2.resize(sim_map, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

        # Colormap + blend with original image
        sim_colored = cv2.applyColorMap((sim_map_resized * 255).astype(np.uint8), cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(image_bgr, 0.5, sim_colored, 0.5, 0)

        # Draw query point
        cv2.circle(overlay, (px, py), 8, (0, 255, 0), -1)
        cv2.circle(overlay, (px, py), 10, (255, 255, 255), 2)

        return overlay

    @classmethod
    def _postprocess_query_image(
        cls, outputs: np.ndarray, image_bgr: np.ndarray, query_vec: np.ndarray, threshold: float
    ):
        """Returns (overlay, bbox, max_similarity). bbox is None if nothing
        in the frame clears `threshold`.
        """
        patch_tokens = cls._get_patch_tokens(outputs)
        num_patches = int(patch_tokens.shape[0] ** 0.5)
        orig_h, orig_w = image_bgr.shape[:2]

        similarity = patch_tokens @ query_vec  # patch_tokens is already L2-normalized
        sim_map = similarity.reshape(num_patches, num_patches)
        sim_norm = (sim_map - sim_map.min()) / (sim_map.max() - sim_map.min() + 1e-8)
        sim_resized = cv2.resize(sim_norm, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

        sim_colored = cv2.applyColorMap((sim_resized * 255).astype(np.uint8), cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(image_bgr, 0.55, sim_colored, 0.45, 0)

        bbox = None
        mask = (sim_resized >= threshold).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            if cv2.contourArea(largest) > 100:
                bbox = cv2.boundingRect(largest)
                x, y, w, h = bbox
                cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 255, 0), 2)

        return overlay, bbox, float(sim_map.max())

    def infer(
        self,
        image_bgr: np.ndarray,
        point=None,
        model_flags=None,
        query_image_bgr: np.ndarray = None,
    ) -> dict:
        if self.predictor is None:
            mean_bgr = image_bgr.mean(axis=(0, 1)).tolist()
            h, w = image_bgr.shape[:2]
            return {
                "mode": "placeholder",
                "outputs": {"mean_bgr": mean_bgr, "width": w, "height": h},
            }

        flags = flags_to_dict(model_flags) if model_flags else {}
        width = int(flags.get("input_width", self.DEFAULT_INPUT_SIZE[0]))
        height = int(flags.get("input_height", self.DEFAULT_INPUT_SIZE[1]))
        size = (width, height)

        if query_image_bgr is not None:
            threshold = float(flags.get("threshold", self.DEFAULT_QUERY_THRESHOLD))
            query_vec = self._build_query_embedding(query_image_bgr, size)
            outputs = self._run_model(image_bgr, size)
            overlay, bbox, max_similarity = self._postprocess_query_image(outputs, image_bgr, query_vec, threshold)
            ok, buf = cv2.imencode(".jpg", overlay)
            overlay_b64 = base64.b64encode(buf.tobytes()).decode("ascii") if ok else None

            return {
                "mode": "dino_query",
                "outputs": {"bbox": bbox, "max_similarity": max_similarity, "threshold": threshold},
                "overlay_b64": overlay_b64,
            }

        outputs = self._run_model(image_bgr, size)
        h, w = image_bgr.shape[:2]
        query_point = point or (w // 2, h // 2)
        overlay = self._postprocess_query_point(outputs, image_bgr, query_point)
        ok, buf = cv2.imencode(".jpg", overlay)
        overlay_b64 = base64.b64encode(buf.tobytes()).decode("ascii") if ok else None

        return {
            "mode": "dino",
            "outputs": outputs.tolist(),
            "overlay_b64": overlay_b64,
        }

    def infer_clip(
        self,
        frames_bgr: list,
        point=None,
        model_flags=None,
        query_image_bgr: np.ndarray = None,
    ) -> dict:
        if not frames_bgr:
            raise ValueError("empty clip")
        return {
            "mode": "dino_clip",
            "frames": [
                self.infer(frame, point=point, model_flags=model_flags, query_image_bgr=query_image_bgr)
                for frame in frames_bgr
            ],
        }


class InternVLEngine(InferenceBackend):
    """InternVL-style vision-language model: a vision encoder + MLP
    projector feed image embeddings into a causal language model for
    VQA-style generation. Each of the four sub-models is served via MERA
    or ONNX Runtime depending on model_path; falls back to a placeholder
    if any model or the tokenizer is missing.
    """

    IMAGE_SIZE = 448
    STOP_TOKEN_ID = 151645  # from tokenizer_config.json

    def __init__(
        self,
        vision_model_path,
        embed_model_path,
        mlp_model_path,
        language_model_path,
        target="ip",
        device="sakura2",
        device_ids=None,
    ):
        set_seeds(22)  # make deterministic
        self.target = target
        self.device = device
        self.device_ids = device_ids
        self.predictors = None
        self.tokenizer = None

        paths = [vision_model_path, embed_model_path, mlp_model_path, language_model_path]
        if not all(Path(p).exists() for p in paths):
            print("[npu_handler] internvl models not fully present, running in placeholder mode")
            return

        self.predictors = {
            "vision_model": self._load_model(vision_model_path, target=target, device=device, device_ids=device_ids),
            "embed_tokens": self._load_model(embed_model_path, target=target, device=device, device_ids=device_ids),
            "mlp1": self._load_model(mlp_model_path, target=target, device=device, device_ids=device_ids),
            "language_model": self._load_model(
                language_model_path, is_language_model=True, target=target, device=device, device_ids=device_ids
            ),
        }

        if Path(language_model_path).resolve().is_dir():
            config_path = language_model_path
        else:
            config_path, _ = os.path.split(language_model_path)
        self.tokenizer = Tokenizer.from_file(f"{config_path}/tokenizer.json")
        print("[npu_handler] loaded internvl models + tokenizer")

    @property
    def is_loaded(self) -> bool:
        return self.predictors is not None and self.tokenizer is not None

    @staticmethod
    def _load_model(model_path, is_language_model=False, target="ip", device="sakura2", device_ids=None):
        model_path = Path(model_path).resolve()
        check_language_model_path = model_path / "model.onnx"
        if check_language_model_path.is_file():
            model_path = check_language_model_path

        print(f"[npu_handler] model_path is {model_path}")
        if model_path.is_dir():
            print(f"[npu_handler] running inference on MERA {target}")
            if is_language_model:
                print("[npu_handler] loading language model with mera-models")
                from mera_models.hf.meraruntime import MERAModelForCausalLM as mf

                return mf.from_pretrained(
                    model_id=model_path,
                    target=target,
                    device_target=device,
                    device_ids=device_ids,
                )

            print("[npu_handler] loading non-language model")
            ip1 = mera.load_mera_deployment(model_path, target=get_target(target))
            return ip1.get_runner(device_target=get_device_target(device), device_ids=device_ids)

        print("[npu_handler] loading model on ONNX runtime")
        return ort.InferenceSession(str(model_path), sess_options=ort_session_options())

    @staticmethod
    def _preprocess_image(img: "Image.Image") -> np.ndarray:
        img = img.resize((InternVLEngine.IMAGE_SIZE, InternVLEngine.IMAGE_SIZE), Image.BILINEAR)
        arr = np.array(img).astype(np.float32) * (1.0 / 255.0)
        arr = (arr - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
            [0.229, 0.224, 0.225], dtype=np.float32
        )
        arr = arr.transpose(2, 0, 1)
        return np.expand_dims(arr, axis=0)

    @staticmethod
    def _pixel_shuffle(x: np.ndarray, scale_factor: float = 0.5) -> np.ndarray:
        n, w, h, c = x.shape
        x = x.reshape(n, w, int(h * scale_factor), int(c / scale_factor))
        x = x.transpose(0, 2, 1, 3)
        x = x.reshape(
            n,
            int(h * scale_factor),
            int(w * scale_factor),
            int(c / (scale_factor * scale_factor)),
        )
        return x.transpose(0, 2, 1, 3)

    def _extract_features(self, pixel_values: np.ndarray) -> np.ndarray:
        vision_model = self.predictors["vision_model"]
        mlp = self.predictors["mlp1"]

        if vision_model.__class__.__name__ == "InferenceSession":
            vit_embeds = vision_model.run(None, {"pixel_values": pixel_values})[0]
        else:
            vit_embeds = vision_model.set_input({"pixel_values": pixel_values}).run().get_outputs()[0]

        vit_embeds = vit_embeds[:, 1:, :]
        h = w = int(vit_embeds.shape[1] ** 0.5)
        vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], h, w, -1)
        vit_embeds = self._pixel_shuffle(vit_embeds)
        vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], -1, vit_embeds.shape[-1])

        if mlp.__class__.__name__ == "InferenceSession":
            vit_embeds = mlp.run(None, {"hidden_states": vit_embeds})[0]
        else:
            vit_embeds = mlp.set_input({"hidden_states": vit_embeds}).run().get_outputs()[0]

        return vit_embeds

    @staticmethod
    def _padding(inputs: dict, max_length: int = 448) -> dict:
        for k, v in inputs.items():
            if v.shape[1] < max_length:
                pad_len = max_length - v.shape[1]
                if v.ndim == 2:
                    inputs[k] = np.pad(v, ((0, 0), (0, pad_len)), mode="constant", constant_values=0)
                elif v.ndim == 3:
                    inputs[k] = np.pad(v, ((0, 0), (0, pad_len), (0, 0)), mode="constant", constant_values=0)
            else:
                inputs[k] = v[:, -max_length:]
        return inputs

    @staticmethod
    def _apply_template(input_txt: str) -> str:
        template = (
            "<|im_start|>system\n你是书生·万象,英文名是InternVL,是由上海人工智能实验室,"
            "清华大学及多家合作单位联合开发的多模态大语言模型.<|im_end|>\n"
            f"<|im_start|>user\n<image>\n{input_txt}<|im_end|>\n<|im_start|>assistant\n"
        )
        # int((image_size // patch_size) ** 2 * (config.downsample_ratio ** 2))
        num_image_token = int((448 // 14) ** 2 * (0.5 ** 2))
        image_tokens = "<img>" + "<IMG_CONTEXT>" * num_image_token + "</img>"
        return template.replace("<image>", image_tokens, 1)

    @staticmethod
    def _post_process_logits(logits: np.ndarray, temperature: float = 1.0) -> int:
        logits = logits / temperature
        exp_logits = np.exp(logits - np.max(logits, axis=-1, keepdims=True))[0]
        probs = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)
        probs = probs.astype(np.float64)
        probs /= probs.sum()
        return int(np.random.multinomial(1, probs).argmax())

    def _extract_embedding(self, embed_input: dict, predictor, id_length: int) -> np.ndarray:
        if predictor.__class__.__name__ == "InferenceSession":
            return predictor.run(None, embed_input)[0]

        predictor.set_input(self._padding(embed_input))
        output = predictor.run().get_output().copy()
        return output[:, :id_length, :]

    def infer(self, image_bgr: np.ndarray, text: str = "Describe the image.", model_flags=None) -> dict:
        if not self.is_loaded:
            mean_bgr = image_bgr.mean(axis=(0, 1)).tolist()
            h, w = image_bgr.shape[:2]
            return {
                "mode": "placeholder",
                "outputs": {"mean_bgr": mean_bgr, "width": w, "height": h},
            }

        flags = flags_to_dict(model_flags) if model_flags else {}
        max_tokens = int(flags.get("max_tokens", 200))

        embed_tokens = self.predictors["embed_tokens"]
        language_model = self.predictors["language_model"]

        img = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))

        template_str = self._apply_template(text)
        input_encoded = self.tokenizer.encode(template_str)
        input_ids = np.array([input_encoded.ids], dtype=np.int64)
        id_length = input_ids.shape[1]
        position_ids = np.expand_dims(np.arange(id_length), axis=0)

        pixel_values = self._preprocess_image(img)
        vit_embeds = self._extract_features(pixel_values)

        inputs_embeds = self._extract_embedding({"input_ids": input_ids}, embed_tokens, id_length)

        img_context_token_id = self.tokenizer.token_to_id("<IMG_CONTEXT>")
        image_mask = np.array(
            [[1 if id_ == img_context_token_id else 0 for id_ in input_encoded.ids]],
            dtype=np.bool_,
        )
        image_indices = np.where(image_mask[0])[0]
        inputs_embeds[:, image_indices, :] = vit_embeds[0]

        temperature = 1
        generated_tokens = []
        for _ in range(max_tokens):
            lm_inputs = {"inputs_embeds": inputs_embeds, "position_ids": position_ids}
            last_position = position_ids[0, -1]

            if language_model.__class__.__name__ == "InferenceSession":
                logits = language_model.run(None, lm_inputs)[0][:, -1, :]
            else:
                output = language_model.forward(**lm_inputs)
                logits = output.logits[:, -1, :].detach().numpy()

            next_token = self._post_process_logits(logits, temperature)
            generated_tokens.append(next_token)

            if next_token == self.STOP_TOKEN_ID:
                break

            next_embed_input = {"input_ids": np.array([[next_token]], dtype=np.int64)}
            if embed_tokens.__class__.__name__ == "InferenceSession":
                next_embed_output = embed_tokens.run(None, next_embed_input)[0]
            else:
                next_embed_output = self._extract_embedding(
                    self._padding(next_embed_input), embed_tokens, id_length=1
                )
            inputs_embeds = np.concatenate([inputs_embeds, next_embed_output], axis=1)

            new_position_ids = np.full(
                (position_ids.shape[0], 1), last_position + 1, dtype=position_ids.dtype
            )
            position_ids = np.concatenate([position_ids, new_position_ids], axis=1)

        decoded_text = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)

        return {
            "mode": "internvl",
            "outputs": {
                "text": decoded_text,
                "prompt": text,
                "max_tokens": max_tokens,
                "generated_tokens": len(generated_tokens),
            },
        }

    def infer_clip(
            self,
            frames,
            text="Describe the image.",
            model_flags=None,
        ):
            """
            Run InternVL independently on every frame.
    
            Args:
                frames: List of OpenCV BGR images.
                text: Prompt for every frame.
                model_flags: Same flags accepted by infer().
    
            Returns:
                {
                    "mode": "internvl_video",
                    "outputs": [
                        "...",
                        "...",
                        ...
                    ]
                }
            """
    
            if not self.is_loaded:
                return {
                    "mode": "placeholder",
                    "outputs": {"text": "", "prompt": text},
                }
    
            outputs = []
    
            print(f"[InternVL] Running inference on {len(frames)} frames...")
    
            for i, frame in enumerate(frames):
                print(f"[InternVL] Frame {i+1}/{len(frames)}")
    
                result = self.infer(
                    image_bgr=frame,
                    text=text,
                    model_flags=model_flags,
                )
    
                outputs.append(result["outputs"]["text"])
    
            return {
                "mode": "internvl_video",
                "outputs": outputs,
            }


class YamnetEngine(LiveAudioBackend):
    def __init__(
        self,
        model_path: str,
        class_map_path: str,
        lookup_path: str,
        config_path: str,
    ):
        self.model_path = Path(model_path)
        self.class_map_path = Path(class_map_path)
        self.lookup_path = Path(lookup_path)
        self.config_path = Path(config_path)

        self.model = None
        self.class_names: list[str] = []
        self.class_lookup = {}

        self.audio_settings: AudioSettings | None = None

        self.window_samples = 0
        self.hops_per_window = 0
        self.decision_window_count = 5
        self.decision_stride = 5
        self.top_k = 10

        self.priority_thresholds: dict[str, float] = {}
        self.aggregation_methods: dict[str, str] = {}

        # Set after construction (see module-level wiring below WhisperEngine's
        # definition) -- when speech is detected, the live loop hands the mic
        # over to this engine rather than running both mics simultaneously.
        self.whisper_engine: "WhisperEngine | None" = None

        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._result_lock = threading.Lock()

        self._latest_result = {
            "status": "starting",
            "mode": "live_yamnet",
            "detections": [],
        }

        self._load()

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    @property
    def is_running(self) -> bool:
        return (
            self._thread is not None
            and self._thread.is_alive()
        )

    def _load(self) -> None:
        config = load_yaml(self.config_path)

        audio_config = config.get("audio", {})
        live_config = config.get(
            "live_inference",
            {},
        )

        sample_rate = int(
            audio_config.get("sample_rate", 16000)
        )

        device = audio_config.get("device")

        window_seconds = float(
            live_config.get("window_seconds", 0.96)
        )

        hop_seconds = float(
            live_config.get("hop_seconds", 0.48)
        )

        self.decision_window_count = int(
            live_config.get(
                "decision_window_count",
                5,
            )
        )

        self.decision_stride = int(
            live_config.get(
                "decision_stride",
                self.decision_window_count,
            )
        )

        self.top_k = int(live_config.get("top_k", 10))

        warmup_runs = int(
            live_config.get("warmup_runs", 1)
        )

        self.priority_thresholds = {
            str(priority): float(threshold)
            for priority, threshold
            in live_config.get(
                "priority_thresholds",
                {
                    "P1": 0.35,
                    "P2": 0.50,
                    "P3": 0.65,
                    "P4": 1.00,
                },
            ).items()
        }

        self.aggregation_methods = {
            str(priority): str(method).lower()
            for priority, method
            in live_config.get(
                "aggregation",
                {
                    "P1": "max",
                    "P2": "mean",
                    "P3": "mean",
                    "P4": "mean",
                },
            ).items()
        }

        if sample_rate != 16000:
            raise ValueError(
                "YAMNet expects a 16,000 Hz waveform."
            )

        if self.decision_window_count <= 0:
            raise ValueError(
                "decision_window_count must be greater than zero."
            )

        if self.decision_stride <= 0:
            raise ValueError(
                "decision_stride must be greater than zero."
            )

        if self.decision_stride > self.decision_window_count:
            raise ValueError(
                "decision_stride cannot be greater than "
                "decision_window_count."
            )

        window_samples = round(
            sample_rate * window_seconds
        )

        hop_samples = round(
            sample_rate * hop_seconds
        )

        if window_samples % hop_samples != 0:
            raise ValueError(
                "window_seconds must be an exact multiple "
                "of hop_seconds."
            )

        self.window_samples = window_samples
        self.hops_per_window = (
            window_samples // hop_samples
        )

        validate_aggregation_methods(
            self.aggregation_methods
        )

        if not self.model_path.exists():
            print(
                f"[npu_handler] no YAMNet model at "
                f"{self.model_path}"
            )
            return

        self.class_names = load_class_names(
            self.class_map_path
        )

        self.class_lookup = load_audio_lookup(
            self.lookup_path
        )

        validate_lookup_classes(
            self.class_names,
            self.class_lookup,
        )

        print(
            f"[npu_handler] loading YAMNet from "
            f"{self.model_path}"
        )

        self.model = tf.saved_model.load(
            str(self.model_path)
        )

        self.audio_settings = AudioSettings(
            sample_rate=sample_rate,
            channels=1,
            hop_seconds=hop_seconds,
            device=device,
        )

        silent_waveform = np.zeros(
            self.window_samples,
            dtype=np.float32,
        )

        for _ in range(warmup_runs):
            self.model(silent_waveform)

        print("[npu_handler] YAMNet loaded")

    def start(self) -> None:
        if not self.is_loaded:
            print(
                "[npu_handler] YAMNet not loaded; "
                "live inference will not start"
            )
            return

        if self.is_running:
            return

        self._stop_event.clear()

        self._thread = threading.Thread(
            target=self._run_live_loop,
            name="yamnet-live-inference",
            daemon=True,
        )

        self._thread.start()

        print("[npu_handler] live YAMNet started")

    def stop(self) -> None:
        self._stop_event.set()

        if self._thread is not None:
            self._thread.join(timeout=3.0)

        self._thread = None

    def get_latest_result(self) -> dict:
        with self._result_lock:
            return dict(self._latest_result)

    def _run_live_loop(self) -> None:
        if self.audio_settings is None:
            return

        audio_hops: deque[np.ndarray] = deque(
            maxlen=self.hops_per_window
        )

        decision_scores: deque[np.ndarray] = deque(
            maxlen=self.decision_window_count
        )

        total_window_count = 0
        windows_since_decision = 0
        decision_number = 0

        try:
            with LiveAudioInput(
                self.audio_settings
            ) as microphone:

                while not self._stop_event.is_set():
                    try:
                        newest_hop = microphone.read_hop(
                            timeout=1.0
                        )
                    except TimeoutError:
                        continue

                    audio_hops.append(newest_hop)

                    if len(audio_hops) < self.hops_per_window:
                        continue

                    waveform = np.concatenate(
                        tuple(audio_hops)
                    ).astype(np.float32)

                    inference_start = time.perf_counter()

                    scores, _, _ = self.model(waveform)

                    inference_ms = (
                        time.perf_counter()
                        - inference_start
                    ) * 1000

                    window_scores = tf.reduce_mean(
                        scores,
                        axis=0,
                    ).numpy()

                    decision_scores.append(window_scores)

                    total_window_count += 1
                    windows_since_decision += 1

                    enough_scores = (
                        len(decision_scores)
                        == self.decision_window_count
                    )

                    stride_reached = (
                        windows_since_decision
                        >= self.decision_stride
                    )

                    if not (
                        enough_scores
                        and stride_reached
                    ):
                        continue

                    stacked_scores = np.stack(
                        tuple(decision_scores),
                        axis=0,
                    )

                    detections = find_detections(
                        decision_scores=stacked_scores,
                        class_names=self.class_names,
                        class_lookup=self.class_lookup,
                        priority_thresholds=(
                            self.priority_thresholds
                        ),
                        aggregation_methods=(
                            self.aggregation_methods
                        ),
                        top_k=self.top_k,
                    )

                    decision_number += 1

                    latest_result = self._build_result(
                        decision_number=decision_number,
                        detections=detections,
                        inference_ms=inference_ms,
                        total_window_count=(
                            total_window_count
                        ),
                        dropped_chunks=(
                            microphone.dropped_chunks
                        ),
                    )

                    with self._result_lock:
                        self._latest_result = latest_result

                    windows_since_decision = 0

                    retain_count = (
                        self.decision_window_count
                        - self.decision_stride
                    )

                    if retain_count == 0:
                        decision_scores.clear()
                    else:
                        retained = list(
                            decision_scores
                        )[-retain_count:]

                        decision_scores.clear()
                        decision_scores.extend(retained)

                    if (
                        latest_result["call_whisper"]
                        and self.whisper_engine is not None
                        and self.whisper_engine.is_loaded
                        and not self.whisper_engine.is_running
                    ):
                        # Only one live mic stream at a time: release ours
                        # before Whisper opens its own, and don't resume
                        # until it's done with the segment it detected.
                        print("[npu_handler] YAMNet detected speech, handing mic to Whisper")
                        microphone.stop()
                        try:
                            self._run_whisper_handoff()
                        finally:
                            microphone.start()
                        print("[npu_handler] mic handed back to YAMNet")

        except Exception as exc:
            with self._result_lock:
                self._latest_result = {
                    "status": "error",
                    "mode": "live_yamnet",
                    "message": str(exc),
                    "timestamp": time.time(),
                }

            print(
                f"[npu_handler] YAMNet error: {exc}"
            )

    def _run_whisper_handoff(self) -> None:
        """Start Whisper, block until it finalizes the segment it's mid-way
        through capturing (or times out), then stop it -- so YAMNet's mic
        stays released for no longer than one segment needs.
        """
        segment_before = self.whisper_engine.segment_number
        max_wait_s = self.whisper_engine.max_segment_s + self.whisper_engine.post_roll_s + 5.0

        self.whisper_engine.start()
        deadline = time.monotonic() + max_wait_s
        while time.monotonic() < deadline:
            if self.whisper_engine.segment_number > segment_before:
                break
            if self._stop_event.is_set():
                break
            time.sleep(0.1)
        self.whisper_engine.stop()

    def _build_result(
        self,
        decision_number: int,
        detections: list[Detection],
        inference_ms: float,
        total_window_count: int,
        dropped_chunks: int,
    ) -> dict:
        speech_detected = any(
            detection.category == "human_speech"
            for detection in detections
        )

        high_priority_detected = any(
            detection.priority == "P1"
            for detection in detections
        )

        return {
            "status": "running",
            "mode": "live_yamnet",
            "decision_number": decision_number,
            "total_window_count": total_window_count,
            "inference_ms": inference_ms,
            "speech_detected": speech_detected,
            "call_whisper": speech_detected,
            "high_priority_detected": (
                high_priority_detected
            ),
            "dropped_audio_chunks": dropped_chunks,
            "detections": [
                {
                    "class_name": detection.class_name,
                    "score": detection.score,
                    "category": detection.category,
                    "priority": detection.priority,
                }
                for detection in detections
            ],
            "timestamp": time.time(),
        }

    def infer_clip_audio(self, waveform: np.ndarray) -> dict:
        """Run YAMNet once over a whole clip's waveform (e.g. the ~5s of
        audio pulled out of a camera clip), instead of the live loop's
        manual hop-by-hop windowing. The tf-hub YAMNet model already slides
        its own 0.96s/0.48s window internally when given a longer waveform,
        so a single call returns one score row per internal frame -- those
        rows are exactly what find_detections expects as decision_scores.
        """
        if not self.is_loaded:
            return {
                "status": "error",
                "mode": "yamnet_clip",
                "message": "YAMNet model not loaded",
            }

        if waveform.size < self.window_samples:
            waveform = np.pad(waveform, (0, self.window_samples - waveform.size))

        inference_start = time.perf_counter()
        scores, _, _ = self.model(waveform.astype(np.float32))
        inference_ms = (time.perf_counter() - inference_start) * 1000

        detections = find_detections(
            decision_scores=scores.numpy(),
            class_names=self.class_names,
            class_lookup=self.class_lookup,
            priority_thresholds=self.priority_thresholds,
            aggregation_methods=self.aggregation_methods,
            top_k=self.top_k,
        )

        speech_detected = any(detection.category == "human_speech" for detection in detections)
        high_priority_detected = any(detection.priority == "P1" for detection in detections)

        return {
            "status": "success",
            "mode": "yamnet_clip",
            "inference_ms": inference_ms,
            "speech_detected": speech_detected,
            "call_whisper": speech_detected,
            "high_priority_detected": high_priority_detected,
            "detections": [
                {
                    "class_name": detection.class_name,
                    "score": detection.score,
                    "category": detection.category,
                    "priority": detection.priority,
                }
                for detection in detections
            ],
            "timestamp": time.time(),
        }

class WhisperEngine(LiveAudioBackend):
    """Transcribe speech segments from live microphone audio, using a simple
    energy-based VAD (see whisper_utils.audio_level /
    whisper.minimum_audio_level in live_config.yaml) to decide when a
    segment starts/ends -- mirrors YamnetEngine's pattern of owning its own
    LiveAudioInput directly rather than requiring a shared AudioHub, so it
    stays a self-contained addition that doesn't touch YamnetEngine's
    working live-audio loop above. See main.py's WhisperEngine docstring
    note in the port report for the tradeoff (two independent microphone
    captures instead of one shared stream).

    If a DistilBertTextClassifier is supplied, every non-empty finalized
    transcript is run through it in-process (no HTTP hop) and the result is
    attached under "classification" in get_latest_result()'s output.
    """

    def __init__(
        self,
        model_path: str,
        config_path: str,
        target: str = "ip",
        device: str = "sakura2",
        device_ids: str | None = None,
        model_flags: str = "multi=False",
        warmup: bool = True,
        warmup_duration_s: float = 1.0,
        classifier: DistilBertTextClassifier | None = None,
        alert_threshold: float = 0.80,
        npu_release_delay_s: float = 2.0,
    ) -> None:
        self.model_path = Path(model_path)
        self.config_path = Path(config_path)
        self.target = target
        self.device = device
        self.device_ids = parse_device_ids(device_ids)
        self.model_flags = model_flags

        # Runs automatically on every finalized transcript below, in-process
        # -- no HTTP hop. None if DISTILBERT_MODEL_PATH wasn't mounted, in
        # which case segments are returned without a "classification" field.
        self.classifier = classifier
        self.alert_threshold = alert_threshold
        self.npu_release_delay_s = npu_release_delay_s

        self.pipeline = None
        self.generate_kwargs: dict[str, object] = {}
        self.audio_settings: AudioSettings | None = None

        self.pre_roll_s = 2.0
        self.post_roll_s = 1.5
        self.max_segment_s = 20.0
        self.min_segment_s = 1.0
        self.minimum_audio_level = 0.01

        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._result_lock = threading.Lock()
        self._segment_number = 0
        self._latest_result = {
            "status": "starting",
            "mode": "live_whisper",
            "transcript": "",
        }

        self._load(warmup=warmup, warmup_duration_s=warmup_duration_s)

    @property
    def is_loaded(self) -> bool:
        return self.pipeline is not None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def segment_number(self) -> int:
        return self._segment_number

    def _load(self, warmup: bool, warmup_duration_s: float) -> None:
        settings = load_whisper_settings(self.config_path)

        self.audio_settings = settings["audio_settings"]
        self.pre_roll_s = settings["pre_roll_s"]
        self.post_roll_s = settings["post_roll_s"]
        self.max_segment_s = settings["max_segment_s"]
        self.min_segment_s = settings["min_segment_s"]
        self.minimum_audio_level = settings["minimum_audio_level"]

        sample_rate = self.audio_settings.sample_rate

        if not self.model_path.exists():
            print(f"[npu_handler] no Whisper model at {self.model_path}")
            return

        print(f"[npu_handler] loading Whisper from {self.model_path}")
        predictor = load_auto_model(
            model_id=str(self.model_path.resolve()),
            runtime="mera",
            task="automatic-speech-recognition",
            target=self.target,
            device_target=self.device,
            device_ids=self.device_ids,
        )
        tokenizer = AutoTokenizer.from_pretrained(str(self.model_path))
        feature_extractor = AutoFeatureExtractor.from_pretrained(str(self.model_path))
        pipeline_class = load_auto_pipeline("mera")
        self.pipeline = pipeline_class(
            task="automatic-speech-recognition",
            model=predictor,
            feature_extractor=feature_extractor,
            tokenizer=tokenizer,
            return_timestamps=True,
        )

        flags = flags_to_dict(self.model_flags)
        if str(flags.get("multi", "True")).lower() != "false":
            self.generate_kwargs = {
                "language": str(flags.get("language", "english")),
                "task": "transcribe",
            }

        # Applied regardless of the multi flag -- these bound decode time so a
        # runaway repetition loop on noisy audio can't exceed event_handler's
        # per-call timeout. Tunable via WHISPER_MAX_NEW_TOKENS /
        # WHISPER_NO_REPEAT_NGRAM_SIZE (0 disables either).
        if WHISPER_MAX_NEW_TOKENS > 0:
            self.generate_kwargs["max_new_tokens"] = WHISPER_MAX_NEW_TOKENS
        if WHISPER_NO_REPEAT_NGRAM_SIZE > 0:
            self.generate_kwargs["no_repeat_ngram_size"] = WHISPER_NO_REPEAT_NGRAM_SIZE

        if warmup and warmup_duration_s > 0:
            try:
                self._transcribe(
                    np.zeros(round(sample_rate * warmup_duration_s), dtype=np.float32)
                )
            except Exception as exc:
                print(f"[npu_handler] Whisper warm-up warning: {exc}")
        print("[npu_handler] Whisper loaded")

    def start(self) -> None:
        if not self.is_loaded:
            print("[npu_handler] Whisper not loaded; live transcription will not start")
            return
        if self.is_running:
            return

        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_live_loop,
            name="whisper-live-inference",
            daemon=True,
        )
        with self._result_lock:
            self._latest_result = {
                "status": "waiting_for_speech",
                "mode": "live_whisper",
                "transcript": "",
                "timestamp": time.time(),
            }
        self._thread.start()
        print("[npu_handler] live Whisper started")

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        self._thread = None

    def get_latest_result(self) -> dict:
        with self._result_lock:
            return dict(self._latest_result)

    def _transcribe(self, audio: np.ndarray) -> str:
        if self.pipeline is None:
            raise RuntimeError("Whisper pipeline is not loaded.")
        result = self.pipeline(audio.astype(np.float32), generate_kwargs=self.generate_kwargs)
        if not isinstance(result, dict):
            raise RuntimeError("Whisper returned an unexpected result format.")
        return str(result.get("text", "")).strip()

    def transcribe_clip_audio(self, waveform: np.ndarray) -> dict:
        """One-shot transcription for a whole clip's audio (e.g. the ~5s
        pulled out of a camera clip after YAMNet's yamnet_clip result came
        back call_whisper=True) -- the clip-path equivalent of
        _run_live_loop's VAD-segmented transcription, but for a single
        already-bounded buffer instead of an open-ended mic stream, so no
        pre/post-roll or segmenting is needed here.
        """
        if not self.is_loaded:
            return {"status": "error", "mode": "whisper_clip", "message": "Whisper model not loaded"}

        # Cap the buffer length so one clip can't drive an arbitrarily long
        # decode (e.g. if its muxed audio window came out longer than the clip).
        sample_rate = self.audio_settings.sample_rate if self.audio_settings else 16000
        if WHISPER_MAX_CLIP_S > 0:
            max_samples = int(WHISPER_MAX_CLIP_S * sample_rate)
            if waveform.size > max_samples:
                print(
                    f"[npu_handler] whisper clip {waveform.size / sample_rate:.1f}s "
                    f"trimmed to {WHISPER_MAX_CLIP_S:.1f}s"
                )
                waveform = waveform[:max_samples]

        level = audio_level(waveform)
        if level < self.minimum_audio_level:
            return {"status": "skipped_silence", "mode": "whisper_clip", "transcript": ""}

        started = time.perf_counter()
        try:
            transcript = self._transcribe(waveform)
        except Exception as exc:
            return {"status": "error", "mode": "whisper_clip", "message": str(exc), "transcript": ""}
        inference_ms = (time.perf_counter() - started) * 1000

        result = {
            "status": "success",
            "mode": "whisper_clip",
            "transcript": transcript,
            "audio_level": level,
            "inference_ms": inference_ms,
        }
        if transcript and self.classifier is not None:
            time.sleep(self.npu_release_delay_s)
            result["classification"] = self._classify(transcript)
        return result

    def _run_live_loop(self) -> None:
        if self.audio_settings is None:
            return

        hop_s = self.audio_settings.hop_seconds
        pre_roll: deque[np.ndarray] = deque(maxlen=max(1, round(self.pre_roll_s / hop_s)))
        segment: list[np.ndarray] = []
        last_speech_at: float | None = None

        try:
            with LiveAudioInput(self.audio_settings) as microphone:
                while not self._stop_event.is_set():
                    try:
                        hop = microphone.read_hop(timeout=1.0)
                    except TimeoutError:
                        continue

                    now = time.monotonic()
                    if audio_level(hop) >= self.minimum_audio_level:
                        last_speech_at = now

                    speech_active = (
                        last_speech_at is not None
                        and now - last_speech_at <= self.post_roll_s
                    )
                    if not segment and speech_active:
                        segment = list(pre_roll)

                    if segment:
                        segment.append(hop)
                        duration_s = len(segment) * hop_s
                        should_finalize = (
                            duration_s >= self.max_segment_s
                            or (not speech_active and duration_s >= self.min_segment_s)
                        )
                        if should_finalize:
                            self._finalize_segment(segment, duration_s)
                            segment = []
                            last_speech_at = None
                            pre_roll.clear()
                            continue

                    if not segment:
                        pre_roll.append(hop)

                if segment and len(segment) * hop_s >= self.min_segment_s:
                    self._finalize_segment(segment, len(segment) * hop_s)

        except Exception as exc:
            with self._result_lock:
                self._latest_result = {
                    "status": "error",
                    "mode": "live_whisper",
                    "message": str(exc),
                    "timestamp": time.time(),
                }
            print(f"[npu_handler] Whisper error: {exc}")

    def _finalize_segment(self, chunks: list[np.ndarray], duration_s: float) -> None:
        audio = np.concatenate(chunks).astype(np.float32)
        level = audio_level(audio)
        self._segment_number += 1
        base_result = {
            "mode": "live_whisper",
            "segment_number": self._segment_number,
            "duration_s": duration_s,
            "audio_level": level,
            "timestamp": time.time(),
        }
        if level < self.minimum_audio_level:
            result = {**base_result, "status": "skipped_silence", "transcript": ""}
        else:
            started = time.perf_counter()
            try:
                transcript = self._transcribe(audio)
                result = {
                    **base_result,
                    "status": "running",
                    "transcript": transcript,
                    "inference_ms": (time.perf_counter() - started) * 1000,
                }
                print(f"[npu_handler] Whisper transcript: {transcript}")

                if transcript and self.classifier is not None:
                    time.sleep(self.npu_release_delay_s)
                    result["classification"] = self._classify(transcript)
            except Exception as exc:
                result = {**base_result, "status": "error", "message": str(exc), "transcript": ""}
                print(f"[npu_handler] Whisper error: {exc}")
        with self._result_lock:
            self._latest_result = result

    def _classify(self, transcript: str) -> dict:
        try:
            classification = self.classifier.predict(transcript)
        except Exception as exc:
            print(f"[npu_handler] DistilBERT classification error: {exc}")
            return {"status": "error", "message": str(exc)}

        classification["alert_threshold"] = self.alert_threshold
        classification["should_alert"] = (
            classification["label"] != "normal"
            and classification["confidence"] >= self.alert_threshold
        )
        return classification


# audio model
yamnet_engine = YamnetEngine(
    model_path=YAMNET_MODEL_PATH,
    class_map_path=YAMNET_CLASS_MAP_PATH,
    lookup_path=YAMNET_LOOKUP_PATH,
    config_path=YAMNET_CONFIG_PATH,
)

try:
    distilbert_classifier = DistilBertTextClassifier(
        model_dir=DISTILBERT_MODEL_PATH,
        max_length=DISTILBERT_MAX_LENGTH,
        device=DISTILBERT_DEVICE,
    )
    print(f"[npu_handler] loaded DistilBERT classifier from {DISTILBERT_MODEL_PATH}")
except FileNotFoundError:
    distilbert_classifier = None
    print(f"[npu_handler] no DistilBERT model at {DISTILBERT_MODEL_PATH}, transcripts won't be classified")

whisper_engine = WhisperEngine(
    model_path=WHISPER_MODEL_PATH,
    config_path=WHISPER_CONFIG_PATH,
    target=WHISPER_TARGET,
    device=WHISPER_DEVICE,
    device_ids=WHISPER_DEVICE_IDS,
    model_flags=WHISPER_FLAGS,
    warmup=WHISPER_WARMUP,
    warmup_duration_s=WHISPER_WARMUP_DURATION_S,
    classifier=distilbert_classifier,
    alert_threshold=DISTILBERT_ALERT_THRESHOLD,
)

aggregator_engine = AggregatorEngine(
    model_path=AGGREGATOR_MODEL_PATH,
    target=AGGREGATOR_TARGET,
    device=AGGREGATOR_DEVICE,
    device_ids=parse_device_ids(AGGREGATOR_DEVICE_IDS),
    model_flags=AGGREGATOR_FLAGS,
)

# YAMNet's live loop hands the mic over to Whisper on speech detection (see
# YamnetEngine._run_whisper_handoff) rather than both engines opening their
# own mic stream at once -- Whisper is started/stopped on demand, not here.
yamnet_engine.whisper_engine = whisper_engine

# image model
engines: dict[str, InferenceBackend] = {
    "/infer/dino": _build_engine(
        "/infer/dino", lambda: DinoEngine(DINO_MODEL_PATH, target_str=DINO_TARGET, device_str=DINO_DEVICE)
    ),
    "/infer/internvl": _build_engine(
        "/infer/internvl",
        lambda: InternVLEngine(
            VISION_MODEL_PATH,
            EMBED_MODEL_PATH,
            MLP_MODEL_PATH,
            LANGUAGE_MODEL_PATH,
            target=INTERNVL_TARGET,
            device=INTERNVL_DEVICE,
        ),
    ),
    "/infer/videomae": _build_engine(
        "/infer/videomae",
        lambda: VideoMAECpuEngine(
            VIDEOMAE_MODEL_PATH, classes_path=VIDEOMAE_CLASSES_PATH, alert_threshold=VIDEOMAE_ALERT_THRESHOLD
        ),
    ),
    "/infer/yoloe": _build_engine(
        "/infer/yoloe",
        lambda: YOLOEEngine(
            YOLOE_MODEL_PATH,
            conf=YOLOE_CONF,
            classes=YOLOE_CLASSES.split(",") if YOLOE_CLASSES else None,
        ),
    ),
    "/infer/xclip": _build_engine(
        "/infer/xclip", lambda: XClipEngine(XCLIP_MODEL_ID, device=XCLIP_DEVICE, prompts=XCLIP_PROMPTS)
    ),
    "/infer/fusion": _build_engine(
        "/infer/fusion",
        lambda: FusionEngine(
            FUSION_DINO_DIR, FUSION_INJECTOR_DIR, FUSION_STEM_DIR, FUSION_NECK_DIR,
            FUSION_YOLO_CHECKPOINT, FUSION_YOLO_WEIGHTS,
            device=FUSION_DEVICE, target=FUSION_TARGET, conf=FUSION_CONF, iou=FUSION_IOU,
            classes=FUSION_CLASSES.split(",") if FUSION_CLASSES else None,
            dino_hidden_size=FUSION_DINO_HIDDEN_SIZE,
            teacher_imgsz=FUSION_TEACHER_IMGSZ,
            dino_grid=FUSION_DINO_GRID,
        ),
    )
    if FUSION_ENABLED
    else FailedEngine(
        RuntimeError("fusion engine disabled (FUSION_ENABLED not set) -- see comment in main.py")
    ),
}

# Continuous background engines, keyed by path like `engines` but polled with
# GET instead of dispatched with POST -- there's no per-request image, so the
# route just reports whatever the background thread most recently decided.
live_engines: dict[str, LiveAudioBackend] = {
    "/audio/yamnet": yamnet_engine,
    "/audio/whisper": whisper_engine,
}


def save_yoloe_checkpoint(filename: str, data: bytes) -> Path:
    """Write checkpoint bytes into YOLOE_UPLOAD_DIR under a sanitized
    filename, atomically (temp file + rename) so a concurrent
    set_model()/inference call never observes a partially-written file.
    Shared by the POST /models/yoloe handler and yoloe_model_consumer().
    """
    safe_name = Path(filename).name  # drop any directory components
    if not safe_name or safe_name in (".", ".."):
        raise ValueError(f"invalid filename {filename!r}")
    if Path(safe_name).suffix not in (".pt", ".pth"):
        raise ValueError("only .pt/.pth checkpoints are accepted")

    dest = (YOLOE_UPLOAD_DIR / safe_name).resolve()
    if dest != YOLOE_UPLOAD_DIR and YOLOE_UPLOAD_DIR not in dest.parents:
        raise ValueError(f"resolved filename escapes {YOLOE_UPLOAD_DIR}")

    tmp = dest.with_name(dest.name + ".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return dest


def activate_yoloe_checkpoint(dest: Path) -> YOLOEEngine:
    engine = engines.get("/infer/yoloe")
    if not isinstance(engine, YOLOEEngine):
        raise RuntimeError("yoloe engine unavailable")
    engine.set_model(str(dest))
    return engine


def yoloe_model_consumer():
    """Background thread: hot-swap the yoloe checkpoint as new ones arrive
    on YOLOE_MODEL_TOPIC, instead of (or alongside) POST /models/yoloe.

    Message value is the raw .pt/.pth bytes -- no base64, unlike the HTTP
    upload path, since Kafka carries binary natively. Filename comes from a
    'filename' header (falls back to the message key); an 'activate' header
    of exactly b'false' stages the file without swapping the live model.

    SECURITY NOTE: same as POST /models/yoloe -- this loads (torch.load, via
    ultralytics) whatever bytes show up on the topic, and a malicious
    checkpoint can execute arbitrary code on load. Anyone who can produce to
    YOLOE_MODEL_TOPIC can make npu_handler run their code; keep that topic
    as locked down as you'd keep the HTTP endpoint.
    """
    try:
        from kafka import KafkaConsumer
        from kafka.errors import KafkaError
    except ImportError as exc:
        # Dynamic YOLOE checkpoint delivery is optional; inference endpoints
        # must stay available even if the local mera-env has a conflicting
        # package named "kafka". Model outputs are published by event_handler.
        print(
            "[npu_handler] KafkaConsumer unavailable; dynamic YOLOE model "
            f"updates disabled: {exc}"
        )
        return

    # This is a daemon thread with nothing supervising it -- if the initial
    # KafkaConsumer(...) connect isn't wrapped, an unreachable broker at
    # container startup (or a later broker restart) kills this thread once,
    # silently, and the Kafka model-delivery path is gone for the rest of
    # the container's life with no sign of it in /health. Retry instead.
    consumer = None
    backoff = 5
    while consumer is None:
        try:
            consumer = KafkaConsumer(
                YOLOE_MODEL_TOPIC,
                bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
                group_id="npu_handler-yoloe-models",
                fetch_max_bytes=MAX_YOLOE_UPLOAD_BYTES,
                max_partition_fetch_bytes=MAX_YOLOE_UPLOAD_BYTES,
            )
        except KafkaError as exc:
            print(f"[npu_handler] yoloe model consumer: broker unreachable ({exc}), retrying in {backoff}s")
            time.sleep(backoff)
            backoff = min(backoff * 2, 60)

    print(f"[npu_handler] yoloe model consumer listening on '{YOLOE_MODEL_TOPIC}' ({KAFKA_BOOTSTRAP_SERVERS})")

    while True:
        try:
            for message in consumer:
                try:
                    headers = dict(message.headers or [])
                    filename_bytes = headers.get("filename") or message.key
                    if not filename_bytes:
                        raise ValueError("message has no filename (set a 'filename' header or Kafka key)")
                    filename = filename_bytes.decode("utf-8")
                    activate = headers.get("activate", b"true") != b"false"

                    dest = save_yoloe_checkpoint(filename, message.value)
                    print(f"[npu_handler] received yoloe checkpoint '{filename}' via Kafka ({len(message.value)} bytes)")

                    if activate:
                        engine = activate_yoloe_checkpoint(dest)
                        print(f"[npu_handler] yoloe model swapped to {engine.model_path} via Kafka")
                except Exception as exc:
                    # per-message failure (bad payload, engine unavailable,
                    # ...) -- log and keep consuming, don't tear down the loop
                    print(f"[npu_handler] failed to process yoloe model message: {exc}")
        except KafkaError as exc:
            # connection-level failure (broker dropped, etc.) -- the
            # `for message in consumer` iterator itself raised. Recreate the
            # consumer rather than let the thread die.
            print(f"[npu_handler] yoloe model consumer lost connection ({exc}), reconnecting in 5s")
            time.sleep(5)
            try:
                consumer.close()
            except Exception:
                pass
            consumer = KafkaConsumer(
                YOLOE_MODEL_TOPIC,
                bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
                group_id="npu_handler-yoloe-models",
                fetch_max_bytes=MAX_YOLOE_UPLOAD_BYTES,
                max_partition_fetch_bytes=MAX_YOLOE_UPLOAD_BYTES,
            )


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        live_engine = live_engines.get(self.path)
        if live_engine is not None:
            body = json.dumps(live_engine.get_latest_result()).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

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

    @staticmethod
    def _decode_image(image_b64: str) -> np.ndarray:
        buf = base64.b64decode(image_b64)
        arr = np.frombuffer(buf, dtype=np.uint8)
        image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("could not decode image")
        return image

    @staticmethod
    def _resolve_yoloe_model_path(candidate: str) -> str:
        """Resolve a user-supplied model_path against the two allowed roots
        (the read-only bundled models dir, and the writable upload dir) and
        reject anything (../.., an absolute path elsewhere) that would read
        outside both of them.
        """
        candidate_path = Path(candidate)
        roots = [YOLOE_UPLOAD_DIR, YOLOE_MODELS_DIR] if not candidate_path.is_absolute() else [None]

        for root in roots:
            resolved = candidate_path if root is None else (root / candidate_path)
            resolved = resolved.resolve()
            for allowed in (YOLOE_UPLOAD_DIR, YOLOE_MODELS_DIR):
                if resolved == allowed or allowed in resolved.parents:
                    if resolved.exists():
                        return str(resolved)
                    break  # right root, wrong filename -- no point trying the other root

        raise FileNotFoundError(
            f"model_path {candidate!r} not found under {YOLOE_UPLOAD_DIR} or {YOLOE_MODELS_DIR}"
        )

    def _handle_yoloe_upload(self):
        """POST /models/yoloe {"filename": "...", "checkpoint_b64": "...", "activate": bool}

        Writes an uploaded checkpoint into YOLOE_UPLOAD_DIR so it can then be
        selected via POST /infer/yoloe {"model_path": "<filename>"} (or
        immediately via "activate": true here).

        SECURITY NOTE: loading a .pt checkpoint means the yoloe engine's
        loader (torch.load under the hood, via ultralytics) deserializes
        whatever bytes were uploaded -- a malicious checkpoint can execute
        arbitrary code on load, same as any other untrusted pickle. This
        endpoint has no auth, matching the rest of this service, which is
        only acceptable while npu_handler stays on the private Docker
        network as documented; do not expose it beyond that boundary, and
        only feed it checkpoints from a source you trust.
        """
        length = int(self.headers.get("Content-Length", 0))
        if length > MAX_YOLOE_UPLOAD_BYTES:
            body = json.dumps({
                "status": "error",
                "message": f"upload of {length} bytes exceeds MAX_YOLOE_UPLOAD_BYTES ({MAX_YOLOE_UPLOAD_BYTES})",
            }).encode("utf-8")
            self.send_response(413)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        try:
            payload = json.loads(self.rfile.read(length))
            data = base64.b64decode(payload["checkpoint_b64"])
            dest = save_yoloe_checkpoint(payload["filename"], data)

            response = {"status": "success", "saved_to": str(dest), "bytes": len(data)}

            if payload.get("activate"):
                engine = activate_yoloe_checkpoint(dest)
                response["mode"] = "yoloe_config_updated"
                response["model_path"] = engine.model_path
                response["classes"] = engine.classes

            status_code = 200
        except Exception as exc:
            response = {"status": "error", "message": str(exc)}
            status_code = 400

        body = json.dumps(response).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _handle_yamnet_clip(self):
        """POST /infer/yamnet {"audio_b64": "<mono f32le PCM @ 16kHz>"}

        Separate from the generic `engines` dispatch below because the
        payload is a raw waveform, not an image_b64/frames_b64 frame --
        there's nothing for `_decode_image` to do here.
        """
        length = int(self.headers.get("Content-Length", 0))
        try:
            payload = json.loads(self.rfile.read(length))
            waveform = np.frombuffer(base64.b64decode(payload["audio_b64"]), dtype=np.float32)

            start = time.time()
            result = yamnet_engine.infer_clip_audio(waveform)
            latency_ms = (time.time() - start) * 1000

            response = {**result, "latency_ms": latency_ms}
            status_code = 200 if result.get("status") == "success" else 400
            set_status("running", last_infer_at=time.time(), latency_ms=latency_ms)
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

    def _handle_whisper_clip(self):
        """POST /infer/whisper {"audio_b64": "<mono f32le PCM @ 16kHz>"}

        Clip-path counterpart to /infer/yamnet: called by event_handler only
        after that yamnet_clip result comes back call_whisper=True, so this
        is a single one-shot transcription of an already-bounded buffer, not
        the live loop's VAD segmenting.
        """
        length = int(self.headers.get("Content-Length", 0))
        try:
            payload = json.loads(self.rfile.read(length))
            waveform = np.frombuffer(base64.b64decode(payload["audio_b64"]), dtype=np.float32)

            start = time.time()
            result = whisper_engine.transcribe_clip_audio(waveform)
            latency_ms = (time.time() - start) * 1000

            response = {**result, "latency_ms": latency_ms}
            status_code = 200 if result.get("status") in ("success", "skipped_silence") else 400
            set_status("running", last_infer_at=time.time(), latency_ms=latency_ms)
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

    def _format_percentage(self, confidence):
        try:
            return f"{round(float(confidence) * 100)}%"
        except Exception:
            return None

    def _format_pairs_line(self, prefix, pairs):
        norm = self._normalize_pairs(pairs)
        if not norm:
            return f"{prefix}:No output available for this event."
        parts = []
        for label, confidence in norm:
            pct = self._format_percentage(confidence)
            parts.append(f"{label} ({pct})" if pct is not None else str(label))
        return f"{prefix}:{', '.join(parts)}"

    def _normalize_pairs(self, pairs):
        """Normalize various pair representations into list of (label, score).

        Accepts:
        - list of dicts: {"label": ..., "score": ...} or {"class_name": ..., "confidence": ...}
        - list of lists/tuples: [label, score]
        - legacy tuples
        """
        result = []
        if not pairs:
            return result
        if isinstance(pairs, dict):
            # unexpected dict at top-level, skip
            return result
        for item in pairs:
            if isinstance(item, dict):
                label = item.get("label") or item.get("class_name") or item.get("category") or item.get("name")
                score = item.get("score", item.get("confidence", item.get("value")))
                if label is None:
                    continue
                try:
                    s = float(score or 0.0)
                except (TypeError, ValueError):
                    s = 0.0
                result.append((str(label), s))
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                label = item[0]
                score = item[1]
                try:
                    s = float(score or 0.0)
                except (TypeError, ValueError):
                    s = 0.0
                result.append((str(label), s))
            else:
                # skip unknown formats
                continue
        return result

    def _convert_raw_model_output_to_text(self, raw):
        """Convert structured `raw_model_output` (dict) into the text blob
        expected by the aggregator summarizer. Accepts the JSON shape sent by
        `event_handler.build_aggregator_raw_model_output`.
        """
        if not isinstance(raw, dict):
            return str(raw or "")

        internvl_text = (raw.get("internvl_text") or (raw.get("internvl") or {}).get("text") or "").strip()
        whisper_text = (raw.get("whisper_transcript") or (raw.get("whisper") or {}).get("transcript") or "").strip()
        yoloe = raw.get("yoloe_pairs") or raw.get("yoloe") or []
        yolo_dino = raw.get("yolo_dino_pairs") or raw.get("yolo_dino") or []
        videomae = raw.get("videomae_pairs") or raw.get("videomae") or []
        xclip = raw.get("xclip_pairs") or raw.get("xclip") or []
        yamnet = raw.get("yamnet_pairs") or raw.get("yamnet") or []
        distil = raw.get("distilbert_pairs") or raw.get("distilbert") or []

        lines = [
            f"InternVL3:{internvl_text}" if internvl_text else "InternVL3:No output available for this event.",
            self._format_pairs_line("YOLOE", yoloe),
            self._format_pairs_line("VideoMAE", videomae),
            self._format_pairs_line("X-CLIP", xclip),
            self._format_pairs_line("YOLO-DINO", yolo_dino),
            self._format_pairs_line("YAMNet", yamnet),
            f"Whisper:{whisper_text}" if whisper_text else "Whisper:No output available for this event.",
            self._format_pairs_line("DistilBERT", distil),
        ]
        return "\n".join(lines)

    def _handle_aggregator_summary(self):
        """POST /infer/aggregator {"raw_model_output": "...", ...}

        Converts collated event evidence text into the normalized event prompt
        and runs the local summarizer model.
        """
        length = int(self.headers.get("Content-Length", 0))
        try:
            payload = json.loads(self.rfile.read(length))
            raw_model_output = payload.get("raw_model_output")
            # Accept either the legacy text blob or the new structured JSON dict.
            if isinstance(raw_model_output, dict):
                raw_model_output = self._convert_raw_model_output_to_text(raw_model_output)
            else:
                raw_model_output = str(raw_model_output or "").strip()

            if not raw_model_output:
                raise ValueError("'raw_model_output' must be a non-empty string or non-empty dict")

            start = time.time()
            result = aggregator_engine.summarize(
                raw_model_output=raw_model_output,
                model_flags=payload.get("model_flags"),
                event_instruction=payload.get("event_instruction"),
            )
            latency_ms = (time.time() - start) * 1000

            response = {"mode": "aggregator", **result, "latency_ms": latency_ms}
            status_code = 200 if result.get("status") in ("success", "fallback") else 400
            set_status("running", last_infer_at=time.time(), latency_ms=latency_ms)
        except Exception as exc:
            set_status("degraded", reason=str(exc))
            response = {"status": "error", "mode": "aggregator", "message": str(exc)}
            status_code = 400

        body = json.dumps(response).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path == "/models/yoloe":
            self._handle_yoloe_upload()
            return

        if self.path == "/infer/aggregator":
            self._handle_aggregator_summary()
            return

        if self.path == "/infer/whisper":
            self._handle_whisper_clip()
            return

        if self.path == "/infer/yamnet":
            self._handle_yamnet_clip()
            return

        engine = engines.get(self.path)
        if engine is None:
            self.send_response(404)
            self.end_headers()
            return

        length = int(self.headers.get("Content-Length", 0))
        try:
            payload = json.loads(self.rfile.read(length))

            if isinstance(engine, YOLOEEngine) and ("classes" in payload or "model_path" in payload):
                if "model_path" in payload:
                    engine.set_model(self._resolve_yoloe_model_path(payload["model_path"]))
                if "classes" in payload:
                    engine.set_classes(payload["classes"])
                if "image_b64" not in payload and "frames_b64" not in payload:
                    # config-only request: apply the swap and stop, no frame
                    # to run inference on.
                    response = {
                        "status": "success",
                        "mode": "yoloe_config_updated",
                        "model_path": engine.model_path,
                        "classes": engine.classes,
                    }
                    body = json.dumps(response).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

            extra_kwargs = {}
            if isinstance(engine, InternVLEngine):
                if "text" in payload:
                    extra_kwargs["text"] = payload["text"]
                if "model_flags" in payload:
                    model_flags = payload["model_flags"]
                    if isinstance(model_flags, dict):
                        max_tokens = int(model_flags.get("max_tokens", 200))
                    elif isinstance(model_flags, str):
                        max_tokens = 200
                        for part in model_flags.split(","):
                            key, separator, value = part.partition("=")
                            if separator and key.strip() == "max_tokens":
                                max_tokens = int(value.strip())
                                break
                    else:
                        raise ValueError("internvl model_flags must be a string or JSON object")
                    if max_tokens < 50 or max_tokens > 500:
                        raise ValueError("InternVL max_tokens must be between 50 and 500")
                    extra_kwargs["model_flags"] = f"max_tokens={max_tokens}"
            if isinstance(engine, XClipEngine) and "prompts" in payload:
                prompts = payload["prompts"]
                if not isinstance(prompts, dict):
                    raise ValueError("xclip prompts must be an action -> description object")
                extra_kwargs["prompts"] = prompts
            if isinstance(engine, DinoEngine):
                if "point" in payload:
                    extra_kwargs["point"] = tuple(payload["point"])
                if "model_flags" in payload:
                    extra_kwargs["model_flags"] = payload["model_flags"]
                if "query_image_b64" in payload:
                    extra_kwargs["query_image_bgr"] = self._decode_image(payload["query_image_b64"])
            if isinstance(engine, FusionEngine):
                if "conf" in payload:
                    extra_kwargs["conf"] = float(payload["conf"])
                if "iou" in payload:
                    extra_kwargs["iou"] = float(payload["iou"])

            start = time.time()
            if "frames_b64" in payload:
                frames = [self._decode_image(b64) for b64 in payload["frames_b64"]]
                result = engine.infer_clip(frames, **extra_kwargs)
            else:
                image = self._decode_image(payload["image_b64"])
                result = engine.infer(image, **extra_kwargs)
            latency_ms = (time.time() - start) * 1000

            response = {"status": "success", **result, "latency_ms": latency_ms}
            set_status("running", last_infer_at=time.time(), latency_ms=latency_ms)

            body = json.dumps(response).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except Exception as exc:
            set_status("degraded", reason=str(exc))
            body = json.dumps({"status": "error", "message": str(exc)}).encode("utf-8")
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    def log_message(self, *args):
        pass


def main():
    loaded = {path: engine.is_loaded for path, engine in engines.items()}
    loaded.update({path: engine.is_loaded for path, engine in live_engines.items()})
    loaded["/infer/aggregator"] = aggregator_engine.is_loaded
    set_status("running", models_loaded=loaded)

    threading.Thread(target=yoloe_model_consumer, daemon=True).start()

    for path, engine in live_engines.items():
        if path == "/audio/whisper":
            # Started on demand by YamnetEngine's speech handoff, so only
            # one live mic stream is ever open at a time.
            continue
        engine.start()

    server = ThreadingHTTPServer(("0.0.0.0", SERVICE_PORT), Handler)
    print(
        f"[npu_handler] listening on :{SERVICE_PORT} "
        "(POST /infer/dino, POST /infer/internvl, POST /infer/videomae, POST /infer/yoloe, "
        "POST /infer/xclip, POST /infer/fusion, POST /infer/yamnet, POST /infer/aggregator, POST /models/yoloe, "
        "GET /audio/yamnet, GET /audio/whisper)"
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
