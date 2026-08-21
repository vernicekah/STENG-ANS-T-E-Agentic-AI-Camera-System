import base64
import json
import os
import queue
import threading
import time
from abc import ABC, abstractmethod
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from PIL import Image
from tokenizers import Tokenizer
from transformers import AutoFeatureExtractor, AutoTokenizer

import mera
from mera_models.hf.auto import load_auto_model, load_auto_pipeline
from mera_models.utils import flags_to_dict, get_target, get_device_target, set_seeds

from collections import deque
import tensorflow as tf
from live_audio import AudioHub, AudioSettings
from yamnet_utils import (
    aggregate_class_score,
    build_yamnet_result,
    find_detections,
    format_detections,
    has_high_priority_detection,
    load_audio_lookup,
    load_class_names,
    load_yamnet_settings,
    validate_lookup_classes,
)
from whisper_utils import audio_level, load_whisper_settings, parse_device_ids
from whisper_utils import transcribe as whisper_transcribe
from distilbert_utils import DistilBertTextClassifier, classify_with_alert


SERVICE_PORT = int(os.environ.get("SERVICE_PORT", "8084"))
MODEL_PATH = os.environ.get("MODEL_PATH", "/app/models/model.onnx")
DINO_MODEL_PATH = os.environ.get("DINO_MODEL_PATH", "/app/models/deploy_dino3-vitb")
DINO_TARGET = os.environ.get("DINO_TARGET", "ip")
DINO_DEVICE = os.environ.get("DINO_DEVICE", "sakura2")

VISION_MODEL_PATH = os.environ.get("VISION_MODEL_PATH", "/app/models/internvl/vision_model")
EMBED_MODEL_PATH = os.environ.get("EMBED_MODEL_PATH", "/app/models/internvl/embed_tokens")
MLP_MODEL_PATH = os.environ.get("MLP_MODEL_PATH", "/app/models/internvl/mlp1")
LANGUAGE_MODEL_PATH = os.environ.get("LANGUAGE_MODEL_PATH", "/app/models/internvl/language_model")
INTERNVL_TARGET = os.environ.get("INTERNVL_TARGET", "ip")
INTERNVL_DEVICE = os.environ.get("INTERNVL_DEVICE", "sakura2")

VIDEOMAE_MODEL_PATH = os.environ.get("VIDEOMAE_MODEL_PATH", "/app/models/videomae")
VIDEOMAE_TARGET = os.environ.get("VIDEOMAE_TARGET", "ip")
VIDEOMAE_DEVICE = os.environ.get("VIDEOMAE_DEVICE", "sakura2")
VIDEOMAE_CLASSES_PATH = os.environ.get("VIDEOMAE_CLASSES_PATH", "/app/models/videomae/classes.txt")

YAMNET_MODEL_PATH = os.environ.get("YAMNET_MODEL_PATH","/app/models/yamnet",)
YAMNET_CLASS_MAP_PATH = os.environ.get("YAMNET_CLASS_MAP_PATH","/app/models/yamnet_class_map.csv",)
YAMNET_LOOKUP_PATH = os.environ.get("YAMNET_LOOKUP_PATH","/app/config/audio_lookup.yaml",)
YAMNET_CONFIG_PATH = os.environ.get("YAMNET_CONFIG_PATH","/app/config/live_config.yaml",)

WHISPER_MODEL_PATH = os.environ.get("WHISPER_MODEL_PATH", "/app/models/deploy_whisper_base_en")
WHISPER_TARGET = os.environ.get("WHISPER_TARGET", "ip")
WHISPER_DEVICE = os.environ.get("WHISPER_DEVICE", "sakura2")
WHISPER_DEVICE_IDS = os.environ.get("WHISPER_DEVICE_IDS")
WHISPER_FLAGS = os.environ.get("WHISPER_FLAGS", "multi=False")
WHISPER_CONFIG_PATH = os.environ.get("WHISPER_CONFIG_PATH", "/app/config/live_config.yaml")
WHISPER_WARMUP = os.environ.get("WHISPER_WARMUP", "true").lower() != "false"
WHISPER_WARMUP_DURATION_S = float(os.environ.get("WHISPER_WARMUP_DURATION_S", "1.0"))

DISTILBERT_MODEL_PATH = os.environ.get("DISTILBERT_MODEL_PATH", "/app/models/distilbert-finetuned")
DISTILBERT_MAX_LENGTH = int(os.environ.get("DISTILBERT_MAX_LENGTH", "128"))
DISTILBERT_ALERT_THRESHOLD = float(os.environ.get("DISTILBERT_ALERT_THRESHOLD", "0.80"))
DISTILBERT_DEVICE = os.environ.get("DISTILBERT_DEVICE")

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
        return ort.InferenceSession(str(model_path))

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
        return ort.InferenceSession(str(model_path))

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

        return {"mode": "internvl", "outputs": {"text": decoded_text, "prompt": text}}
class VideoMAEEngine(InferenceBackend):
    """Run a MERA-deployed VideoMAE action-recognition model on the NPU.

    VideoMAE classifies a short clip, not a single frame, so real inference
    only happens via infer_clip(). Frames are uniformly sampled down to
    NUM_FRAMES if the caller sends a longer clip.
    """

    NUM_FRAMES = 16
    FRAME_SIZE = 224
    VIDEOMAE_MEAN = [0.485, 0.456, 0.406]
    VIDEOMAE_STD = [0.229, 0.224, 0.225]

    def __init__(
        self,
        model_path: str,
        target: str = "ip",
        device: str = "sakura2",
        device_ids=None,
        classes_path: str | None = None,
    ):
        self.classes = self._load_classes(classes_path)
        self.runner = None

        resolved = Path(model_path)
        if resolved.exists():
            deployment = mera.load_mera_deployment(resolved, target=get_target(target))
            self.runner = deployment.get_runner(device_target=get_device_target(device), device_ids=device_ids)
            print(f"[npu_handler] loaded videomae model from {resolved} classes={len(self.classes)}")
        else:
            print(f"[npu_handler] no videomae model at {resolved}, running in placeholder mode")

    @property
    def is_loaded(self) -> bool:
        return self.runner is not None

    @staticmethod
    def _load_classes(classes_path: str | None) -> list:
        if not classes_path or not os.path.isfile(classes_path):
            return []
        with open(classes_path) as f:
            return [line.strip() for line in f if line.strip()]

    @classmethod
    def _sample_frames(cls, frames_bgr: list) -> list:
        if len(frames_bgr) <= cls.NUM_FRAMES:
            return frames_bgr
        indices = np.linspace(0, len(frames_bgr) - 1, cls.NUM_FRAMES).round().astype(int)
        return [frames_bgr[i] for i in indices]

    @classmethod
    def _preprocess(cls, frames_bgr: list) -> np.ndarray:
        mean = np.array(cls.VIDEOMAE_MEAN, dtype=np.float32)
        std = np.array(cls.VIDEOMAE_STD, dtype=np.float32)

        resized = []
        for frame_bgr in frames_bgr:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            rgb = cv2.resize(rgb, (cls.FRAME_SIZE, cls.FRAME_SIZE))
            resized.append(rgb.astype(np.float32) / 255.0)

        clip = np.stack(resized)  # (T, H, W, C)
        clip = (clip - mean) / std
        clip = clip.transpose(0, 3, 1, 2)  # (T, C, H, W)
        return np.expand_dims(clip, axis=0).astype(np.float32)  # (1, T, C, H, W)

    def infer(self, image_bgr: np.ndarray) -> dict:
        raise NotImplementedError(
            f"VideoMAEEngine requires a clip; send {{'frames_b64': [...]}} instead of 'image_b64'"
        )

    def infer_clip(self, frames_bgr: list) -> dict:
        if not frames_bgr:
            raise ValueError("empty clip")

        if self.runner is None:
            mean_bgr = frames_bgr[-1].mean(axis=(0, 1)).tolist()
            h, w = frames_bgr[-1].shape[:2]
            return {
                "mode": "placeholder",
                "outputs": {"mean_bgr": mean_bgr, "width": w, "height": h},
            }

        if len(frames_bgr) < self.NUM_FRAMES:
            return {
                "mode": "insufficient_frames",
                "outputs": {"frames_received": len(frames_bgr), "frames_needed": self.NUM_FRAMES},
            }

        sampled = self._sample_frames(frames_bgr)
        clip = self._preprocess(sampled)
        logits = self.runner.set_input(clip).run().get_outputs()[0]  # (1, num_classes)

        exp_logits = np.exp(logits - np.max(logits, axis=-1, keepdims=True))[0]
        probs = exp_logits / np.sum(exp_logits)

        k = min(5, len(probs))
        top_indices = np.argsort(probs)[::-1][:k]
        predictions = [
            {
                "label": self.classes[i] if i < len(self.classes) else str(i),
                "score": float(probs[i]),
            }
            for i in top_indices
        ]

        return {"mode": "videomae", "outputs": {"predictions": predictions}}


class YamnetEngine(LiveAudioBackend):
    def __init__(
        self,
        model_path: str,
        class_map_path: str,
        lookup_path: str,
        config_path: str,
        on_speech_detected=None,
    ):
        self.model_path = Path(model_path)
        self.class_map_path = Path(class_map_path)
        self.lookup_path = Path(lookup_path)
        self.config_path = Path(config_path)

        # Called with the block's raw audio (np.ndarray) whenever a decision
        # flags human_speech, so callers can e.g. extend a live transcription
        # segment and/or transcribe this block directly -- YamnetEngine
        # itself stays unaware of what any listener does with the signal.
        self.on_speech_detected = on_speech_detected

        self.model = None
        self.class_names: list[str] = []
        self.class_lookup = {}

        self.audio_settings: AudioSettings | None = None
        self.audio_hub: AudioHub | None = None
        self._audio_queue: queue.Queue[np.ndarray] | None = None

        self.window_samples = 0
        self.hop_samples = 0
        self.block_samples = 0
        self.windows_per_block = 0
        self.top_k = 10

        self.priority_thresholds: dict[str, float] = {}
        self.aggregation_methods: dict[str, str] = {}

        # Decoupled from priority_thresholds/aggregation_methods: Whisper
        # should fire on any window with clear speech, not on the P2
        # block-mean used for general event severity.
        self.speech_trigger_threshold = 0.3
        self.speech_class_indices: list[int] = []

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
        settings = load_yamnet_settings(self.config_path)

        self.window_samples = settings["window_samples"]
        self.hop_samples = settings["hop_samples"]
        self.block_samples = settings["block_samples"]
        self.windows_per_block = settings["windows_per_block"]
        self.top_k = settings["top_k"]
        self.priority_thresholds = settings["priority_thresholds"]
        self.aggregation_methods = settings["aggregation_methods"]
        self.speech_trigger_threshold = settings["speech_trigger_threshold"]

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

        self.speech_class_indices = [
            index
            for index, class_name in enumerate(self.class_names)
            if self.class_lookup.get(class_name) is not None
            and self.class_lookup[class_name].category == "human_speech"
        ]

        print(
            f"[npu_handler] loading YAMNet from "
            f"{self.model_path}"
        )

        self.model = tf.saved_model.load(
            str(self.model_path)
        )

        self.audio_settings = settings["audio_settings"]

        silent_waveform = np.zeros(
            self.window_samples,
            dtype=np.float32,
        )

        for _ in range(settings["warmup_runs"]):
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

        if self.audio_hub is None or self._audio_queue is None:
            raise RuntimeError("YAMNet has no shared AudioHub attached.")

        self._stop_event.clear()

        self._thread = threading.Thread(
            target=self._run_live_loop,
            name="yamnet-live-inference",
            daemon=True,
        )

        self._thread.start()

        print("[npu_handler] live YAMNet started")

    def attach_audio_hub(self, audio_hub: AudioHub) -> None:
        if self.is_running:
            raise RuntimeError("Cannot replace YAMNet's AudioHub while it is running.")
        if self.audio_settings != audio_hub.settings:
            raise ValueError("YAMNet and AudioHub audio settings do not match.")
        self.audio_hub = audio_hub
        self._audio_queue = audio_hub.subscribe()

    def stop(self) -> None:
        self._stop_event.set()

        if self._thread is not None:
            self._thread.join(timeout=3.0)

        self._thread = None

    def get_latest_result(self) -> dict:
        with self._result_lock:
            return dict(self._latest_result)

    def _run_live_loop(self) -> None:
        if self.audio_settings is None or self._audio_queue is None:
            return

        # Continuous raw-sample buffer, independent of the mic's fixed
        # hop_seconds delivery granularity. buffer_start_sample is the
        # absolute sample index (since stream start) of sample_buffer[0].
        sample_buffer = np.zeros(0, dtype=np.float32)
        buffer_start_sample = 0

        # Absolute sample index where the current block begins. Advancing
        # this by exactly self.block_samples per decision (instead of by
        # however many hops the windows happened to consume) keeps decision
        # boundaries on a fixed block_seconds grid, matching the camera's
        # non-overlapping video clips.
        block_start_sample = 0

        block_span_samples = (
            self.window_samples
            + (self.windows_per_block - 1) * self.hop_samples
        )

        total_window_count = 0
        decision_number = 0

        try:
            while not self._stop_event.is_set():
                try:
                    newest_hop = self._audio_queue.get(timeout=1.0)
                except queue.Empty:
                    continue

                sample_buffer = np.concatenate(
                    (sample_buffer, newest_hop)
                ).astype(np.float32)

                block_end_sample = (
                    block_start_sample + block_span_samples
                )

                samples_received = (
                    buffer_start_sample + len(sample_buffer)
                )

                if samples_received < block_end_sample:
                    continue

                block_offset = (
                    block_start_sample - buffer_start_sample
                )

                window_scores_list = []
                inference_ms_total = 0.0

                for window_index in range(self.windows_per_block):
                    window_start = (
                        block_offset
                        + window_index * self.hop_samples
                    )
                    window_end = window_start + self.window_samples

                    waveform = sample_buffer[window_start:window_end]

                    inference_start = time.perf_counter()

                    scores, _, _ = self.model(waveform)

                    inference_ms_total += (
                        time.perf_counter()
                        - inference_start
                    ) * 1000

                    window_scores_list.append(
                        tf.reduce_mean(scores, axis=0).numpy()
                    )

                    total_window_count += 1

                stacked_scores = np.stack(
                    window_scores_list,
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

                # Whisper trigger: max-aggregated per class, independent of
                # human_speech's P2 mean/threshold used for the detections
                # list above, so a brief clear utterance in one window still
                # fires Whisper even if the block-mean stays under 0.50.
                speech_detected = any(
                    aggregate_class_score(
                        decision_scores=stacked_scores,
                        class_index=class_index,
                        method="max",
                    )
                    >= self.speech_trigger_threshold
                    for class_index in self.speech_class_indices
                )

                decision_number += 1

                latest_result = build_yamnet_result(
                    decision_number=decision_number,
                    detections=detections,
                    speech_detected=speech_detected,
                    inference_ms=(
                        inference_ms_total
                        / self.windows_per_block
                    ),
                    total_window_count=(
                        total_window_count
                    ),
                    dropped_chunks=(
                        self.audio_hub.dropped_chunks
                    ),
                )

                with self._result_lock:
                    self._latest_result = latest_result

                # Captured before the trim below so callers get exactly the
                # audio these windows were run on -- block_span_samples
                # (~4.8s at the default config), not the nominal
                # block_seconds (5.0s), since the trailing leftover is
                # discarded unanalyzed (see the trim comment further down).
                block_audio = None
                if speech_detected:
                    block_audio = sample_buffer[
                        block_offset:block_offset + block_span_samples
                    ].astype(np.float32).copy()

                # Jump to the next block on the fixed block_samples grid.
                # The trailing (block_samples - block_span_samples)
                # leftover of this block is intentionally left unanalyzed
                # so the next block still starts exactly block_seconds
                # after this one.
                block_start_sample += self.block_samples

                trim = block_start_sample - buffer_start_sample
                if trim > 0:
                    sample_buffer = sample_buffer[trim:]
                    buffer_start_sample += trim

                if latest_result["speech_detected"] and self.on_speech_detected:
                    try:
                        self.on_speech_detected(block_audio)
                    except Exception as exc:
                        print(f"[npu_handler] speech callback error: {exc}")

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

    def infer_clip_audio(self, waveform: np.ndarray) -> dict:
        """Run YAMNet once over a whole clip's waveform, instead of the live
        loop's block-by-block windowing. Stateless and independent of the
        live loop's thread/lock state -- mirrors the vision engines' infer()
        contract (DinoEngine, InternVLEngine, etc.): one call in, one result
        dict out. Uses the same speech-detection criteria as the live loop
        (max-aggregated per-class score against speech_trigger_threshold).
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

        stacked_scores = scores.numpy()

        detections = find_detections(
            decision_scores=stacked_scores,
            class_names=self.class_names,
            class_lookup=self.class_lookup,
            priority_thresholds=self.priority_thresholds,
            aggregation_methods=self.aggregation_methods,
            top_k=self.top_k,
        )

        speech_detected = any(
            aggregate_class_score(
                decision_scores=stacked_scores,
                class_index=class_index,
                method="max",
            )
            >= self.speech_trigger_threshold
            for class_index in self.speech_class_indices
        )

        return {
            "status": "success",
            "mode": "yamnet_clip",
            "inference_ms": inference_ms,
            "speech_detected": speech_detected,
            "call_whisper": speech_detected,
            "high_priority_detected": has_high_priority_detection(detections),
            "detections": format_detections(detections),
            "timestamp": time.time(),
        }


class WhisperEngine(LiveAudioBackend):
    """Transcribe speech segments selected by YAMNet from shared live audio."""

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
        self.generate_kwargs: dict[str, str] = {}
        self.audio_settings: AudioSettings | None = None
        self.audio_hub: AudioHub | None = None
        self._audio_queue: queue.Queue[np.ndarray] | None = None

        self.pre_roll_s = 2.0
        self.post_roll_s = 1.5
        self.max_segment_s = 20.0
        self.min_segment_s = 1.0
        self.minimum_audio_level = 0.01

        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._speech_lock = threading.Lock()
        self._last_speech_at: float | None = None
        self._result_lock = threading.Lock()
        self._segment_number = 0
        self._latest_result = {
            "status": "starting",
            "mode": "live_whisper",
            "transcript": "",
        }

        # Clip mode: a separate worker thread transcribes audio clips handed
        # to it via transcribe_clip() (e.g. YAMNet-triggered blocks), fully
        # independent of the live mic loop above -- works whether or not
        # start()/stop() (live mode) has ever been called, and never blocks
        # the caller. Kept in its own result slot so clip-mode transcripts
        # don't overwrite the live loop's _latest_result.
        self._clip_queue: queue.Queue[tuple[np.ndarray, int]] = queue.Queue(maxsize=5)
        self._clip_thread: threading.Thread | None = None
        self._clip_stop_event = threading.Event()
        self._clip_result_lock = threading.Lock()
        self._clip_segment_number = 0
        self._latest_clip_result = {
            "status": "starting",
            "mode": "clip_whisper",
            "transcript": "",
        }

        self._load(warmup=warmup, warmup_duration_s=warmup_duration_s)

        if self.is_loaded:
            self._clip_thread = threading.Thread(
                target=self._run_clip_worker,
                name="whisper-clip-worker",
                daemon=True,
            )
            self._clip_thread.start()

    @property
    def is_loaded(self) -> bool:
        return self.pipeline is not None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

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

        if warmup and warmup_duration_s > 0:
            try:
                whisper_transcribe(
                    self.pipeline,
                    self.generate_kwargs,
                    np.zeros(round(sample_rate * warmup_duration_s), dtype=np.float32),
                )
            except Exception as exc:
                print(f"[npu_handler] Whisper warm-up warning: {exc}")
        print("[npu_handler] Whisper loaded")

    def attach_audio_hub(self, audio_hub: AudioHub) -> None:
        if self.is_running:
            raise RuntimeError("Cannot replace Whisper's AudioHub while it is running.")
        if self.audio_settings != audio_hub.settings:
            raise ValueError("Whisper and AudioHub audio settings do not match.")
        self.audio_hub = audio_hub
        self._audio_queue = audio_hub.subscribe()

    def notify_speech_detected(self) -> None:
        with self._speech_lock:
            self._last_speech_at = time.monotonic()

    def start(self) -> None:
        if not self.is_loaded:
            print("[npu_handler] Whisper not loaded; live transcription will not start")
            return
        if self.is_running:
            return
        if self.audio_hub is None or self._audio_queue is None:
            raise RuntimeError("Whisper has no shared AudioHub attached.")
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

    def _run_live_loop(self) -> None:
        if self.audio_settings is None or self._audio_queue is None:
            return

        hop_s = self.audio_settings.hop_seconds
        pre_roll: deque[np.ndarray] = deque(maxlen=max(1, round(self.pre_roll_s / hop_s)))
        segment: list[np.ndarray] = []

        while not self._stop_event.is_set():
            try:
                hop = self._audio_queue.get(timeout=1.0)
            except queue.Empty:
                continue

            now = time.monotonic()
            with self._speech_lock:
                last_speech_at = self._last_speech_at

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
                    with self._speech_lock:
                        if self._last_speech_at == last_speech_at:
                            self._last_speech_at = None
                    pre_roll.clear()
                    continue

            if not segment:
                pre_roll.append(hop)

        if segment and len(segment) * hop_s >= self.min_segment_s:
            self._finalize_segment(segment, len(segment) * hop_s)

    def _finalize_segment(self, chunks: list[np.ndarray], duration_s: float) -> None:
        audio = np.concatenate(chunks).astype(np.float32)
        self._segment_number += 1
        result = self._process_clip(
            audio,
            mode="live_whisper",
            extra={"segment_number": self._segment_number, "duration_s": duration_s},
        )
        with self._result_lock:
            self._latest_result = result

    def transcribe_clip(self, audio: np.ndarray) -> None:
        """Queue a completed audio clip (e.g. a YAMNet-flagged block) for
        transcription on the dedicated clip worker thread. Non-blocking and
        independent of live mode -- works as soon as the model is loaded,
        whether or not start() has been called. Silently drops the clip if
        the worker is backlogged, so a slow Whisper never stalls the caller
        (YAMNet's block loop).
        """
        if not self.is_loaded:
            return
        self._clip_segment_number += 1
        try:
            self._clip_queue.put_nowait((audio.astype(np.float32), self._clip_segment_number))
        except queue.Full:
            print("[npu_handler] Whisper clip queue full, dropping clip")

    def _run_clip_worker(self) -> None:
        while not self._clip_stop_event.is_set():
            try:
                audio, clip_number = self._clip_queue.get(timeout=1.0)
            except queue.Empty:
                continue

            result = self._process_clip(
                audio,
                mode="clip_whisper",
                extra={"clip_number": clip_number, "duration_s": len(audio) / self.audio_settings.sample_rate},
            )
            with self._clip_result_lock:
                self._latest_clip_result = result

    def stop_clip_worker(self) -> None:
        self._clip_stop_event.set()
        if self._clip_thread is not None:
            self._clip_thread.join(timeout=3.0)
        self._clip_thread = None

    def get_latest_clip_result(self) -> dict:
        with self._clip_result_lock:
            return dict(self._latest_clip_result)

    def _process_clip(self, audio: np.ndarray, mode: str, extra: dict) -> dict:
        level = audio_level(audio)
        base_result = {
            "mode": mode,
            "audio_level": level,
            "timestamp": time.time(),
            **extra,
        }
        if level < self.minimum_audio_level:
            return {**base_result, "status": "skipped_silence", "transcript": ""}

        started = time.perf_counter()
        try:
            transcript = whisper_transcribe(self.pipeline, self.generate_kwargs, audio)
            result = {
                **base_result,
                "status": "running",
                "transcript": transcript,
                "inference_ms": (time.perf_counter() - started) * 1000,
            }
            print(f"[npu_handler] Whisper transcript: {transcript}")

            if transcript and self.classifier is not None:
                time.sleep(self.npu_release_delay_s)
                result["classification"] = classify_with_alert(self.classifier, transcript, self.alert_threshold)
            return result
        except Exception as exc:
            print(f"[npu_handler] Whisper error: {exc}")
            return {**base_result, "status": "error", "message": str(exc), "transcript": ""}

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

# Both consumers subscribe before capture starts, ensuring they receive the
# same microphone hops and never contend for the physical input device.
audio_settings = yamnet_engine.audio_settings or whisper_engine.audio_settings
audio_hub = AudioHub(audio_settings) if audio_settings is not None else None
if audio_hub is not None:
    if yamnet_engine.is_loaded:
        yamnet_engine.attach_audio_hub(audio_hub)
    if whisper_engine.is_loaded:
        whisper_engine.attach_audio_hub(audio_hub)

def _on_speech_detected(block_audio: np.ndarray | None) -> None:
    # Existing live path: unchanged, still just a timing signal.
    whisper_engine.notify_speech_detected()
    # New clip path: transcribe the exact block YAMNet just analyzed,
    # independent of whether live mode is running.
    if block_audio is not None:
        whisper_engine.transcribe_clip(block_audio)


yamnet_engine.on_speech_detected = _on_speech_detected

# image model
engines: dict[str, InferenceBackend] = {
    "/infer/dino": DinoEngine(DINO_MODEL_PATH, target_str=DINO_TARGET, device_str=DINO_DEVICE),
    "/infer/internvl": InternVLEngine(
        VISION_MODEL_PATH,
        EMBED_MODEL_PATH,
        MLP_MODEL_PATH,
        LANGUAGE_MODEL_PATH,
        target=INTERNVL_TARGET,
        device=INTERNVL_DEVICE,
    ),
    "/infer/videomae": VideoMAEEngine(
        VIDEOMAE_MODEL_PATH,
        target=VIDEOMAE_TARGET,
        device=VIDEOMAE_DEVICE,
        classes_path=VIDEOMAE_CLASSES_PATH,
    ),
}

# Continuous background engines, keyed by path like `engines` but polled with
# GET instead of dispatched with POST -- there's no per-request image, so the
# route just reports whatever the background thread most recently decided.
live_engines: dict[str, LiveAudioBackend] = {
    "/audio/yamnet": yamnet_engine,
    "/audio/whisper": whisper_engine,
}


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

        if self.path == "/audio/whisper/events":
            body = json.dumps(whisper_engine.get_latest_clip_result()).encode("utf-8")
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

    def do_POST(self):
        engine = engines.get(self.path)
        if engine is None:
            self.send_response(404)
            self.end_headers()
            return

        length = int(self.headers.get("Content-Length", 0))
        try:
            payload = json.loads(self.rfile.read(length))
            extra_kwargs = {}
            if isinstance(engine, InternVLEngine) and "text" in payload:
                extra_kwargs["text"] = payload["text"]
            if isinstance(engine, DinoEngine):
                if "point" in payload:
                    extra_kwargs["point"] = tuple(payload["point"])
                if "model_flags" in payload:
                    extra_kwargs["model_flags"] = payload["model_flags"]
                if "query_image_b64" in payload:
                    extra_kwargs["query_image_bgr"] = self._decode_image(payload["query_image_b64"])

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
    set_status("running", models_loaded=loaded)

    for engine in live_engines.values():
        engine.start()

    if audio_hub is not None and any(engine.is_loaded for engine in live_engines.values()):
        audio_hub.start()

    server = HTTPServer(("0.0.0.0", SERVICE_PORT), Handler)
    print(
        f"[npu_handler] listening on :{SERVICE_PORT} "
        "(POST /infer/dino, POST /infer/internvl, POST /infer/videomae, "
        "GET /audio/yamnet, GET /audio/whisper, GET /audio/whisper/events)"
    )
    try:
        server.serve_forever()
    finally:
        server.server_close()
        for engine in live_engines.values():
            engine.stop()
        whisper_engine.stop_clip_worker()
        if audio_hub is not None:
            audio_hub.stop()


if __name__ == "__main__":
    main()
