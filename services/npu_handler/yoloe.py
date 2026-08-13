import base64
from pathlib import Path

import cv2
import numpy as np

# Security-relevant subset rather than full COCO-80: fewer false positives,
# faster, and aligned with the unattended-object / threat-detection theme
# already in this codebase (see event_handler's BASELINE_PROMPTS).
DEFAULT_CLASSES = [
    "person", "backpack", "bag", "handbag", "suitcase", "knife", "gun", "phone",
]


class YOLOEEngine:
    """Open-vocabulary detection/segmentation via Ultralytics YOLOE.

    Unlike the other engines here, this runs as a plain PyTorch model (no
    MERA NPU compilation) -- ultralytics handles preprocessing/postprocessing
    internally, so this class is mostly a thin adapter to the InferenceBackend
    interface used by main.py's do_POST dispatch. Falls back to placeholder
    mode if the checkpoint isn't mounted.
    """

    def __init__(self, model_path: str, conf: float = 0.25, classes: list = None):
        self.conf = conf
        self.model = None
        self.model_path = None
        self.classes = classes or DEFAULT_CLASSES
        self._load_model(model_path)

    def _load_model(self, model_path: str):
        """Load (or reload) a YOLOE checkpoint and re-apply self.classes.

        Ultralytics' YOLOE() constructor infers the model architecture
        (v8s-seg, 11m, ...) from the checkpoint file itself, so swapping
        variants is just pointing this at a different .pt -- no code change.
        Leaves self.model/self.model_path untouched (still whatever was
        loaded before, possibly None) if the checkpoint isn't there, so a
        failed swap doesn't leave the engine in a half-loaded state.
        """
        resolved = Path(model_path)
        if not resolved.exists():
            print(f"[npu_handler] no yoloe model at {resolved}, running in placeholder mode")
            return

        from ultralytics import YOLOE

        model = YOLOE(str(resolved))
        # YOLOE is prompt-based: without this, predict() returns numeric
        # placeholder labels ("0", "1", ...) instead of real class names.
        model.set_classes(self.classes, model.get_text_pe(self.classes))
        self.model = model
        self.model_path = str(resolved.resolve())
        print(f"[npu_handler] loaded yoloe model from {self.model_path} (classes={self.classes})")

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def set_model(self, model_path: str):
        """Swap the underlying checkpoint at runtime, e.g. yoloe-v8s-seg.pt
        -> a yoloe-11 variant, without restarting npu_handler. Re-applies
        the current class prompts to the newly loaded model so detection
        vocabulary is unaffected by the swap.
        """
        before = self.model_path
        self._load_model(model_path)
        if self.model_path == before:
            raise FileNotFoundError(f"no yoloe checkpoint at {model_path}")

    def set_classes(self, classes: list):
        """Swap the open-vocabulary prompt set at runtime.

        Cheap relative to a checkpoint reload: only recomputes text-prompt
        embeddings for the new class list (get_text_pe), doesn't touch the
        vision backbone weights. Lets a caller redirect what yoloe looks for
        (e.g. add "fire", drop "phone") without restarting npu_handler.
        """
        if not classes:
            raise ValueError("classes must be a non-empty list")
        self.classes = list(classes)
        if self.is_loaded:
            self.model.set_classes(self.classes, self.model.get_text_pe(self.classes))
            print(f"[npu_handler] yoloe classes updated to {self.classes}")

    def infer(self, image_bgr: np.ndarray, conf: float = None, model_flags=None) -> dict:
        if not self.is_loaded:
            mean_bgr = image_bgr.mean(axis=(0, 1)).tolist()
            h, w = image_bgr.shape[:2]
            return {
                "mode": "placeholder",
                "outputs": {"mean_bgr": mean_bgr, "width": w, "height": h},
            }

        result = self.model.predict(image_bgr, conf=conf or self.conf, verbose=False)[0]

        detections = []
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            cls_id = int(box.cls[0])
            detections.append({
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "class_id": cls_id,
                "class_name": result.names.get(cls_id, str(cls_id)),
                "confidence": float(box.conf[0]),
            })

        overlay = result.plot()  # BGR annotated frame (boxes/masks/labels)
        ok, buf = cv2.imencode(".jpg", overlay)
        overlay_b64 = base64.b64encode(buf.tobytes()).decode("ascii") if ok else None

        return {
            "mode": "yoloe",
            "outputs": {"detections": detections},
            "overlay_b64": overlay_b64,
        }

    def infer_clip(self, frames_bgr: list, **kwargs) -> dict:
        if not frames_bgr:
            raise ValueError("empty clip")
        return {
            "mode": "yoloe_clip",
            "frames": [self.infer(frame, **kwargs) for frame in frames_bgr],
        }
