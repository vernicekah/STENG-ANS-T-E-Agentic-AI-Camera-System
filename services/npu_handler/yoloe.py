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
        self.classes = classes or DEFAULT_CLASSES

        resolved = Path(model_path)
        if resolved.exists():
            from ultralytics import YOLOE

            self.model = YOLOE(str(resolved))
            # YOLOE is prompt-based: without this, predict() returns numeric
            # placeholder labels ("0", "1", ...) instead of real class names.
            self.model.set_classes(self.classes, self.model.get_text_pe(self.classes))
            print(f"[npu_handler] loaded yoloe model from {resolved.resolve()} (classes={self.classes})")
        else:
            print(f"[npu_handler] no yoloe model at {resolved}, running in placeholder mode")

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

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
