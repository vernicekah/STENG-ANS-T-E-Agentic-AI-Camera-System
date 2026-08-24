"""
VideoMAE action-recognition engine for the /infer/videomae route.

This is "videomaeV2" -- a plain torch.onnx.export (see models/videomaeV2/
export_videomae_onnx.py) of the fine-tuned 8-class (arson/explosion/fall/
fight/normal/roadaccidents/run/shoot) checkpoint, keeping VideoMAE's original Conv3d
patch embedding (a rank-5 `pixel_values` input: batch x frames x channels x
H x W). MERA's Sakura II compiler can only handle 4D tensors, so this model
can't be deployed to the NPU at all -- it crashes the compiler frontend
outright ("Could not find layout value H in layout abcde"), not just an
accuracy bug a rewrite could fix. A Conv3d->Conv2d rewrite (like the one
used elsewhere for VideoMAE-on-Sakura deployments) would remove the rank-5
tensor and let it compile, but isn't done here -- ONNX Runtime has no such
restriction, so this just runs the model on CPU as-is.
"""

import json
import os
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from transformers import VideoMAEImageProcessor

# Match the thread cap main.py sets for every onnxruntime session in this
# process -- see NPU_HANDLER_THREADS in main.py for why (torch/tensorflow/
# onnxruntime all default to one worker thread per core, and uncapped that's
# 3x oversubscription with all three loaded together).
_NPU_HANDLER_THREADS = int(os.environ.get("NPU_HANDLER_THREADS", "4"))


def _ort_session_options() -> ort.SessionOptions:
    options = ort.SessionOptions()
    options.intra_op_num_threads = _NPU_HANDLER_THREADS
    options.inter_op_num_threads = _NPU_HANDLER_THREADS
    return options


class VideoMAECpuEngine:
    """CPU (ONNX Runtime) VideoMAE inference. Implements the InferenceBackend
    interface (is_loaded / infer / infer_clip) used by main.py's do_POST dispatch.
    """

    NUM_FRAMES = 8
    # HF model id used only to load the matching image processor (resize/crop/
    # normalize) -- the classification weights come from model_path.
    PREPROCESSOR_MODEL_ID = "MCG-NJU/videomae-base-finetuned-kinetics"
    NORMAL_LABEL = "normal"

    def __init__(self, model_path: str, classes_path: str | None = None, alert_threshold: float = 0.3):
        self.classes = self._load_classes(classes_path)
        self.alert_threshold = alert_threshold
        self.session = None
        self.processor = None
        self._input_name = None

        resolved = Path(model_path)
        if resolved.exists():
            self.session = ort.InferenceSession(
                str(resolved), sess_options=_ort_session_options(), providers=["CPUExecutionProvider"]
            )
            self._input_name = self.session.get_inputs()[0].name
            self.processor = VideoMAEImageProcessor.from_pretrained(self.PREPROCESSOR_MODEL_ID)
            print(f"[npu_handler] loaded videomae model from {resolved} classes={self.classes}")
        else:
            print(f"[npu_handler] no videomae model at {resolved}, running in placeholder mode")

    @property
    def is_loaded(self) -> bool:
        return self.session is not None

    @staticmethod
    def _load_classes(classes_path: str | None) -> list:
        if not classes_path:
            return []
        path = Path(classes_path)
        if not path.exists():
            return []
        if path.suffix == ".json":
            labels = json.loads(path.read_text())
            return [labels[str(i)] for i in range(len(labels))]
        return [line.strip() for line in path.read_text().splitlines() if line.strip()]

    @classmethod
    def _sample_frames(cls, frames_bgr: list) -> list:
        if len(frames_bgr) <= cls.NUM_FRAMES:
            return frames_bgr
        indices = np.linspace(0, len(frames_bgr) - 1, cls.NUM_FRAMES).round().astype(int)
        return [frames_bgr[i] for i in indices]

    def _preprocess(self, frames_bgr: list) -> np.ndarray:
        rgb = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames_bgr]
        inputs = self.processor(rgb, return_tensors="np")
        return inputs["pixel_values"].astype(np.float32)  # (1, T, 3, H, W)

    def infer(self, image_bgr: np.ndarray) -> dict:
        raise NotImplementedError(
            f"VideoMAECpuEngine requires a clip; send {{'frames_b64': [...]}} instead of 'image_b64'"
        )

    def infer_clip(self, frames_bgr: list, **kwargs) -> dict:
        if not frames_bgr:
            raise ValueError("empty clip")

        if not self.is_loaded:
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
        pixel_values = self._preprocess(sampled)
        logits = self.session.run(None, {self._input_name: pixel_values})[0][0]

        exp_logits = np.exp(logits - np.max(logits))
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

        # Below alert_threshold, the top class isn't confident enough to act
        # on -- fall back to "normal" (promoted to the front, using its own
        # actual score rather than the fallen-through top score) instead of
        # reporting a low-confidence action label as if it were a real event.
        if (
            predictions
            and predictions[0]["score"] < self.alert_threshold
            and predictions[0]["label"] != self.NORMAL_LABEL
            and self.NORMAL_LABEL in self.classes
        ):
            normal_idx = self.classes.index(self.NORMAL_LABEL)
            normal_prediction = {"label": self.NORMAL_LABEL, "score": float(probs[normal_idx])}
            rest = [p for p in predictions if p["label"] != self.NORMAL_LABEL]
            predictions = [normal_prediction] + rest[: k - 1]

        return {"mode": "videomae", "outputs": {"predictions": predictions}}
