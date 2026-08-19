"""
X-CLIP zero-shot action-recognition engine for the /infer/xclip route.

Unlike VideoMAE (fine-tuned, closed label set, runs two-stage CPU+NPU), X-CLIP
is HuggingFace's off-the-shelf microsoft/xclip-base-patch32: it scores a clip
against arbitrary text prompts via CLIP-style contrastive similarity, so
adding/changing classes is just an edit to config.cfg, no retraining or NPU
recompilation. Runs on CPU/GPU through transformers -- there is no MERA/NPU
deployment for it.
"""

import os

import cv2
import numpy as np
import torch
from transformers import XCLIPProcessor, XCLIPModel

# Match the thread cap main.py sets for the other frameworks it loads
# alongside torch in this process -- see NPU_HANDLER_THREADS in main.py.
torch.set_num_threads(int(os.environ.get("NPU_HANDLER_THREADS", "4")))


DEFAULT_PROMPTS = {
    "fall": "a person in the act of falling, off-balance",
    "fight": "two people struggling or grappling",
    "run": "a person running",
    "shoot": "a person holding a gun",
    "throw": "a person throwing something",
}


class XClipEngine:
    """Zero-shot clip classification via X-CLIP. Implements the InferenceBackend
    interface (is_loaded / infer / infer_clip) used by main.py's do_POST dispatch.
    """

    def __init__(self, model_id: str = "microsoft/xclip-base-patch32", device: str = "cpu", prompts: dict = None):
        self.device = device
        self.prompts = prompts or DEFAULT_PROMPTS
        self.labels = list(self.prompts.keys())
        self.processor = None
        self.model = None
        self.num_frames = None

        try:
            self.processor = XCLIPProcessor.from_pretrained(model_id)
            self.model = XCLIPModel.from_pretrained(model_id).to(device).eval()
            self.num_frames = self.model.config.vision_config.num_frames
            print(f"[npu_handler] loaded xclip model {model_id} (num_frames={self.num_frames}, labels={self.labels})")
        except Exception as exc:
            print(f"[npu_handler] failed to load xclip model {model_id} ({exc}), running in placeholder mode")

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def _sample_frames(self, frames_bgr: list) -> list:
        indices = np.linspace(0, len(frames_bgr) - 1, self.num_frames).round().astype(int)
        return [frames_bgr[i] for i in indices]

    def infer(self, image_bgr: np.ndarray) -> dict:
        raise NotImplementedError(
            f"XClipEngine requires a clip; send {{'frames_b64': [...]}} instead of 'image_b64'"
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

        sampled = self._sample_frames(frames_bgr)
        rgb = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in sampled]

        inputs = self.processor(
            text=list(self.prompts.values()), videos=[rgb], return_tensors="pt", padding=True
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            probs = self.model(**inputs).logits_per_video.softmax(dim=1)[0]

        scores = {label: float(p) for label, p in zip(self.labels, probs)}
        top_label = max(scores, key=scores.get)

        return {"mode": "xclip", "outputs": {"label": top_label, "scores": scores}}
