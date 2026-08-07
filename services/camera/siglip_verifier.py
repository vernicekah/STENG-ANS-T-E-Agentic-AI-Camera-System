"""
SigLIP-based second-pass verifier for the background-subtraction detector.

The detector's alerts are just "this contour has been static and the right
size for N frames" -- it has no idea what's actually in the box. This module
crops the alerted region out of the real frame and zero-shot classifies it
against a small set of text prompts, so we can reject alerts that are really
a person standing still, or sensor noise on a blank wall (see video7 in the
ABODA set), while keeping ones that look like a left-behind bag/box.

Uses SigLIP (sigmoid loss) instead of CLIP's softmax contrastive loss, so
each prompt gets an independent, calibrated probability instead of one that's
forced to sum to 1 across the prompt set.
"""

from dataclasses import dataclass, field
import cv2
import numpy as np
import torch
from transformers import AutoModel, AutoProcessor
from PIL import Image


# Alternate prompt set for a coarser suspicious/not-suspicious framing, e.g.:
#   SiglipVerifierConfig(prompts=SUSPICIOUS_PROMPTS, accept_label="suspicious")
# "accepted" then means SigLIP thinks the crop looks suspicious.
SUSPICIOUS_PROMPTS = {
    "suspicious": "a photo of an unattended bag, box, backpack, or suitcase left alone on the ground",
    "not_suspicious": "a photo of a person, or an empty wall, floor, or background with no object",
}


@dataclass
class SiglipVerifierConfig:
    device: str = "cpu"
    model_name: str = "google/siglip-base-patch16-224"
    # padding (px) added around the detector's bbox before cropping, so the
    # model sees some context instead of a tight, texture-less crop
    context_padding: int = 20
    # prompts to score the crop against; label -> phrase
    prompts: dict = field(default_factory=lambda: {
        "object": "a photo of a bag, box, backpack, or suitcase left on the ground",
        "person": "a photo of a person",
        "background": "a photo of an empty wall, floor, or background with no object",
    })
    # which prompt label counts as a surviving alert
    accept_label: str = "object"
    # only accept_label wins with this or more confidence does the alert survive.
    # SigLIP's sigmoid scores run much lower than CLIP's softmax ones -- even a
    # clean, unambiguous match rarely clears ~0.3, and on real detector crops
    # (small, cluttered, oddly cropped) a correctly-identified "object" typically
    # scores ~0.02-0.08 while person/background land ~1e-4. 0.5 (CLIP-scale)
    # would never accept anything; tune this against your own footage.
    accept_threshold: float = 0.02


class SiglipVerifier:
    def __init__(self, cfg: SiglipVerifierConfig = None):
        self.cfg = cfg or SiglipVerifierConfig()
        self.processor = AutoProcessor.from_pretrained(self.cfg.model_name)
        self.model = AutoModel.from_pretrained(self.cfg.model_name).to(self.cfg.device).eval()
        self.labels = list(self.cfg.prompts.keys())

        # SigLIP was trained with padding="max_length" -- keep that at inference too
        text_inputs = self.processor(
            text=[self.cfg.prompts[l] for l in self.labels],
            padding="max_length",
            return_tensors="pt",
        ).to(self.cfg.device)
        with torch.no_grad():
            # get_text_features() already returns the pooled embedding tensor
            # directly (unlike calling .text_model(...) for the raw model
            # output, which would wrap it in an object with .pooler_output)
            text_features = self.model.get_text_features(**text_inputs)
            self.text_features = text_features / text_features.norm(p=2, dim=-1, keepdim=True)

    def _crop(self, frame_bgr: np.ndarray, bbox: tuple) -> np.ndarray:
        x, y, w, h = bbox
        p = self.cfg.context_padding
        H, W = frame_bgr.shape[:2]
        x0, y0 = max(0, x - p), max(0, y - p)
        x1, y1 = min(W, x + w + p), min(H, y + h + p)
        return frame_bgr[y0:y1, x0:x1]

    def classify(self, frame_bgr: np.ndarray, bbox: tuple) -> dict:
        """
        Returns {"label": str, "scores": {label: prob}, "accepted": bool}.
        "accepted" means the top-scoring label is accept_label and its score
        clears accept_threshold. Unlike CLIP's softmax, each score here is an
        independent sigmoid probability, not a distribution over labels.
        """
        crop = self._crop(frame_bgr, bbox)
        if crop.size == 0:
            return {"label": None, "scores": {}, "accepted": False}

        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        image_inputs = self.processor(
            images=Image.fromarray(crop_rgb), return_tensors="pt"
        ).to(self.cfg.device)

        with torch.no_grad():
            image_features = self.model.get_image_features(**image_inputs)
            image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)

            logit_scale = self.model.logit_scale.to(image_features.device)
            logit_bias = self.model.logit_bias.to(image_features.device)
            logits = image_features @ self.text_features.T * logit_scale.exp() + logit_bias
            probs = torch.sigmoid(logits)[0]

        scores = {label: p.item() for label, p in zip(self.labels, probs)}
        top_label = max(scores, key=scores.get)
        accepted = top_label == self.cfg.accept_label and scores[top_label] >= self.cfg.accept_threshold
        return {"label": top_label, "scores": scores, "accepted": accepted}
