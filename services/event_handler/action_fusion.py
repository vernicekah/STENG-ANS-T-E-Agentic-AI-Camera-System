"""action_fusion.py: combine videomae + xclip's per-clip results into one
rolling verdict.

Calibrated (2nd pass) against a proper labeled holdout set -- 617 clips
across arson/explosion/fall/fight/normal/roadaccidents/run/shoot, each
pre-segmented to ~2-5s (matching real camera clip length), never used to
build the gates below. Supersedes an earlier calibration pass built from
XD-Violence movie clips (long, heavily-edited footage), which did not
transfer here -- see the conversation this was built from for the
before/after numbers, no separate write-up exists yet.

Camera fires one motion-centered clip every CLIP_DURATION_SEC (see
services/camera/config.cfg) continuously, forever -- there's no "whole
clip" to normalize a fraction against like the offline action_pipeline_eval
chunking did. This can keep a trailing window of the last WINDOW clips'
results per camera and recompute the verdict after every new one; the
holdout set's clips are independent (not a real temporal sequence), so its
window-level gates were derived by bootstrapping: repeatedly sampling
WINDOW clips from a class (with replacement if needed) to approximate what
a real trailing window would look like if that many same-class events
happened in a row, then sweeping frac/score(or margin) thresholds for the
tightest combo holding false-positive rate <= 2% against everything else.

WINDOW defaults to 1 -- each verdict is decided purely from the current
clip, no temporal smoothing. With WINDOW == 1 the per-class `frac` gates
degenerate to a boolean ("did this clip's top-1 land on the class"), so
only the score/margin gates and the MIN_SCORE floor still bite, and the
<=2% FPR the bootstrap targeted no longer holds -- a single noisy clip can
now carry a verdict. Set ACTION_FUSION_WINDOW > 1 to restore the trailing
window (6 ~= 30s at the default 5s/clip) and its calibrated behaviour.

Usage (from npu_worker, after both engine calls for kind=="clip"):

    fusion = get_fusion(camera_id)          # camera_id may be None -- single shared window then
    verdict = fusion.update(videomae_result, xclip_result)
    if verdict["predicted_class"] != "normal":
        ...

Calibration status per class (see EQUIV / XC_GATES / VM_GATES / TRUST_VM):
  - Both engines are now gated per class (frac + a confidence measure --
    margin-over-runnerup for xclip, raw score for videomae, since xclip's
    zero-shot scores aren't calibrated to compare directly against
    videomae's classifier softmax).
  - Once gated, videomae's signal dominates almost every class on the
    holdout (92-100% recall at <=2% FPR for fire_explosion/fall/fight/
    crash) -- the opposite of what the first XD-Violence-based pass found,
    where xclip looked stronger on fall/crash. That was an artifact of
    calibrating on noisy, multi-minute movie clips; the holdout's short,
    clean clips (closer to what the camera actually produces) favor
    videomae's fine-tuned 8-class checkpoint.
  - shoot and run: both engines are weak (videomae ~24%/~4% recall, xclip
    ~15%/~10%) -- neither is trustworthy here yet. Contributes what little
    signal exists, weighted toward whichever side measured (slightly)
    better, but don't expect this pipeline to reliably catch either.
  - normal: not gated at all -- both models default to "normal" under
    uncertainty regardless of actual content, so it is never scored as a
    positive detection here. The verdict falls back to "normal" only when
    nothing else clears its gate/threshold, i.e. by absence, not by vote.
"""

import os
from collections import deque

# Trailing clips kept per camera. 1 (default) = decide each verdict from the
# current clip alone, no temporal smoothing. Raise via ACTION_FUSION_WINDOW
# (6 ~= 30s at the default 5s/clip) to restore the bootstrapped window gates.
WINDOW = max(1, int(os.environ.get("ACTION_FUSION_WINDOW", "1")))

# Collapse both engines' label vocabularies onto one taxonomy so their
# per-class shares can be combined -- videomae's 8-class checkpoint and
# xclip's zero-shot prompt set don't line up 1:1.
EQUIV = {
    "fall": "fall", "fight": "fight", "run": "run", "shoot": "shoot", "normal": "normal",
    "explosion": "fire_explosion", "fire": "fire_explosion", "arson": "fire_explosion",
    "roadaccidents": "crash", "crash": "crash",
}

CLASSES = ("normal", "fight", "shoot", "fall", "run", "fire_explosion", "crash")

# xclip's vote for a class only counts if its trailing-window behavior
# clears both bars -- otherwise treated as noise and zeroed. frac = share of
# the window that top-1'd this label; margin = mean(top_score - runnerup
# score) on the chunks that did. Bootstrapped against the 617-clip holdout
# (see module docstring) -- FPR figures are against a bootstrap sample of
# all other classes combined, not one specific negative class.
XC_GATES = {
    "fire_explosion": {"frac": 0.20, "margin": 0.35},  # recall ~47%, FPR ~1.2%
    "fall":           {"frac": 0.55, "margin": 0.00},  # recall ~80%, FPR ~1.8%
    "fight":          {"frac": 0.20, "margin": 0.00},  # recall ~10%, FPR ~0.5%
    "shoot":          {"frac": 0.35, "margin": 0.20},  # recall ~15%, FPR ~2.0%
    "crash":          {"frac": 0.55, "margin": 0.35},  # recall ~82%, FPR ~1.8%
    "run":            {"frac": 0.35, "margin": 0.00},  # recall ~10%, FPR ~0.5%
    "normal":         None,  # excluded entirely -- see module docstring
}

# Same idea as XC_GATES but for videomae's own vote -- gated by frac + raw
# per-chunk score directly, since videomae has no runner-up-margin concept
# the same way xclip's zero-shot scoring does. Bootstrapped the same way.
VM_GATES = {
    "fire_explosion": {"frac": 0.20, "score": 0.25},  # recall ~100%, FPR ~2.0%
    "fall":           {"frac": 0.00, "score": 0.05},  # recall ~100%, FPR ~0.5%
    "fight":          {"frac": 0.20, "score": 0.00},  # recall ~96%,  FPR ~0.2%
    "shoot":          {"frac": 0.20, "score": 0.30},  # recall ~24%,  FPR ~1.0%
    "crash":          {"frac": 0.20, "score": 0.35},  # recall ~92%,  FPR ~0.8%
    "run":            {"frac": 0.20, "score": 0.00},  # recall ~4%,   FPR ~0.2%
    "normal":         None,
}

# A predicted class must clear this combined score to win over the "normal"
# fallback. Without it, a class can win the argmax off a single stray
# high-confidence chunk in an otherwise calm window even after gating.
MIN_SCORE = 0.15

# Weight given to videomae vs. (gated) xclip when fusing each class' share.
# 1.0 = videomae only, 0.0 = xclip only. Set from each engine's *gated*
# recall/FPR on the holdout (see VM_GATES/XC_GATES docstrings above) --
# videomae wins clearly on fire_explosion/fall/fight/crash, so it gets most
# of the weight there; shoot/run are weak on both sides and split close to
# even. "normal" is irrelevant since it's never scored.
TRUST_VM = {
    "normal": 0.5,
    "fight": 0.9,             # videomae 96% vs xclip 10% gated recall
    "fire_explosion": 0.75,   # videomae 100% vs xclip 47%
    "fall": 0.75,             # videomae 100% vs xclip 80% -- both good, lean videomae
    "crash": 0.6,             # videomae 92% vs xclip 82% -- closer, keep xclip meaningful
    "shoot": 0.6,             # both weak (24% vs 15%) -- slight videomae lean
    "run": 0.4,               # both weak (4% vs 10%) -- slight xclip lean
}


def _top_prediction(engine_result):
    """(label, score) from either engine's raw npu_handler response, or
    (None, None) if the call errored/placeholder'd.
    """
    outputs = (engine_result or {}).get("outputs", {})
    if "predictions" in outputs:  # videomae
        preds = outputs["predictions"]
        return (preds[0]["label"], preds[0]["score"]) if preds else (None, None)
    if "label" in outputs:  # xclip
        label = outputs["label"]
        return label, outputs.get("scores", {}).get(label)
    return None, None


def _xclip_margin(xclip_result):
    scores = (xclip_result or {}).get("outputs", {}).get("scores")
    if not scores:
        return None
    ranked = sorted(scores.values(), reverse=True)
    return ranked[0] - (ranked[1] if len(ranked) > 1 else 0)


class ActionFusion:
    """Rolling per-camera fusion of videomae + xclip clip results. Not
    thread-safe -- one instance per camera, called from a single worker
    (matches npu_worker's current single-threaded consumption).
    """

    def __init__(self, window=WINDOW):
        self._window = deque(maxlen=window)

    def update(self, videomae_result, xclip_result):
        """Feed this clip's engine results in, return the fused verdict over
        the trailing window (which is just this clip when WINDOW == 1).
        """
        vm_label, vm_score = _top_prediction(videomae_result)
        xc_label, xc_score = _top_prediction(xclip_result)
        xc_margin = _xclip_margin(xclip_result)

        self._window.append({
            "vm_label": EQUIV.get(vm_label), "vm_score": vm_score,
            "xc_label": EQUIV.get(xc_label), "xc_score": xc_score, "xc_margin": xc_margin,
        })

        n = len(self._window)
        vm_raw = {c: [] for c in CLASSES}  # scores, pre-gate
        xc_raw = {c: [] for c in CLASSES}  # (score, margin) pairs, pre-gate

        for entry in self._window:
            if entry["vm_label"] in vm_raw:
                vm_raw[entry["vm_label"]].append(entry["vm_score"] or 0)
            if entry["xc_label"] in xc_raw:
                xc_raw[entry["xc_label"]].append((entry["xc_score"] or 0, entry["xc_margin"] or 0))

        vm_share = {}
        for c in CLASSES:
            hits = vm_raw[c]
            gate = VM_GATES.get(c)
            if gate is None:
                vm_share[c] = sum(hits) / n
                continue
            frac = len(hits) / n
            avg_score = sum(hits) / len(hits) if hits else 0
            passes = frac >= gate["frac"] and avg_score >= gate["score"]
            vm_share[c] = (sum(hits) / n) if passes else 0.0

        xc_share = {}
        for c in CLASSES:
            hits = xc_raw[c]
            gate = XC_GATES.get(c)
            if gate is None:
                # no calibrated gate -- contribute ungated (still divided by
                # the full window so a single stray hit stays small)
                xc_share[c] = sum(s for s, _ in hits) / n
                continue
            frac = len(hits) / n
            margin = sum(m for _, m in hits) / len(hits) if hits else 0
            passes = frac >= gate["frac"] and (gate["margin"] is None or margin >= gate["margin"])
            xc_share[c] = (sum(s for s, _ in hits) / n) if passes else 0.0

        combined = {
            c: TRUST_VM[c] * vm_share[c] + (1 - TRUST_VM[c]) * xc_share[c]
            for c in CLASSES if c != "normal"
        }

        predicted = max(combined, key=combined.get)
        if combined[predicted] < MIN_SCORE:
            predicted = "normal"  # nothing cleared -- fall back by absence, not by vote

        return {
            "predicted_class": predicted,
            "scores": combined,
            "window_size": n,
            "vm_share": vm_share,
            "xc_share": xc_share,
        }


_fusion_by_camera = {}


def get_fusion(camera_id=None):
    """One ActionFusion per camera_id, created on first use. camera_id=None
    collapses to a single shared window -- matches event_handler's current
    single-stream buffer, which doesn't track camera_id per item.
    """
    if camera_id not in _fusion_by_camera:
        _fusion_by_camera[camera_id] = ActionFusion()
    return _fusion_by_camera[camera_id]
