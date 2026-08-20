"""action_fusion.py: combine videomae + xclip's per-clip results into one
rolling verdict, calibrated from paired positive/negative XD-Violence
samples (n=23-45 per class, see the conversation this was built from --
no separate write-up exists yet).

Camera fires one motion-centered clip every CLIP_DURATION_SEC (see
services/camera/config.cfg) continuously, forever -- there's no "whole
clip" to normalize a fraction against like the offline action_pipeline_eval
chunking did. Instead this keeps a trailing window of the last WINDOW
clips' results per camera and recomputes the verdict after every new one.

Usage (from npu_worker, after both engine calls for kind=="clip"):

    fusion = get_fusion(camera_id)          # camera_id may be None -- single shared window then
    verdict = fusion.update(videomae_result, xclip_result)
    if verdict["predicted_class"] != "normal":
        ...

Calibration status per class (see EQUIV / GATES / TRUST_VM below):
  - crash, fall, fight, shoot: real gate thresholds, each checked against a
    same-size negative sample with a measured separation gap.
  - fire_explosion: no clean gate found (B4-vs-B1 test showed heavy frac/
    margin overlap) -- contributes ungated, at reduced trust.
  - normal: not gated at all -- both models default to "normal" under
    uncertainty regardless of actual content (measured near-equal frac on
    genuinely normal vs. violent clips), so it is never scored as a
    positive detection here. The verdict falls back to "normal" only when
    nothing else clears its gate/threshold, i.e. by absence, not by vote.
"""

from collections import deque

WINDOW = 6  # trailing clips kept per camera (~30s at the default 5s/clip)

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
# clears both bars -- otherwise treated as noise and zeroed. Thresholds are
# frac-of-window-that-fired-this-label and mean(top_score - runnerup_score)
# on the chunks that did fire it. None means "no calibrated gate for this
# class yet" -- xclip's raw share still contributes, just at whatever
# W_VM leaves for it (see TRUST_VM), with no noise filter.
# Recalibrated at WINDOW=6 (30s) directly -- the first pass reused
# thresholds fit on much longer clips (up to 45+ chunks), which turned out
# not to transfer: at n=6 a frac like 0.5 is just "3 of 6 chunks," trivially
# crossable by chance noise (confirmed -- it produced real false positives
# on a 12-clip ground-truth check). These were found by sweeping frac/margin
# combinations over a sliding 6-chunk window across the same calibration
# clips, keeping the tightest thresholds with zero false positives on the
# matched negative set.
GATES = {
    "crash":          {"frac": 0.55, "margin": 0.30},  # 15/15 recall, 0/30 FP
    "fall":           {"frac": 0.55, "margin": 0.0},   # 8/8 recall, 0/15 FP
    "fight":          {"frac": 0.30, "margin": 0.10},  # 9/15 recall, 0/30 FP
    "shoot":          {"frac": 0.30, "margin": 0.45},  # 5/15 recall, 0/45 FP
    # weak on purpose -- checked against both A (calm) and B1 (fight)
    # negatives and this is the tightest zero-FP combo found; xclip's "fire"
    # doesn't separate real fire/explosion from other chaotic motion nearly
    # as cleanly as crash/fall/fight/shoot did. Low recall (2/15) is
    # expected -- videomae's gate below carries this class instead.
    "fire_explosion": {"frac": 0.70, "margin": 0.35},  # 2/15 recall, 0/45 FP
    "run":            None,
    "normal":         None,  # excluded entirely -- see module docstring
}

# Same idea as GATES but for videomae's own vote, since it has no
# runner-up-margin concept the same way xclip does -- gated by per-chunk
# score directly instead. Only fire_explosion has one: a single chunk
# scoring >= this is a clean, zero-FP signal (frac doesn't even help here),
# far stronger than xclip's gate for this class -- see TRUST_VM's weighting.
VM_MIN_SCORE = {
    "fire_explosion": 0.40,  # 6/15 recall, 0/45 FP
}

# A predicted class must clear this combined score to win over the "normal"
# fallback. Without it, fire_explosion/run (which have no GATES entry, so
# no noise filter of their own) can win the argmax off a single stray
# high-confidence chunk in an otherwise calm window -- confirmed this
# happened on two genuinely-normal ground-truth clips before this floor
# was added. ~0.15 is enough to require roughly 2+ chunks of agreement in a
# 6-chunk window, not just one.
MIN_SCORE = 0.15

# Weight given to videomae vs. (gated) xclip when fusing each class' share.
# 1.0 = videomae only (xclip has shown no real signal for this class);
# 0.0 would be xclip only. "normal" is irrelevant since it's never scored.
TRUST_VM = {
    "normal": 0.5, "fight": 0.5, "run": 0.5,
    "shoot": 1.0,             # xclip's gate is real but thin -- lean on videomae
    "fall": 0.2,              # xclip demonstrably stronger here
    "fire_explosion": 0.65,   # videomae's best-calibrated class
    "crash": 0.5,             # even split once xclip's vote is gated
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
        """Feed this clip's engine results in, return the fused verdict for
        the trailing window (including this clip).
        """
        vm_label, vm_score = _top_prediction(videomae_result)
        xc_label, xc_score = _top_prediction(xclip_result)
        xc_margin = _xclip_margin(xclip_result)

        self._window.append({
            "vm_label": EQUIV.get(vm_label), "vm_score": vm_score,
            "xc_label": EQUIV.get(xc_label), "xc_score": xc_score, "xc_margin": xc_margin,
        })

        n = len(self._window)
        vm_share = {c: 0.0 for c in CLASSES}
        xc_raw = {c: [] for c in CLASSES}  # (score, margin) pairs, pre-gate

        for entry in self._window:
            vm_class, vm_score = entry["vm_label"], entry["vm_score"] or 0
            if vm_class in vm_share:
                min_score = VM_MIN_SCORE.get(vm_class)
                if min_score is None or vm_score >= min_score:
                    vm_share[vm_class] += vm_score / n
            if entry["xc_label"] in xc_raw:
                xc_raw[entry["xc_label"]].append((entry["xc_score"] or 0, entry["xc_margin"] or 0))

        xc_share = {}
        for c in CLASSES:
            hits = xc_raw[c]
            gate = GATES.get(c)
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
