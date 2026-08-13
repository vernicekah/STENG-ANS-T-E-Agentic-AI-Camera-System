"""severity.py: post-inference compliance/severity checks run over an
npu_handler engine's raw detections. Each mode is a self-contained function
keyed in MODES, so a caller (npu_worker, a future route, whatever) picks a
check by name via check() without needing to import mode internals directly.
"""

# yoloe is open-vocabulary (its classes are whatever prompt text the caller
# set via /infer/yoloe's "classes" or yoloe.DEFAULT_CLASSES) -- match a
# handful of common synonyms case-insensitively rather than one exact
# string, since this module doesn't control what the class was named.
HELMET_ALIASES = {"helmet", "hard hat", "hardhat", "safety helmet", "hard-hat"}
VEST_ALIASES = {"vest", "safety vest", "hi-vis vest", "hi vis vest", "high visibility vest"}

# xclip/videomae labels (event_handler's BASELINE_PROMPTS / videomae's
# classes.json, see determine_event_type() in main.py) worth raising an
# alert over -- shoot/throw are also in that vocabulary but aren't checked
# here per the request that only fight/fall page out.
ALERT_LABELS = {"fight", "fall"}


def _iou(box_a, box_b):
    """box = [x, y, w, h] (yoloe's format, see yoloe.py's infer()). Returns
    0..1 intersection-over-union.
    """
    ax1, ay1, aw, ah = box_a
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx1, by1, bw, bh = box_b
    bx2, by2 = bx1 + bw, by1 + bh

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    intersection = iw * ih
    if intersection <= 0:
        return 0.0

    union = aw * ah + bw * bh - intersection
    return intersection / union if union > 0 else 0.0


def _overlaps_person(item_box, person_box, min_iou=0.02):
    """Cheap "is this PPE item on this person" test: any meaningful bbox
    overlap. yoloe gives boxes, not keypoints, so there's no cleaner way to
    associate a helmet with a head or a vest with a torso than overlap with
    the whole person box -- a low threshold since a helmet/vest box is
    usually much smaller than the person box it belongs to.
    """
    return _iou(item_box, person_box) >= min_iou


def _detections_from_yoloe_result(yoloe_result):
    """Normalize both yoloe result shapes into one flat detections list:
    single-frame ("mode": "yoloe", "outputs": {"detections": [...]}) and
    clip ("mode": "yoloe_clip", "frames": [{"outputs": {...}}, ...]) --
    event_handler's npu_worker calls yoloe with both frame and clip payloads.
    """
    if not yoloe_result:
        return []

    if yoloe_result.get("mode") == "yoloe_clip":
        detections = []
        for frame in yoloe_result.get("frames", []):
            detections.extend(frame.get("outputs", {}).get("detections", []))
        return detections

    return yoloe_result.get("outputs", {}).get("detections", [])


def check_ppe(yoloe_result, helmet_aliases=HELMET_ALIASES, vest_aliases=VEST_ALIASES):
    """For every detected person, check whether a helmet and a vest
    detection overlap their bbox.

    Only sees what's in `yoloe_result` -- if yoloe wasn't given "helmet"/
    "vest" (or an alias) as one of its classes for this call, it never
    detects one, and every person comes back missing both. That's on the
    caller to configure via /infer/yoloe's "classes", not something this
    function can fix after the fact.

    Returns:
        {
            "mode": "ppe",
            "compliant": bool,       # True iff every detected person has both
            "person_count": int,
            "violations": [          # one entry per non-compliant person
                {"bbox": [x, y, w, h], "missing": ["helmet", "vest"]},
                ...
            ],
        }
    A frame with no detected people is trivially compliant.
    """
    detections = _detections_from_yoloe_result(yoloe_result)

    persons = [d for d in detections if str(d.get("class_name", "")).strip().lower() == "person"]
    helmets = [d for d in detections if str(d.get("class_name", "")).strip().lower() in helmet_aliases]
    vests = [d for d in detections if str(d.get("class_name", "")).strip().lower() in vest_aliases]

    violations = []
    for person in persons:
        person_box = person.get("bbox")
        if person_box is None:
            continue

        has_helmet = any(_overlaps_person(h["bbox"], person_box) for h in helmets if h.get("bbox"))
        has_vest = any(_overlaps_person(v["bbox"], person_box) for v in vests if v.get("bbox"))

        if not (has_helmet and has_vest):
            missing = []
            if not has_helmet:
                missing.append("helmet")
            if not has_vest:
                missing.append("vest")
            violations.append({"bbox": person_box, "missing": missing})

    return {
        "mode": "ppe",
        "compliant": len(violations) == 0,
        "person_count": len(persons),
        "violations": violations,
    }


def check_xclip(xclip_result, alert_labels=ALERT_LABELS):
    """Alert when xclip's zero-shot label is "fight" or "fall".

    Returns:
        {"mode": "xclip", "alert": bool, "label": str | None}
    `label` is xclip's raw label whether or not it triggers an alert, so a
    caller logging/publishing this can always see what was actually seen.
    """
    label = (xclip_result or {}).get("outputs", {}).get("label")
    alert = str(label).strip().lower() in alert_labels if label else False

    return {"mode": "xclip", "alert": alert, "label": label}


def check_videomae(videomae_result, alert_labels=ALERT_LABELS):
    """Alert when videomae's top prediction is "fight" or "fall".

    videomae (see determine_event_type() in main.py) returns predictions
    sorted best-first, so only predictions[0] is checked -- matching how
    event_handler already picks videomae's winning label.

    Returns:
        {"mode": "videomae", "alert": bool, "label": str | None, "predictions": [...]}
    """
    predictions = (videomae_result or {}).get("outputs", {}).get("predictions") or []
    label = predictions[0]["label"] if predictions else None
    alert = str(label).strip().lower() in alert_labels if label else False

    return {"mode": "videomae", "alert": alert, "label": label, "predictions": predictions}


MODES = {
    "ppe": check_ppe,
    "xclip": check_xclip,
    "videomae": check_videomae,
}


def check(mode, result, **kwargs):
    """Dispatch to MODES[mode](result, **kwargs). Raises KeyError for an
    unregistered mode -- fail loud rather than silently no-op on a typo'd
    mode name.
    """
    return MODES[mode](result, **kwargs)
