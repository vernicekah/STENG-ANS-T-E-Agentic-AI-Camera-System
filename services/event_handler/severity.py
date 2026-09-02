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

# Ground-truth review of ~/Desktop/www's 15 clips (see ppe_tracking.py, which
# tracks people across frames and needs this same per-frame compliance
# test) found yoloe mistaking hair for a helmet, but never above 0.55
# confidence, while every real helmet detection reviewed scored 0.85-0.95
# somewhere -- 0.5 was set from that. Lowered to 0.35 (with a matching
# floor added for vest, which previously had none) to catch more real
# detections at the cost of letting weaker hits back in; revisit against
# fresh ground truth if false positives reappear at this threshold.
HELMET_MIN_CONF = 0.35
VEST_MIN_CONF = 0.35

# yoloe class names (and common synonyms) that count as a visible weapon.
# Same open-vocab caveat as the PPE aliases: yoloe's classes are whatever
# prompt text the caller set, so match a small synonym set case-insensitively
# rather than one exact string.
WEAPON_ALIASES = {
    "knife", "gun", "pistol", "handgun", "revolver", "rifle", "shotgun",
    "firearm", "weapon",
}
# YOLOE open-vocab weapon prompts fire on other hand-held objects (phones,
# tools, bottles) at low confidence -- only count a detection at/above this.
# Higher than the PPE floors on purpose: a false weapon alert is costlier
# than a missed helmet. Revisit against ground truth if it over- or
# under-fires.
WEAPON_MIN_CONF = 0.40
# Per-class overrides of WEAPON_MIN_CONF, keyed by the (lowercased) yoloe
# class name. "knife" runs lower than the firearm floor on purpose: the
# knife prompt is a weaker detector (small, low-contrast blade) so it needs
# a lower bar to fire at all, and a false knife alert is judged less costly
# than a false gun alert. Firearms stay at the 0.40 default.
WEAPON_MIN_CONF_BY_CLASS = {
    "knife": 0.30,
}

# xclip/videomae labels (event_handler's BASELINE_PROMPTS / videomae's
# labels.json, see determine_event_type() in main.py) worth raising a
# severity level over. "normal" is the no-event class and never counts as
# alert-worthy.
ALERT_LABELS = {"fight", "fall", "fire", "smoke", "arson", "explosion", "roadaccidents", "shoot"}

# videomae's top label alone is enough to raise straight to "alert" -- the
# most serious incident classes in its 8-class checkpoint.
VIDEOMAE_ALERT_LABELS = {"fight", "fire", "arson", "explosion", "smoke"}
# videomae's top label alone only raises to "warning" -- still worth a human
# look, but not paged as urgently as the classes above. "shoot" sits here
# (not in VIDEOMAE_ALERT_LABELS) per the request that shooting only warn;
# it still escalates to "alert" when videomae and xclip agree on it, same
# as "fall".
VIDEOMAE_WARNING_LABELS = {"roadaccidents", "fall", "shoot"}
assert VIDEOMAE_ALERT_LABELS | VIDEOMAE_WARNING_LABELS == ALERT_LABELS

LEVEL_WARNING = "warning"
LEVEL_ALERT = "alert"
_LEVEL_RANK = {None: 0, LEVEL_WARNING: 1, LEVEL_ALERT: 2}


def _max_level(a, b):
    return a if _LEVEL_RANK[a] >= _LEVEL_RANK[b] else b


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


def compute_frame_compliance(detections, helmet_aliases=HELMET_ALIASES, vest_aliases=VEST_ALIASES,
                              helmet_min_conf=HELMET_MIN_CONF, vest_min_conf=VEST_MIN_CONF):
    """One frame/clip's raw yoloe detections -> per-person compliance list.

    The single source of truth for "does this person have a helmet and a
    vest" -- both check_ppe (this module, single-frame/clip, no memory) and
    ppe_tracking.py (multi-frame, tracks people across a whole clip) build on
    this rather than each re-implementing the overlap test, so the two
    can't silently drift apart on what counts.

    Returns a list of:
        {"bbox": [x,y,w,h], "confidence": float,
         "has_helmet": bool, "has_vest": bool, "compliant": bool}
    """
    persons = [d for d in detections if str(d.get("class_name", "")).strip().lower() == "person"]
    helmets = [
        d for d in detections
        if str(d.get("class_name", "")).strip().lower() in helmet_aliases
        and d.get("confidence", 0) >= helmet_min_conf
    ]
    vests = [
        d for d in detections
        if str(d.get("class_name", "")).strip().lower() in vest_aliases
        and d.get("confidence", 0) >= vest_min_conf
    ]

    people = []
    for p in persons:
        pb = p.get("bbox")
        if pb is None:
            continue
        has_helmet = any(_overlaps_person(h["bbox"], pb) for h in helmets if h.get("bbox"))
        has_vest = any(_overlaps_person(v["bbox"], pb) for v in vests if v.get("bbox"))
        people.append({
            "bbox": pb,
            "confidence": p.get("confidence"),
            "has_helmet": has_helmet,
            "has_vest": has_vest,
            "compliant": has_helmet and has_vest,
        })
    return people


def check_ppe(yoloe_result, helmet_aliases=HELMET_ALIASES, vest_aliases=VEST_ALIASES,
              helmet_min_conf=HELMET_MIN_CONF, vest_min_conf=VEST_MIN_CONF):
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
    people = compute_frame_compliance(detections, helmet_aliases, vest_aliases, helmet_min_conf, vest_min_conf)

    violations = []
    for person in people:
        if person["compliant"]:
            continue
        missing = []
        if not person["has_helmet"]:
            missing.append("helmet")
        if not person["has_vest"]:
            missing.append("vest")
        violations.append({"bbox": person["bbox"], "missing": missing})

    return {
        "mode": "ppe",
        "compliant": len(violations) == 0,
        "person_count": len(people),
        "violations": violations,
    }


def check_weapons(yoloe_result, weapon_aliases=WEAPON_ALIASES, weapon_min_conf=WEAPON_MIN_CONF,
                  weapon_min_conf_by_class=WEAPON_MIN_CONF_BY_CLASS):
    """Scan a frame/clip's raw yoloe detections for a visible weapon.

    Requires a weapon class ("knife"/"gun" or an alias in `weapon_aliases`)
    among npu_handler's yoloe classes -- see yoloe.DEFAULT_CLASSES /
    [yoloe] classes in config.cfg. Without one, yoloe never detects a weapon
    and this always returns detected=False.

    Returns:
        {
            "mode": "weapons",
            "detected": bool,
            "weapons": [
                {"bbox": [x, y, w, h], "class_name": str, "confidence": float},
                ...
            ],  # one entry per qualifying detection, across all frames
        }
    """
    detections = _detections_from_yoloe_result(yoloe_result)

    weapons = []
    for d in detections:
        name = str(d.get("class_name", "")).strip().lower()
        min_conf = weapon_min_conf_by_class.get(name, weapon_min_conf)
        if name in weapon_aliases and d.get("confidence", 0) >= min_conf:
            weapons.append({
                "bbox": d.get("bbox"),
                "class_name": name,
                "confidence": d.get("confidence"),
            })

    return {
        "mode": "weapons",
        "detected": len(weapons) > 0,
        "weapons": weapons,
    }


def _xclip_label(xclip_result):
    label = (xclip_result or {}).get("outputs", {}).get("label")
    return str(label).strip().lower() if label else None


def _xclip_confidence(xclip_result):
    outputs = (xclip_result or {}).get("outputs", {})
    label = outputs.get("label")
    return outputs.get("scores", {}).get(label) if label else None


def _videomae_label(videomae_result):
    predictions = (videomae_result or {}).get("outputs", {}).get("predictions") or []
    label = predictions[0]["label"] if predictions else None
    return str(label).strip().lower() if label else None


def check_severity(videomae_result, xclip_result, alert_labels=ALERT_LABELS):
    """Combine videomae + xclip's raw results into one severity verdict.

    Rules, each evaluated independently -- final level is the highest that
    applies (warning < alert):
      - xclip's label is alert-worthy (in `alert_labels`, i.e. not the
        "normal" no-event class) -> at least warning.
      - videomae's top label is in VIDEOMAE_ALERT_LABELS -> alert.
      - videomae's top label is in VIDEOMAE_WARNING_LABELS -> warning.
      - videomae and xclip agree on the same alert-worthy label -> alert,
        even if neither alone would have (e.g. two independently weaker
        signals corroborating each other).

    Returns:
        {"mode": "severity", "level": "alert" | "warning" | None,
         "videomae_label": str | None, "xclip_label": str | None,
         "xclip_confidence": float | None}
    `level` is None when nothing above warned or alerted.
    """
    videomae_label = _videomae_label(videomae_result)
    xclip_label = _xclip_label(xclip_result)
    xclip_confidence = _xclip_confidence(xclip_result)

    level = None
    if xclip_label in alert_labels:
        level = _max_level(level, LEVEL_WARNING)
    if videomae_label in VIDEOMAE_ALERT_LABELS:
        level = _max_level(level, LEVEL_ALERT)
    elif videomae_label in VIDEOMAE_WARNING_LABELS:
        level = _max_level(level, LEVEL_WARNING)
    if videomae_label and videomae_label == xclip_label and videomae_label in alert_labels:
        level = _max_level(level, LEVEL_ALERT)

    return {
        "mode": "severity",
        "level": level,
        "videomae_label": videomae_label,
        "xclip_label": xclip_label,
        "xclip_confidence": xclip_confidence,
    }


MODES = {
    "ppe": check_ppe,
    "weapons": check_weapons,
}


def check(mode, result, **kwargs):
    """Dispatch to MODES[mode](result, **kwargs). Raises KeyError for an
    unregistered mode -- fail loud rather than silently no-op on a typo'd
    mode name.
    """
    return MODES[mode](result, **kwargs)
