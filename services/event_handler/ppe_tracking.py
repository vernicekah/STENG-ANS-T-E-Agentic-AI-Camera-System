"""ppe_tracking.py: person-level PPE compliance across a sequence of frames --
IoU-based tracking, a compliance streak that locks a person "compliant"
once satisfied for a few consecutive frames, a minimum-track-length filter
to drop single-frame detector noise, and drawing the result onto a frame.

Ported from the ad-hoc analysis scripts used to review ~/Desktop/www's 15
clips (yoloe_compliance_10fps.py, yoloe_tracking.py, yoloe_annotate_tracked.py).
Unlike severity.check_ppe (a single frame/clip snapshot, no memory across
calls), everything here needs a whole ordered sequence of per-frame yoloe
detections to track anyone across time -- reuses severity.py's bbox-overlap
logic (_iou, _overlaps_person, HELMET_ALIASES, VEST_ALIASES) rather than
re-implementing it, so the two stay in agreement on what counts as "on
this person."

Two ground-truth findings from that review are baked in here:
  - the compliance lock is sticky on purpose: once a track logs
    COMPLIANCE_STREAK_NEEDED consecutive compliant frames, it stays locked
    "compliant" even if PPE comes off later in the same track. Confirmed
    against real footage (someone took their helmet off mid-clip and
    stayed marked compliant) and kept as-is by request -- a track's
    locked_compliant means "was compliant for a while," not "is compliant
    right now."
  - HELMET_MIN_CONF exists because yoloe mistook hair for a helmet on one
    clip, but never above 0.55 confidence, while every real helmet
    detection found across the reviewed clips scored 0.85-0.95 somewhere.
    Vest has no equivalent floor -- no comparable false positive was found
    for it.
"""

import cv2

from severity import _iou, HELMET_ALIASES, VEST_ALIASES, HELMET_MIN_CONF, compute_frame_compliance

IOU_MATCH_THRESHOLD = 0.3  # min IoU between a track's last box and a new detection to count as the same person
MAX_GAP_FRAMES = 3         # consecutive unmatched frames a track survives before being considered "left view"
COMPLIANCE_STREAK_NEEDED = 5  # consecutive compliant frames before a track locks "compliant"
MIN_TRACK_FRAMES = 10      # tracks with fewer matched detections than this are excluded as detector noise

TRACK_COLORS = {
    "compliant": (0, 255, 0),
    "non_compliant": (60, 60, 220),
    "excluded": (140, 140, 140),
}


def track_frames(
    frames,
    iou_threshold=IOU_MATCH_THRESHOLD,
    max_gap_frames=MAX_GAP_FRAMES,
    streak_needed=COMPLIANCE_STREAK_NEEDED,
    min_track_frames=MIN_TRACK_FRAMES,
    helmet_min_conf=HELMET_MIN_CONF,
):
    """Track people across an ordered sequence of frames and apply the
    compliance streak + noise filter.

    `frames`: list of {"frame_index": int, "detections": [...]}, in
    ascending frame_index order, "detections" being one frame's raw yoloe
    detections (as compute_frame_compliance expects).

    Returns (annotated_frames, tracks):
      - annotated_frames: same order as `frames`, each person tagged with
        track_id, locked_compliant, and excluded (True once that track's
        total matched-frame count falls under min_track_frames -- known
        only after seeing every frame, so this is set on the whole track's
        history at the end, not causally frame-by-frame).
      - tracks: every track (id, first/last frame_index, frame_count,
        locked_compliant, excluded), for building summary stats.
    """
    active = []
    closed = []
    next_id = 1
    raw_frame_refs = []

    for f in frames:
        idx = f["frame_index"]
        people = compute_frame_compliance(f["detections"], helmet_min_conf=helmet_min_conf)
        matched_track_ids = set()
        frame_refs = []

        for person in people:
            pb = person["bbox"]
            best_track, best_iou = None, 0.0
            for t in active:
                if t["id"] in matched_track_ids:
                    continue
                score = _iou(t["bbox"], pb)
                if score > best_iou:
                    best_iou, best_track = score, t

            if best_track is not None and best_iou >= iou_threshold:
                t = best_track
            else:
                t = {"id": next_id, "bbox": pb, "first_frame_index": idx, "last_frame_index": idx,
                     "compliant_streak": 0, "locked_compliant": False, "frame_count": 0}
                next_id += 1
                active.append(t)

            matched_track_ids.add(t["id"])
            t["bbox"] = pb
            t["last_frame_index"] = idx
            t["frame_count"] += 1

            if person["compliant"]:
                t["compliant_streak"] += 1
            else:
                t["compliant_streak"] = 0
            if t["compliant_streak"] >= streak_needed:
                t["locked_compliant"] = True

            frame_refs.append({"person": person, "track": t})

        still_active = []
        for t in active:
            if idx - t["last_frame_index"] > max_gap_frames:
                closed.append(t)
            else:
                still_active.append(t)
        active = still_active

        raw_frame_refs.append((idx, f["detections"], frame_refs))

    closed.extend(active)
    kept_ids = {t["id"] for t in closed if t["frame_count"] >= min_track_frames}
    for t in closed:
        t["excluded"] = t["id"] not in kept_ids

    annotated_frames = []
    for idx, detections, frame_refs in raw_frame_refs:
        people_out = []
        for ref in frame_refs:
            t, person = ref["track"], ref["person"]
            excluded = t["id"] not in kept_ids
            people_out.append({
                **person, "track_id": t["id"],
                "locked_compliant": t["locked_compliant"] and not excluded,
                "excluded": excluded,
            })
        annotated_frames.append({"frame_index": idx, "detections": detections, "people": people_out})

    return annotated_frames, closed


def track_violations(annotated_frames, tracks):
    """Collapse track_frames() output into one violation per non-excluded
    track that never locked compliant -- so a person seen across many
    frames of one clip counts once, not once per frame. Reports what they
    were missing as of the last frame the track appears in.

    Returns [{"track_id", "bbox", "missing": ["helmet", "vest"], "frame_count"}]
    """
    last_person_by_track = {}
    for frame in annotated_frames:
        for person in frame["people"]:
            last_person_by_track[person["track_id"]] = person

    violations = []
    for t in tracks:
        if t["excluded"] or t["locked_compliant"]:
            continue
        person = last_person_by_track.get(t["id"])
        if person is None:
            continue
        missing = []
        if not person["has_helmet"]:
            missing.append("helmet")
        if not person["has_vest"]:
            missing.append("vest")
        violations.append({
            "track_id": t["id"],
            "bbox": person["bbox"],
            "missing": missing,
            "frame_count": t["frame_count"],
        })
    return violations


def annotate_frame(image_bgr, detections, people, helmet_min_conf=HELMET_MIN_CONF):
    """Draw one frame's yoloe detections + tracked people onto image_bgr in
    place (and return it). helmet/vest boxes get their own color; a
    sub-threshold helmet detection is drawn dim grey and labeled "(below
    threshold)" instead of identically to one that counts. Person boxes are
    green/red/grey by locked_compliant/excluded status, from `people` (an
    entry of track_frames()'s annotated_frames output).
    """
    for d in detections:
        class_name = str(d.get("class_name", "")).strip().lower()
        if class_name == "person":
            continue
        x, y, w, h = d["bbox"]
        x1, y1, x2, y2 = int(x), int(y), int(x + w), int(y + h)
        if class_name in HELMET_ALIASES:
            below = d.get("confidence", 0) < helmet_min_conf
            color = (110, 110, 110) if below else (0, 200, 255)
            suffix = " (below threshold)" if below else ""
        elif class_name in VEST_ALIASES:
            color, suffix = (255, 120, 0), ""
        else:
            continue
        cv2.rectangle(image_bgr, (x1, y1), (x2, y2), color, 2)
        cv2.putText(image_bgr, f"{d['class_name']} {d.get('confidence', 0):.2f}{suffix}", (x1, max(0, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    for p in people:
        x, y, w, h = p["bbox"]
        x1, y1, x2, y2 = int(x), int(y), int(x + w), int(y + h)
        if p["excluded"]:
            color, label = TRACK_COLORS["excluded"], f"#{p['track_id']} noise"
        elif p["locked_compliant"]:
            color, label = TRACK_COLORS["compliant"], f"#{p['track_id']} COMPLIANT"
        else:
            color, label = TRACK_COLORS["non_compliant"], f"#{p['track_id']} person"
        cv2.rectangle(image_bgr, (x1, y1), (x2, y2), color, 3 if p["locked_compliant"] and not p["excluded"] else 2)
        cv2.putText(image_bgr, label, (x1, y2 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    return image_bgr
