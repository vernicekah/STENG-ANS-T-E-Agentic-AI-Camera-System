"""ppe_compliance_eval.py: measure ppe_tracking's per-person compliance
accuracy against hand-labeled ground truth -- not yoloe's raw detection
accuracy. What matters for the PPE feature is "did locked_compliant call it
right for this person," not "did yoloe find every helmet box."

Two-step workflow, run against a live npu_handler (see test_case.py):

  1. annotate: for each clip, sample frames at --fps, run them through
     yoloe (classes=person,helmet,vest) and ppe_tracking.track_frames(),
     write an annotated review video (track ids + locked_compliant overlay,
     same drawing ppe_tracking.annotate_frame already does for the live
     overlay stream) plus a <clip>.review.json listing every kept track
     with its predicted locked_compliant and a "ground_truth": null slot.

         python ppe_compliance_eval.py annotate ~/Desktop/www --out eval_out

     Watch each review video, decide per track_id whether that person was
     actually wearing both helmet and vest, and fill in ground_truth (true/
     false) in the matching .review.json. Leave it null to exclude a track
     from scoring (e.g. ambiguous camera angle) rather than guessing.

  2. score: once ground_truth is filled in, compute confusion-matrix
     compliance metrics (accuracy/precision/recall/F1) across all reviewed
     tracks, per clip and aggregate.

         python ppe_compliance_eval.py score eval_out
"""

import argparse
import json
import sys
import urllib.request
from pathlib import Path

import cv2

from ppe_tracking import annotate_frame, track_frames
from video_helper import decode_clip_frames, encode_frame_b64

DEFAULT_BASE_URL = "http://localhost:8084"
DEFAULT_SAMPLE_FPS = 10  # matches camera's clip_fps (services/camera/config.cfg)
PPE_CLASSES = ["person", "helmet", "vest"]


def post_json(url, payload, timeout=60):
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def sample_frame_indices(frame_count, video_fps, sample_fps):
    """Evenly spaced frame indices approximating sample_fps from a clip shot
    at video_fps -- same idea as camera's own capture cadence, just applied
    after the fact to a pre-recorded file.
    """
    if video_fps <= 0 or sample_fps >= video_fps:
        return list(range(frame_count))
    step = max(1, round(video_fps / sample_fps))
    return list(range(0, frame_count, step))


def run_clip(clip_path, base_url):
    """Decode clip_path, sample frames, run yoloe per sampled frame, and
    track compliance across them. Returns (annotated_frames, tracks, fps)
    where annotated_frames/tracks are track_frames()'s output and fps is
    the frame rate to write the review video at.
    """
    cap = cv2.VideoCapture(str(clip_path))
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()

    raw_frames = decode_clip_frames(clip_path.read_bytes())
    indices = sample_frame_indices(len(raw_frames), video_fps, DEFAULT_SAMPLE_FPS)

    post_json(f"{base_url}/infer/yoloe", {"classes": PPE_CLASSES})

    frames_payload = []
    for i, idx in enumerate(indices):
        result = post_json(f"{base_url}/infer/yoloe", {"image_b64": encode_frame_b64(raw_frames[idx])})
        detections = result.get("outputs", {}).get("detections", [])
        frames_payload.append({"frame_index": i, "detections": detections, "_raw_frame": raw_frames[idx]})
        print(f"  frame {i + 1}/{len(indices)} (source idx {idx}): {len(detections)} detections", file=sys.stderr)

    annotated_frames, tracks = track_frames([
        {"frame_index": f["frame_index"], "detections": f["detections"]} for f in frames_payload
    ])
    return annotated_frames, tracks, frames_payload, DEFAULT_SAMPLE_FPS


def write_review_video(out_path, annotated_frames, frames_payload):
    raw_by_index = {f["frame_index"]: f["_raw_frame"] for f in frames_payload}
    h, w = frames_payload[0]["_raw_frame"].shape[:2]
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), DEFAULT_SAMPLE_FPS, (w, h))
    try:
        for af in annotated_frames:
            frame = raw_by_index[af["frame_index"]].copy()
            annotate_frame(frame, af["detections"], af["people"])
            writer.write(frame)
    finally:
        writer.release()


def cmd_annotate(args):
    src = Path(args.source).expanduser()
    clips = sorted(src.glob("*.mp4")) if src.is_dir() else [src]
    if not clips:
        raise SystemExit(f"no .mp4 clips found under {src}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    for clip_path in clips:
        print(f"[annotate] {clip_path.name}")
        annotated_frames, tracks, frames_payload, fps = run_clip(clip_path, args.base_url)

        video_out = out_dir / f"{clip_path.stem}.review.mp4"
        write_review_video(video_out, annotated_frames, frames_payload)

        review = {
            "clip": clip_path.name,
            "sample_fps": fps,
            "tracks": [
                {
                    "track_id": t["id"],
                    "first_frame_index": t["first_frame_index"],
                    "last_frame_index": t["last_frame_index"],
                    "frame_count": t["frame_count"],
                    "excluded": t["excluded"],
                    "predicted_locked_compliant": t["locked_compliant"] and not t["excluded"],
                    "ground_truth": None,
                }
                for t in sorted(tracks, key=lambda t: t["id"])
            ],
        }
        json_out = out_dir / f"{clip_path.stem}.review.json"
        json_out.write_text(json.dumps(review, indent=2))
        print(f"  -> {video_out.name}, {json_out.name} ({len(review['tracks'])} tracks, "
              f"{sum(1 for t in review['tracks'] if not t['excluded'])} kept)")

    print(f"\nWatch each *.review.mp4 and fill in ground_truth (true/false) per track_id "
          f"in the matching *.review.json, then run:\n  python ppe_compliance_eval.py score {out_dir}")


def cmd_score(args):
    review_dir = Path(args.reviews)
    review_files = sorted(review_dir.glob("*.review.json"))
    if not review_files:
        raise SystemExit(f"no *.review.json files found under {review_dir}")

    tp = fp = fn = tn = 0
    unlabeled = 0
    per_clip = []

    for path in review_files:
        review = json.loads(path.read_text())
        clip_tp = clip_fp = clip_fn = clip_tn = clip_unlabeled = 0
        for t in review["tracks"]:
            if t["excluded"]:
                continue
            gt = t["ground_truth"]
            if gt is None:
                clip_unlabeled += 1
                continue
            pred = t["predicted_locked_compliant"]
            if pred and gt:
                clip_tp += 1
            elif pred and not gt:
                clip_fp += 1
            elif not pred and gt:
                clip_fn += 1
            else:
                clip_tn += 1

        tp += clip_tp; fp += clip_fp; fn += clip_fn; tn += clip_tn
        unlabeled += clip_unlabeled
        labeled = clip_tp + clip_fp + clip_fn + clip_tn
        acc = (clip_tp + clip_tn) / labeled if labeled else float("nan")
        per_clip.append((review["clip"], clip_tp, clip_fp, clip_fn, clip_tn, clip_unlabeled, acc))

    print(f"{'clip':45s} {'TP':>4s} {'FP':>4s} {'FN':>4s} {'TN':>4s} {'unlabeled':>9s} {'acc':>6s}")
    for clip, ctp, cfp, cfn, ctn, cun, acc in per_clip:
        acc_str = f"{acc:.2f}" if acc == acc else "  n/a"
        print(f"{clip:45s} {ctp:4d} {cfp:4d} {cfn:4d} {ctn:4d} {cun:9d} {acc_str:>6s}")

    total_labeled = tp + fp + fn + tn
    if total_labeled == 0:
        print("\nNo labeled tracks yet -- fill in ground_truth in the .review.json files first.")
        return

    accuracy = (tp + tn) / total_labeled
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if precision == precision and recall == recall and (precision + recall) else float("nan")

    print(f"\n{total_labeled} labeled tracks across {len(review_files)} clips ({unlabeled} unlabeled, excluded from scoring)")
    print(f"compliance accuracy:  {accuracy:.3f}")
    print(f"compliance precision: {precision:.3f}  (of tracks predicted compliant, fraction actually compliant)")
    print(f"compliance recall:    {recall:.3f}  (of actually-compliant tracks, fraction predicted compliant)")
    print(f"compliance F1:        {f1:.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    ap_annotate = sub.add_parser("annotate", help="run yoloe+tracking over clip(s), write review video+JSON")
    ap_annotate.add_argument("source", help="a clip file or a directory of .mp4 clips (e.g. ~/Desktop/www)")
    ap_annotate.add_argument("--out", default="eval_out", help="output directory for review files (default: eval_out)")
    ap_annotate.add_argument("--base-url", default=DEFAULT_BASE_URL, help="npu_handler base URL")
    ap_annotate.set_defaults(func=cmd_annotate)

    ap_score = sub.add_parser("score", help="compute compliance accuracy/precision/recall/F1 from labeled reviews")
    ap_score.add_argument("reviews", help="directory of *.review.json files (from `annotate`, ground_truth filled in)")
    ap_score.set_defaults(func=cmd_score)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
