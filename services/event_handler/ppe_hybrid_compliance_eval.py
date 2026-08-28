"""ppe_hybrid_compliance_eval.py: same annotate/score workflow as
ppe_compliance_eval.py, but the per-frame detections are assembled from TWO
engines instead of one:

  - person boxes come from yoloe over HTTP (POST /infer/yoloe, classes=["person"])
  - helmet + vest boxes come from the DINOv3-YOLO fusion checkpoint
    (stage1_v8_personfix.pt) run locally on CPU -- the exact same model and
    postprocessing fusion_compliance_eval.py uses, just filtered down to
    helmet/vest (person is dropped, yoloe supplies it instead).

Everything downstream (ppe_tracking.track_frames, the review video, the
review JSON, scoring) is identical to ppe_compliance_eval.py, so yoloe-only
and this hybrid are directly comparable on the same ~/Desktop/www clips.

Run under /usr/bin/python3 (needs transformers that knows `dinov3_vit` --
see fusion_compliance_eval.py's docstring):

    HF_HUB_OFFLINE=1 /usr/bin/python3 ppe_hybrid_compliance_eval.py annotate ~/Desktop/www --out eval_out_hybrid
    /usr/bin/python3 ppe_hybrid_compliance_eval.py score eval_out_hybrid
"""

import argparse
import json
import sys
import urllib.request
from pathlib import Path

import cv2
import torch

from ppe_tracking import annotate_frame, track_frames
from video_helper import decode_clip_frames, encode_frame_b64
from ppe_compliance_eval import cmd_score  # scoring is identical -- reuse it

import fusion_compliance_eval as FUS

DEFAULT_BASE_URL = "http://localhost:8084"
DEFAULT_SAMPLE_FPS = 10
PERSON_CLASSES = ["person"]


def post_json(url, payload, timeout=60):
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def sample_frame_indices(frame_count, video_fps, sample_fps):
    if video_fps <= 0 or sample_fps >= video_fps:
        return list(range(frame_count))
    step = max(1, round(video_fps / sample_fps))
    return list(range(0, frame_count, step))


def person_detections(base_url, frame):
    result = post_json(f"{base_url}/infer/yoloe", {"image_b64": encode_frame_b64(frame)})
    dets = result.get("outputs", {}).get("detections", [])
    return [d for d in dets if str(d.get("class_name", "")).strip().lower() == "person"]


def ppe_detections(fusion, ppe_class_ids, frame):
    dets = FUS.infer_frame(fusion, ppe_class_ids, frame)
    return [d for d in dets if str(d.get("class_name", "")).strip().lower() in ("helmet", "vest")]


def run_clip(clip_path, base_url, fusion, ppe_class_ids):
    cap = cv2.VideoCapture(str(clip_path))
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()

    raw_frames = decode_clip_frames(clip_path.read_bytes())
    indices = sample_frame_indices(len(raw_frames), video_fps, DEFAULT_SAMPLE_FPS)

    post_json(f"{base_url}/infer/yoloe", {"classes": PERSON_CLASSES})

    frames_payload = []
    for i, idx in enumerate(indices):
        frame = raw_frames[idx]
        detections = person_detections(base_url, frame) + ppe_detections(fusion, ppe_class_ids, frame)
        frames_payload.append({"frame_index": i, "detections": detections, "_raw_frame": frame})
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

    ppe_class_ids = FUS.load_ppe_class_ids(args.classes_yaml)
    print(f"[fusion] loading {args.checkpoint} ...", file=sys.stderr)
    fusion = FUS.load_fusion_model(args.checkpoint, args.yolo_weights, torch.device("cpu"))
    print(f"[fusion] ready, ppe classes={ppe_class_ids}", file=sys.stderr)

    for clip_path in clips:
        print(f"[annotate] {clip_path.name}")
        annotated_frames, tracks, frames_payload, fps = run_clip(clip_path, args.base_url, fusion, ppe_class_ids)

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

    print(f"\nWatch each *.review.mp4 and fill in ground_truth per track in the matching "
          f"*.review.json, then run:\n  python ppe_hybrid_compliance_eval.py score {out_dir}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    ap_annotate = sub.add_parser("annotate", help="yoloe(person)+fusion(helmet/vest)+tracking over clip(s)")
    ap_annotate.add_argument("source", help="a clip file or a directory of .mp4 clips (e.g. ~/Desktop/www)")
    ap_annotate.add_argument("--out", default="eval_out_hybrid")
    ap_annotate.add_argument("--base-url", default=DEFAULT_BASE_URL, help="npu_handler base URL (yoloe/person)")
    ap_annotate.add_argument("--checkpoint", default=FUS.DEFAULT_CHECKPOINT)
    ap_annotate.add_argument("--classes-yaml", default=FUS.DEFAULT_CLASSES_YAML)
    ap_annotate.add_argument("--yolo-weights", default=FUS.DEFAULT_YOLO_WEIGHTS)
    ap_annotate.set_defaults(func=cmd_annotate)

    ap_score = sub.add_parser("score", help="compliance accuracy/precision/recall/F1 from labeled reviews")
    ap_score.add_argument("reviews")
    ap_score.set_defaults(func=cmd_score)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
