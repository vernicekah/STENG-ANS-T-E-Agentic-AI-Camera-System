"""fusion_compliance_eval.py: same annotate/score workflow as
ppe_compliance_eval.py, but running the new DINOv3-YOLO fusion checkpoint
(stage1_v8_personfix.pt) locally instead of yoloe over HTTP -- lets the two
engines' PPE-compliance accuracy be compared on the same ~/Desktop/www clips
using the same tracking/scoring logic.

Must run under a Python with a transformers version that recognizes the
`dinov3_vit` architecture (mera-env's transformers 4.53 doesn't -- see
models/yolo_fusion/bench_cpu.py's docstring). /usr/bin/python3 on this
machine works (transformers 5.9, torch 2.12, ultralytics 8.4, torchvision
0.27 all present).

    HF_HUB_OFFLINE=1 /usr/bin/python3 fusion_compliance_eval.py annotate ~/Desktop/www --out eval_out_fusion
    /usr/bin/python3 fusion_compliance_eval.py score eval_out_fusion

Fill in ground_truth in eval_out_fusion's *.review.json the same way as
ppe_compliance_eval.py, then compare its `score` output against
eval_out_yoloe's to see which engine's compliance calls are more accurate.
"""

import argparse
import json
import sys
import yaml
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision

YOLO_FUSION_DIR = Path(__file__).resolve().parent.parent / "npu_handler" / "models" / "yolo_fusion"
sys.path.insert(0, str(YOLO_FUSION_DIR))

from kd.common import build_student
from kd.fusion import DinoYoloFusion
from kd.pyramid import pyramid_channels, pyramid_layer_indices
from kd.teachers import DinoTeacher

from ppe_tracking import annotate_frame, track_frames
from video_helper import decode_clip_frames

DEFAULT_CHECKPOINT = "/home/genai-pc-1/Downloads/exports/stage1_v8_personfix.pt"
DEFAULT_CLASSES_YAML = "/home/genai-pc-1/Downloads/exports/classes.yaml"
DEFAULT_YOLO_WEIGHTS = str(YOLO_FUSION_DIR / "yolo11n.pt")
DEFAULT_SAMPLE_FPS = 10  # matches camera's clip_fps (services/camera/config.cfg)
YOLO_IMGSZ = 640
CONF_THRESH = 0.25
IOU_THRESH = 0.45

# classes.yaml names -> the exact strings severity.py's HELMET_ALIASES /
# VEST_ALIASES / ppe_tracking.py recognize ("safety-vest" isn't one of the
# aliases as-is). Only these three of the checkpoint's 20 classes matter for
# PPE compliance; every other detection (car, guns, fire, ...) is dropped.
PPE_CLASS_RENAME = {"person": "person", "helmet": "helmet", "safety-vest": "vest"}


def load_fusion_model(checkpoint_path, yolo_weights, device=torch.device("cpu")):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    student = build_student(yolo_weights, YOLO_IMGSZ, device, nc=ckpt.get("nc"))
    level_idxs = pyramid_layer_indices(student)
    level_channels = pyramid_channels(student, YOLO_IMGSZ, device)
    student.load_state_dict(ckpt["model"])

    dino = DinoTeacher(ckpt["dino_model"]).to(device)
    fusion = DinoYoloFusion(student, dino, level_idxs, level_channels, ckpt["teacher_imgsz"]).to(device)
    fusion.injector.load_state_dict(ckpt["injector"])
    fusion.eval()
    return fusion


def load_ppe_class_ids(classes_yaml_path):
    """id -> renamed name, restricted to PPE_CLASS_RENAME's keys."""
    names = yaml.safe_load(Path(classes_yaml_path).read_text())["names"]
    return {cid: PPE_CLASS_RENAME[name] for cid, name in names.items() if name in PPE_CLASS_RENAME}


def postprocess(preds, ppe_class_ids, conf_thresh, iou_thresh, scale_x, scale_y):
    """Same NMS/decode as fusion_engine.py's FusionEngine._postprocess, plus
    an id->name filter down to just person/helmet/vest so output matches
    yoloe's detection schema for ppe_tracking.track_frames().
    """
    preds = preds[0].T  # (num_anchors, nc+4)
    boxes_xywh, scores = preds[:, :4], preds[:, 4:]
    class_conf, class_id = scores.max(dim=1)

    keep = class_conf > conf_thresh
    if keep.sum() == 0:
        return []
    boxes_xywh, class_conf, class_id = boxes_xywh[keep], class_conf[keep], class_id[keep]

    cx, cy, w, h = boxes_xywh.unbind(-1)
    boxes_xyxy = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=-1)

    nms_keep = torchvision.ops.batched_nms(boxes_xyxy, class_conf, class_id, iou_thresh)

    detections = []
    for i in nms_keep:
        cid = int(class_id[i].item())
        name = ppe_class_ids.get(cid)
        if name is None:
            continue
        x1 = boxes_xyxy[i, 0].item() * scale_x
        y1 = boxes_xyxy[i, 1].item() * scale_y
        x2 = boxes_xyxy[i, 2].item() * scale_x
        y2 = boxes_xyxy[i, 3].item() * scale_y
        detections.append({
            "bbox": [x1, y1, x2 - x1, y2 - y1],
            "class_id": cid,
            "class_name": name,
            "confidence": class_conf[i].item(),
        })
    return detections


def infer_frame(fusion, ppe_class_ids, image_bgr):
    h0, w0 = image_bgr.shape[:2]
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (YOLO_IMGSZ, YOLO_IMGSZ))
    img = torch.from_numpy(resized.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)

    with torch.no_grad():
        out = fusion(img)
        if isinstance(out, tuple):
            out = out[0]

    return postprocess(out, ppe_class_ids, CONF_THRESH, IOU_THRESH, w0 / YOLO_IMGSZ, h0 / YOLO_IMGSZ)


def sample_frame_indices(frame_count, video_fps, sample_fps):
    if video_fps <= 0 or sample_fps >= video_fps:
        return list(range(frame_count))
    step = max(1, round(video_fps / sample_fps))
    return list(range(0, frame_count, step))


def run_clip(clip_path, fusion, ppe_class_ids):
    cap = cv2.VideoCapture(str(clip_path))
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()

    raw_frames = decode_clip_frames(clip_path.read_bytes())
    indices = sample_frame_indices(len(raw_frames), video_fps, DEFAULT_SAMPLE_FPS)

    frames_payload = []
    for i, idx in enumerate(indices):
        detections = infer_frame(fusion, ppe_class_ids, raw_frames[idx])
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

    ppe_class_ids = load_ppe_class_ids(args.classes_yaml)
    print(f"[fusion] loading {args.checkpoint} ...", file=sys.stderr)
    fusion = load_fusion_model(args.checkpoint, args.yolo_weights)
    print(f"[fusion] ready, ppe classes={ppe_class_ids}", file=sys.stderr)

    for clip_path in clips:
        print(f"[annotate] {clip_path.name}")
        annotated_frames, tracks, frames_payload, fps = run_clip(clip_path, fusion, ppe_class_ids)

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
          f"in the matching *.review.json, then run:\n  python fusion_compliance_eval.py score {out_dir}")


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

    ap_annotate = sub.add_parser("annotate", help="run the fusion model+tracking over clip(s), write review video+JSON")
    ap_annotate.add_argument("source", help="a clip file or a directory of .mp4 clips (e.g. ~/Desktop/www)")
    ap_annotate.add_argument("--out", default="eval_out_fusion", help="output directory for review files")
    ap_annotate.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap_annotate.add_argument("--classes-yaml", default=DEFAULT_CLASSES_YAML)
    ap_annotate.add_argument("--yolo-weights", default=DEFAULT_YOLO_WEIGHTS)
    ap_annotate.set_defaults(func=cmd_annotate)

    ap_score = sub.add_parser("score", help="compute compliance accuracy/precision/recall/F1 from labeled reviews")
    ap_score.add_argument("reviews", help="directory of *.review.json files (from `annotate`, ground_truth filled in)")
    ap_score.set_defaults(func=cmd_score)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
