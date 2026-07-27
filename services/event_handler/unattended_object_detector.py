import cv2
from services.event_handler.unattended_object_algo import UnattendedObjectDetector, DetectorConfig
from services.event_handler.config_loader import CONFIG

_det_cfg = CONFIG["detector"]
DEFAULT_CFG = DetectorConfig(
    kernel_size=_det_cfg.getint("kernel_size"),
    morph_iterations=_det_cfg.getint("morph_iterations"),
    canny_low=_det_cfg.getint("canny_low"),
    canny_high=_det_cfg.getint("canny_high"),
    diff_threshold=_det_cfg.getint("diff_threshold"),
    warmup_frames=_det_cfg.getint("warmup_frames"),
    offsets=tuple(int(x) for x in _det_cfg.get("offsets").split(",")),
    min_object_area=_det_cfg.getint("min_object_area"),       # was 300 - too low, caught thin noise slivers (~900px area)
    max_object_area=_det_cfg.getint("max_object_area"),       # was 10000 - real dropped objects in these clips are ~3-6.5k
    confirm_frames=_det_cfg.getint("confirm_frames"),
    centroid_tolerance=_det_cfg.getfloat("centroid_tolerance"),
    border_margin=_det_cfg.getint("border_margin"),
    max_aspect_ratio=_det_cfg.getfloat("max_aspect_ratio"),   # rejects thin vertical/horizontal slivers (door edges, shadows)
    edge_close_kernel_size=_det_cfg.getint("edge_close_kernel_size"),
)


def run_unattended_object_detection(frames, cfg=None, out_path=None, debug_out_path=None, fps=20.0):
    """Run UnattendedObjectDetector over a list of raw BGR `frames`.

    Writes an annotated video to `out_path` and a debug (mask | contours)
    video to `debug_out_path` when given. Returns a stats dict with
    `total_frames`, `detections_per_frame`, `first_detection_frame`, and
    `frames_with_detection`.
    """
    if not frames:
        raise ValueError("no frames to process")
    h, w = frames[0].shape[:2]

    detector = UnattendedObjectDetector(cfg or DEFAULT_CFG)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(out_path, fourcc, fps, (w, h)) if out_path else None
    # debug_view() renders mask | contours side by side, so it's double-width
    debug_out = cv2.VideoWriter(debug_out_path, fourcc, fps, (w * 2, h)) if debug_out_path else None

    first_detection_frame = None
    detections_per_frame = []

    try:
        for frame_idx, frame in enumerate(frames):
            annotated, unattended = detector.process_frame(frame)
            detections_per_frame.append(len(unattended))
            if unattended and first_detection_frame is None:
                first_detection_frame = frame_idx
            if out is not None:
                out.write(annotated)
            if debug_out is not None:
                debug_out.write(detector.debug_view(frame))
    finally:
        if out is not None:
            out.release()
        if debug_out is not None:
            debug_out.release()

    return {
        "total_frames": len(frames),
        "detections_per_frame": detections_per_frame,
        "first_detection_frame": first_detection_frame,
        "frames_with_detection": sum(1 for d in detections_per_frame if d > 0),
    }


def print_detection_report(stats, out_path=None, debug_out_path=None, ground_truth_frame=None):
    total_frames = stats["total_frames"]
    print(f"Total frames processed: {total_frames}")
    if ground_truth_frame is not None:
        print(f"Bag was dropped at frame {ground_truth_frame} (ground truth)")
    print(f"First frame with an 'unattended object' alert: {stats['first_detection_frame']}")
    print(f"Frames with >=1 detection: {stats['frames_with_detection']} "
          f"({100 * stats['frames_with_detection'] / total_frames:.1f}% of video)")
    if out_path:
        print(f"Output video written to {out_path}")
    if debug_out_path:
        print(f"Debug (mask | contours) video written to {debug_out_path}")


def _read_frames(path):
    cap = cv2.VideoCapture(path)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
    finally:
        cap.release()
    return frames, fps

