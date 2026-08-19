import base64
import tempfile

import cv2
import numpy as np

from config_loader import CONFIG

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

BASELINE_PROMPTS = dict(CONFIG.items("clip_classifier.prompts"))

_NUM_FRAMES = CONFIG.getint("clip_classifier", "num_frames")
_PROBE_COUNT = CONFIG.getint("clip_classifier", "probe_count")


def get_text_embeds_base(model, processor, prompts, device):
    text_inputs = processor(text=prompts, return_tensors="pt", padding=True).to(device)
    text_outputs = model.text_model(
        input_ids=text_inputs["input_ids"],
        attention_mask=text_inputs.get("attention_mask"),
        return_dict=True,
    )
    return model.text_projection(text_outputs[1])  # (K, D)


def get_image_embeds_base(model, processor, frames, device):
    image_inputs = processor(images=frames, return_tensors="pt").to(device)
    vision_outputs = model.vision_model(
        pixel_values=image_inputs["pixel_values"],
        return_dict=True,
    )
    return model.visual_projection(vision_outputs[1])  # (N, D)


def decode_clip_frames(clip_bytes):
    """Decode an mp4 clip into a list of raw BGR frames."""
    with tempfile.NamedTemporaryFile(suffix=".mp4") as tmp:
        tmp.write(clip_bytes)
        tmp.flush()
        cap = cv2.VideoCapture(tmp.name)
        try:
            frames = []
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frames.append(frame)
        finally:
            cap.release()
    if not frames:
        raise ValueError("clip contained no readable frames")
    return frames


def encode_frame_b64(frame):
    ok, buf = cv2.imencode(".jpg", frame)
    if not ok:
        raise RuntimeError("failed to encode clip frame")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def extract_clip_frames_b64(clip_bytes):
    """Decode an mp4 clip into its frames, each re-encoded as a jpg base64
    string, so they can be sent as `frames_b64` to npu_handler.
    """
    return [encode_frame_b64(frame) for frame in decode_clip_frames(clip_bytes)]


def _motion_centered_indices(frames, num_frames, probe_count=_PROBE_COUNT):
    """Indices of `num_frames` frames from `frames` (raw BGR, as returned by
    decode_clip_frames) centered on the window of highest motion -- shared by
    motion_centered_frames() (RGB output, for local embedding use) and
    motion_centered_frames_b64() (jpg/base64, for sending over the wire) so
    the two can't drift apart on what "centered on the motion" means.
    """
    total = len(frames)
    if total < probe_count:
        return np.linspace(0, max(total - 1, 0), num_frames, dtype=int)

    probe_indices = np.linspace(0, total - 1, probe_count, dtype=int)
    grays = [cv2.cvtColor(frames[idx], cv2.COLOR_BGR2GRAY) for idx in probe_indices]

    diffs = []
    for i in range(1, probe_count):
        diffs.append(float(np.abs(grays[i].astype(int) - grays[i - 1].astype(int)).mean()))
    diffs = np.array(diffs)

    win = max(1, num_frames)
    if len(diffs) < win:
        return np.linspace(0, max(total - 1, 0), num_frames, dtype=int)
    cum = np.convolve(diffs, np.ones(win), mode="valid")
    center_start = int(np.argmax(cum))

    start_frame = int(probe_indices[center_start])
    end_frame = int(probe_indices[min(center_start + win, probe_count - 1)])
    return np.linspace(start_frame, max(end_frame, start_frame + 1), num_frames, dtype=int)


def motion_centered_frames(frames, num_frames, probe_count=_PROBE_COUNT):
    """Pick `num_frames` frames from `frames` (raw BGR frames, as returned by
    `decode_clip_frames`) centered on the window of highest motion, converted
    to RGB for local embedding use (classify_clip).
    """
    indices = _motion_centered_indices(frames, num_frames, probe_count)
    picked = [cv2.cvtColor(frames[idx], cv2.COLOR_BGR2RGB) for idx in indices]
    while len(picked) < num_frames:
        picked.append(picked[-1] if picked else np.zeros((224, 224, 3), dtype=np.uint8))
    return picked[:num_frames]


def motion_centered_frames_b64(clip_bytes, num_frames=_NUM_FRAMES, probe_count=_PROBE_COUNT):
    """Decode a clip and jpg/base64-encode `num_frames` frames centered on
    its highest-motion window (BGR preserved, unlike motion_centered_frames)
    -- for sending frames_b64 to npu_handler's videomae/xclip routes, whose
    action classification cares about the moment something happens rather
    than the whole clip uniformly.
    """
    frames = decode_clip_frames(clip_bytes)
    indices = _motion_centered_indices(frames, num_frames, probe_count)
    return [encode_frame_b64(frames[idx]) for idx in indices]


def classify_clip(clip_bytes, model, processor, device, num_frames=_NUM_FRAMES, prompts=None):
    """Classify a clip against `prompts` (defaults to BASELINE_PROMPTS) by
    cosine similarity between motion-centered frame embeddings and text
    embeddings, returning the best-matching label.
    """
    prompts = prompts or BASELINE_PROMPTS
    labels = list(prompts.keys())

    frames = decode_clip_frames(clip_bytes)
    picked = motion_centered_frames(frames, num_frames)

    image_embeds = get_image_embeds_base(model, processor, picked, device)
    text_embeds = get_text_embeds_base(model, processor, list(prompts.values()), device)

    image_embeds = image_embeds / image_embeds.norm(dim=-1, keepdim=True)
    text_embeds = text_embeds / text_embeds.norm(dim=-1, keepdim=True)

    scores = (image_embeds @ text_embeds.T).mean(dim=0)  # (K,) avg over frames
    return labels[int(scores.argmax())]
