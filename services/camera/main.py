import base64
import json
import os
import queue
import shutil
import subprocess
import threading
import time
import urllib.request
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# Must be set before transformers/huggingface_hub are imported anywhere below
# (siglip_verifier.py) -- huggingface_hub reads these into module-level
# constants at import time, so setting them later has no effect. Forces
# AutoModel/AutoProcessor.from_pretrained() to resolve purely from this
# service's own models/ folder, never the network -- mirrors npu_handler's
# main.py, so the whole system is portable by copying models/ folders around,
# not by depending on a host-wide ~/.cache/huggingface.
os.environ.setdefault("HF_HUB_CACHE", "/app/models")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import cv2
import numpy as np

from unattended_object_algo import UnattendedObjectDetector, DetectorConfig
from siglip_verifier import SiglipVerifier, SiglipVerifierConfig
from config_loader import CONFIG

_cam_cfg = CONFIG["camera"]

CAPTURE_INTERVAL_SEC = float(os.environ.get("CAPTURE_INTERVAL_SEC", _cam_cfg.get("capture_interval_sec")))
CAMERA_DEVICE = os.environ.get("CAMERA_DEVICE", _cam_cfg.get("camera_device"))
TEST_MODE = os.environ.get("CAMERA_TEST_MODE", _cam_cfg.get("test_mode")).lower() in {"1", "true", "yes", "on"}
TEST_VIDEO_PATH = os.environ.get("TEST_VIDEO_PATH", _cam_cfg.get("test_video_path"))
SERVICE_PORT = int(os.environ.get("SERVICE_PORT", _cam_cfg.get("service_port")))
OVERLAY_STREAM_PORT = int(os.environ.get("OVERLAY_STREAM_PORT", _cam_cfg.get("overlay_stream_port")))
EVENT_HANDLER_URL = os.environ.get("EVENT_HANDLER_URL", _cam_cfg.get("event_handler_url"))
EVENT_HANDLER_CLIPS_URL = os.environ.get("EVENT_HANDLER_CLIPS_URL", _cam_cfg.get("event_handler_clips_url"))
NPU_HANDLER_URL = os.environ.get("NPU_HANDLER_URL", _cam_cfg.get("npu_handler_url"))
NPU_VIDEOMAE_URL = os.environ.get("NPU_VIDEOMAE_URL", _cam_cfg.get("npu_videomae_url"))
CLIPS_DIR = os.environ.get("CLIPS_DIR", _cam_cfg.get("clips_dir"))
OVERLAY_CLIPS_DIR = os.environ.get("OVERLAY_CLIPS_DIR", _cam_cfg.get("overlay_clips_dir"))
CLIP_FPS = float(os.environ.get("CLIP_FPS", _cam_cfg.get("clip_fps")))
CLIP_DURATION_SEC = float(os.environ.get("CLIP_DURATION_SEC", _cam_cfg.get("clip_duration_sec")))
CAPTURE_DELAY_SEC = float(os.environ.get("CAPTURE_DELAY_SEC", _cam_cfg.get("capture_delay_sec")))
CLIP_RETENTION_DAYS = float(os.environ.get("CLIP_RETENTION_DAYS", _cam_cfg.get("clip_retention_days")))
CLIPS_MAX_SIZE_GB = float(os.environ.get("CLIPS_MAX_SIZE_GB", _cam_cfg.get("clips_max_size_gb")))
CAMERA_ID = os.environ.get("CAMERA_ID", "Camera02")
UPLOAD_TO_DASHBOARD = os.environ.get("UPLOAD_TO_DASHBOARD", "true").lower() in {"1", "true", "yes", "on"}
DASHBOARD_API_BASE_URL = os.environ.get("DASHBOARD_API_BASE_URL", "http://dashboard.local/api").rstrip("/")
CAMERA_API_KEY = os.environ.get("CAMERA_API_KEY", "")
UPLOAD_TIMEOUT_SEC = float(os.environ.get("UPLOAD_TIMEOUT_SEC", "30"))
SNAPSHOT_UPLOAD_TIMEOUT_SEC = float(
    os.environ.get("SNAPSHOT_UPLOAD_TIMEOUT_SEC", "150")
)
UPLOAD_RETRIES = max(1, int(os.environ.get("UPLOAD_RETRIES", "3")))
CAMERA_LOCATION = os.environ.get("CAMERA_LOCATION", "Unknown Location")
BUILDING_NAME = os.environ.get("BUILDING_NAME", "Unknown Building")
REGION = os.environ.get("REGION", "Unknown Region")
MEDIA_UPLOAD_QUEUE_MAXSIZE = max(1, int(os.environ.get("MEDIA_UPLOAD_QUEUE_MAXSIZE", "32")))
WARMUP_FRAMES = 5

# Low-latency RTSP publishing to MediaMTX on the dashboard host.
# The camera process continues to own /dev/video0; no second webcam reader is
# created. Frames from capture_loop are copied into a tiny latest-frame queue.
RTSP_STREAM_ENABLED = os.environ.get(
    "RTSP_STREAM_ENABLED", "true"
).lower() in {"1", "true", "yes", "on"}
RTSP_BASE_URL = os.environ.get(
    "RTSP_BASE_URL", "rtsp://dashboard.local:8554"
).rstrip("/")
RTSP_URL = os.environ.get(
    "RTSP_URL", f"{RTSP_BASE_URL}/{CAMERA_ID}"
)
RTSP_WIDTH = int(os.environ.get("RTSP_WIDTH", "1280"))
RTSP_HEIGHT = int(os.environ.get("RTSP_HEIGHT", "720"))
RTSP_FPS = max(1, int(os.environ.get("RTSP_FPS", "15")))
RTSP_BITRATE = os.environ.get("RTSP_BITRATE", "2000k")
RTSP_RESTART_DELAY_SEC = float(
    os.environ.get("RTSP_RESTART_DELAY_SEC", "2")
)

# Both ai_agent and event_handler now ack these POSTs immediately (202/200)
# and run the NPU/InternVL/Whisper inference chain on a background thread, so
# this timeout only covers payload upload + that fast ack, never inference.
# Kept generous purely as headroom for a slow local network or a large clip
# base64 body; a longer downstream pipeline (e.g. a bounded-but-cold Whisper
# run) no longer pushes against it.
FRAME_SUBMIT_TIMEOUT_SEC = float(os.environ.get("FRAME_SUBMIT_TIMEOUT_SEC", "60"))
CLIP_SUBMIT_TIMEOUT_SEC = float(os.environ.get("CLIP_SUBMIT_TIMEOUT_SEC", "60"))

_state_lock = threading.Lock()
_state = {"status": "starting", "last_update": None, "detail": {}}

_latest_frame_lock = threading.Lock()
_latest_frame_jpg = None

# At most two raw frames are retained for the RTSP publisher. If FFmpeg or the
# network falls behind, stale frames are dropped instead of blocking capture,
# clip recording, or NPU/event processing.
_rtsp_frame_queue: queue.Queue = queue.Queue(maxsize=2)

# Media transfer is intentionally separate from the capture/inference path.
# Two workers keep clip capture moving even when Voyage embedding takes time.
_media_upload_queue: queue.Queue = queue.Queue(maxsize=MEDIA_UPLOAD_QUEUE_MAXSIZE)

# raw (unannotated) frame, kept for mark_non_suspicious() -- an "claimed"
# verdict arrives on the OverlayHandler's own request thread, not the
# capture_loop thread, so it needs some current frame to rebaseline the
# detector's background against and can't just reuse the frame variable
# capture_loop already has in scope.
_latest_raw_frame_lock = threading.Lock()
_latest_raw_frame = None

# _unattended_detector's process_frame()/mark_non_suspicious() both mutate
# its internal state (bg_gray, tracked) with no locking of their own.
# capture_loop calls process_frame continuously on its own thread;
# mark_non_suspicious can now be called from an OverlayHandler request
# thread when a "claimed" verdict arrives -- this lock keeps those two
# threads from touching the detector's state at the same time.
_detector_lock = threading.Lock()

_latest_overlay_lock = threading.Lock()
_latest_overlay_clip_path = None

# TEST_MODE only: how far into TEST_VIDEO_PATH's own audio track the
# simulated live feed has "played", so each saved clip's muxed-in audio
# window advances in step with the looping video instead of always starting
# from 0:00 -- see mux_test_clip_audio / _probe_test_video_duration below.
_test_audio_cursor_sec = 0.0
_test_video_duration_sec = None

_det_cfg = CONFIG["detector"]
_clip_cfg = CONFIG["siglip_verifier"]
_verifier = None
if _clip_cfg.getboolean("enabled"):
    _verifier = SiglipVerifier(SiglipVerifierConfig(
        device=_clip_cfg.get("device"),
        model_name=_clip_cfg.get("model_name"),
        context_padding=_clip_cfg.getint("context_padding"),
        accept_threshold=_clip_cfg.getfloat("accept_threshold"),
    ))

_unattended_detector = UnattendedObjectDetector(DetectorConfig(
    kernel_size=_det_cfg.getint("kernel_size"),
    morph_iterations=_det_cfg.getint("morph_iterations"),
    canny_low=_det_cfg.getint("canny_low"),
    canny_high=_det_cfg.getint("canny_high"),
    diff_threshold=_det_cfg.getint("diff_threshold"),
    warmup_frames=_det_cfg.getint("warmup_frames"),
    offsets=tuple(int(x) for x in _det_cfg.get("offsets").split(",")),
    min_object_area=_det_cfg.getint("min_object_area"),
    max_object_area=_det_cfg.getint("max_object_area"),
    confirm_frames=_det_cfg.getint("confirm_frames"),
    centroid_tolerance=_det_cfg.getfloat("centroid_tolerance"),
    border_margin=_det_cfg.getint("border_margin"),
    max_aspect_ratio=_det_cfg.getfloat("max_aspect_ratio"),
    edge_close_kernel_size=_det_cfg.getint("edge_close_kernel_size"),
), verifier=_verifier)

# tracked-object keys already reported to event_handler, so a still-static
# object doesn't re-trigger every frame for as long as it stays confirmed.
# key -> "pending" (reported, awaiting an operator verdict) or "ignore"
# (operator confirmed it's benign, suppressed for good). A "claimed" verdict
# removes the key entirely instead of storing a third state, so the same
# spot is treated as brand new and can flag again -- see
# receive_unattended_verdict() and report_unattended_objects() below.
_unattended_state = {}
_unattended_state_lock = threading.Lock()


def set_status(status: str, **detail):
    with _state_lock:
        _state["status"] = status
        _state["last_update"] = time.time()
        _state["detail"] = detail


def queue_rtsp_frame(frame):
    """Offer the newest raw camera frame to the RTSP worker without blocking."""
    if not RTSP_STREAM_ENABLED or frame is None:
        return

    try:
        _rtsp_frame_queue.put_nowait(frame.copy())
        return
    except queue.Full:
        pass

    # Drop one stale frame and replace it with the newest.
    try:
        _rtsp_frame_queue.get_nowait()
    except queue.Empty:
        pass

    try:
        _rtsp_frame_queue.put_nowait(frame.copy())
    except queue.Full:
        # Another producer cannot exist today, but silently drop rather than
        # ever blocking the camera loop.
        pass


def _rtsp_ffmpeg_command():
    keyframe_interval = max(RTSP_FPS * 2, 1)
    return [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "warning",
        "-f",
        "rawvideo",
        "-pixel_format",
        "bgr24",
        "-video_size",
        f"{RTSP_WIDTH}x{RTSP_HEIGHT}",
        "-framerate",
        str(RTSP_FPS),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-tune",
        "zerolatency",
        "-pix_fmt",
        "yuv420p",
        "-profile:v",
        "baseline",
        "-bf",
        "0",
        "-g",
        str(keyframe_interval),
        "-keyint_min",
        str(keyframe_interval),
        "-sc_threshold",
        "0",
        "-b:v",
        RTSP_BITRATE,
        "-f",
        "rtsp",
        "-rtsp_transport",
        "tcp",
        RTSP_URL,
    ]


def _close_rtsp_process(process):
    if process is None:
        return
    try:
        if process.stdin is not None:
            process.stdin.close()
    except OSError:
        pass
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        process.terminate()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()


def rtsp_publish_loop():
    """Publish the camera's existing frames to MediaMTX over RTSP.

    This deliberately does not open CAMERA_DEVICE. capture_loop remains the
    only owner of /dev/video0, which avoids USB camera contention.
    """
    if not RTSP_STREAM_ENABLED:
        print("[camera] RTSP stream disabled")
        return

    if shutil.which("ffmpeg") is None:
        print("[camera] RTSP disabled: ffmpeg is not installed in camera image")
        return

    period = 1.0 / RTSP_FPS
    process = None

    while True:
        try:
            print(
                f"[camera] RTSP publishing {RTSP_WIDTH}x{RTSP_HEIGHT} "
                f"@ {RTSP_FPS} FPS {RTSP_BITRATE} -> {RTSP_URL}"
            )
            process = subprocess.Popen(
                _rtsp_ffmpeg_command(),
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                bufsize=0,
            )

            next_send = time.monotonic()

            while process.poll() is None:
                try:
                    frame = _rtsp_frame_queue.get(timeout=1.0)
                except queue.Empty:
                    continue

                # Always send the newest available frame.
                while True:
                    try:
                        frame = _rtsp_frame_queue.get_nowait()
                    except queue.Empty:
                        break

                now = time.monotonic()
                if now < next_send:
                    time.sleep(next_send - now)

                if frame.shape[1] != RTSP_WIDTH or frame.shape[0] != RTSP_HEIGHT:
                    frame = cv2.resize(
                        frame,
                        (RTSP_WIDTH, RTSP_HEIGHT),
                        interpolation=cv2.INTER_LINEAR,
                    )

                frame = np.ascontiguousarray(frame, dtype=np.uint8)

                if process.stdin is None:
                    raise BrokenPipeError("FFmpeg stdin is unavailable")

                process.stdin.write(frame.tobytes())
                next_send = max(next_send + period, time.monotonic())

            raise RuntimeError(
                f"FFmpeg exited with code {process.returncode}"
            )

        except (BrokenPipeError, OSError, RuntimeError) as exc:
            print(
                f"[camera] RTSP publisher disconnected ({exc}); "
                f"retrying in {RTSP_RESTART_DELAY_SEC:.1f}s"
            )
        finally:
            _close_rtsp_process(process)
            process = None

        time.sleep(max(0.2, RTSP_RESTART_DELAY_SEC))


def set_latest_frame(frame):
    """Stash the most recently captured frame (as jpg bytes) for /stream."""
    global _latest_frame_jpg
    ok, buf = cv2.imencode(".jpg", frame)
    if ok:
        with _latest_frame_lock:
            _latest_frame_jpg = buf.tobytes()


def set_latest_raw_frame(frame):
    """Stash the most recently captured raw (unannotated) frame, for
    mark_non_suspicious() when a "claimed" verdict arrives off-thread.
    """
    global _latest_raw_frame
    with _latest_raw_frame_lock:
        _latest_raw_frame = frame


def save_overlay_clip(frames):
    """Assemble annotated frames (from event_handler's /overlay POST) into an
    mp4 and atomically swap it in as the file OVERLAY_STREAM_PORT's /stream
    serves for download -- kept separate from the raw live feed's
    SERVICE_PORT/stream so this bursty, clip-delayed content never interrupts
    the live view.
    """
    global _latest_overlay_clip_path
    if not frames:
        return
    os.makedirs(OVERLAY_CLIPS_DIR, exist_ok=True)
    # cv2.VideoWriter picks its muxer from the file extension, so the temp
    # name must still end in .mp4 -- a .tmp suffix makes it silently fail to
    # open (no exception, just no file), which then breaks the os.replace below.
    tmp_path = os.path.join(OVERLAY_CLIPS_DIR, "latest.tmp.mp4")
    final_path = os.path.join(OVERLAY_CLIPS_DIR, "latest.mp4")

    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(tmp_path, cv2.VideoWriter_fourcc(*"mp4v"), CLIP_FPS, (w, h))
    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()

    os.replace(tmp_path, final_path)  # atomic, so a concurrent GET never sees a partial file
    with _latest_overlay_lock:
        _latest_overlay_clip_path = final_path


def open_camera():
    if TEST_MODE:
        if not os.path.isfile(TEST_VIDEO_PATH):
            raise RuntimeError(f"CAMERA_TEST_MODE is on but no video found at {TEST_VIDEO_PATH}")
        cap = cv2.VideoCapture(TEST_VIDEO_PATH)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open test video at {TEST_VIDEO_PATH}")
        return cap

    cap = cv2.VideoCapture(CAMERA_DEVICE)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open camera at {CAMERA_DEVICE}")
    return cap


def capture_image(cap):
    ret, frame = cap.read()
    if not ret and TEST_MODE:
        # hit end of file -- loop back to the start so the file simulates a
        # continuous live feed instead of ending after one pass
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ret, frame = cap.read()
    if not ret:
        raise RuntimeError("Failed to read frame from camera")
    return frame


def warm_up_camera(cap):
    if TEST_MODE:
        return  # no auto-exposure to settle when reading from a file
    for _ in range(WARMUP_FRAMES):
        capture_image(cap)
        time.sleep(0.1)  # let auto-exposure settle


def _probe_test_video_duration():
    """ffprobe TEST_VIDEO_PATH's duration once, cached module-wide -- needed
    to know when the audio cursor should wrap back to 0 in step with the
    looping video (capture_image already loops the frames independently).
    """
    global _test_video_duration_sec
    if _test_video_duration_sec is not None:
        return _test_video_duration_sec
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", TEST_VIDEO_PATH],
        capture_output=True, timeout=10,
    )
    _test_video_duration_sec = float(result.stdout.strip())
    return _test_video_duration_sec


def mux_test_clip_audio(video_path, duration_sec):
    """TEST_MODE only: cv2.VideoWriter (used by save_clips) is video-only, so
    a clip built from TEST_VIDEO_PATH never carries its audio track even
    though the source file has one. Mux in the audio window starting at the
    current test-audio cursor, advance the cursor, and wrap via
    -stream_loop -1 on the audio input so a window crossing the end of the
    source file just continues from its start -- mirrors how capture_image
    loops the video frames for the same simulated live feed.

    Returns True if the clip now has a muxed-in audio track, False if muxing
    failed (video_path is left as the video-only original) -- the caller
    uses this to tell event_handler whether the clip it's about to receive
    actually has audio, instead of event_handler having to probe the file
    itself.
    """
    global _test_audio_cursor_sec
    start_sec = _test_audio_cursor_sec
    duration = _probe_test_video_duration()
    _test_audio_cursor_sec = (start_sec + duration_sec) % duration

    tmp_path = video_path + ".withaudio.tmp.mp4"
    try:
        result = subprocess.run(
            [
                "ffmpeg", "-v", "error", "-y",
                "-i", video_path,
                "-stream_loop", "-1", "-ss", str(start_sec), "-i", TEST_VIDEO_PATH,
                "-t", str(duration_sec),
                "-map", "0:v:0", "-map", "1:a:0",
                # downmix to mono: the native aac encoder rejects 5.1/6-channel
                # layouts (some test clips have them), and YAMNet wants mono anyway
                "-c:v", "copy", "-c:a", "aac", "-ac", "1", "-shortest",
                tmp_path,
            ],
            capture_output=True, timeout=30,
        )
        if result.returncode != 0:
            print(f"[camera] failed to mux test audio into clip: {result.stderr.decode(errors='replace')}")
            return False
        os.replace(tmp_path, video_path)
        return True
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"[camera] failed to mux test audio into clip: {exc}")
        return False
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def save_clips(frames, prefix="clip", fps=None):
    """Write a sequence of frames to disk as a single mp4 clip. Returns
    (path, has_audio), or (None, False) if there are no frames to write.

    `fps` should be the *actual* rate the frames were captured at (real
    elapsed wall-clock seconds / frame count), not the configured CLIP_FPS --
    capture_loop's inner loop runs at whatever rate CAPTURE_INTERVAL_SEC's
    sleep actually achieves, which doesn't match CLIP_FPS, so stamping the
    container at CLIP_FPS made every saved clip play back in slow motion
    relative to how long the capture window really was. Falls back to
    CLIP_FPS only if the caller doesn't know the real rate.

    `has_audio` is only ever True in TEST_MODE (a real CAMERA_DEVICE capture
    has no mic, so cv2.VideoWriter's clip is always video-only) -- checked
    here, once, right after muxing, so event_handler doesn't need to probe
    the clip itself before deciding whether to call YAMNet.
    """
    if not frames:
        return None, False
    if not fps or fps <= 0:
        fps = CLIP_FPS
    date = time.strftime("%d_%m_%Y", time.localtime())
    os.makedirs(CLIPS_DIR + "/" + date, exist_ok=True)
    path = os.path.join(CLIPS_DIR, date, f"{prefix}_{int(time.time())}.mp4")


    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()

    has_audio = False
    if TEST_MODE:
        has_audio = mux_test_clip_audio(path, len(frames) / fps)

    return path, has_audio


def _encode_image_b64(image):
    ok, buf = cv2.imencode(".jpg", image)
    if not ok:
        raise RuntimeError("failed to encode image")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _post_json(url, payload, timeout=5):
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def send_frame_to_event_handler(frame, unattended_keys=None, timeout=FRAME_SUBMIT_TIMEOUT_SEC):
    """POST a single captured frame to event_handler, which republishes it
    to Kafka and runs downstream detection. `unattended_keys` (grid_x,
    grid_y) tuples, when given, let event_handler surface which objects this
    frame is reporting so an operator's later ignore/claimed verdict can be
    matched back to them.
    """
    body = {
        "image_b64": _encode_image_b64(frame),
        "camera_id": CAMERA_ID,
        "location": CAMERA_LOCATION,
        "building_name": BUILDING_NAME,
        "region": REGION,
    }
    if unattended_keys:
        body["unattended_keys"] = [list(key) for key in unattended_keys]
    return _post_json(EVENT_HANDLER_URL, body, timeout=timeout)


def report_unattended_objects(frame, unattended):
    """Forward newly-confirmed unattended objects to event_handler.

    `unattended` keeps listing a tracked object every frame for as long as
    it stays confirmed, so this only acts on keys with no state yet -- keys
    already "pending" (awaiting a verdict) or "ignore" (operator confirmed
    benign) are skipped. A "claimed" verdict deletes the key from
    _unattended_state entirely (see receive_unattended_verdict), so the same
    spot reads as brand new here and can be reported again.
    """
    with _unattended_state_lock:
        new_keys = [obj["key"] for obj in unattended if obj["key"] not in _unattended_state]
        for key in new_keys:
            _unattended_state[key] = "pending"
    if not new_keys:
        return
    try:
        send_frame_to_event_handler(frame, unattended_keys=new_keys)
        print(f"[camera] reported {len(new_keys)} new unattended object(s) to event_handler")
    except Exception as exc:
        # the report never reached event_handler, so there's nothing for an
        # operator to act on -- undo the pending mark so it gets retried
        # instead of being stuck unreportable forever
        with _unattended_state_lock:
            for key in new_keys:
                if _unattended_state.get(key) == "pending":
                    del _unattended_state[key]
        print(f"[camera] failed to report unattended object to event_handler: {exc}")


def receive_unattended_verdict(key, verdict):
    """Apply an operator's ignore/claimed verdict (relayed by event_handler
    from OPERATOR_DECISIONS_TOPIC).

    "ignore": permanent, region-agnostic suppression -- this exact key never
    reports again, regardless of what shows up there later. Handled purely
    via _unattended_state; the detector itself isn't touched, since a
    genuinely different future object in the same spot should still be free
    to look different from the background and get flagged on its own merits.

    "claimed": this specific object has been dealt with. Bakes its bbox into
    the detector's background (mark_non_suspicious) so it stops reading as
    foreground, then evicts the key from _unattended_state -- if something
    new is later dropped in the same spot, that creates a fresh diff against
    the now-updated background and reports as a new detection.
    """
    key = tuple(key)
    if verdict == "ignore":
        with _unattended_state_lock:
            _unattended_state[key] = "ignore"
    elif verdict == "claimed":
        with _latest_raw_frame_lock:
            frame = _latest_raw_frame
        if frame is not None:
            with _detector_lock:
                _unattended_detector.mark_non_suspicious(key, frame)
        with _unattended_state_lock:
            _unattended_state.pop(key, None)
    else:
        raise ValueError(f"unknown verdict {verdict!r}")


def send_clip_to_event_handler(
    clip_path,
    has_audio,
    *,
    event_id,
    recorded_at,
    timeout=CLIP_SUBMIT_TIMEOUT_SEC,
):
    """POST a saved MP4 clip plus correlation metadata to the local AI
    pipeline. `has_audio` (decided once in save_clips, when the clip was
    written) rides along as the "audio" flag so event_handler knows whether
    to call YAMNet on this clip without re-probing the file itself.
    """
    with open(clip_path, "rb") as f:
        clip_b64 = base64.b64encode(f.read()).decode("ascii")
    return _post_json(
        EVENT_HANDLER_CLIPS_URL,
        {
            "clip_b64": clip_b64,
            "camera_id": CAMERA_ID,
            "audio": has_audio,
            "event_id": event_id,
            "recorded_at": recorded_at,
            "location": CAMERA_LOCATION,
            "building_name": BUILDING_NAME,
            "region": REGION,
        },
        timeout=timeout,
    )


def _multipart_body(fields, *, file_field, filename, content_type, file_bytes):
    """Build one small multipart/form-data request without extra dependencies."""
    boundary = f"----AgenticCameraBoundary{uuid.uuid4().hex}"
    body = bytearray()
    for name, value in fields.items():
        body.extend(f"--{boundary}\r\n".encode())
        body.extend(
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode()
        )
        body.extend(str(value).encode())
        body.extend(b"\r\n")

    body.extend(f"--{boundary}\r\n".encode())
    body.extend(
        f'Content-Disposition: form-data; name="{file_field}"; filename="{filename}"\r\n'.encode()
    )
    body.extend(f"Content-Type: {content_type}\r\n\r\n".encode())
    body.extend(file_bytes)
    body.extend(b"\r\n")
    body.extend(f"--{boundary}--\r\n".encode())
    return boundary, bytes(body)

def _post_dashboard_multipart(
    endpoint,
    *,
    fields,
    file_field,
    filename,
    content_type,
    file_bytes,
    timeout=None,
):
    """POST media to dashboard.local with bounded retry/backoff.

    The same event_id is reused on every retry; dashboard ingest is idempotent,
    so a response lost after a successful write does not create duplicates.
    """
    if not CAMERA_API_KEY or CAMERA_API_KEY.startswith("REPLACE_WITH"):
        raise RuntimeError(
            "CAMERA_API_KEY is not configured. It must match "
            "CAMERA_INGEST_API_KEY on the dashboard computer."
        )

    boundary, body = _multipart_body(
        fields,
        file_field=file_field,
        filename=filename,
        content_type=content_type,
        file_bytes=file_bytes,
    )
    url = f"{DASHBOARD_API_BASE_URL}/{endpoint.lstrip('/')}"
    last_exc = None
    for attempt in range(1, UPLOAD_RETRIES + 1):
        request = urllib.request.Request(
            url,
            data=body,
            headers={
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "X-Camera-Key": CAMERA_API_KEY,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout or UPLOAD_TIMEOUT_SEC) as response:
                return json.loads(response.read().decode("utf-8"))
        except Exception as exc:
            last_exc = exc
            if attempt < UPLOAD_RETRIES:
                delay = min(2 ** (attempt - 1), 5)
                print(
                    f"[camera] dashboard {endpoint} attempt "
                    f"{attempt}/{UPLOAD_RETRIES} failed: {exc}; retrying in {delay}s"
                )
                time.sleep(delay)
    raise last_exc


def upload_clip_to_dashboard(clip_path, event_id, recorded_at):
    """Upload an MP4 directly to dashboard.local for dashboard-PC disk storage."""
    if not UPLOAD_TO_DASHBOARD:
        return {"status": "disabled"}

    with open(clip_path, "rb") as f:
        clip_bytes = f.read()

    return _post_dashboard_multipart(
        "ingest/clips",
        fields={
            "camera_id": CAMERA_ID,
            "event_id": event_id,
            "recorded_at": recorded_at,
            "duration_seconds": str(CLIP_DURATION_SEC),
        },
        file_field="clip",
        filename=f"{event_id}.mp4",
        content_type="video/mp4",
        file_bytes=clip_bytes,
    )


def upload_snapshot_to_dashboard(snapshot_jpg, event_id, captured_at):
    """Upload the clip's exact middle frame.

    The dashboard writes this JPEG to its snapshot directory, calls Voyage
    multimodal embedding there, and stores the resulting vector in MongoDB.
    """
    if not UPLOAD_TO_DASHBOARD:
        return {"status": "disabled"}

    return _post_dashboard_multipart(
        "ingest/snapshots",
        fields={
            "camera_id": CAMERA_ID,
            "snapshot_id": event_id,
            "captured_at": captured_at,
            "location": CAMERA_LOCATION,
            "building_name": BUILDING_NAME,
            "region": REGION,
        },
        file_field="snapshot",
        filename=f"{event_id}.jpg",
        content_type="image/jpeg",
        file_bytes=snapshot_jpg,
        timeout=SNAPSHOT_UPLOAD_TIMEOUT_SEC,
    )


def enqueue_event_media_upload(clip_path, middle_frame, event_id, recorded_at):
    """Queue both media objects without blocking camera capture on Wi-Fi/Voyage."""
    ok, encoded = cv2.imencode(".jpg", middle_frame)
    if not ok:
        raise RuntimeError("Could not JPEG-encode middle-frame snapshot")
    task = {
        "clip_path": clip_path,
        "snapshot_jpg": encoded.tobytes(),
        "event_id": event_id,
        "recorded_at": recorded_at,
    }
    # Reliability is more important than dropping event media. If the network
    # is down long enough to fill the queue, capture applies backpressure here.
    _media_upload_queue.put(task)


def dashboard_media_upload_worker():
    while True:
        task = _media_upload_queue.get()
        retry_needed = False
        try:
            if not task.get("clip_done"):
                try:
                    result = upload_clip_to_dashboard(
                        task["clip_path"],
                        event_id=task["event_id"],
                        recorded_at=task["recorded_at"],
                    )
                    task["clip_done"] = True
                    print(
                        f"[camera] dashboard clip upload: {result.get('status')} "
                        f"event_id={task['event_id']}"
                    )
                except Exception as exc:
                    retry_needed = True
                    print(
                        f"[camera] dashboard clip upload failed "
                        f"event_id={task['event_id']}: {exc}"
                    )

            # Clip failure must never prevent snapshot storage/embedding.
            if not task.get("snapshot_done"):
                try:
                    result = upload_snapshot_to_dashboard(
                        task["snapshot_jpg"],
                        event_id=task["event_id"],
                        captured_at=task["recorded_at"],
                    )
                    task["snapshot_done"] = True
                    print(
                        f"[camera] dashboard snapshot upload: {result.get('status')} "
                        f"event_id={task['event_id']} "
                        f"embedding_dim={result.get('embedding_dimension')}"
                    )
                except Exception as exc:
                    retry_needed = True
                    print(
                        f"[camera] dashboard snapshot upload failed "
                        f"event_id={task['event_id']}: {exc}"
                    )

            if retry_needed:
                # Keep the same event_id and retry later. Both dashboard
                # endpoints are idempotent, so partial success is safe.
                time.sleep(5)
                _media_upload_queue.put(task)
        finally:
            _media_upload_queue.task_done()


## ===== Depreciated ====
# def send_image_to_npu(image, timeout=5):
#     """Manual/debug helper: POST a frame straight to npu_handler instead of
#     going through event_handler.
#     """
#     try:
#         return _post_json(NPU_HANDLER_URL, {"image_b64": _encode_image_b64(image)}, timeout=timeout)
#     except Exception as exc:
#         return {"status": "error", "message": str(exc)}


# def send_clip_to_npu(frames, timeout=5):
#     """Manual/debug helper: POST a sequence of frames to npu_handler's
#     clip-based route (VideoMAE action recognition).
#     """
#     try:
#         frames_b64 = [_encode_image_b64(frame) for frame in frames]
#         return _post_json(NPU_VIDEOMAE_URL, {"frames_b64": frames_b64}, timeout=timeout)
#     except Exception as exc:
#         return {"status": "error", "message": str(exc)}
#========================

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            self._serve_health()
        elif self.path == "/stream":
            self._serve_stream()
        else:
            self.send_response(404)
            self.end_headers()

    def _serve_health(self):
        with _state_lock:
            body = json.dumps(_state).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _serve_stream(self):
        """MJPEG stream, viewable by pointing a browser at /stream."""
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        try:
            while True:
                with _latest_frame_lock:
                    jpg = _latest_frame_jpg
                if jpg is not None:
                    self.wfile.write(b"--frame\r\n")
                    self.wfile.write(b"Content-Type: image/jpeg\r\n")
                    self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii"))
                    self.wfile.write(jpg)
                    self.wfile.write(b"\r\n")
                time.sleep(max(CAPTURE_INTERVAL_SEC, 0.05))
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, *args):
        pass


class OverlayHandler(BaseHTTPRequestHandler):
    """Separate server (OVERLAY_STREAM_PORT) dedicated to the annotated
    clip frames npu_handler/event_handler push back -- kept off SERVICE_PORT
    so this bursty, clip-delayed feed never interrupts the raw live /stream.
    """

    def do_GET(self):
        if self.path != "/stream":
            self.send_response(404)
            self.end_headers()
            return

        with _latest_overlay_lock:
            path = _latest_overlay_clip_path
        if path is None or not os.path.exists(path):
            self.send_response(404)
            self.end_headers()
            return

        with open(path, "rb") as f:
            body = f.read()
        self.send_response(200)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Content-Disposition", 'attachment; filename="overlay_clip.mp4"')
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        routes = {
            "/overlay": self._handle_overlay,
            "/unattended/verdict": self._handle_unattended_verdict,
        }
        handler = routes.get(self.path)
        if handler is None:
            self.send_response(404)
            self.end_headers()
            return

        length = int(self.headers.get("Content-Length", 0))
        try:
            payload = json.loads(self.rfile.read(length))
            response = handler(payload)
            status_code = 200
        except Exception as exc:
            print(f"[camera] {self.path} failed: {exc}")
            response = {"status": "error", "message": str(exc)}
            status_code = 400

        body = json.dumps(response).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _handle_overlay(self, payload):
        frames = []
        for frame_b64 in payload["frames_b64"]:
            buf = np.frombuffer(base64.b64decode(frame_b64), dtype=np.uint8)
            frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if frame is not None:
                frames.append(frame)
        save_overlay_clip(frames)
        print(f"[camera] received {len(frames)} overlay frames, saved to {OVERLAY_CLIPS_DIR}/latest.mp4")
        return {"status": "success"}

    def _handle_unattended_verdict(self, payload):
        receive_unattended_verdict(payload["key"], payload["verdict"])
        print(f"[camera] applied unattended verdict key={payload['key']} verdict={payload['verdict']}")
        return {"status": "success"}

    def log_message(self, *args):
        pass


def serve_http():
    server = ThreadingHTTPServer(("0.0.0.0", SERVICE_PORT), Handler)
    server.daemon_threads = True  # don't let a lingering /stream connection block shutdown
    print(f"[camera] listening on :{SERVICE_PORT} (GET /health, GET /stream)")
    server.serve_forever()


def serve_overlay_http():
    server = ThreadingHTTPServer(("0.0.0.0", OVERLAY_STREAM_PORT), OverlayHandler)
    server.daemon_threads = True
    print(f"[camera] overlay listening on :{OVERLAY_STREAM_PORT} (GET /stream, POST /overlay, POST /unattended/verdict)")
    server.serve_forever()


def prune_old_clips(max_age_days=CLIP_RETENTION_DAYS):
    """Remove date folders (named %d_%m_%Y) under CLIPS_DIR older than max_age_days."""
    if not os.path.isdir(CLIPS_DIR):
        return
    cutoff = time.time() - max_age_days * 86400
    for folder in os.listdir(CLIPS_DIR):
        folder_path = os.path.join(CLIPS_DIR, folder)
        if not os.path.isdir(folder_path):
            continue
        try:
            folder_date = time.mktime(time.strptime(folder, "%d_%m_%Y"))
        except ValueError:
            continue
        if folder_date < cutoff:
            shutil.rmtree(folder_path)
            print(f"[camera] removed {folder_path} (older than {max_age_days} days)")


def prune_clips_by_size(max_size_gb=CLIPS_MAX_SIZE_GB):
    """Delete oldest clip files under CLIPS_DIR until total size <= max_size_gb."""
    if not os.path.isdir(CLIPS_DIR):
        return
    max_bytes = max_size_gb * 1024**3
    files = []
    for root, _dirs, names in os.walk(CLIPS_DIR):
        for name in names:
            path = os.path.join(root, name)
            files.append((os.path.getmtime(path), path, os.path.getsize(path)))
    files.sort()  # oldest first

    total = sum(size for _mtime, _path, size in files)
    for _mtime, path, size in files:
        if total <= max_bytes:
            break
        os.remove(path)
        total -= size
        print(f"[camera] removed {path} ({max_size_gb}GB clips cap)")


def capture_loop(cap):
    clips_saved = 0
    start_time = time.time()
    while True:
        frames = []
        clip_start = time.time()
        try:
            while time.time() - clip_start < CLIP_DURATION_SEC:
                frame = capture_image(cap)
                frames.append(frame)
                queue_rtsp_frame(frame)
                set_latest_raw_frame(frame)
                with _detector_lock:
                    annotated, unattended = _unattended_detector.process_frame(frame)
                set_latest_frame(annotated)
                report_unattended_objects(frame, unattended)
                time.sleep(CAPTURE_INTERVAL_SEC)

            elapsed = time.time() - clip_start
            actual_fps = len(frames) / elapsed if elapsed > 0 else CLIP_FPS
            path, has_audio = save_clips(frames, prefix="clip", fps=actual_fps)
            event_id = f"{CAMERA_ID}-{int(time.time() * 1000)}"
            recorded_at = datetime.now(timezone.utc).isoformat()
            middle_frame = frames[len(frames) // 2]

            # Inference/Kafka and media upload are independent transports. A
            # failure in one must not suppress the other.
            try:
                submit_result = send_clip_to_event_handler(
                    path,
                    has_audio,
                    event_id=event_id,
                    recorded_at=recorded_at,
                )
                print(
                    f"[camera] event handler submit: "
                    f"{submit_result.get('status')} event_id={event_id}"
                )
            except Exception as event_exc:
                print(
                    f"[camera] event handler submit failed "
                    f"event_id={event_id}: {event_exc}"
                )

            try:
                enqueue_event_media_upload(
                    path,
                    middle_frame,
                    event_id=event_id,
                    recorded_at=recorded_at,
                )
            except Exception as upload_exc:
                print(
                    f"[camera] failed to queue dashboard media "
                    f"event_id={event_id}: {upload_exc}"
                )

            clips_saved += 1
            set_status("running", clips_saved=clips_saved, last_clip=path, last_capture_at=time.time())
            print(f"[camera] saved {CLIP_DURATION_SEC}s clip to {path}")
            prune_clips_by_size()
            if time.time() - start_time > 24 * 3600:  # only prune once per day
                start_time = time.time()
                prune_old_clips()

        except Exception as exc:
            set_status("degraded", reason=str(exc))
            print(f"[camera] capture error: {exc}")

        if CAPTURE_DELAY_SEC > 0:
            # Keep the live /stream updating during the gap between clips --
            # these frames are shown and run through the unattended-object
            # detector like any other, just not accumulated into a clip.
            delay_start = time.time()
            while time.time() - delay_start < CAPTURE_DELAY_SEC:
                frame = capture_image(cap)
                queue_rtsp_frame(frame)
                set_latest_raw_frame(frame)
                with _detector_lock:
                    annotated, unattended = _unattended_detector.process_frame(frame)
                set_latest_frame(annotated)
                report_unattended_objects(frame, unattended)
                time.sleep(CAPTURE_INTERVAL_SEC)


def main():
    threading.Thread(target=serve_http, daemon=True).start()
    threading.Thread(target=serve_overlay_http, daemon=True).start()
    for index in range(2):
        threading.Thread(
            target=dashboard_media_upload_worker,
            name=f"dashboard-media-upload-{index + 1}",
            daemon=True,
        ).start()
    if RTSP_STREAM_ENABLED:
        threading.Thread(
            target=rtsp_publish_loop,
            name="camera-rtsp-publisher",
            daemon=True,
        ).start()

    cap = open_camera()
    warm_up_camera(cap)
    if TEST_MODE:
        print(f"[camera] TEST_MODE: looping {TEST_VIDEO_PATH} as a simulated live feed")
    print(f"[camera] warmed up, capturing {CLIP_DURATION_SEC}s clips to {CLIPS_DIR} every {CAPTURE_INTERVAL_SEC}s per frame")

    try:
        capture_loop(cap)
    finally:
        cap.release()


if __name__ == "__main__":
    main()
