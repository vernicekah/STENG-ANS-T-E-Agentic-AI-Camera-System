"""
Standalone smoke test for npu_handler's inference routes.

Sends real frames from test_case/fight.mp4 to each /infer/* endpoint the
same way event_handler's npu_worker does (image_b64 for single-frame routes,
frames_b64 for clip routes), and prints what came back -- including whether
a route is actually running its model or just returning a placeholder
because nothing is mounted.

Run against a live npu_handler, e.g.:
    docker compose up -d npu_handler
    python test_case.py
    python test_case.py --routes yoloe,xclip
    python test_case.py --base-url http://localhost:8084 --video test_case/fight.mp4
"""

import argparse
import json
import os
import time
import urllib.request
from pathlib import Path

from video_helper import decode_clip_frames, encode_frame_b64, extract_clip_frames_b64

DEFAULT_VIDEO = Path(__file__).parent / "test_case" / "fight.mp4"
DEFAULT_BASE_URL = os.environ.get("NPU_HANDLER_BASE_URL", "http://localhost:8084")


def post_json(url, payload, timeout=60):
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST",
    )
    start = time.time()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = json.loads(response.read().decode("utf-8"))
    return body, (time.time() - start) * 1000


def summarize(route, body, wall_ms):
    status = body.get("status")
    mode = body.get("mode")
    latency = body.get("latency_ms")
    passed = status == "success" and mode != "placeholder"
    tag = "OK" if passed else ("FAIL" if status != "success" else "SKIP")
    warn = "  (placeholder -- model not mounted)" if mode == "placeholder" else ""
    latency_str = f"{latency:.1f}" if isinstance(latency, (int, float)) else "-"
    print(f"[{tag:4s}] {route:12s} mode={str(mode):14s} server_ms={latency_str:>8s} wall_ms={wall_ms:8.1f}{warn}")

    outputs = body.get("outputs")
    if outputs is not None:
        rendered = json.dumps(outputs)
        print(f"         outputs: {rendered[:300]}{'...' if len(rendered) > 300 else ''}")
    if status != "success":
        print(f"         message: {body.get('message')}")
    return passed


TESTS = {}


def register(name):
    def deco(fn):
        TESTS[name] = fn
        return fn
    return deco


@register("dino")
def test_dino(base_url, frame_b64, frames_b64):
    return post_json(f"{base_url}/infer/dino", {"image_b64": frame_b64})


@register("internvl")
def test_internvl(base_url, frame_b64, frames_b64):
    return post_json(f"{base_url}/infer/internvl", {"image_b64": frame_b64, "text": "Describe the image."}, timeout=120)


@register("yoloe")
def test_yoloe(base_url, frame_b64, frames_b64):
    return post_json(f"{base_url}/infer/yoloe", {"image_b64": frame_b64})


@register("yoloe_clip")
def test_yoloe_clip(base_url, frame_b64, frames_b64):
    return post_json(f"{base_url}/infer/yoloe", {"frames_b64": frames_b64})


@register("videomae")
def test_videomae(base_url, frame_b64, frames_b64):
    return post_json(f"{base_url}/infer/videomae", {"frames_b64": frames_b64}, timeout=120)


@register("xclip")
def test_xclip(base_url, frame_b64, frames_b64):
    return post_json(f"{base_url}/infer/xclip", {"frames_b64": frames_b64}, timeout=120)


def check_health(base_url):
    try:
        with urllib.request.urlopen(f"{base_url}/health", timeout=5) as response:
            body = json.loads(response.read().decode("utf-8"))
        loaded = body.get("detail", {}).get("models_loaded", {})
        print(f"npu_handler status={body.get('status')} models_loaded={loaded}\n")
    except Exception as exc:
        print(f"WARNING: couldn't reach {base_url}/health ({exc}) -- is npu_handler running?\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL, help="npu_handler base URL (env NPU_HANDLER_BASE_URL)")
    ap.add_argument("--video", default=str(DEFAULT_VIDEO), help="Test clip to send")
    ap.add_argument("--routes", default=",".join(TESTS), help="Comma-separated subset of: " + ", ".join(TESTS))
    args = ap.parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        raise SystemExit(f"test clip not found: {video_path}")
    clip_bytes = video_path.read_bytes()

    frames = decode_clip_frames(clip_bytes)
    frame_b64 = encode_frame_b64(frames[len(frames) // 2])  # a representative middle frame
    frames_b64 = extract_clip_frames_b64(clip_bytes)
    print(f"Loaded {video_path} -> {len(frames)} frames, testing against {args.base_url}\n")

    check_health(args.base_url)

    routes = [r.strip() for r in args.routes.split(",") if r.strip()]
    results = {}
    for route in routes:
        test_fn = TESTS.get(route)
        if test_fn is None:
            print(f"[SKIP] unknown route '{route}' (known: {', '.join(TESTS)})")
            continue
        try:
            body, wall_ms = test_fn(args.base_url, frame_b64, frames_b64)
            results[route] = summarize(route, body, wall_ms)
        except Exception as exc:
            print(f"[FAIL] {route:12s} request error: {exc}")
            results[route] = False

    passed = sum(results.values())
    print(f"\n{passed}/{len(results)} routes returned a real (non-placeholder) result.")


if __name__ == "__main__":
    main()
