"""
Standalone smoke test for npu_handler's inference routes.

Sends real frames from test_case/fight.mp4 to each /infer/* endpoint the
same way event_handler's npu_worker does (image_b64 for single-frame routes,
frames_b64 for clip routes), and prints what came back -- including whether
a route is actually running its model or just returning a placeholder
because nothing is mounted.

Run against a live npu_handler, e.g.:
    cd services/npu_handler && ../../mera-env/bin/python3 main.py
    python test_case.py
    python test_case.py --routes yoloe,xclip
    python test_case.py --base-url http://localhost:8084 --video test_case/fight.mp4

Each run's full results are also written as JSON under test_case/results/,
and --serve starts a small HTTP server (default :8085) over that directory
so the file can be downloaded/browsed, e.g.:
    python test_case.py --serve
    curl -O http://localhost:8085/latest.json
Note: 8085 is also camera's overlay-stream port in docker-compose.yml --
if that container is running, pass --serve-port to use a free one instead.
"""

import argparse
import json
import os
import time
import urllib.request
from functools import partial
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path

from video_helper import decode_clip_frames, encode_frame_b64, extract_clip_frames_b64

DEFAULT_VIDEO = Path(__file__).parent / "test_case" / "fight.mp4"
DEFAULT_BASE_URL = os.environ.get("NPU_HANDLER_BASE_URL", "http://localhost:8084")
RESULTS_DIR = Path(__file__).parent / "test_case" / "results"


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


@register("internvl")
def test_internvl(base_url, frame_b64, frames_b64):
    return post_json(f"{base_url}/infer/internvl", {"image_b64": frame_b64, "text": "Describe the image."}, timeout=120)


@register("yoloe")
def test_yoloe(base_url, frame_b64, frames_b64):
    return post_json(f"{base_url}/infer/yoloe", {"image_b64": frame_b64})


@register("yoloe_clip")
def test_yoloe_clip(base_url, frame_b64, frames_b64):
    return post_json(f"{base_url}/infer/yoloe", {"frames_b64": frames_b64})


@register("xclip")
def test_xclip(base_url, frame_b64, frames_b64):
    return post_json(f"{base_url}/infer/xclip", {"frames_b64": frames_b64}, timeout=120)


@register("videomae")
def test_videomae(base_url, frame_b64, frames_b64):
    return post_json(f"{base_url}/infer/videomae", {"frames_b64": frames_b64}, timeout=120)


@register("fusion")
def test_fusion(base_url, frame_b64, frames_b64):
    # image_b64 (single representative frame), not frames_b64 -- FusionEngine
    # overrides infer_clip to run its full DINO+YOLO pipeline on every frame
    # individually, so a frames_b64 clip here would mean hundreds of full
    # forward passes instead of one.
    return post_json(f"{base_url}/infer/fusion", {"image_b64": frame_b64}, timeout=120)


def check_health(base_url):
    try:
        with urllib.request.urlopen(f"{base_url}/health", timeout=5) as response:
            body = json.loads(response.read().decode("utf-8"))
        loaded = body.get("detail", {}).get("models_loaded", {})
        print(f"npu_handler status={body.get('status')} models_loaded={loaded}\n")
    except Exception as exc:
        print(f"WARNING: couldn't reach {base_url}/health ({exc}) -- is npu_handler running?\n")


def save_results(run):
    """Write this run's results as JSON to test_case/results/, both a
    timestamped file (history) and latest.json (stable name to link/download).
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    dated_path = RESULTS_DIR / f"results_{stamp}.json"
    latest_path = RESULTS_DIR / "latest.json"
    body = json.dumps(run, indent=2)
    dated_path.write_text(body)
    latest_path.write_text(body)
    return dated_path


def serve_results(port):
    """Block, serving RESULTS_DIR over HTTP so results files can be
    downloaded/browsed at http://localhost:<port>/. Ctrl+C to stop.
    """
    handler = partial(SimpleHTTPRequestHandler, directory=str(RESULTS_DIR))
    try:
        server = ThreadingHTTPServer(("0.0.0.0", port), handler)
    except OSError as exc:
        print(f"\nCouldn't bind :{port} ({exc}) -- pass --serve-port to use a free one "
              f"(8085 collides with camera's overlay-stream port in docker-compose.yml).")
        return
    print(f"\nServing {RESULTS_DIR} at http://localhost:{port}/ "
          f"(e.g. http://localhost:{port}/latest.json) -- Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL, help="npu_handler base URL (env NPU_HANDLER_BASE_URL)")
    ap.add_argument("--video", default=str(DEFAULT_VIDEO), help="Test clip to send")
    ap.add_argument("--routes", default=",".join(TESTS), help="Comma-separated subset of: " + ", ".join(TESTS))
    ap.add_argument("--serve", action="store_true", help="After running, serve test_case/results/ over HTTP for download")
    ap.add_argument("--serve-port", type=int, default=8085, help="Port for --serve (default 8085)")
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
    run = {"video": str(video_path), "base_url": args.base_url, "started_at": time.time(), "routes": {}}
    for route in routes:
        test_fn = TESTS.get(route)
        if test_fn is None:
            print(f"[SKIP] unknown route '{route}' (known: {', '.join(TESTS)})")
            continue
        try:
            body, wall_ms = test_fn(args.base_url, frame_b64, frames_b64)
            passed = summarize(route, body, wall_ms)
            results[route] = passed
            run["routes"][route] = {"passed": passed, "wall_ms": wall_ms, "response": body}
        except Exception as exc:
            print(f"[FAIL] {route:12s} request error: {exc}")
            results[route] = False
            run["routes"][route] = {"passed": False, "error": str(exc)}

    passed = sum(results.values())
    run["passed"] = passed
    run["total"] = len(results)
    print(f"\n{passed}/{len(results)} routes returned a real (non-placeholder) result.")

    saved_path = save_results(run)
    print(f"Results written to {saved_path}")

    if args.serve:
        serve_results(args.serve_port)


if __name__ == "__main__":
    main()
