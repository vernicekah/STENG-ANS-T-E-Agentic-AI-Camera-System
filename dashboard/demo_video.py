import json
from pathlib import Path
from html import escape
from datetime import datetime

from fastapi import APIRouter, Form, File, UploadFile
from fastapi.responses import HTMLResponse, FileResponse

# Stored demo video shown in the dashboard Demo Video tab.
# The camera/VLM script can also use this same file as its input source.
DEMO_VIDEO_DIR = Path("/home/pc2/Desktop/dashboard/demo_videos")
DEFAULT_DEMO_VIDEO_PATH = None
SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
CONTROL_DIR = Path("/tmp/agentic_camera_control")
CONTROL_FILE = CONTROL_DIR / "source.json"
PROMPT_FILE = CONTROL_DIR / "vlm_prompt.json"
MODEL_FILE = CONTROL_DIR / "model.json"
DINO_CONTROL_FILE = CONTROL_DIR / "dino_control.json"
DINO_QUERY_UPLOAD_DIR = CONTROL_DIR / "dino_query_uploads"
DEFAULT_MODEL = "internvl3"
ALLOWED_MODELS = {"internvl3", "detr", "dino", "videomae"}
DEMO_STATE_FILE = Path("/tmp/agentic_camera_demo/latest.json")
DEFAULT_VLM_PROMPT = "Describe the scene in detail. Look out for held objects."
DEFAULT_MAX_TOKENS = 100
MIN_MAX_TOKENS = 10
MAX_MAX_TOKENS = 300

router = APIRouter()


def clamp_max_tokens(value):
    try:
        tokens = int(value)
    except Exception:
        tokens = DEFAULT_MAX_TOKENS

    if tokens < MIN_MAX_TOKENS:
        tokens = MIN_MAX_TOKENS
    if tokens > MAX_MAX_TOKENS:
        tokens = MAX_MAX_TOKENS
    return tokens



def read_model():
    if not MODEL_FILE.exists():
        return DEFAULT_MODEL
    try:
        data = json.loads(MODEL_FILE.read_text(encoding="utf-8"))
        model = str(data.get("model", DEFAULT_MODEL)).strip().lower()
        return model if model in ALLOWED_MODELS else DEFAULT_MODEL
    except Exception:
        return DEFAULT_MODEL

def write_model(model):
    model = str(model or DEFAULT_MODEL).strip().lower()
    if model not in ALLOWED_MODELS:
        model = DEFAULT_MODEL
    CONTROL_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = MODEL_FILE.with_name("model_tmp.json")
    tmp_path.write_text(json.dumps({"model": model, "updated_at": datetime.now().isoformat()}, indent=2), encoding="utf-8")
    tmp_path.replace(MODEL_FILE)
    return model

def write_dino_control(cmd, query_image_path=None):
    cmd = str(cmd or "").strip().lower()
    allowed = {"capture_query", "recapture_query", "threshold_up", "threshold_down", "toggle_heatmap", "upload_query"}
    if cmd not in allowed:
        return {"status": "error", "message": "Invalid DINO command."}

    CONTROL_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "cmd": cmd,
        "updated_at": datetime.now().isoformat(),
    }
    if query_image_path:
        payload["query_image_path"] = str(query_image_path)

    tmp_path = DINO_CONTROL_FILE.with_name("dino_control_tmp.json")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_path.replace(DINO_CONTROL_FILE)
    return {"status": "ok", "cmd": cmd, "message": f"DINO command sent: {cmd}"}

def read_vlm_settings():
    settings = {
        "prompt": DEFAULT_VLM_PROMPT,
        "max_tokens": DEFAULT_MAX_TOKENS,
    }

    if not PROMPT_FILE.exists():
        return settings

    try:
        data = json.loads(PROMPT_FILE.read_text(encoding="utf-8"))
        prompt = str(data.get("prompt", DEFAULT_VLM_PROMPT)).strip()
        settings["prompt"] = prompt or DEFAULT_VLM_PROMPT
        settings["max_tokens"] = clamp_max_tokens(data.get("max_tokens", DEFAULT_MAX_TOKENS))
        return settings
    except Exception:
        return settings


def read_prompt():
    return read_vlm_settings()["prompt"]


def read_max_tokens():
    return read_vlm_settings()["max_tokens"]


def write_vlm_settings(prompt=None, max_tokens=None):
    current = read_vlm_settings()

    prompt = str(prompt if prompt is not None else current["prompt"]).strip() or DEFAULT_VLM_PROMPT
    tokens = clamp_max_tokens(max_tokens if max_tokens is not None else current["max_tokens"])

    CONTROL_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = PROMPT_FILE.with_name("vlm_prompt_tmp.json")
    tmp_path.write_text(
        json.dumps(
            {
                "prompt": prompt,
                "max_tokens": tokens,
                "updated_at": datetime.now().isoformat(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    tmp_path.replace(PROMPT_FILE)
    return {"prompt": prompt, "max_tokens": tokens}


def write_prompt(prompt: str, max_tokens=None):
    return write_vlm_settings(prompt=prompt, max_tokens=max_tokens)["prompt"]



def list_demo_videos():
    """Automatically return all video files inside demo_videos.

    Add or remove files from DEMO_VIDEO_DIR and the dropdown updates without
    changing this code. Supported formats are mp4, mov, avi, mkv, and webm.
    """
    try:
        DEMO_VIDEO_DIR.mkdir(parents=True, exist_ok=True)
        return sorted(
            [
                p for p in DEMO_VIDEO_DIR.iterdir()
                if p.is_file() and p.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS
            ],
            key=lambda p: p.name.lower(),
        )
    except Exception as e:
        print(f"Failed to scan demo videos in {DEMO_VIDEO_DIR}: {e}")
        return []


def read_control_data():
    if not CONTROL_FILE.exists():
        return {}
    try:
        return json.loads(CONTROL_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def get_selected_demo_video_path():
    """Return selected demo video if valid; otherwise first detected video."""
    data = read_control_data()
    raw_path = str(data.get("demo_video_path", "")).strip()

    if raw_path:
        candidate = Path(raw_path)
        try:
            candidate_resolved = candidate.resolve()
            demo_dir_resolved = DEMO_VIDEO_DIR.resolve()
            if (
                candidate_resolved.is_file()
                and demo_dir_resolved in candidate_resolved.parents
                and candidate_resolved.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS
            ):
                return candidate_resolved
        except Exception:
            pass

    videos = list_demo_videos()
    if videos:
        return videos[0]

    # Fallback path only used for the "not found" message when folder is empty.
    return DEMO_VIDEO_DIR / "no_demo_videos_found.mp4"


def render_demo_video_selector(selected_path):
    videos = list_demo_videos()
    selected_name = selected_path.name if selected_path else ""

    if not videos:
        return (
            '<div class="prompt-box">'
            '<div class="status-label">Demo Video Selector</div>'
            '<div class="empty">No demo videos found in:<br><b>' + escape(str(DEMO_VIDEO_DIR)) + '</b></div>'
            '</div>'
        )

    options_html = ""
    for video in videos:
        selected_attr = "selected" if video.name == selected_name else ""
        options_html += f'<option value="{escape(video.name)}" {selected_attr}>{escape(video.name)}</option>'

    return (
        '<div class="prompt-box">'
        '<div class="status-label">Demo Video Selector</div>'
        '<div class="small">Choose which demo video the camera/VLM should infer on. This list is scanned automatically from the demo_videos folder.</div>'
        '<select id="demo-video-select" style="width:240px; padding:8px; border-radius:10px; border:1px solid #334155; background:#020617; color:#e5e7eb; margin-top:8px;">'
        + options_html +
        '</select>'
        '<button onclick="saveDemoVideoSelection()">Switch Demo Video</button>'
        '<div class="small" id="demo-video-select-status" style="margin-top:8px;"></div>'
        '</div>'
    )

def write_input_mode_control(mode: str, demo_video_path=None):
    """Write camera/VLM source mode to the shared control file.

    Rule for this dashboard:
      - every normal page sets live
      - only /demo-video sets demo
    """
    mode = str(mode or "live").strip().lower()
    if mode not in {"live", "demo"}:
        mode = "live"

    CONTROL_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = CONTROL_FILE.with_name("source_tmp.json")
    tmp_path.write_text(
        json.dumps(
            {
                "input_mode": mode,
                "updated_at": datetime.now().isoformat(),
                "demo_video_path": str(demo_video_path or get_selected_demo_video_path()),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    tmp_path.replace(CONTROL_FILE)
    return mode


@router.get("/api/demo-prompt")
def api_get_demo_prompt():
    settings = read_vlm_settings()
    return {"prompt": settings["prompt"], "max_tokens": settings["max_tokens"]}


@router.post("/api/demo-prompt")
def api_set_demo_prompt(prompt: str = Form(...)):
    settings = write_vlm_settings(prompt=prompt, max_tokens=None)
    return {"status": "ok", "prompt": settings["prompt"], "max_tokens": settings["max_tokens"], "message": "VLM prompt updated."}


@router.post("/api/demo-max-tokens")
def api_set_demo_max_tokens(max_tokens: int = Form(...)):
    settings = write_vlm_settings(prompt=None, max_tokens=max_tokens)
    return {"status": "ok", "prompt": settings["prompt"], "max_tokens": settings["max_tokens"], "message": "Max tokens updated. Camera will restart the VLM worker for the next inference."}



@router.get("/api/demo-model")
def api_get_demo_model():
    return {"model": read_model()}

@router.post("/api/demo-model")
def api_set_demo_model(model: str = Form(...)):
    selected = write_model(model)
    label = {"internvl3":"InternVL3", "detr":"DETR", "dino":"DINOv3", "videomae":"VideoMAE"}.get(selected, selected)
    return {"status":"ok","model":selected,"message":f"Switched inference model to {label}."}

@router.post("/api/demo-dino-control")
def api_demo_dino_control(cmd: str = Form(...)):
    return write_dino_control(cmd)

@router.post("/api/demo-dino-upload")
async def api_demo_dino_upload(query_image: UploadFile = File(...)):
    suffix = Path(query_image.filename or "query.jpg").suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        suffix = ".jpg"

    DINO_QUERY_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    save_path = DINO_QUERY_UPLOAD_DIR / f"demo_dino_query{suffix}"
    data = await query_image.read()
    if not data:
        return {"status": "error", "message": "Uploaded query image is empty."}

    save_path.write_bytes(data)
    result = write_dino_control("upload_query", query_image_path=save_path)
    result["message"] = "DINO query image uploaded. The camera will build the query embedding from this image."
    result["query_image_path"] = str(save_path)
    return result


@router.get("/api/demo-state")
def api_demo_state():
    if not DEMO_STATE_FILE.exists():
        return {
            "caption": "No demo caption yet. Make sure opencv_test_2.py is running, then open this page.",
            "prompt": read_prompt(),
            "max_tokens": read_max_tokens(),
            "fps": "-",
            "is_inferencing": False,
            "input_mode": "demo",
            "updated_at": None,
            "state_available": False,
            "model": read_model(),
        }

    try:
        data = json.loads(DEMO_STATE_FILE.read_text(encoding="utf-8"))
        data["state_available"] = True
        data["prompt"] = read_prompt()
        data["max_tokens"] = read_max_tokens()
        data["model"] = read_model()
        return data
    except Exception as e:
        return {
            "caption": f"Could not read demo caption state: {e}",
            "prompt": read_prompt(),
            "max_tokens": read_max_tokens(),
            "fps": "-",
            "is_inferencing": False,
            "input_mode": "demo",
            "updated_at": None,
            "state_available": False,
            "model": read_model(),
        }


@router.get("/api/demo-video-file")
def demo_video_file():
    selected_path = get_selected_demo_video_path()

    if not selected_path.exists():
        return HTMLResponse(
            f"Demo video not found at {escape(str(selected_path))}",
            status_code=404,
        )

    return FileResponse(
        path=str(selected_path),
        media_type="video/mp4",
        filename=selected_path.name,
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


@router.post("/api/demo-video-select")
def api_select_demo_video(video_name: str = Form(...)):
    safe_name = Path(str(video_name)).name
    selected_path = DEMO_VIDEO_DIR / safe_name

    if not selected_path.exists() or not selected_path.is_file():
        return {
            "status": "error",
            "message": f"Demo video not found: {safe_name}",
        }

    write_input_mode_control("demo", demo_video_path=selected_path)

    return {
        "status": "ok",
        "video_name": selected_path.name,
        "demo_video_path": str(selected_path),
        "message": f"Switched demo video to {selected_path.name}. Camera/VLM will reopen this video.",
    }

@router.get("/demo-video", response_class=HTMLResponse)
def demo_video_page():
    selected_demo_video_path = get_selected_demo_video_path()
    write_input_mode_control("demo", demo_video_path=selected_demo_video_path)
    safe_prompt = escape(read_prompt())
    safe_max_tokens = read_max_tokens()
    safe_model = read_model()
    selector_html = render_demo_video_selector(selected_demo_video_path)
    exists = selected_demo_video_path.exists()
    size_text = ""
    if exists:
        size_mb = selected_demo_video_path.stat().st_size / (1024 * 1024)
        size_text = f"{size_mb:.1f} MB"

    if exists:
        video_html = f"""
        <div style="width:100%; height:50vh; max-height:520px; min-height:280px; background:#020617; border-radius:14px; border:1px solid #334155; display:flex; align-items:center; justify-content:center; overflow:hidden;">
            <img id="demo-processed-stream" src="http://127.0.0.1:9001/video_feed" style="width:100%; height:100%; object-fit:contain; display:block;" alt="Waiting for processed demo video stream" />
        </div>
        <div class="small" style="margin-top:8px;">
            Processing: {escape(str(selected_demo_video_path))} ({escape(size_text)})<br>
            This stream comes from opencv.py, so DETR boxes, DINO heatmap/bbox, and VideoMAE predictions can appear on the demo video.
        </div>
        """
    else:
        video_html = f"""
        <div class="empty">
            Demo video not found.<br>
            Expected path:<br>
            <b>{escape(str(selected_demo_video_path))}</b>
        </div>
        """

    return f"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>Demo Video</title>
<style>
* {{ box-sizing: border-box; }}
html, body {{
    width: 100%;
    min-height: 100vh;
    margin: 0;
    background: #0f172a;
    color: #e5e7eb;
    font-family: Arial, sans-serif;
}}
header {{ min-height: 64px; padding: 10px 18px; background: #111827; border-bottom: 1px solid #334155; }}
h1 {{ margin: 0; font-size: 20px; }}
.subtitle {{ margin-top: 4px; color: #94a3b8; font-size: 12px; }}
.nav-tabs {{ display: flex; gap: 10px; flex-wrap: wrap; margin-top: 10px; }}
.nav-tab {{
    display: inline-block;
    padding: 7px 11px;
    border-radius: 999px;
    border: 1px solid #334155;
    background: #0f172a;
    color: #93c5fd;
    text-decoration: none;
    font-size: 12px;
    font-weight: bold;
}}
.nav-tab:hover, .nav-tab.active {{ background: #2563eb; border-color: #2563eb; color: white; }}
main {{ padding: 10px; }}
.card {{ background: #111827; border: 1px solid #334155; border-radius: 14px; padding: 12px; }}
h2 {{ margin: 0 0 8px 0; font-size: 16px; }}
.small {{ color: #94a3b8; font-size: 12px; white-space: pre-line; }}
.empty {{ color: #94a3b8; padding: 16px 0; line-height: 1.6; }}
.caption-box, .prompt-box {{
    margin-top: 10px;
    background: #0f172a;
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 10px;
    line-height: 1.4;
    white-space: pre-line;
}}
.prompt-box input[type="text"] {{
    width: 140px;
    padding: 8px;
    border-radius: 10px;
    border: 1px solid #334155;
    background: #020617;
    color: #e5e7eb;
}}
.prompt-box textarea {{
    width: 100%;
    min-height: 70px;
    resize: vertical;
    padding: 9px;
    border-radius: 10px;
    border: 1px solid #334155;
    background: #020617;
    color: #e5e7eb;
    font-family: Arial, sans-serif;
}}
.prompt-box button {{
    margin-top: 8px;
    padding: 8px 12px;
    border: 0;
    border-radius: 10px;
    background: #2563eb;
    color: white;
    font-weight: bold;
    cursor: pointer;
}}
.code {{ background: #020617; border: 1px solid #334155; border-radius: 10px; padding: 10px; color: #cbd5e1; font-family: monospace; margin-top: 10px; font-size: 12px; }}
.status-label {{ color:#93c5fd; font-weight:bold; margin-bottom:6px; }}
.model-select {{
    width: 240px;
    padding: 8px;
    border-radius: 10px;
    border: 1px solid #334155;
    background: #020617;
    color: #e5e7eb;
    margin-top: 8px;
}}

.demo-timeline-card {{
    margin-top: 10px;
    background: #0f172a;
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 10px;
}}
.demo-timeline-header {{
    display: flex;
    justify-content: space-between;
    gap: 10px;
    align-items: center;
    margin-bottom: 8px;
}}
.demo-timeline-title {{ color:#93c5fd; font-weight:bold; }}
.demo-timeline-now {{ color:#94a3b8; font-size:12px; }}
.demo-timeline-wrap {{
    position: relative;
    height: 245px;
    overflow-x: auto;
    overflow-y: hidden;
    background: #020617;
    border: 1px solid #334155;
    border-radius: 10px;
    padding: 12px;
}}
.demo-timeline-track {{
    position: relative;
    height: 190px;
    min-width: 900px;
    background: #0b1220;
    border-radius: 10px;
    box-shadow: inset 0 0 0 1px rgba(148,163,184,0.12);
    overflow: visible;
    padding: 0;
}}
.demo-timeline-svg {{
    display: block;
    width: 100%;
    height: 190px;
}}
.demo-timeline-point {{
    cursor: pointer;
    stroke: #ffffff;
    stroke-width: 1.5;
}}
.demo-timeline-point:hover {{
    filter: drop-shadow(0 0 8px rgba(255,255,255,0.8));
}}
.demo-timeline-segment {{
    position: relative;
    height: 22px;
    min-width: 32px;
    flex: 1 0 42px;
    border-radius: 5px;
    cursor: pointer;
    border: 1px solid rgba(255,255,255,0.35);
}}
.demo-timeline-segment:hover {{
    transform: scaleY(1.35);
    z-index: 4;
    box-shadow: 0 0 0 2px rgba(255,255,255,0.25);
}}
.demo-seg-safe {{ background:#22c55e; box-shadow:0 0 10px rgba(34,197,94,0.55); }}
.demo-seg-critical {{ background:#ef4444; box-shadow:0 0 12px rgba(239,68,68,0.75); }}
.demo-seg-high {{ background:#f97316; box-shadow:0 0 10px rgba(249,115,22,0.65); }}
.demo-seg-other {{ background:#f59e0b; box-shadow:0 0 10px rgba(245,158,11,0.6); }}
.demo-timeline-labels {{
    min-width: 900px;
    display: flex;
    justify-content: space-between;
    margin-top: 10px;
    color: #94a3b8;
    font-size: 11px;
}}
.demo-timeline-empty {{ color:#64748b; font-size:12px; padding: 6px 0 0 2px; }}
.demo-timeline-legend {{ display:flex; gap:12px; flex-wrap:wrap; margin-top:8px; color:#94a3b8; font-size:11px; }}
.demo-legend-item {{ display:flex; align-items:center; gap:5px; }}
.demo-legend-box {{ width:12px; height:8px; border-radius:3px; display:inline-block; }}
.demo-seg-safe {{ background:#22c55e; }}
.demo-seg-critical {{ background:#ef4444; }}
.demo-seg-high {{ background:#f97316; }}
.demo-tooltip {{
    position: fixed;
    display: none;
    max-width: 320px;
    background:#020617;
    color:#e5e7eb;
    border:1px solid #475569;
    border-radius:10px;
    padding:10px;
    font-size:12px;
    line-height:1.35;
    z-index:9999;
    pointer-events:none;
    box-shadow:0 12px 24px rgba(0,0,0,0.35);
}}


.header-top {{
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 16px;
}}

.alert-bell-wrap {{
    position: relative;
    margin-left: auto;
}}

.alert-bell {{
    position: relative;
    width: 44px;
    height: 44px;
    border-radius: 999px;
    border: 1px solid #334155;
    background: #0f172a;
    color: #e5e7eb;
    font-size: 22px;
    cursor: pointer;
    display: flex;
    align-items: center;
    justify-content: center;
}}

.alert-bell:hover {{
    background: #1e293b;
    border-color: #64748b;
}}

.alert-bell-badge {{
    position: absolute;
    top: -5px;
    right: -5px;
    min-width: 20px;
    height: 20px;
    padding: 0 6px;
    border-radius: 999px;
    background: #ef4444;
    color: white;
    border: 2px solid #111827;
    font-size: 11px;
    font-weight: bold;
    line-height: 16px;
    display: none;
    align-items: center;
    justify-content: center;
}}

.alert-bell-badge.show {{
    display: flex;
}}

.alert-dropdown {{
    position: absolute;
    top: 52px;
    right: 0;
    width: 360px;
    max-width: calc(100vw - 28px);
    max-height: 430px;
    overflow-y: auto;
    background: #020617;
    border: 1px solid #475569;
    border-radius: 14px;
    box-shadow: 0 18px 36px rgba(0,0,0,0.45);
    z-index: 10001;
    display: none;
}}

.alert-dropdown.show {{ display: block; }}
.alert-dropdown-header {{
    padding: 12px 14px;
    border-bottom: 1px solid #334155;
    color: #fecaca;
    font-weight: bold;
    background: #0f172a;
    position: sticky;
    top: 0;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
}}

.alert-clear-all-btn {{
    border: 1px solid #475569;
    background: #334155;
    color: #e5e7eb;
    border-radius: 8px;
    padding: 4px 9px;
    font-size: 11px;
    font-weight: bold;
    cursor: pointer;
    white-space: nowrap;
}}

.alert-clear-all-btn:hover {{
    background: #475569;
}}
.alert-dropdown-empty {{ padding: 14px; color: #94a3b8; font-size: 12px; }}
.alert-dropdown-item {{ display: block; padding: 11px 14px; border-bottom: 1px solid #1e293b; color: #e5e7eb; text-decoration: none; background: #020617; }}
.alert-dropdown-item:hover {{ background: #1e293b; }}
.alert-dropdown-item-title {{ color: #fecaca; font-weight: bold; font-size: 13px; margin-bottom: 4px; }}
.alert-dropdown-item-meta {{ color: #94a3b8; font-size: 11px; line-height: 1.35; }}


.alert-toast {{
    position: fixed;
    top: 82px;
    right: 18px;
    width: 320px;
    max-width: calc(100vw - 36px);
    background: #450a0a;
    border: 1px solid #ef4444;
    color: #fee2e2;
    border-radius: 14px;
    padding: 12px 14px;
    box-shadow: 0 18px 36px rgba(0,0,0,0.38);
    z-index: 10000;
    display: none;
}}

.alert-toast.show {{
    display: block;
    animation: alertToastIn 0.18s ease-out;
}}

.alert-toast-title {{
    font-weight: bold;
    margin-bottom: 4px;
}}

@keyframes alertToastIn {{
    from {{ transform: translateY(-8px); opacity: 0; }}
    to {{ transform: translateY(0); opacity: 1; }}
}}

</style>
</head>
<body>
<header>

    <div class="header-top">
        <div>
            <h1>Demo Video</h1>
            <nav class="nav-tabs">
                <a class="nav-tab" href="/">Dashboard</a>
                <a class="nav-tab" href="/live">Live View</a>
                <a class="nav-tab active" href="/demo-video">Demo Video</a>
                <a class="nav-tab" href="/search">Search Events</a>
            </nav>
        </div>
        <div class="alert-bell-wrap">
            <button class="alert-bell" id="alert-bell" title="High severity alerts" onclick="toggleAlertDropdown(event)">
                🔔
                <span class="alert-bell-badge" id="alert-bell-badge">0</span>
            </button>
            <div class="alert-dropdown" id="alert-dropdown">
                <div class="alert-dropdown-header"><span>🔔 High Alert Events</span><button class="alert-clear-all-btn" onclick="clearAllAlerts(event)">Clear All</button></div>
                <div class="alert-dropdown-empty">Loading alerts...</div>
            </div>
        </div>
    </div>
</header>
<main>
    <section class="card">
        <h2>Demo Video</h2>
        {video_html}
        {selector_html}
        <div class="demo-timeline-card">
            <div class="demo-timeline-header">
                <div class="demo-timeline-title">Severity Timeline</div>
                <div id="demo-timeline-now" class="demo-timeline-now">Current time: -</div>
            </div>
            <div class="small">Recent camera events. Hover for details, click a segment to open its event page.</div>
            <div class="demo-timeline-wrap">
                <div id="demo-timeline-track" class="demo-timeline-track"></div>
                <div id="demo-timeline-labels" class="demo-timeline-labels"></div>
                <div id="demo-timeline-empty" class="demo-timeline-empty">Loading timeline...</div>
            </div>
            <div class="demo-timeline-legend">
                <span class="demo-legend-item"><span class="demo-legend-box demo-seg-safe"></span>Safe</span>
                <span class="demo-legend-item"><span class="demo-legend-box demo-seg-critical"></span>Critical</span>
                <span class="demo-legend-item"><span class="demo-legend-box demo-seg-high"></span>High</span>
            </div>
        </div>
        <div id="demo-tooltip" class="demo-tooltip"></div>
<div id="alert-toast" class="alert-toast"></div>

        <div class="caption-box">
            <div class="status-label">Demo VLM Caption</div>
            <div id="demo-caption">No demo caption yet.</div>
            <div class="small" style="margin-top:8px;" id="demo-status">Waiting for demo inference state...</div>
        </div>
        <div class="prompt-box">
            <div class="status-label">Current VLM Prompt</div>
            <div id="current-vlm-prompt" class="current-prompt">{safe_prompt}</div>
            <div class="status-label" style="margin-top:10px;">New Prompt</div>
            <textarea id="vlm-prompt" placeholder="Type a new prompt here. It will not be overwritten while you type."></textarea>
            <button onclick="savePrompt()">Update Prompt</button>
            <div class="small" id="prompt-status" style="margin-top:8px;"></div>
        </div>
        <div class="prompt-box">
            <div class="status-label">Current Max Tokens</div>
            <div id="current-max-tokens" class="current-prompt">{safe_max_tokens}</div>
            <div class="status-label" style="margin-top:10px;">New Max Tokens</div>
            <input id="vlm-max-tokens" type="text" inputmode="numeric" pattern="[0-9]*" placeholder="Example: 50" />
            <button onclick="saveMaxTokens()">Update Max Tokens</button>
            <div class="small" id="tokens-status" style="margin-top:8px;"></div>
        </div>
        <div class="prompt-box">
            <div class="status-label">Inference Model</div>
            <div class="small">Choose which model the camera script should run on the demo video.</div>
            <select id="demo-model-select" class="model-select">
                <option value="internvl3" {"selected" if safe_model == "internvl3" else ""}>InternVL3</option>
                <option value="detr" {"selected" if safe_model == "detr" else ""}>DETR</option>
                <option value="dino" {"selected" if safe_model == "dino" else ""}>DINOv3</option>
                <option value="videomae" {"selected" if safe_model == "videomae" else ""}>VideoMAE</option>
            </select>
            <button onclick="saveDemoModelSelection()">Switch Model</button>
            <div class="small" id="demo-model-status" style="margin-top:8px;">For DINOv3 on demo video: dashboard Space captures query, R re-captures, + / - changes threshold, O toggles heatmap.</div>
        </div>
        <div class="prompt-box">
            <div class="status-label">DINO Query Image</div>
            <div class="small">Switch to DINOv3, upload a picture of the object, then DINO will detect similar patches in the demo video.</div>
            <input id="demo-dino-query-image" type="file" accept="image/*" />
            <button onclick="uploadDemoDinoQueryImage()">Upload DINO Query</button>
            <div style="display:flex; gap:6px; flex-wrap:wrap; margin-top:8px;">
                <button onclick="sendDemoDinoControl('capture_query')">Capture Query (Space)</button>
                <button onclick="sendDemoDinoControl('recapture_query')">Recapture (R)</button>
                <button onclick="sendDemoDinoControl('threshold_up')">Threshold +</button>
                <button onclick="sendDemoDinoControl('threshold_down')">Threshold -</button>
                <button onclick="sendDemoDinoControl('toggle_heatmap')">Toggle Heatmap (O)</button>
            </div>
            <div class="small" id="demo-dino-upload-status" style="margin-top:8px;">Dashboard shortcuts: Space, R, +, -, O. Click the page first if the shortcut does not fire.</div>
        </div>
    </section>
</main>
<script>


async function uploadDemoDinoQueryImage() {{
    const status = document.getElementById("demo-dino-upload-status");
    const input = document.getElementById("demo-dino-query-image");
    const select = document.getElementById("demo-model-select");
    const currentModel = select ? String(select.value).toLowerCase() : "";

    if (currentModel !== "dino") {{
        status.innerText = "Switch to DINOv3 first.";
        return;
    }}
    if (!input || !input.files || input.files.length === 0) {{
        status.innerText = "Choose an image first.";
        return;
    }}

    const formData = new FormData();
    formData.append("query_image", input.files[0]);
    status.innerText = "Uploading DINO query image...";

    try {{
        const res = await fetch("/api/demo-dino-upload", {{ method: "POST", body: formData }});
        const data = await res.json();
        if (!res.ok || data.status === "error") {{
            status.innerText = data.message || "Failed to upload query image.";
            return;
        }}
        status.innerText = data.message || "DINO query image uploaded.";
    }} catch (err) {{
        status.innerText = "Failed to upload query image: " + err;
    }}
}}

async function saveDemoModelSelection() {{
    const select = document.getElementById("demo-model-select");
    const status = document.getElementById("demo-model-status");
    if (!select || !status) return;

    const formData = new FormData();
    formData.append("model", select.value);
    status.innerText = "Switching model...";

    try {{
        const res = await fetch("/api/demo-model", {{ method: "POST", body: formData }});
        const data = await res.json();

        if (!res.ok || data.status === "error") {{
            status.innerText = data.message || "Failed to switch model.";
            return;
        }}

        const label = data.model === "detr" ? "DETR" :
            (data.model === "dino" ? "DINOv3" :
            (data.model === "videomae" ? "VideoMAE" : "InternVL3"));

        status.innerText = data.message || ("Switched model to " + label + ".");
    }} catch (err) {{
        status.innerText = "Failed to switch model: " + err;
    }}
}}

async function refreshDemoModelSelection() {{
    const select = document.getElementById("demo-model-select");
    if (!select) return;
    try {{
        const res = await fetch("/api/demo-model?t=" + Date.now(), {{ cache: "no-store" }});
        const data = await res.json();
        if (data.model) select.value = data.model;
    }} catch (err) {{
        console.log("Could not refresh demo model:", err);
    }}
}}

async function sendDemoDinoControl(cmd) {{
    const status = document.getElementById("demo-model-status");
    const select = document.getElementById("demo-model-select");
    const currentModel = select ? String(select.value).toLowerCase() : "";
    if (currentModel !== "dino") {{
        if (status) status.innerText = "Switch to DINOv3 first.";
        return;
    }}

    const formData = new FormData();
    formData.append("cmd", cmd);

    try {{
        const res = await fetch("/api/demo-dino-control", {{ method: "POST", body: formData }});
        const data = await res.json();
        if (status) status.innerText = data.message || ("Sent DINO command: " + cmd);
    }} catch (err) {{
        if (status) status.innerText = "Failed to send DINO command: " + err;
    }}
}}

async function saveDemoVideoSelection() {{
    const select = document.getElementById("demo-video-select");
    const status = document.getElementById("demo-video-select-status");
    if (!select || !status) return;

    const formData = new FormData();
    formData.append("video_name", select.value);
    status.innerText = "Switching demo video...";

    try {{
        const res = await fetch("/api/demo-video-select", {{ method: "POST", body: formData }});
        const data = await res.json();

        if (!res.ok || data.status === "error") {{
            status.innerText = data.message || "Failed to switch demo video.";
            return;
        }}

        status.innerText = data.message || "Demo video switched.";

        // opencv.py reopens the selected demo video after source.json changes.
        // Reloading the page refreshes the processed MJPEG stream and current state.
        setTimeout(() => window.location.reload(), 800);
    }} catch (err) {{
        status.innerText = "Failed to switch demo video: " + err;
    }}
}}

function shortTime(value) {{
    if (!value) return "-";
    try {{ return new Date(value).toLocaleString(); }} catch {{ return String(value); }}
}}

async function savePrompt() {{
    const status = document.getElementById("prompt-status");
    const formData = new FormData();
    const textArea = document.getElementById("vlm-prompt");
    const newPrompt = textArea.value.trim();
    if (!newPrompt) {{
        status.innerText = "Type a new prompt before updating.";
        return;
    }}
    formData.append("prompt", newPrompt);
    status.innerText = "Updating prompt...";
    try {{
        const res = await fetch("/api/demo-prompt", {{ method: "POST", body: formData }});
        const data = await res.json();
        status.innerText = data.message || "Prompt updated.";
        document.getElementById("current-vlm-prompt").innerText = data.prompt || newPrompt;
        textArea.value = "";
    }} catch (err) {{
        status.innerText = "Failed to update prompt: " + err;
    }}
}}


async function saveMaxTokens() {{
    const status = document.getElementById("tokens-status");
    const input = document.getElementById("vlm-max-tokens");
    const rawValue = input.value.trim();

    if (!rawValue) {{
        status.innerText = "Type a max token number before updating.";
        return;
    }}

    const parsed = Number.parseInt(rawValue, 10);
    if (Number.isNaN(parsed)) {{
        status.innerText = "Max tokens must be a number.";
        return;
    }}

    const formData = new FormData();
    formData.append("max_tokens", String(parsed));

    status.innerText = "Updating max tokens...";
    try {{
        const res = await fetch("/api/demo-max-tokens", {{ method: "POST", body: formData }});
        const data = await res.json();

        if (!res.ok || data.status === "error") {{
            status.innerText = data.message || "Failed to update max tokens.";
            return;
        }}

        status.innerText = data.message || "Max tokens updated.";
        document.getElementById("current-max-tokens").innerText = data.max_tokens ?? parsed;
        input.value = "";
    }} catch (err) {{
        status.innerText = "Failed to update max tokens: " + err;
    }}
}}


function parseEventTime(event) {{
    const raw = event.date_time || event.stored_at || event.updated_at;
    if (!raw) return null;
    const d = new Date(raw);
    if (Number.isNaN(d.getTime())) return null;
    return d;
}}

function severityValue(severity) {{
    const sev = String(severity || "safe").toLowerCase();
    if (sev === "critical") return 4;
    if (sev === "high") return 3;
    if (sev === "medium") return 2;
    if (sev === "low") return 1;
    return 0;
}}

function severityColor(severity) {{
    const sev = String(severity || "safe").toLowerCase();
    if (sev === "critical") return "#ef4444";
    if (sev === "high") return "#f97316";
    if (sev === "medium") return "#f59e0b";
    if (sev === "low") return "#84cc16";
    return "#22c55e";
}}



let lastKnownAlertIds = new Set();
let alertBellInitialized = false;
let alertToastTimer = null;
let latestAlertEvents = [];

const ALERT_READ_STORAGE_KEY = "agentic_dashboard_read_alert_ids";

function getAlertId(alertEvent) {{ return String(alertEvent.db_id ?? alertEvent.id ?? alertEvent.date_time ?? Math.random()); }}
function getReadAlertIds() {{ try {{ return new Set(JSON.parse(localStorage.getItem(ALERT_READ_STORAGE_KEY) || "[]").map(String)); }} catch (err) {{ return new Set(); }} }}
function saveReadAlertIds(readIds) {{ localStorage.setItem(ALERT_READ_STORAGE_KEY, JSON.stringify(Array.from(readIds))); }}
function markAlertRead(alertId) {{ const readIds = getReadAlertIds(); readIds.add(String(alertId)); saveReadAlertIds(readIds); updateAlertBell(latestAlertEvents); }}
function clearAllAlerts(event) {{ if (event) event.stopPropagation(); const readIds = getReadAlertIds(); const activeAlerts = Array.isArray(latestAlertEvents) ? latestAlertEvents : []; activeAlerts.forEach(alertEvent => {{ readIds.add(getAlertId(alertEvent)); }}); saveReadAlertIds(readIds); updateAlertBell(latestAlertEvents); }}
function pruneReadAlertIds(activeAlerts) {{
    const activeIds = new Set((activeAlerts || []).map(getAlertId));
    const readIds = getReadAlertIds();
    let changed = false;
    for (const readId of Array.from(readIds)) {{ if (!activeIds.has(readId)) {{ readIds.delete(readId); changed = true; }} }}
    if (changed) saveReadAlertIds(readIds);
}}
function escapeHtml(value) {{ return String(value ?? "").replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;").replaceAll("'", "&#039;"); }}
function updateAlertDropdown(unreadAlerts) {{
    const dropdown = document.getElementById("alert-dropdown");
    if (!dropdown) return;
    if (!unreadAlerts.length) {{
        dropdown.innerHTML = `<div class="alert-dropdown-header"><span>🔔 High Alert Events</span><button class="alert-clear-all-btn" onclick="clearAllAlerts(event)">Clear All</button></div><div class="alert-dropdown-empty">No unread high/critical alerts.</div>`;
        return;
    }}
    const items = unreadAlerts.slice().reverse().map(alertEvent => {{
        const alertId = getAlertId(alertEvent);
        const title = `${{alertEvent.event || "Alert"}} | ${{alertEvent.severity || "high"}}`;
        const meta = `${{alertEvent.camera_id || "-"}} · ${{alertEvent.location || "-"}}`;
        const time = alertEvent.date_time || alertEvent.stored_at || "";
        const caption = alertEvent.caption || "";
        return `<a class="alert-dropdown-item" href="/alerts/${{encodeURIComponent(alertId)}}" onclick="markAlertRead('${{escapeHtml(alertId)}}')"><div class="alert-dropdown-item-title">${{escapeHtml(title)}}</div><div class="alert-dropdown-item-meta">${{escapeHtml(meta)}}</div><div class="alert-dropdown-item-meta">${{escapeHtml(time)}}</div><div class="alert-dropdown-item-meta">${{escapeHtml(caption).slice(0, 120)}}</div></a>`;
    }}).join("");
    dropdown.innerHTML = `<div class="alert-dropdown-header"><span>🔔 High Alert Events (${{unreadAlerts.length}} unread)</span><button class="alert-clear-all-btn" onclick="clearAllAlerts(event)">Clear All</button></div>${{items}}`;
}}
function updateAlertBell(alerts) {{
    const badge = document.getElementById("alert-bell-badge");
    if (!badge) return;
    const activeAlerts = Array.isArray(alerts) ? alerts : [];
    latestAlertEvents = activeAlerts;
    pruneReadAlertIds(activeAlerts);
    const readIds = getReadAlertIds();
    const unreadAlerts = activeAlerts.filter(a => !readIds.has(getAlertId(a)));
    const unreadCount = unreadAlerts.length;
    if (unreadCount > 0) {{ badge.innerText = unreadCount > 99 ? "99+" : String(unreadCount); badge.classList.add("show"); }} else {{ badge.innerText = "0"; badge.classList.remove("show"); }}
    updateAlertDropdown(unreadAlerts);
    const currentIds = new Set(activeAlerts.map(getAlertId));
    const newestUnread = unreadAlerts.length ? unreadAlerts[unreadAlerts.length - 1] : null;
    const hasNewAlert = alertBellInitialized && activeAlerts.some(a => !lastKnownAlertIds.has(getAlertId(a)));
    if (hasNewAlert && newestUnread) showAlertToast(newestUnread, unreadCount);
    lastKnownAlertIds = currentIds;
    alertBellInitialized = true;
}}
function showAlertToast(alertEvent, count) {{
    const toast = document.getElementById("alert-toast");
    if (!toast) return;
    toast.innerHTML = `<div class="alert-toast-title">🔔 New alert triggered</div><div>${{alertEvent.event || "Alert"}} | ${{alertEvent.severity || "high"}}</div><div class="small">${{alertEvent.camera_id || "-"}} - ${{alertEvent.location || "-"}}</div><div class="small">${{count}} unread high/critical alert${{count === 1 ? "" : "s"}}</div>`;
    toast.classList.add("show");
    if (alertToastTimer) clearTimeout(alertToastTimer);
    alertToastTimer = setTimeout(() => toast.classList.remove("show"), 4500);
}}
function toggleAlertDropdown(event) {{ if (event) event.stopPropagation(); const dropdown = document.getElementById("alert-dropdown"); if (!dropdown) return; dropdown.classList.toggle("show"); }}
document.addEventListener("click", function (event) {{ const wrap = document.querySelector(".alert-bell-wrap"); const dropdown = document.getElementById("alert-dropdown"); if (!wrap || !dropdown) return; if (!wrap.contains(event.target)) dropdown.classList.remove("show"); }});

function showDemoTooltip(event, html) {{
    const tip = document.getElementById("demo-tooltip");
    if (!tip) return;
    tip.innerHTML = html;
    tip.style.display = "block";
    const x = Math.min(event.clientX + 14, window.innerWidth - 340);
    const y = Math.min(event.clientY + 14, window.innerHeight - 160);
    tip.style.left = x + "px";
    tip.style.top = y + "px";
}}

function hideDemoTooltip() {{
    const tip = document.getElementById("demo-tooltip");
    if (tip) tip.style.display = "none";
}}

function formatTimelineLabel(date) {{
    return date.toLocaleTimeString([], {{ hour: "2-digit", minute: "2-digit", second: "2-digit" }});
}}

function svgEl(name) {{
    return document.createElementNS("http://www.w3.org/2000/svg", name);
}}

async function refreshSeverityTimeline() {{
    const track = document.getElementById("demo-timeline-track");
    const labelsBox = document.getElementById("demo-timeline-labels");
    const empty = document.getElementById("demo-timeline-empty");
    const nowBox = document.getElementById("demo-timeline-now");
    if (!track || !labelsBox || !empty) return;

    const now = new Date();
    if (nowBox) nowBox.innerText = "Current time: " + now.toLocaleString();

    try {{
        const res = await fetch("/api/events?t=" + Date.now(), {{ cache: "no-store" }});
        const data = await res.json();
        updateAlertBell(data.active_alerts || []);
        const events = Array.isArray(data.events) ? data.events : [];

        const parsed = events
            .map(e => ({{ event: e, time: parseEventTime(e) }}))
            .filter(x => x.time !== null)
            .sort((a, b) => a.time - b.time);

        track.innerHTML = "";
        labelsBox.innerHTML = "";

        if (!parsed.length) {{
            empty.style.display = "block";
            empty.innerText = "No camera events found. /api/events returned 0 valid events.";
            return;
        }}

        empty.style.display = "none";

        const visible = parsed.slice(-80);
        const width = Math.max(900, visible.length * 46);
        const height = 190;
        const padLeft = 86;
        const padRight = 34;
        const padTop = 18;
        const padBottom = 32;
        const chartW = width - padLeft - padRight;
        const chartH = height - padTop - padBottom;

        track.style.minWidth = width + "px";
        labelsBox.style.minWidth = width + "px";

        const svg = svgEl("svg");
        svg.setAttribute("class", "demo-timeline-svg");
        svg.setAttribute("viewBox", `0 0 ${{width}} ${{height}}`);
        svg.setAttribute("preserveAspectRatio", "none");

        const levels = [
            {{ label: "Critical", value: 4 }},
            {{ label: "High", value: 3 }},
            {{ label: "Medium", value: 2 }},
            {{ label: "Low", value: 1 }},
            {{ label: "Safe", value: 0 }},
        ];

        function yFor(v) {{
            return padTop + ((4 - v) / 4) * chartH;
        }}

        function xFor(i) {{
            if (visible.length <= 1) return padLeft + chartW / 2;
            return padLeft + (i / (visible.length - 1)) * chartW;
        }}

        levels.forEach(level => {{
            const y = yFor(level.value);
            const line = svgEl("line");
            line.setAttribute("x1", padLeft);
            line.setAttribute("x2", width - padRight);
            line.setAttribute("y1", y);
            line.setAttribute("y2", y);
            line.setAttribute("stroke", level.value === 0 ? "#334155" : "#1e293b");
            line.setAttribute("stroke-width", "1.2");
            svg.appendChild(line);

            const text = svgEl("text");
            text.setAttribute("x", 8);
            text.setAttribute("y", y + 4);
            text.setAttribute("fill", "#94a3b8");
            text.setAttribute("font-size", "13");
            text.textContent = level.label;
            svg.appendChild(text);
        }});

        const axis = svgEl("line");
        axis.setAttribute("x1", padLeft);
        axis.setAttribute("x2", width - padRight);
        axis.setAttribute("y1", yFor(0));
        axis.setAttribute("y2", yFor(0));
        axis.setAttribute("stroke", "#64748b");
        axis.setAttribute("stroke-width", "2");
        svg.appendChild(axis);

        const points = visible.map((x, i) => {{
            const sev = String(x.event.severity || "safe").toLowerCase();
            return {{
                x: xFor(i),
                y: yFor(severityValue(sev)),
                severity: sev,
                item: x,
            }};
        }});

        if (points.length > 1) {{
            const polyline = svgEl("polyline");
            polyline.setAttribute("points", points.map(p => `${{p.x}},${{p.y}}`).join(" "));
            polyline.setAttribute("fill", "none");
            polyline.setAttribute("stroke", "#93c5fd");
            polyline.setAttribute("stroke-width", "4");
            polyline.setAttribute("opacity", "0.85");
            svg.appendChild(polyline);
        }}

        points.forEach((p) => {{
            const e = p.item.event;
            const circle = svgEl("circle");
            circle.setAttribute("cx", p.x);
            circle.setAttribute("cy", p.y);
            circle.setAttribute("r", p.severity === "critical" ? 9 : 7);
            circle.setAttribute("fill", severityColor(p.severity));
            circle.setAttribute("class", "demo-timeline-point");

            const title = [
                "<b>" + p.severity.toUpperCase() + "</b> - " + (e.event || "event"),
                "Time: " + p.item.time.toLocaleString(),
                "Camera: " + (e.camera_id || "-"),
                "Location: " + (e.location || "-"),
                "Caption: " + String(e.caption || "-").slice(0, 140)
            ].join("<br>");

            circle.addEventListener("mousemove", (ev) => showDemoTooltip(ev, title));
            circle.addEventListener("mouseleave", hideDemoTooltip);
            circle.addEventListener("click", () => {{
                if (e.db_id !== undefined && e.db_id !== null) {{
                    window.location.href = "/alerts/" + e.db_id;
                }}
            }});

            svg.appendChild(circle);
        }});

        track.appendChild(svg);

        const startLabel = document.createElement("span");
        startLabel.innerText = formatTimelineLabel(visible[0].time);
        const endLabel = document.createElement("span");
        endLabel.innerText = formatTimelineLabel(visible[visible.length - 1].time);
        labelsBox.appendChild(startLabel);
        labelsBox.appendChild(endLabel);

    }} catch (err) {{
        empty.style.display = "block";
        empty.innerText = "Could not load timeline: " + err;
    }}
}}

async function refreshDemoState() {{
    try {{
        const res = await fetch("/api/demo-state?t=" + Date.now(), {{ cache: "no-store" }});
        const state = await res.json();
        document.getElementById("demo-caption").innerText = state.caption || "No demo caption yet.";
        if (state.prompt) document.getElementById("current-vlm-prompt").innerText = state.prompt;
        if (state.max_tokens) document.getElementById("current-max-tokens").innerText = state.max_tokens;
        const statusText =
            "Mode: " + (state.input_mode || "demo") +
            " | FPS: " + (state.fps ?? "-") +
            " | Inference: " + (state.is_inferencing ? "running" : "idle") +
            " | Updated: " + shortTime(state.updated_at);
        document.getElementById("demo-status").innerText = statusText;
    }} catch (err) {{
        document.getElementById("demo-status").innerText = "Could not refresh demo state: " + err;
    }}
}}


document.addEventListener("keydown", function(event) {{
    const tag = (event.target && event.target.tagName || "").toLowerCase();
    if (tag === "input" || tag === "textarea" || tag === "select") return;

    const select = document.getElementById("demo-model-select");
    const currentModel = select ? String(select.value).toLowerCase() : "";
    if (currentModel !== "dino") return;

    if (event.code === "Space") {{
        event.preventDefault();
        sendDemoDinoControl("capture_query");
    }} else if (event.key === "r" || event.key === "R") {{
        event.preventDefault();
        sendDemoDinoControl("recapture_query");
    }} else if (event.key === "+" || event.key === "=") {{
        event.preventDefault();
        sendDemoDinoControl("threshold_up");
    }} else if (event.key === "-" || event.key === "_") {{
        event.preventDefault();
        sendDemoDinoControl("threshold_down");
    }} else if (event.key === "o" || event.key === "O") {{
        event.preventDefault();
        sendDemoDinoControl("toggle_heatmap");
    }}
}});

refreshDemoModelSelection();
refreshDemoState();
refreshSeverityTimeline();
setInterval(refreshDemoState, 500);
setInterval(refreshSeverityTimeline, 2000);
</script>
</body>
</html>
    """
