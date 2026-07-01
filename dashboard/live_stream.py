import json
import time
from pathlib import Path
from html import escape
from datetime import datetime

from fastapi import APIRouter, Form, File, UploadFile
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse, Response

router = APIRouter()

LIVE_DIR = Path("/tmp/agentic_camera_live")
LIVE_FRAME = LIVE_DIR / "latest.jpg"
LIVE_STATE = LIVE_DIR / "latest.json"
DETR_RESULT_IMAGE = LIVE_DIR / "detr_result.png"

CONTROL_DIR = Path("/tmp/agentic_camera_control")
PROMPT_FILE = CONTROL_DIR / "vlm_prompt.json"
MODEL_FILE = CONTROL_DIR / "model.json"
DINO_CONTROL_FILE = CONTROL_DIR / "dino_control.json"
DINO_QUERY_UPLOAD_DIR = CONTROL_DIR / "dino_query_uploads"
DEFAULT_MODEL = "internvl3"
ALLOWED_MODELS = {"internvl3", "detr", "dino", "videomae"}
DEFAULT_VLM_PROMPT = "Describe the scene in detail. Look out for held objects."
DEFAULT_MAX_TOKENS = 100
MIN_MAX_TOKENS = 10
MAX_MAX_TOKENS = 300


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
    tmp_path.write_text(
        json.dumps(
            {
                "model": model,
                "updated_at": datetime.now().isoformat(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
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


def read_live_state():
    if not LIVE_STATE.exists():
        return {
            "camera_id": "-",
            "location": "-",
            "caption": "",
            "caption_is_partial": False,
            "prompt": read_prompt(),
            "max_tokens": read_max_tokens(),
            "model": read_model(),
            "fps": "-",
            "is_inferencing": False,
            "updated_at": None,
            "status": "waiting_for_camera",
            "detr_result_available": DETR_RESULT_IMAGE.exists(),
        }

    try:
        state = json.loads(LIVE_STATE.read_text(encoding="utf-8"))
        state.setdefault("prompt", read_prompt())
        state.setdefault("max_tokens", read_max_tokens())
        state.setdefault("model", read_model())
        return state
    except Exception as e:
        return {
            "camera_id": "-",
            "location": "-",
            "caption": f"Could not read live caption state: {e}",
            "caption_is_partial": False,
            "prompt": read_prompt(),
            "max_tokens": read_max_tokens(),
            "model": read_model(),
            "fps": "-",
            "is_inferencing": False,
            "updated_at": None,
            "status": "state_read_error",
            "detr_result_available": DETR_RESULT_IMAGE.exists(),
        }


@router.get("/api/live-prompt")
def api_get_live_prompt():
    settings = read_vlm_settings()
    return {"prompt": settings["prompt"], "max_tokens": settings["max_tokens"]}


@router.post("/api/live-prompt")
def api_set_live_prompt(prompt: str = Form(...)):
    settings = write_vlm_settings(prompt=prompt, max_tokens=None)
    return {"status": "ok", "prompt": settings["prompt"], "max_tokens": settings["max_tokens"], "message": "VLM prompt updated."}


@router.post("/api/live-max-tokens")
def api_set_live_max_tokens(max_tokens: int = Form(...)):
    settings = write_vlm_settings(prompt=None, max_tokens=max_tokens)
    return {"status": "ok", "prompt": settings["prompt"], "max_tokens": settings["max_tokens"], "message": "Max tokens updated. Camera will restart the VLM worker for the next inference."}


@router.get("/api/live-model")
def api_get_live_model():
    return {"model": read_model()}


@router.post("/api/live-model")
def api_set_live_model(model: str = Form(...)):
    selected = write_model(model)
    label = "DETR" if selected == "detr" else ("DINOv3" if selected == "dino" else ("VideoMAE" if selected == "videomae" else "InternVL3"))
    return {
        "status": "ok",
        "model": selected,
        "message": f"Switched inference model to {label}.",
    }


@router.post("/api/live-dino-control")
def api_live_dino_control(cmd: str = Form(...)):
    return write_dino_control(cmd)

@router.post("/api/live-dino-upload")
async def api_live_dino_upload(query_image: UploadFile = File(...)):
    suffix = Path(query_image.filename or "query.jpg").suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        suffix = ".jpg"

    DINO_QUERY_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    save_path = DINO_QUERY_UPLOAD_DIR / f"live_dino_query{suffix}"
    data = await query_image.read()
    if not data:
        return {"status": "error", "message": "Uploaded query image is empty."}

    save_path.write_bytes(data)
    result = write_dino_control("upload_query", query_image_path=save_path)
    result["message"] = "DINO query image uploaded. The camera will build the query embedding from this image."
    result["query_image_path"] = str(save_path)
    return result


@router.get("/api/live-frame")
def api_live_frame():
    if not LIVE_FRAME.exists():
        return Response(status_code=404, content="No live frame yet. Start opencv_test_2.py first.")
    return FileResponse(
        LIVE_FRAME,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


@router.get("/api/live-detr-result")
def api_live_detr_result():
    if not DETR_RESULT_IMAGE.exists():
        return Response(status_code=404, content="No DETR result image yet.")
    return FileResponse(
        DETR_RESULT_IMAGE,
        media_type="image/png",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


@router.get("/api/live-state")
def api_live_state():
    state = read_live_state()
    state["prompt"] = read_prompt()
    state["max_tokens"] = read_max_tokens()
    state["model"] = read_model()
    state["frame_available"] = LIVE_FRAME.exists()
    if LIVE_FRAME.exists():
        state["frame_updated_at"] = LIVE_FRAME.stat().st_mtime
        state["frame_age_seconds"] = round(time.time() - LIVE_FRAME.stat().st_mtime, 2)
    else:
        state["frame_updated_at"] = None
        state["frame_age_seconds"] = None

    state["detr_result_available"] = DETR_RESULT_IMAGE.exists()
    if DETR_RESULT_IMAGE.exists():
        state["detr_result_updated_at"] = DETR_RESULT_IMAGE.stat().st_mtime
        state["detr_result_age_seconds"] = round(time.time() - DETR_RESULT_IMAGE.stat().st_mtime, 2)
    else:
        state["detr_result_updated_at"] = None
        state["detr_result_age_seconds"] = None

    return JSONResponse(state)


@router.get("/live", response_class=HTMLResponse)
def live_view():
    state = read_live_state()
    safe_caption = escape(str(state.get("caption", "")))
    safe_caption_badge = "Generating word by word..." if state.get("caption_is_partial") else ""
    safe_prompt = escape(read_prompt())
    safe_max_tokens = read_max_tokens()
    safe_model = read_model()
    safe_model_label = "DETR" if safe_model == "detr" else ("DINOv3" if safe_model == "dino" else ("VideoMAE" if safe_model == "videomae" else "InternVL3"))

    return f"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>Live Camera View</title>
<style>
* {{ box-sizing: border-box; }}
html, body {{
    width: 100%;
    min-height: 100vh;
    margin: 0;
    overflow-x: hidden;
    overflow-y: auto;
    background: #0f172a;
    color: #e5e7eb;
    font-family: Arial, sans-serif;
}}
header {{
    min-height: 64px;
    padding: 10px 18px;
    background: #111827;
    border-bottom: 1px solid #334155;
}}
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
.layout {{
    display: grid;
    grid-template-columns: minmax(0, 2fr) minmax(320px, 0.75fr);
    gap: 10px;
    padding: 10px;
    align-items: start;
}}
.card {{
    background: #111827;
    border: 1px solid #334155;
    border-radius: 14px;
    padding: 12px;
}}
h2 {{ margin: 0 0 8px 0; font-size: 16px; }}
.live-frame-wrap {{
    width: 100%;
    height: 58vh;
    max-height: 560px;
    min-height: 300px;
    background: #020617;
    border: 1px solid #334155;
    border-radius: 14px;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
}}
.live-frame {{ width: 100%; height: 100%; object-fit: contain; display: block; }}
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
.small {{ color: #94a3b8; font-size: 12px; white-space: pre-line; }}
.status-row {{
    background: #0f172a;
    border-radius: 10px;
    padding: 8px;
    margin-bottom: 8px;
    font-size: 12px;
    color: #cbd5e1;
    border: 1px solid #334155;
}}
.status-label {{ color: #93c5fd; font-weight: bold; margin-bottom: 4px; }}
.pill {{ display: inline-block; padding: 4px 8px; border-radius: 999px; font-size: 11px; font-weight: bold; }}
.safe {{ background: #166534; color: white; }}
.medium {{ background: #f59e0b; color: #1f2937; }}
.high {{ background: #ef4444; color: white; }}

.live-timeline-card {{
    margin-top: 10px;
    background: #0f172a;
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 10px;
}}
.live-timeline-header {{
    display: flex;
    justify-content: space-between;
    gap: 10px;
    align-items: center;
    margin-bottom: 8px;
}}
.live-timeline-title {{ color:#93c5fd; font-weight:bold; }}
.live-timeline-now {{ color:#94a3b8; font-size:12px; }}
.live-timeline-wrap {{
    position: relative;
    height: 245px;
    overflow-x: auto;
    overflow-y: hidden;
    background: #020617;
    border: 1px solid #334155;
    border-radius: 10px;
    padding: 12px;
}}
.live-timeline-track {{
    position: relative;
    height: 190px;
    min-width: 900px;
    background: #0b1220;
    border-radius: 10px;
    box-shadow: inset 0 0 0 1px rgba(148,163,184,0.12);
    overflow: visible;
    padding: 0;
}}
.live-timeline-svg {{
    display: block;
    width: 100%;
    height: 190px;
}}
.live-timeline-point {{
    cursor: pointer;
    stroke: #ffffff;
    stroke-width: 1.5;
}}
.live-timeline-point:hover {{ filter: drop-shadow(0 0 8px rgba(255,255,255,0.8)); }}
.live-timeline-labels {{
    min-width: 900px;
    display: flex;
    justify-content: space-between;
    margin-top: 10px;
    color: #94a3b8;
    font-size: 11px;
}}
.live-timeline-empty {{ color:#64748b; font-size:12px; padding: 6px 0 0 2px; }}
.live-timeline-legend {{ display:flex; gap:12px; flex-wrap:wrap; margin-top:8px; color:#94a3b8; font-size:11px; }}
.live-legend-item {{ display:flex; align-items:center; gap:5px; }}
.live-legend-box {{ width:12px; height:8px; border-radius:3px; display:inline-block; }}
.live-seg-safe {{ background:#22c55e; }}
.live-seg-critical {{ background:#ef4444; }}
.live-seg-high {{ background:#f97316; }}
.live-tooltip {{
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
.model-select {{
    width: 240px;
    padding: 8px;
    border-radius: 10px;
    border: 1px solid #334155;
    background: #020617;
    color: #e5e7eb;
    margin-top: 8px;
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

@media (max-width: 900px) {{ .layout {{ grid-template-columns: 1fr; }} .live-frame-wrap {{ height: 45vh; }} }}
</style>
</head>
<body>
<header>

    <div class="header-top">
        <div>
            <h1>Live Camera View</h1>
            <nav class="nav-tabs">
                <a class="nav-tab" href="/">Dashboard</a>
                <a class="nav-tab active" href="/live">Live View</a>
                <a class="nav-tab" href="/demo-video">Demo Video</a>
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

<main class="layout">
    <section class="card">
        <h2>Camera Feed</h2>
        <div class="live-frame-wrap">
            <img id="live-frame" class="live-frame" src="http://127.0.0.1:9001/video_feed" alt="Waiting for live camera stream" />
        </div>
        <div class="caption-box">
            <div class="status-label">Live Caption <span id="caption-partial-badge" class="small">{safe_caption_badge}</span></div>
            <div id="live-caption"><div id="live-caption-text">{safe_caption}</div></div>
        </div>
        <div class="live-timeline-card">
            <div class="live-timeline-header">
                <div class="live-timeline-title">Severity Timeline</div>
                <div id="live-timeline-now" class="live-timeline-now">Current time: -</div>
            </div>
            <div class="small">Recent camera events. Hover for details, click a point to open its event page.</div>
            <div class="live-timeline-wrap">
                <div id="live-timeline-track" class="live-timeline-track"></div>
                <div id="live-timeline-labels" class="live-timeline-labels"></div>
                <div id="live-timeline-empty" class="live-timeline-empty">Loading timeline...</div>
            </div>
            <div class="live-timeline-legend">
                <span class="live-legend-item"><span class="live-legend-box live-seg-safe"></span>Safe</span>
                <span class="live-legend-item"><span class="live-legend-box live-seg-critical"></span>Critical</span>
                <span class="live-legend-item"><span class="live-legend-box live-seg-high"></span>High</span>
            </div>
        </div>
        <div id="live-tooltip" class="live-tooltip"></div>
<div id="alert-toast" class="alert-toast"></div>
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
            <div class="status-label">Current Inference Model</div>
            <div id="current-model" class="current-prompt">{safe_model_label}</div>
            <select id="model-select" class="model-select" onchange="setInferenceModel(this.value)">
                <option value="internvl3" {'selected' if safe_model == 'internvl3' else ''}>InternVL3</option>
                <option value="detr" {'selected' if safe_model == 'detr' else ''}>DETR</option>
                <option value="dino" {'selected' if safe_model == 'dino' else ''}>DINOv3</option>
                <option value="videomae" {'selected' if safe_model == 'videomae' else ''}>VideoMAE</option>
            </select>
            <div class="small" id="model-status" style="margin-top:8px;">DETR draws object boxes. DINOv3 highlights a query object. VideoMAE classifies actions from a short frame buffer. These visual modes do not send dashboard events.</div>
        </div>
        <div class="prompt-box">
            <div class="status-label">DINO Query Image</div>
            <div class="small">Switch to DINOv3, upload a picture of the object, then DINO will detect similar patches in the live stream.</div>
            <input id="dino-query-image" type="file" accept="image/*" />
            <button onclick="uploadDinoQueryImage()">Upload DINO Query</button>
            <div style="display:flex; gap:6px; flex-wrap:wrap; margin-top:8px;">
                <button onclick="sendDinoControl('capture_query')">Capture Query (Space)</button>
                <button onclick="sendDinoControl('recapture_query')">Recapture (R)</button>
                <button onclick="sendDinoControl('threshold_up')">Threshold +</button>
                <button onclick="sendDinoControl('threshold_down')">Threshold -</button>
                <button onclick="sendDinoControl('toggle_heatmap')">Toggle Heatmap (O)</button>
            </div>
            <div class="small" id="dino-upload-status" style="margin-top:8px;">Dashboard shortcuts: Space, R, +, -, O. Click the page first if the shortcut does not fire.</div>
        </div>
    </section>

    <aside class="card">
        <h2>Live Status</h2>
        <div class="status-row"><div class="status-label">Camera</div><div id="live-camera">-</div></div>
        <div class="status-row"><div class="status-label">Location</div><div id="live-location">-</div></div>
        <div class="status-row"><div class="status-label">FPS</div><div id="live-fps">-</div></div>
        <div class="status-row"><div class="status-label">Model</div><div id="live-model">-</div></div>
        <div class="status-row"><div class="status-label">Inference</div><div id="live-inference"><span class="pill medium">waiting</span></div></div>
        <div class="status-row"><div class="status-label">Last Updated</div><div id="live-updated">-</div></div>
        <div class="small" id="live-note">Start opencv_test_2.py first. Live video is streamed from http://127.0.0.1:9001/video_feed. Captions/state still use /tmp/agentic_camera_live/latest.json.</div>
    </aside>
</main>

<script>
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
        const res = await fetch("/api/live-prompt", {{ method: "POST", body: formData }});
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
        const res = await fetch("/api/live-max-tokens", {{ method: "POST", body: formData }});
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


async function uploadDinoQueryImage() {{
    const status = document.getElementById("dino-upload-status");
    const input = document.getElementById("dino-query-image");
    const modelText = (document.getElementById("current-model")?.innerText || "").toLowerCase();

    if (!modelText.includes("dino")) {{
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
        const res = await fetch("/api/live-dino-upload", {{ method: "POST", body: formData }});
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

async function sendDinoControl(cmd) {{
    const modelText = (document.getElementById("current-model")?.innerText || "").toLowerCase();
    if (!modelText.includes("dino")) return;

    const formData = new FormData();
    formData.append("cmd", cmd);

    try {{
        await fetch("/api/live-dino-control", {{ method: "POST", body: formData }});
    }} catch (err) {{
        console.log("Failed to send DINO command:", err);
    }}
}}

async function setInferenceModel(modelName) {{
    const status = document.getElementById("model-status");
    const formData = new FormData();
    formData.append("model", modelName);

    status.innerText = "Switching model...";
    try {{
        const res = await fetch("/api/live-model", {{ method: "POST", body: formData }});
        const data = await res.json();

        if (!res.ok || data.status === "error") {{
            status.innerText = data.message || "Failed to switch model.";
            return;
        }}

        const label = data.model === "detr" ? "DETR" : (data.model === "dino" ? "DINOv3" : (data.model === "videomae" ? "VideoMAE" : "InternVL3"));
        document.getElementById("current-model").innerText = label;
        document.getElementById("live-model").innerText = label;
        const modelSelect = document.getElementById("model-select");
        if (modelSelect) modelSelect.value = data.model;

        // Clear any old InternVL3 caption immediately when entering visual-only modes.
        if (data.model === "detr" || data.model === "dino") {{
            const captionText = document.getElementById("live-caption-text");
            if (captionText) {{
                captionText.innerText = "";
                captionText.style.display = "none";
            }}
            lastCaptionText = "";
        }}

        status.innerText = data.message || ("Switched to " + label + ".");
    }} catch (err) {{
        status.innerText = "Failed to switch model: " + err;
    }}
}}

let lastCaptionText = null;

function renderLiveCaption(state) {{
    const box = document.getElementById("live-caption");

    // In DETR mode, boxes are drawn directly on the live video feed.
    // In DINO mode, show short status text because the heatmap/bbox is also drawn on the video.
    const caption = state.model === "detr"
        ? ""
        : (state.caption || "");

    let captionText = document.getElementById("live-caption-text");
    if (!captionText) {{
        captionText = document.createElement("div");
        captionText.id = "live-caption-text";
        box.appendChild(captionText);
    }}

    if (caption !== lastCaptionText) {{
        captionText.innerText = caption;
        lastCaptionText = caption;
    }}

    const badge = document.getElementById("caption-partial-badge");
    if (badge) {{
        badge.innerText = state.caption_is_partial && caption ? "Generating word by word..." : "";
    }}

    captionText.style.display = caption ? "block" : "none";
}}

async function refreshLive() {{
    const ts = Date.now();

    try {{
        const res = await fetch("/api/live-state?t=" + ts, {{ cache: "no-store" }});
        const state = await res.json();
        renderLiveCaption(state);
        document.getElementById("live-camera").innerText = state.camera_id || "-";
        document.getElementById("live-location").innerText = state.location || "-";
        document.getElementById("live-fps").innerText = state.fps ?? "-";
        document.getElementById("live-updated").innerText = shortTime(state.updated_at);
        if (state.prompt) document.getElementById("current-vlm-prompt").innerText = state.prompt;
        if (state.max_tokens) document.getElementById("current-max-tokens").innerText = state.max_tokens;
        if (state.model) {{
            const label = state.model === "detr" ? "DETR" : (state.model === "dino" ? "DINOv3" : (state.model === "videomae" ? "VideoMAE" : "InternVL3"));
            document.getElementById("current-model").innerText = label;
            document.getElementById("live-model").innerText = label;
            const modelSelect = document.getElementById("model-select");
            if (modelSelect) modelSelect.value = state.model;
        }}

        const inferenceBox = document.getElementById("live-inference");
        if (state.is_inferencing) inferenceBox.innerHTML = '<span class="pill medium">inferencing</span>';
        else if (state.frame_available) inferenceBox.innerHTML = '<span class="pill safe">live</span>';
        else inferenceBox.innerHTML = '<span class="pill high">no frame yet</span>';
    }} catch (err) {{
        document.getElementById("live-note").innerText = "Could not refresh live state: " + err;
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

function showLiveTooltip(event, html) {{
    const tip = document.getElementById("live-tooltip");
    if (!tip) return;
    tip.innerHTML = html;
    tip.style.display = "block";
    const x = Math.min(event.clientX + 14, window.innerWidth - 340);
    const y = Math.min(event.clientY + 14, window.innerHeight - 160);
    tip.style.left = x + "px";
    tip.style.top = y + "px";
}}

function hideLiveTooltip() {{
    const tip = document.getElementById("live-tooltip");
    if (tip) tip.style.display = "none";
}}

function formatTimelineLabel(date) {{
    return date.toLocaleTimeString([], {{ hour: "2-digit", minute: "2-digit", second: "2-digit" }});
}}

function svgEl(name) {{
    return document.createElementNS("http://www.w3.org/2000/svg", name);
}}

async function refreshSeverityTimeline() {{
    const track = document.getElementById("live-timeline-track");
    const labelsBox = document.getElementById("live-timeline-labels");
    const empty = document.getElementById("live-timeline-empty");
    const nowBox = document.getElementById("live-timeline-now");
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
        svg.setAttribute("class", "live-timeline-svg");
        svg.setAttribute("viewBox", `0 0 ${{width}} ${{height}}`);
        svg.setAttribute("preserveAspectRatio", "none");

        const levels = [
            {{ label: "Critical", value: 4 }},
            {{ label: "High", value: 3 }},
            {{ label: "Medium", value: 2 }},
            {{ label: "Low", value: 1 }},
            {{ label: "Safe", value: 0 }},
        ];

        function yFor(v) {{ return padTop + ((4 - v) / 4) * chartH; }}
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
            return {{ x: xFor(i), y: yFor(severityValue(sev)), severity: sev, item: x }};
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
            circle.setAttribute("class", "live-timeline-point");

            const title = [
                "<b>" + p.severity.toUpperCase() + "</b> - " + (e.event || "event"),
                "Time: " + p.item.time.toLocaleString(),
                "Camera: " + (e.camera_id || "-"),
                "Location: " + (e.location || "-"),
                "Caption: " + String(e.caption || "-").slice(0, 140)
            ].join("<br>");

            circle.addEventListener("mousemove", (ev) => showLiveTooltip(ev, title));
            circle.addEventListener("mouseleave", hideLiveTooltip);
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

async function setLiveModeFromLiveTab() {{
    try {{
        const formData = new FormData();
        formData.append("input_mode", "live");
        await fetch("/api/set-input-mode", {{ method: "POST", body: formData }});
    }} catch (err) {{ console.log("Could not switch VLM input to live mode:", err); }}
}}

document.addEventListener("keydown", function(event) {{
    const tag = (event.target && event.target.tagName || "").toLowerCase();
    if (tag === "input" || tag === "textarea") return;

    const modelText = (document.getElementById("current-model")?.innerText || "").toLowerCase();
    if (!modelText.includes("dino")) return;

    if (event.code === "Space") {{
        event.preventDefault();
        sendDinoControl("capture_query");
    }} else if (event.key === "r" || event.key === "R") {{
        event.preventDefault();
        sendDinoControl("recapture_query");
    }} else if (event.key === "+" || event.key === "=") {{
        event.preventDefault();
        sendDinoControl("threshold_up");
    }} else if (event.key === "-" || event.key === "_") {{
        event.preventDefault();
        sendDinoControl("threshold_down");
    }} else if (event.key === "o" || event.key === "O") {{
        event.preventDefault();
        sendDinoControl("toggle_heatmap");
    }}
}});

setLiveModeFromLiveTab();
refreshLive();
refreshSeverityTimeline();
setInterval(refreshLive, 500);
setInterval(refreshSeverityTimeline, 2000);
</script>
</body>
</html>
"""
