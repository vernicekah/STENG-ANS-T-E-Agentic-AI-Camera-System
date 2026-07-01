import json
import shutil
import sqlite3
import subprocess
from pathlib import Path
from html import escape
from datetime import datetime

from confluent_kafka import Producer
from confluent_kafka.admin import AdminClient, NewTopic

from fastapi import FastAPI, Form, File, UploadFile
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from config import (
    DB_FILE,
    KAFKA_BOOTSTRAP_SERVERS,
    TOPIC_CAMERA_COMMANDS,
    CAMERA_ID,
    DEFAULT_CAMERA_EVENT_TOPIC,
    DEFAULT_SYSTEM_HEALTH_TOPIC,
    SNIPPET_DIR,
)

try:
    from config import DASHBOARD_HTTP_BASE_URL
except ImportError:
    DASHBOARD_HTTP_BASE_URL = "http://127.0.0.1:8000"

# Stored demo video shown in the dashboard Demo Video tab.
# The camera/VLM script can also use this same file as its input source.
DEMO_VIDEO_PATH = Path("/home/pc2/Desktop/dashboard/demo_videos/fire.mp4")
CONTROL_DIR = Path("/tmp/agentic_camera_control")
CONTROL_FILE = CONTROL_DIR / "source.json"
DEMO_STATE_FILE = Path("/tmp/agentic_camera_demo/latest.json")

app = FastAPI(title="Agentic Camera Dashboard")

try:
    from live_stream import router as live_stream_router
    app.include_router(live_stream_router)
except Exception as e:
    print(f"Live stream router disabled: {e}")

try:
    from demo_video import router as demo_video_router
    app.include_router(demo_video_router)
except Exception as e:
    print(f"Demo video router disabled: {e}")

# Folder where camera agents/server should put MP4 snippets.
# URL format:
#   /static/<camera_id>/<camera_id>-<event_type>-<date_time>.mp4
SNIPPET_ROOT = Path(".")
SNIPPET_ROOT.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(SNIPPET_ROOT)), name="static")

producer = Producer({"bootstrap.servers": KAFKA_BOOTSTRAP_SERVERS})
admin_client = AdminClient({"bootstrap.servers": KAFKA_BOOTSTRAP_SERVERS})


def write_input_mode_control(mode: str):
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
                "demo_video_path": str(DEMO_VIDEO_PATH),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    tmp_path.replace(CONTROL_FILE)
    return mode


def get_conn():
    Path(DB_FILE).touch(exist_ok=True)
    return sqlite3.connect(DB_FILE)


def normalize_video_path(video_path):
    if not video_path:
        return ""

    path = str(video_path).replace("\\", "/").lstrip("/")
    safe_parts = []

    for part in path.split("/"):
        if part in ("", ".", ".."):
            continue
        safe_parts.append(part)

    return "/".join(safe_parts)


def video_exists(video_path):
    safe_path = normalize_video_path(video_path)
    if not safe_path:
        return False

    return (SNIPPET_ROOT / safe_path).exists()


def convert_uploaded_video_to_browser_mp4(input_path):
    """
    Dashboard-side safety conversion.

    Even if the producer uploads an MP4, Chrome/Edge may show 0:00 if the codec/container
    is not browser-friendly. This rewrites the uploaded file as H.264 + yuv420p + faststart.
    Requires ffmpeg installed on the DASHBOARD machine.
    """
    input_path = Path(input_path)

    if not input_path.exists() or input_path.stat().st_size == 0:
        return False, "Uploaded file is missing or empty."

    if shutil.which("ffmpeg") is None:
        return False, "FFmpeg not found on dashboard machine. Install: winget install Gyan.FFmpeg"

    temp_path = input_path.with_name(input_path.stem + "_dashboard_browser.mp4")

    cmd = [
        "ffmpeg",
        "-y",
        "-i", str(input_path),
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-an",
        str(temp_path),
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
        return False, result.stderr[-1200:] if result.stderr else "FFmpeg conversion failed."

    if not temp_path.exists() or temp_path.stat().st_size == 0:
        return False, "FFmpeg output file is missing or empty."

    temp_path.replace(input_path)
    return True, "Converted uploaded snippet to browser-safe H.264 MP4."


def static_video_url(video_path):
    """Return static URL with a cache-buster so the browser does not reuse old broken MP4s."""
    safe_path = normalize_video_path(video_path)
    full_path = SNIPPET_ROOT / safe_path
    version = "0"
    if full_path.exists():
        version = f"{int(full_path.stat().st_mtime)}-{full_path.stat().st_size}"
    return f"/static/{safe_path}?v={version}"


def init_video_request_table():
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS requested_video_snippets (
            event_id INTEGER PRIMARY KEY,
            requested_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()


def mark_video_retrieved(event_id):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT OR REPLACE INTO requested_video_snippets (event_id, requested_at)
        VALUES (?, datetime('now'))
        """,
        (event_id,),
    )
    conn.commit()
    conn.close()


def is_video_retrieved(event_id):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        "SELECT 1 FROM requested_video_snippets WHERE event_id = ? LIMIT 1",
        (event_id,),
    )
    found = cur.fetchone() is not None
    conn.close()
    return found


def is_immediate_video_event(event):
    return str(event.get("severity", "")).strip().lower() in ["high", "critical"]


def can_dashboard_view_video(event):
    return is_immediate_video_event(event) or is_video_retrieved(event.get("db_id"))


init_video_request_table()


def fetch_camera_events(limit=120):
    conn = get_conn()
    cur = conn.cursor()

    cur.execute(
        """
        SELECT id, topic, message_key, payload, stored_at
        FROM kafka_events
        WHERE topic LIKE '%CameraEvent'
        ORDER BY id DESC
        LIMIT ?
        """,
        (limit,),
    )

    rows = cur.fetchall()
    conn.close()

    events = []

    for row_id, topic, key, payload, stored_at in rows:
        try:
            data = json.loads(payload)
            data["db_id"] = row_id
            data["topic"] = topic
            data["stored_at"] = stored_at
            events.append(data)
        except Exception:
            continue

    return list(reversed(events))


def search_camera_events(query, limit=1000):
    """
    General dashboard search.

    Supports normal keyword search across useful event fields:
      - camera_id, building_name, location, severity, event, caption, hot_words, topic, date_time

    Also supports field-specific search terms, for example:
      - severity:high
      - camera:Camera01
      - location:PMOOffice
      - event:fight
      - topic:JurongEast

    Multiple search terms use AND logic, so "Camera01 high" means both words must
    appear somewhere in the event.
    "severity:high location:PMOOffice" means both filters must match.
    """
    query = str(query or "").strip().lower()

    if not query:
        return []

    field_aliases = {
        "camera": "camera_id",
        "camera_id": "camera_id",
        "cam": "camera_id",
        "building": "building_name",
        "building_name": "building_name",
        "location": "location",
        "loc": "location",
        "severity": "severity",
        "sev": "severity",
        "event": "event",
        "type": "event",
        "caption": "caption",
        "hot_words": "hot_words",
        "hotwords": "hot_words",
        "topic": "topic",
        "time": "date_time",
        "date": "date_time",
    }

    searchable_fields = [
        "building_name",
        "camera_id",
        "location",
        "date_time",
        "event",
        "severity",
        "caption",
        "hot_words",
        "topic",
        "stored_at",
        "confidence_level",
        "light_level",
        "fps",
    ]

    raw_terms = query.split()
    field_filters = []
    keyword_terms = []

    for term in raw_terms:
        if ":" in term:
            field_name, value = term.split(":", 1)
            mapped_field = field_aliases.get(field_name.strip())
            if mapped_field and value.strip():
                field_filters.append((mapped_field, value.strip()))
            else:
                keyword_terms.append(term)
        else:
            keyword_terms.append(term)

    events = fetch_camera_events(limit)
    matched = []

    for event in events:
        field_values = {
            field: str(event.get(field, "")).lower()
            for field in searchable_fields
        }

        all_text = " ".join(field_values.values())

        keyword_match = all(term in all_text for term in keyword_terms)
        field_match = all(value in field_values.get(field, "") for field, value in field_filters)

        if keyword_match and field_match:
            matched_fields = []

            for field, value in field_values.items():
                if any(term in value for term in keyword_terms) or any(
                        filter_field == field and filter_value in value
                        for filter_field, filter_value in field_filters
                ):
                    matched_fields.append(field)

            event["matched_fields"] = ", ".join(matched_fields) if matched_fields else "all fields"
            matched.append(event)

    return matched


def fetch_system_health(limit=80):
    conn = get_conn()
    cur = conn.cursor()

    cur.execute(
        """
        SELECT id, topic, message_key, payload, stored_at
        FROM kafka_events
        WHERE topic LIKE '%SystemHealth'
        ORDER BY id DESC
        LIMIT ?
        """,
        (limit,),
    )

    rows = cur.fetchall()
    conn.close()

    health_events = []

    for row_id, topic, key, payload, stored_at in rows:
        try:
            data = json.loads(payload)
            data["db_id"] = row_id
            data["topic"] = topic
            data["stored_at"] = stored_at
            health_events.append(data)
        except Exception:
            continue

    return list(reversed(health_events))


@app.get("/api/events")
def api_events():
    events = fetch_camera_events(500)
    system_health = fetch_system_health(80)

    alerts = [
        event
        for event in events
        if str(event.get("severity", "")).strip().lower()
           in ["high", "critical"]
    ]

    for event in events:
        event["video_available_on_dashboard"] = can_dashboard_view_video(event) and video_exists(
            event.get("video_path", ""))

    return {
        "events": events,
        "active_alerts": alerts[-30:],
        "system_health": system_health,
        "latest_system_health": system_health[-1] if system_health else None,
    }


def send_camera_command(command):
    producer.produce(
        TOPIC_CAMERA_COMMANDS,
        key=command["camera_id"].encode("utf-8"),
        value=json.dumps(command).encode("utf-8"),
    )
    producer.flush()


@app.post("/api/upload-snippet")
def upload_snippet(
        camera_id: str = Form(...),
        video_path: str = Form(...),
        event_db_id: str = Form(""),
        file: UploadFile = File(...),
):
    """
    HTTP upload endpoint used by camera agents.

    Camera agents POST MP4 files here instead of sending video through Kafka.
    Kafka carries only metadata/commands; this HTTP API carries the actual video bytes.
    """
    safe_video_path = normalize_video_path(video_path)

    if not safe_video_path:
        return {
            "status": "error",
            "message": "Invalid video_path.",
        }

    if not safe_video_path.startswith(f"{camera_id}/"):
        safe_video_path = normalize_video_path(f"{camera_id}/{Path(safe_video_path).name}")

    destination = SNIPPET_ROOT / safe_video_path
    destination.parent.mkdir(parents=True, exist_ok=True)

    with destination.open("wb") as out_file:
        shutil.copyfileobj(file.file, out_file)

    converted = True

    if str(event_db_id).strip().isdigit():
        mark_video_retrieved(int(event_db_id))

    return {
        "status": "ok" if converted else "warning",
        "message": f"Snippet uploaded by {camera_id}: {safe_video_path}",
        "video_path": safe_video_path,
        "url": static_video_url(safe_video_path),
        "browser_conversion_ok": converted,
    }


@app.post("/api/request-video-snippet")
def request_video_snippet(
        event_id: int = Form(...),
):
    events = fetch_camera_events(1000)

    event = None
    for e in events:
        if e.get("db_id") == event_id:
            event = e
            break

    if event is None:
        return {
            "status": "error",
            "message": f"Event {event_id} was not found.",
        }

    camera_id = str(event.get("camera_id", CAMERA_ID))
    video_path = normalize_video_path(event.get("video_path", ""))

    if not video_path:
        return {
            "status": "error",
            "message": "This event has no video_path to request.",
        }

    command = {
        "camera_id": camera_id,
        "command": "request_video_snippet",
        "event_db_id": event_id,
        "event": event.get("event", ""),
        "severity": event.get("severity", ""),
        "date_time": event.get("date_time", ""),
        "video_path": video_path,
        "upload_url": f"{DASHBOARD_HTTP_BASE_URL.rstrip('/')}/api/upload-snippet",
    }

    send_camera_command(command)

    return {
        "status": "ok",
        "message": (
            f"HTTP snippet upload command sent to {camera_id}. "
            "Refresh this page after a few seconds; the video will show once the camera uploads the MP4 to the dashboard API."
        ),
        "command_sent": command,
    }


@app.get("/alerts/{event_id}", response_class=HTMLResponse)
def alert_details(event_id: int):
    write_input_mode_control("live")
    events = fetch_camera_events(500)

    event = None
    for e in events:
        if e.get("db_id") == event_id:
            event = e
            break

    if event is None:
        return HTMLResponse(
            """
            <html>
            <body style="background:#0f172a;color:white;font-family:Arial;padding:24px;">
                <div style="display:flex; gap:12px; margin-bottom:16px;">

            <a href="/" class="back-btn">
                ← Back to Dashboard
            </a>

            <button onclick="history.back()" class="back-btn" style="border:none; cursor:pointer;">
                ← Back to Search
            </button>

        </div>
                <h1>Event not found</h1>
            </body>
            </html>
            """,
            status_code=404,
        )

    severity = str(event.get("severity", "safe")).lower()
    video_path = normalize_video_path(event.get("video_path", ""))
    has_video_file = video_exists(video_path)
    dashboard_can_view_video = can_dashboard_view_video(event)
    has_video = has_video_file and dashboard_can_view_video

    safe_video_path = escape(video_path)
    safe_snippet_dir = escape(str(SNIPPET_DIR))

    if has_video:
        video_html = f"""
        <video controls style="width:100%; max-width:760px; background:#020617; border-radius:12px;">
            <source src="{escape(static_video_url(video_path))}" type="video/mp4">
            Your browser does not support video playback.
        </video>
        <div style="margin-top:10px;">
            <a href="{escape(static_video_url(video_path))}" target="_blank" style="color:#93c5fd;">Open Video in New Tab</a>
        </div>
        """
    elif is_immediate_video_event(event):
        # High/critical events should be auto-uploaded by the camera agent.
        # Do not show the low/medium/safe "request video" wording here.
        video_html = f"""
        <div class="empty" style="margin-top:12px;">
            High/critical event detected. The camera should auto-upload this MP4 to the dashboard HTTP API immediately.<br>
            If it is still missing, the camera agent probably could not open the webcam or failed the HTTP upload.<br>
            Expected camera-side path:<br>
            <b>{safe_video_path}</b>
        </div>

        <form id="request-snippet-form" style="margin-top:14px;">
            <input type="hidden" id="request_event_id" value="{event_id}">
            <button type="submit" class="back-btn" style="border:none; cursor:pointer; margin-bottom:0; background:#ea580c;">
                Retry Auto Upload From Camera
            </button>
        </form>

        <div id="request-snippet-status" class="small status-box"></div>

        <script>
        document.getElementById("request-snippet-form").addEventListener("submit", async function (e) {{
            e.preventDefault();

            const statusBox = document.getElementById("request-snippet-status");
            statusBox.innerText = "Asking camera to retry HTTP upload...";

            const formData = new FormData();
            formData.append("event_id", document.getElementById("request_event_id").value);

            try {{
                const res = await fetch("/api/request-video-snippet", {{
                    method: "POST",
                    body: formData
                }});

                const data = await res.json();
                statusBox.innerText = data.message || "Retry command sent.";
                setTimeout(() => window.location.reload(), 2500);
            }} catch (err) {{
                statusBox.innerText = "Failed to retry upload: " + err;
            }}
        }});
        </script>
        """
    else:
        video_html = f"""
        <div class="empty" style="margin-top:12px;">
            This low/medium/safe event was recorded locally on the camera but was not uploaded immediately.<br>
            Click the button below to retrieve it over the HTTP upload API.<br>
            Expected camera-side path:<br>
            <b>{safe_snippet_dir}/{safe_video_path}</b>
        </div>

        <form id="request-snippet-form" style="margin-top:14px;">
            <input type="hidden" id="request_event_id" value="{event_id}">
            <button type="submit" class="back-btn" style="border:none; cursor:pointer; margin-bottom:0;">
                Request Video Snippet From Camera
            </button>
        </form>

        <div id="request-snippet-status" class="small status-box"></div>

        <script>
        document.getElementById("request-snippet-form").addEventListener("submit", async function (e) {{
            e.preventDefault();

            const statusBox = document.getElementById("request-snippet-status");
            statusBox.innerText = "Sending HTTP snippet upload request to camera...";

            const formData = new FormData();
            formData.append("event_id", document.getElementById("request_event_id").value);

            try {{
                const res = await fetch("/api/request-video-snippet", {{
                    method: "POST",
                    body: formData
                }});

                const data = await res.json();
                statusBox.innerText = data.message || "Request sent.";
                setTimeout(() => window.location.reload(), 2500);
            }} catch (err) {{
                statusBox.innerText = "Failed to request snippet: " + err;
            }}
        }});
        </script>
        """

    return f"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>Event Details</title>

<style>
* {{
    box-sizing: border-box;
}}

html, body {{
    width: 100%;
    min-height: 100vh;
    margin: 0;
    overflow-x: hidden;
    overflow-y: auto;
    background: #0f172a;
    color: #e5e7eb;
    font-family: Arial, sans-serif;
    font-size: 12px;
}}

header {{
    height: 64px;
    padding: 10px 18px;
    background: #111827;
    border-bottom: 1px solid #334155;
}}

h1 {{
    margin: 0;
    font-size: 18px;
}}

h2 {{
    margin: 0 0 10px 0;
    font-size: 16px;
}}

h4 {{
    margin: 0 0 10px 0;
    font-size: 14px;
}}

.subtitle {{
    margin-top: 4px;
    color: #94a3b8;
    font-size: 12px;
}}

.back-btn {{
    display: inline-block;
    padding: 10px 16px;
    background: #2563eb;
    color: white;
    text-decoration: none;
    border-radius: 10px;
    font-weight: bold;
    margin-bottom: 16px;
}}

.back-btn:hover {{
    background: #1d4ed8;
}}

.layout {{
    min-height: calc(100vh - 64px);
    display: grid;
    grid-template-columns: minmax(0, 2.2fr) minmax(360px, 0.9fr);
    gap: 10px;
    padding: 10px;
    overflow: visible;
    align-items: start;
}}

.card {{
    background: #111827;
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 12px;
    overflow: visible;
    min-height: 0;
}}

.left-card {{
    display: flex;
    flex-direction: column;
    min-width: 0;
    overflow: visible;
}}

.right-column {{
    display: flex;
    flex-direction: column;
    gap: 10px;
    min-height: 0;
    overflow: visible;
    padding-right: 0;
}}

.panel-card {{
    display: flex;
    flex-direction: column;
    min-height: 0;
    overflow: visible;
}}

.panel-scroll {{
    max-height: 210px;
    overflow-y: auto;
    min-height: 0;
    padding-right: 4px;
}}

.events-scroll {{
    overflow-y: auto;
    overflow-x: auto;
    max-height: 430px;
    min-height: 220px;
}}

.priority-alerts-card {{
    margin-bottom: 10px;
    min-height: 260px;
    flex: 0 0 auto;
    overflow: visible;
}}

.timeline-card {{
    margin-bottom: 10px;
    min-height: 330px;
    flex: 0 0 auto;
    overflow: visible;
}}

.timeline-wrapper {{
    position: relative;
    height: 170px;
    border: 1px solid #334155;
    border-radius: 10px;
    background: #0f172a;
    overflow-x: auto;
    overflow-y: hidden;
    margin-top: 10px;
    padding-bottom: 16px;
}}

.timeline-inner {{
    position: relative;
    height: 140px;
    min-width: 100%;
}}

.timeline-axis {{
    position: absolute;
    left: 20px;
    right: 20px;
    top: 70px;
    height: 2px;
    background: #334155;
}}

.timeline-point {{
    position: absolute;
    width: 12px;
    height: 12px;
    border-radius: 999px;
    transform: translate(-50%, -50%);
    cursor: pointer;
    border: 2px solid white;
}}

.timeline-point:hover {{
    width: 16px;
    height: 16px;
    z-index: 5;
}}

.timeline-time-label {{
    position: absolute;
    top: 110px;
    transform: translateX(-50%);
    color: #94a3b8;
    font-size: 10px;
    white-space: nowrap;
}}

.timeline-labels {{
    display: flex;
    justify-content: space-between;
    color: #93c5fd;
    font-size: 10px;
    margin-top: 6px;
    line-height: 1.2;
}}

.legend {{
    display: flex;
    gap: 10px;
    flex-wrap: wrap;
    margin-top: 8px;
    font-size: 10px;
    color: #94a3b8;
}}

.legend-item {{
    display: flex;
    align-items: center;
    gap: 4px;
}}

.legend-dot {{
    width: 8px;
    height: 8px;
    border-radius: 999px;
}}

.timeline-wrapper::-webkit-scrollbar,
.panel-scroll::-webkit-scrollbar,
.health-history::-webkit-scrollbar,
.events-scroll::-webkit-scrollbar {{
    height: 9px;
    width: 9px;
}}

.timeline-wrapper::-webkit-scrollbar-track,
.panel-scroll::-webkit-scrollbar-track,
.health-history::-webkit-scrollbar-track,
.events-scroll::-webkit-scrollbar-track {{
    background: #020617;
    border-radius: 999px;
}}

.timeline-wrapper::-webkit-scrollbar-thumb,
.panel-scroll::-webkit-scrollbar-thumb,
.health-history::-webkit-scrollbar-thumb,
.events-scroll::-webkit-scrollbar-thumb {{
    background: #64748b;
    border-radius: 999px;
}}

.health-history {{
    max-height: 500px;
    overflow-y: auto;
    padding-right: 4px;
}}

.health-row {{
    background: #0f172a;
    border-radius: 10px;
    padding: 9px;
    margin-bottom: 8px;
    font-size: 11px;
    color: #cbd5e1;
}}

.health-row-ok {{
    border: 1px solid #22c55e;
}}

.health-row-warning {{
    border: 1px solid #f59e0b;
}}

.health-row-bad {{
    border: 1px solid #ef4444;
}}




table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 11px;
}}

th, td {{
    border-bottom: 1px solid #334155;
    padding: 6px;
    text-align: left;
    vertical-align: top;
}}

th {{
    color: #93c5fd;
    position: sticky;
    top: 0;
    background: #111827;
    z-index: 2;
}}

.timeline-row {{
    cursor: default;
}}

.timeline-row:hover {{
    background: #1e293b;
}}

.pill {{
    display: inline-block;
    padding: 3px 7px;
    border-radius: 999px;
    font-size: 10px;
    font-weight: bold;
}}

.safe {{ background: #166534; color: white; }}
.low {{ background: #22c55e; color: #052e16; }}
.medium {{ background: #f59e0b; color: #1f2937; }}
.high {{ background: #ef4444; color: white; }}
.critical {{ background: #7f1d1d; color: white; }}

.point-safe {{ background: #166534; }}
.point-low {{ background: #22c55e; }}
.point-medium {{ background: #f59e0b; }}
.point-high {{ background: #ef4444; }}
.point-critical {{ background: #7f1d1d; }}

.small {{
    color: #94a3b8;
    font-size: 10px;
    white-space: pre-line;
}}

.alert-box {{
    background: #450a0a;
    border: 1px solid #dc2626;
    border-radius: 10px;
    padding: 9px;
    margin-bottom: 8px;
    display: block;
    text-decoration: none;
    color: #e5e7eb;
}}

.alert-box:hover {{
    background: #7f1d1d;
}}

.alert-title {{
    color: #fecaca;
    font-weight: bold;
    font-size: 12px;
}}

.empty {{
    color: #64748b;
    padding: 10px 0;
}}

.topic-form label {{
    font-size: 11px;
    color: #93c5fd;
    margin-bottom: 3px;
    display: block;
}}

.topic-form input,
.topic-form select {{
    width: 100%;
    margin-bottom: 7px;
    padding: 7px;
    border-radius: 8px;
    border: 1px solid #334155;
    background: #0f172a;
    color: #e5e7eb;
    font-size: 11px;
}}

.topic-form button {{
    width: 100%;
    padding: 8px;
    border: 0;
    border-radius: 8px;
    color: white;
    font-weight: bold;
    cursor: pointer;
    margin-top: 3px;
    font-size: 11px;
}}

.btn-blue {{ background: #2563eb; }}
.btn-red {{ background: #dc2626; }}
.btn-orange {{ background: #ea580c; }}

.status-box {{
    margin-top: 8px;
    color: #cbd5e1;
}}

.tooltip {{
    position: absolute;
    display: none;
    width: 300px;
    max-width: 90vw;
    background: #020617;
    border: 1px solid #475569;
    color: #e5e7eb;
    padding: 10px;
    border-radius: 10px;
    font-size: 11px;
    pointer-events: none;
    z-index: 9999;
    box-shadow: 0 12px 24px rgba(0,0,0,0.35);
}}

@media (max-width: 1200px) {{
    .layout {{
        grid-template-columns: 1fr;
    }}
}}
</style>
</head>

<body>

<header>
    <h1>Event Details</h1>
</header>

<div class="container">

<div style="display:flex; gap:12px; margin-bottom:16px;">

    <a href="/" class="back-btn">
        ← Back to Dashboard
    </a>

    <button
        onclick="window.history.back()"
        class="back-btn"
        style="border:none; cursor:pointer;"
    >
        ← Back to Search
    </button>

</div>

<section class="card">
    <h2>{event.get("event", "-")}</h2>
    <span class="pill {severity}">{severity.upper()}</span>

    <div class="grid" style="margin-top:18px;">
        <div>
            <div class="label">Camera ID</div>
            <div class="value">{event.get("camera_id", "-")}</div>
        </div>

        <div>
            <div class="label">Location</div>
            <div class="value">{event.get("location", "-")}</div>
        </div>

        <div>
            <div class="label">Topic</div>
            <div class="value">{event.get("topic", "-")}</div>
        </div>

        <div>
            <div class="label">Date Time</div>
            <div class="value">{event.get("date_time", "-")}</div>
        </div>

        <div>
            <div class="label">Confidence</div>
            <div class="value">{event.get("confidence_level", "-")}</div>
        </div>

        <div>
            <div class="label">Light Level</div>
            <div class="value">{event.get("light_level", "-")}</div>
        </div>

        <div>
            <div class="label">FPS</div>
            <div class="value">{event.get("fps", "-")}</div>
        </div>

        <div>
            <div class="label">Stored At</div>
            <div class="value">{event.get("stored_at", "-")}</div>
        </div>
    </div>

    <div style="margin-top:18px;">
        <div class="label">Caption</div>
        <div class="value">{event.get("caption", "-")}</div>
    </div>

    <div style="margin-top:18px;">
        <div class="label">Hot Words</div>
        <div class="value">{event.get("hot_words", "-")}</div>
    </div>
</section>

<section class="card">
    <h2>Video Snippet</h2>
    <div class="small">Expected file path: {SNIPPET_DIR}/{video_path}</div>
    {video_html}
</section>

</div>

</body>
</html>
    """


@app.post("/api/add-detection-rule")
def add_detection_rule(
        camera_id: str = Form(...),
        detect: str = Form(...),
        severity: str = Form(...),
):
    command = {
        "camera_id": camera_id,
        "command": "add_detection_rule",
        "detect": detect.strip(),
        "severity": severity.strip().lower(),
    }

    send_camera_command(command)

    return {
        "status": "ok",
        "message": f"Rule sent to {camera_id}: detect '{detect}' as {severity}",
        "command_sent": command,
    }


@app.post("/api/add-topic")
def add_topic(camera_id: str = Form(...), topic_name: str = Form(...)):
    result = admin_client.create_topics([
        NewTopic(topic_name, num_partitions=3, replication_factor=1)
    ])

    try:
        result[topic_name].result()
        topic_status = f"Created topic: {topic_name}"
    except Exception as e:
        if "already exists" in str(e).lower():
            topic_status = f"Topic already exists: {topic_name}"
        else:
            topic_status = f"Failed to create topic: {e}"

    command = {
        "camera_id": camera_id,
        "command": "add_topic",
        "topic_name": topic_name,
    }

    send_camera_command(command)

    return {
        "status": "ok",
        "message": f"{topic_status}\nProducer will now publish to this topic.",
        "command_sent": command,
    }


@app.post("/api/delete-topic")
def delete_topic(camera_id: str = Form(...), topic_name: str = Form(...)):
    command = {
        "camera_id": camera_id,
        "command": "delete_topic",
        "topic_name": topic_name,
    }

    send_camera_command(command)

    result = admin_client.delete_topics([topic_name])

    try:
        result[topic_name].result()
        delete_status = f"Deleted topic: {topic_name}"
    except Exception as e:
        delete_status = f"Failed to delete topic: {e}"

    return {
        "status": "ok",
        "message": f"Producer stopped publishing to topic.\n{delete_status}",
        "command_sent": command,
    }


@app.post("/api/rename-topic")
def rename_topic(
        camera_id: str = Form(...),
        old_topic_name: str = Form(...),
        new_topic_name: str = Form(...),
):
    result = admin_client.create_topics([
        NewTopic(new_topic_name, num_partitions=3, replication_factor=1)
    ])

    try:
        result[new_topic_name].result()
        create_status = f"Created new topic: {new_topic_name}"
    except Exception as e:
        if "already exists" in str(e).lower():
            create_status = f"New topic already exists: {new_topic_name}"
        else:
            create_status = f"Failed to create new topic: {e}"

    command = {
        "camera_id": camera_id,
        "command": "rename_topic",
        "old_topic_name": old_topic_name,
        "new_topic_name": new_topic_name,
    }

    send_camera_command(command)

    delete_result = admin_client.delete_topics([old_topic_name])

    try:
        delete_result[old_topic_name].result()
        delete_status = f"Deleted old topic: {old_topic_name}"
    except Exception as e:
        delete_status = f"Failed to delete old topic: {e}"

    return {
        "status": "ok",
        "message": f"{create_status}\nProducer switched topic.\n{delete_status}",
        "command_sent": command,
    }


@app.get("/search", response_class=HTMLResponse)
def search_events(q: str = ""):
    write_input_mode_control("live")
    results = search_camera_events(q)
    rows_html = ""

    for event in reversed(results):
        severity = escape(str(event.get("severity", "safe")).lower())
        video_path = normalize_video_path(event.get("video_path", ""))
        event_id = event.get("db_id", "")

        if video_exists(video_path) and can_dashboard_view_video(event):
            safe_video_path = escape(video_path)
            video_html = (
                f'<video controls style="width:260px; max-height:150px; background:#020617; border-radius:10px;">'
                f'<source src="{escape(static_video_url(video_path))}" type="video/mp4">'
                f'</video><br>'
                f'<a href="{escape(static_video_url(video_path))}" target="_blank" style="color:#93c5fd;">Open Video</a>'
            )
        else:
            if is_immediate_video_event(event):
                video_html = (
                    f'<span class="small">Auto-upload pending or failed. Open Details to retry auto-upload.</span>'
                )
            else:
                video_html = (
                    f'<span class="small">Stored on camera. Open Details to request/retrieve.</span>'
                )

        rows_html += f"""
        <tr>
            <td>{escape(str(event.get("date_time", "-")))}</td>
            <td>{escape(str(event.get("camera_id", "-")))}</td>
            <td>{escape(str(event.get("location", "-")))}</td>
            <td>{escape(str(event.get("event", "-")))}</td>
            <td><span class="pill {severity}">{severity}</span></td>
            <td>{escape(str(event.get("hot_words", "-")))}</td>
            <td>{escape(str(event.get("caption", "-")))}</td>
            <td>{video_html}</td>
            <td>{escape(str(event.get("matched_fields", "-")))}</td>
            <td><a href="/alerts/{event_id}" style="color:#93c5fd;">Details</a></td>
        </tr>
        """

    if not rows_html:
        rows_html = """
        <tr>
            <td colspan="10" class="empty">No matching events found.</td>
        </tr>
        """

    safe_q = escape(str(q or ""))

    return f"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>Event Search</title>
<style>
body {{
    background:#0f172a;
    color:#e5e7eb;
    font-family:Arial, sans-serif;
    padding:20px;
}}

.card {{
    background:#111827;
    border:1px solid #334155;
    border-radius:14px;
    padding:16px;
}}

input {{
    width:320px;
    padding:10px;
    border-radius:8px;
    border:1px solid #334155;
    background:#0f172a;
    color:#e5e7eb;
}}

button {{
    padding:10px 16px;
    border:0;
    border-radius:8px;
    background:#2563eb;
    color:white;
    font-weight:bold;
}}

table {{
    width:100%;
    border-collapse:collapse;
    margin-top:18px;
    font-size:13px;
}}

th, td {{
    border-bottom:1px solid #334155;
    padding:8px;
    vertical-align:top;
}}

th {{
    color:#93c5fd;
}}

.pill {{
    display:inline-block;
    padding:4px 8px;
    border-radius:999px;
    font-size:12px;
    font-weight:bold;
}}

.safe {{ background:#166534; color:white; }}
.low {{ background:#22c55e; color:#052e16; }}
.medium {{ background:#f59e0b; color:#1f2937; }}
.high {{ background:#ef4444; color:white; }}
.critical {{ background:#7f1d1d; color:white; }}
.small, .empty {{ color:#94a3b8; }}
a {{ color:#93c5fd; }}
</style>
</head>
<body>

<a href="/">← Back to Dashboard</a>
<h1>Event Search</h1>

<div class="card">
    <form method="get" action="/search">
        <input name="q" value="{safe_q}" placeholder="Search camera, location, severity, event, caption..." />
        <button type="submit">Search</button>
    </form>

    <table>
        <thead>
            <tr>
                <th>Date Time</th>
                <th>Camera</th>
                <th>Location</th>
                <th>Event</th>
                <th>Severity</th>
                <th>Hot Words</th>
                <th>Caption</th>
                <th>Video Snippet</th>
                <th>Matched Fields</th>
                <th>Details</th>
            </tr>
        </thead>
        <tbody>
            {rows_html}
        </tbody>
    </table>
</div>

</body>
</html>
"""


@app.get("/search-hot-words", response_class=HTMLResponse)
def search_hot_words_old(q: str = ""):
    # Backwards-compatible old URL. It now uses the new general search.
    return search_events(q)



@app.post("/api/set-input-mode")
def set_input_mode(input_mode: str = Form(...)):
    mode = str(input_mode or "").strip().lower()
    if mode not in {"live", "demo"}:
        return JSONResponse(
            {"status": "error", "message": "input_mode must be live or demo"},
            status_code=400,
        )

    mode = write_input_mode_control(mode)

    return {
        "status": "ok",
        "input_mode": mode,
        "message": f"Camera/VLM input mode switched to {mode}.",
    }


@app.get("/api/input-mode")
def get_input_mode():
    if not CONTROL_FILE.exists():
        return {"input_mode": "live", "source": "default"}

    try:
        data = json.loads(CONTROL_FILE.read_text(encoding="utf-8"))
        return {"input_mode": data.get("input_mode", "live"), "source": "control_file", "data": data}
    except Exception as e:
        return {"input_mode": "live", "source": "error", "message": str(e)}



@app.get("/", response_class=HTMLResponse)
def dashboard():
    write_input_mode_control("live")
    return f"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>Agentic Camera Dashboard</title>

<style>
* {{
    box-sizing: border-box;
}}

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
    min-height: 72px;
    padding: 14px 24px;
    background: #111827;
    border-bottom: 1px solid #334155;
}}

h1 {{
    margin: 0;
    font-size: 24px;
}}

.subtitle {{
    margin-top: 6px;
    color: #94a3b8;
}}

.nav-tabs {{
    display: flex;
    gap: 10px;
    flex-wrap: wrap;
    margin-top: 12px;
}}

.nav-tab {{
    display: inline-block;
    padding: 9px 13px;
    border-radius: 999px;
    border: 1px solid #334155;
    background: #0f172a;
    color: #93c5fd;
    text-decoration: none;
    font-size: 13px;
    font-weight: bold;
}}

.nav-tab:hover, .nav-tab.active {{
    background: #2563eb;
    border-color: #2563eb;
    color: white;
}}

.layout {{
    min-height: calc(100vh - 72px);
    display: grid;
    grid-template-columns: minmax(0, 2fr) minmax(430px, 1fr);
    gap: 14px;
    padding: 14px;
    overflow: visible;
    align-items: start;
}}

.card {{
    background: #111827;
    border: 1px solid #334155;
    border-radius: 16px;
    padding: 16px;
    overflow: visible;
    min-height: 0;
}}

.left-card {{
    display: flex;
    flex-direction: column;
    min-width: 0;
    overflow: visible;
}}

.right-column {{
    display: flex;
    flex-direction: column;
    gap: 14px;
    min-height: 0;
    overflow: visible;
    padding-right: 6px;
}}

.panel-card {{
    display: flex;
    flex-direction: column;
    min-height: 220px;
    overflow: visible;
}}

.panel-scroll {{
    overflow-y: auto;
    min-height: 0;
    flex: 1;
}}

.events-scroll {{
    overflow-y: auto;
    overflow-x: auto;
    max-height: 560px;
    min-height: 260px;
}}

.priority-alerts-card {{
    margin-bottom: 18px;
    min-height: 280px;
    flex: 0 0 auto;
    overflow: visible;
}}

.timeline-card {{
    margin-bottom: 18px;
    min-height: 420px;
    flex: 0 0 auto;
    overflow: visible;
}}








.health-history {{
    max-height: 520px;
    overflow-y: auto;
    padding-right: 4px;
}}

.health-row {{
    background: #0f172a;
    border-radius: 10px;
    padding: 9px;
    margin-bottom: 8px;
    font-size: 11px;
    color: #cbd5e1;
}}

.health-row-ok {{
    border: 1px solid #22c55e;
}}

.health-row-warning {{
    border: 1px solid #f59e0b;
}}

.health-row-bad {{
    border: 1px solid #ef4444;
}}

.timeline-wrapper {{
    position: relative;
    height: 210px;
    border: 1px solid #334155;
    border-radius: 14px;
    background: #0f172a;
    overflow-x: auto;
    overflow-y: hidden;
    margin-top: 12px;
    padding-bottom: 22px;
}}

.timeline-inner {{
    position: relative;
    height: 175px;
    min-width: 100%;
}}

.timeline-axis {{
    position: absolute;
    left: 20px;
    right: 20px;
    top: 82px;
    height: 2px;
    background: #334155;
}}

.timeline-point {{
    position: absolute;
    width: 15px;
    height: 15px;
    border-radius: 999px;
    transform: translate(-50%, -50%);
    cursor: pointer;
    border: 2px solid white;
}}

.timeline-point:hover {{
    width: 21px;
    height: 21px;
    z-index: 5;
}}

.timeline-time-label {{
    position: absolute;
    top: 137px;
    transform: translateX(-50%);
    color: #94a3b8;
    font-size: 11px;
    white-space: nowrap;
}}

.timeline-labels {{
    display: flex;
    justify-content: space-between;
    color: #93c5fd;
    font-size: 12px;
    margin-top: 10px;
    line-height: 1.2;
}}

.legend {{
    display: flex;
    gap: 12px;
    flex-wrap: wrap;
    margin-top: 12px;
    font-size: 12px;
    color: #94a3b8;
}}

.legend-item {{
    display: flex;
    align-items: center;
    gap: 5px;
}}

.legend-dot {{
    width: 10px;
    height: 10px;
    border-radius: 999px;
}}

.timeline-wrapper::-webkit-scrollbar {{
    height: 12px;
}}

.timeline-wrapper::-webkit-scrollbar-track {{
    background: #020617;
    border-radius: 999px;
}}

.timeline-wrapper::-webkit-scrollbar-thumb {{
    background: #64748b;
    border-radius: 999px;
}}

.timeline-wrapper::-webkit-scrollbar-thumb:hover {{
    background: #94a3b8;
}}

table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 14px;
}}

th, td {{
    border-bottom: 1px solid #334155;
    padding: 10px;
    text-align: left;
    vertical-align: top;
}}

th {{
    color: #93c5fd;
    position: sticky;
    top: 0;
    background: #111827;
}}

.timeline-row {{
    cursor: default;
}}

.timeline-row:hover {{
    background: #1e293b;
}}

.pill {{
    display: inline-block;
    padding: 4px 8px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: bold;
}}

.safe {{ background: #166534; color: white; }}
.low {{ background: #22c55e; color: #052e16; }}
.medium {{ background: #f59e0b; color: #1f2937; }}
.high {{ background: #ef4444; color: white; }}
.critical {{ background: #7f1d1d; color: white; }}

.point-safe {{ background: #166534; }}
.point-low {{ background: #22c55e; }}
.point-medium {{ background: #f59e0b; }}
.point-high {{ background: #ef4444; }}
.point-critical {{ background: #7f1d1d; }}

.small {{
    color: #94a3b8;
    font-size: 12px;
    white-space: pre-line;
}}

.alert-box {{
    background: #450a0a;
    border: 1px solid #dc2626;
    border-radius: 14px;
    padding: 12px;
    margin-bottom: 10px;
    display: block;
    text-decoration: none;
    color: #e5e7eb;
}}

.alert-box:hover {{
    background: #7f1d1d;
}}

.alert-title {{
    color: #fecaca;
    font-weight: bold;
}}

.empty {{
    color: #64748b;
    padding: 12px 0;
}}

.topic-form label {{
    font-size: 13px;
    color: #93c5fd;
    margin-bottom: 4px;
    display: block;
}}

.topic-form input,
.topic-form select {{
    width: 100%;
    margin-bottom: 8px;
    padding: 8px;
    border-radius: 8px;
    border: 1px solid #334155;
    background: #0f172a;
    color: #e5e7eb;
}}

.topic-form button {{
    width: 100%;
    padding: 10px;
    border: 0;
    border-radius: 10px;
    color: white;
    font-weight: bold;
    cursor: pointer;
    margin-top: 4px;
}}

.btn-blue {{ background: #2563eb; }}
.btn-red {{ background: #dc2626; }}
.btn-orange {{ background: #ea580c; }}

.status-box {{
    margin-top: 10px;
    color: #cbd5e1;
}}

.tooltip {{
    position: absolute;
    display: none;
    width: 320px;
    max-width: 90vw;
    background: #020617;
    border: 1px solid #475569;
    color: #e5e7eb;
    padding: 12px;
    border-radius: 12px;
    font-size: 13px;
    pointer-events: none;
    z-index: 9999;
    box-shadow: 0 12px 24px rgba(0,0,0,0.35);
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

.alert-dropdown.show {{
    display: block;
}}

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

.alert-dropdown-empty {{
    padding: 14px;
    color: #94a3b8;
    font-size: 12px;
}}

.alert-dropdown-item {{
    display: block;
    padding: 11px 14px;
    border-bottom: 1px solid #1e293b;
    color: #e5e7eb;
    text-decoration: none;
    background: #020617;
}}

.alert-dropdown-item:hover {{
    background: #1e293b;
}}

.alert-dropdown-item-title {{
    color: #fecaca;
    font-weight: bold;
    font-size: 13px;
    margin-bottom: 4px;
}}

.alert-dropdown-item-meta {{
    color: #94a3b8;
    font-size: 11px;
    line-height: 1.35;
}}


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

@media (max-width: 900px) {{
    html, body {{
        overflow: auto;
        height: auto;
    }}

    .layout {{
        min-height: auto;
        grid-template-columns: 1fr;
    }}
}}
</style>
</head>

<body>

<header>

    <div class="header-top">
        <div>
            <h1>Agentic Camera Dashboard</h1>
            <nav class="nav-tabs">
                <a class="nav-tab active" href="/">Dashboard</a>
                <a class="nav-tab" href="/live">Live View</a>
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

<section class="card left-card">

    <section class="card priority-alerts-card">
        <h2>⚠️ High Severity Alerts ⚠️</h2>
        <div id="priority-alerts" class="panel-scroll" style="margin-top:10px; max-height:220px; overflow-y:auto; padding-right:6px;"></div>
    </section>

    <section class="card timeline-card">
        <h2>Severity Timeline</h2>

        <div id="timeline-wrapper" class="timeline-wrapper">
            <div id="timeline-inner" class="timeline-inner">
                <div class="timeline-axis"></div>
                <div id="timeline-points"></div>
                <div id="timeline-time-labels"></div>
            </div>
        </div>

        <div class="timeline-labels">
            <span id="timeline-start">-</span>
            <span id="timeline-end">-</span>
        </div>

        <div class="legend">
            <span class="legend-item"><span class="legend-dot point-safe"></span>safe</span>
            <span class="legend-item"><span class="legend-dot point-low"></span>low</span>
            <span class="legend-item"><span class="legend-dot point-medium"></span>medium</span>
            <span class="legend-item"><span class="legend-dot point-high"></span>high</span>
            <span class="legend-item"><span class="legend-dot point-critical"></span>critical</span>
        </div>
    </section>

    <h2>Recent Camera Events</h2>

    <div class="events-scroll">
        <table>
            <thead>
                <tr>
                    <th>Date Time</th>
                    <th>Topic</th>
                    <th>Camera</th>
                    <th>Event</th>
                    <th>Hot Words</th>
                    <th>Confidence</th>
                    <th>Severity</th>
                    <th>Light</th>
                    <th>FPS</th>
                    <th>Video</th>
                    <th>Details</th>
                </tr>
            </thead>
            <tbody id="events-table"></tbody>
        </table>
    </div>
</section>

<aside class="right-column">


<section class="card panel-card">
    <h4>Search Events</h4>

    <form class="topic-form" method="get" action="/search">
        <label>Search Any Field</label>
        <input name="q" placeholder="Camera01, PMOOffice, high, fire..." />

        <button class="btn-blue" type="submit">Search Events</button>
    </form>
</section>

<section class="card panel-card">
    <h4>Camera Health Status</h4>
    <div id="system-health-history" class="health-history"></div>
</section>

<section class="card panel-card">
    <h4>Distribute Detection Rule</h4>

    <form class="topic-form" id="rule-form">
        <label>Camera ID</label>
        <input id="rule_camera_id" value="{CAMERA_ID}" />

        <label>Thing to Detect</label>
        <input id="rule_detect" value="loitering" />

        <label>Severity</label>
        <select id="rule_severity">
            <option value="safe">safe</option>
            <option value="low">low</option>
            <option value="medium">medium</option>
            <option value="high" selected>high</option>
            <option value="critical">critical</option>
        </select>

        <button class="btn-blue" type="submit">Send Rule to Camera</button>
    </form>

    <div id="rule-status" class="small status-box"></div>
</section>

<section class="card panel-card">
    <h4>Add Topic</h4>

    <form class="topic-form" id="add-topic-form">
        <label>Camera ID</label>
        <input id="add_camera_id" value="{CAMERA_ID}" />

        <label>New Topic Name</label>
        <input id="add_topic_name" value="BuildingB-Camera01-Lobby-CameraEvent" />

        <button class="btn-blue" type="submit">Add Topic</button>
    </form>

    <div id="add-topic-status" class="small status-box"></div>
</section>

<section class="card panel-card">
    <h4>Delete Topic</h4>

    <form class="topic-form" id="delete-topic-form">
        <label>Camera ID</label>
        <input id="delete_camera_id" value="{CAMERA_ID}" />

        <label>Topic Name</label>
        <input id="delete_topic_name" value="BuildingB-Camera01-Lobby-CameraEvent" />

        <button class="btn-red" type="submit">Delete Topic</button>
    </form>

    <div id="delete-topic-status" class="small status-box"></div>
</section>

<section class="card panel-card">
    <h4>Rename Topic</h4>

    <form class="topic-form" id="rename-topic-form">
        <label>Camera ID</label>
        <input id="rename_camera_id" value="{CAMERA_ID}" />

        <label>Old Topic Name</label>
        <input id="old_topic_name" value="{DEFAULT_CAMERA_EVENT_TOPIC}" />

        <label>New Topic Name</label>
        <input id="new_topic_name" value="BuildingC-Camera01-Lobby-CameraEvent" />

        <button class="btn-orange" type="submit">Rename Topic</button>
    </form>

    <div id="rename-topic-status" class="small status-box"></div>
</section>

</aside>

</main>

<div id="tooltip" class="tooltip"></div>
<div id="alert-toast" class="alert-toast"></div>

<script>


let lastKnownAlertIds = new Set();
let alertBellInitialized = false;
let alertToastTimer = null;
let latestAlertEvents = [];

const ALERT_READ_STORAGE_KEY = "agentic_dashboard_read_alert_ids";

function getAlertId(alertEvent) {{
    return String(alertEvent.db_id ?? alertEvent.id ?? alertEvent.date_time ?? Math.random());
}}

function getReadAlertIds() {{
    try {{
        return new Set(JSON.parse(localStorage.getItem(ALERT_READ_STORAGE_KEY) || "[]").map(String));
    }} catch (err) {{
        return new Set();
    }}
}}

function saveReadAlertIds(readIds) {{
    localStorage.setItem(ALERT_READ_STORAGE_KEY, JSON.stringify(Array.from(readIds)));
}}

function markAlertRead(alertId) {{
    const readIds = getReadAlertIds();
    readIds.add(String(alertId));
    saveReadAlertIds(readIds);
    updateAlertBell(latestAlertEvents);
}}

function clearAllAlerts(event) {{
    if (event) event.stopPropagation();

    const readIds = getReadAlertIds();
    const activeAlerts = Array.isArray(latestAlertEvents) ? latestAlertEvents : [];

    activeAlerts.forEach(alertEvent => {{
        readIds.add(getAlertId(alertEvent));
    }});

    saveReadAlertIds(readIds);
    updateAlertBell(latestAlertEvents);
}}

function pruneReadAlertIds(activeAlerts) {{
    const activeIds = new Set((activeAlerts || []).map(getAlertId));
    const readIds = getReadAlertIds();
    let changed = false;

    for (const readId of Array.from(readIds)) {{
        if (!activeIds.has(readId)) {{
            readIds.delete(readId);
            changed = true;
        }}
    }}

    if (changed) saveReadAlertIds(readIds);
}}

function escapeHtml(value) {{
    return String(value ?? "")
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#039;");
}}

function updateAlertDropdown(unreadAlerts) {{
    const dropdown = document.getElementById("alert-dropdown");
    if (!dropdown) return;

    if (!unreadAlerts.length) {{
        dropdown.innerHTML = `
            <div class="alert-dropdown-header"><span>🔔 High Alert Events</span><button class="alert-clear-all-btn" onclick="clearAllAlerts(event)">Clear All</button></div>
            <div class="alert-dropdown-empty">No unread high/critical alerts.</div>
        `;
        return;
    }}

    const items = unreadAlerts.slice().reverse().map(alertEvent => {{
        const alertId = getAlertId(alertEvent);
        const title = `${{alertEvent.event || "Alert"}} | ${{alertEvent.severity || "high"}}`;
        const meta = `${{alertEvent.camera_id || "-"}} · ${{alertEvent.location || "-"}}`;
        const time = alertEvent.date_time || alertEvent.stored_at || "";
        const caption = alertEvent.caption || "";

        return `
            <a class="alert-dropdown-item" href="/alerts/${{encodeURIComponent(alertId)}}" onclick="markAlertRead('${{escapeHtml(alertId)}}')">
                <div class="alert-dropdown-item-title">${{escapeHtml(title)}}</div>
                <div class="alert-dropdown-item-meta">${{escapeHtml(meta)}}</div>
                <div class="alert-dropdown-item-meta">${{escapeHtml(time)}}</div>
                <div class="alert-dropdown-item-meta">${{escapeHtml(caption).slice(0, 120)}}</div>
            </a>
        `;
    }}).join("");

    dropdown.innerHTML = `
        <div class="alert-dropdown-header"><span>🔔 High Alert Events (${{unreadAlerts.length}} unread)</span><button class="alert-clear-all-btn" onclick="clearAllAlerts(event)">Clear All</button></div>
        ${{items}}
    `;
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

    if (unreadCount > 0) {{
        badge.innerText = unreadCount > 99 ? "99+" : String(unreadCount);
        badge.classList.add("show");
    }} else {{
        badge.innerText = "0";
        badge.classList.remove("show");
    }}

    updateAlertDropdown(unreadAlerts);

    const currentIds = new Set(activeAlerts.map(getAlertId));
    const newestUnread = unreadAlerts.length ? unreadAlerts[unreadAlerts.length - 1] : null;
    const hasNewAlert = alertBellInitialized && activeAlerts.some(a => !lastKnownAlertIds.has(getAlertId(a)));

    if (hasNewAlert && newestUnread) {{
        showAlertToast(newestUnread, unreadCount);
    }}

    lastKnownAlertIds = currentIds;
    alertBellInitialized = true;
}}

function showAlertToast(alertEvent, count) {{
    const toast = document.getElementById("alert-toast");
    if (!toast) return;

    toast.innerHTML = `
        <div class="alert-toast-title">🔔 New alert triggered</div>
        <div>${{alertEvent.event || "Alert"}} | ${{alertEvent.severity || "high"}}</div>
        <div class="small">${{alertEvent.camera_id || "-"}} - ${{alertEvent.location || "-"}}</div>
        <div class="small">${{count}} unread high/critical alert${{count === 1 ? "" : "s"}}</div>
    `;

    toast.classList.add("show");
    if (alertToastTimer) clearTimeout(alertToastTimer);
    alertToastTimer = setTimeout(() => toast.classList.remove("show"), 4500);
}}

function toggleAlertDropdown(event) {{
    if (event) event.stopPropagation();
    const dropdown = document.getElementById("alert-dropdown");
    if (!dropdown) return;
    dropdown.classList.toggle("show");
}}

document.addEventListener("click", function (event) {{
    const wrap = document.querySelector(".alert-bell-wrap");
    const dropdown = document.getElementById("alert-dropdown");
    if (!wrap || !dropdown) return;
    if (!wrap.contains(event.target)) dropdown.classList.remove("show");
}});

function normalizeTimestamp(ts) {{
    if (ts === null || ts === undefined) return null;

    // UNIX seconds → milliseconds
    if (typeof ts === "number") {{
        return ts < 1000000000000 ? ts * 1000 : ts;
    }}

    // numeric string
    if (/^\\d+$/.test(ts)) {{
        const num = Number(ts);
        return num < 1000000000000 ? num * 1000 : num;
    }}

    return ts;
}}

function shortTime(ts) {{
    if (!ts) return "-";

    try {{
        return new Date(normalizeTimestamp(ts)).toLocaleString();
    }} catch {{
        return String(ts);
    }}
}}

function shortClock(ts) {{
    if (!ts) return "-";

    try {{
        return new Date(normalizeTimestamp(ts)).toLocaleTimeString();
    }} catch {{
        return String(ts);
    }}
}}

function showTooltip(mouseEvent, eventData) {{
    const tooltip = document.getElementById("tooltip");

    tooltip.innerHTML = `
        <b>${{eventData.event || "-"}}</b> |
        <span>${{eventData.severity || "-"}}</span>
        <br><br>
        Camera: ${{eventData.camera_id || "-"}}
        <br>
        Location: ${{eventData.location || "-"}}
        <br>
        Confidence: ${{eventData.confidence_level ?? "-"}}
        <br>
        Light: ${{eventData.light_level ?? "-"}}
        <br>
        FPS: ${{eventData.fps ?? "-"}}
        <br>
        Hot Words: ${{eventData.hot_words || "-"}}
        <br>
        Time: ${{shortTime(eventData.date_time)}}
        <br><br>
        ${{eventData.caption || ""}}
    `;

    tooltip.style.display = "block";
    tooltip.style.left = (mouseEvent.pageX + 16) + "px";
    tooltip.style.top = (mouseEvent.pageY + 16) + "px";
}}

function hideTooltip() {{
    document.getElementById("tooltip").style.display = "none";
}}

function drawTimeline(events) {{
    const wrapper = document.getElementById("timeline-wrapper");
    const inner = document.getElementById("timeline-inner");
    const points = document.getElementById("timeline-points");
    const timeLabels = document.getElementById("timeline-time-labels");
    const startLabel = document.getElementById("timeline-start");
    const endLabel = document.getElementById("timeline-end");

    points.innerHTML = "";
    timeLabels.innerHTML = "";

    const timelineEvents = events
        .filter(e => e.date_time)
        .slice(-160);

    if (timelineEvents.length === 0) {{
        startLabel.innerText = "-";
        endLabel.innerText = "-";
        inner.style.width = "100%";
        return;
    }}

    startLabel.innerText = "Oldest: " + shortTime(timelineEvents[0].date_time);
    endLabel.innerText = "Newest: " + shortTime(timelineEvents[timelineEvents.length - 1].date_time);

    // Each event gets spacing so the chart becomes scrollable when many events exist.
    const pixelsPerEvent = 70;
    const chartWidth = Math.max(wrapper.clientWidth, timelineEvents.length * pixelsPerEvent);
    inner.style.width = chartWidth + "px";

    const severityY = {{
        "safe": 112,
        "low": 95,
        "medium": 70,
        "high": 48,
        "critical": 28
    }};

    timelineEvents.forEach((e, index) => {{
        const severity = (e.severity || "safe").toLowerCase();

        const x = timelineEvents.length === 1
            ? chartWidth / 2
            : 30 + (index / (timelineEvents.length - 1)) * (chartWidth - 60);

        const y = severityY[severity] ?? severityY["safe"];

        const dot = document.createElement("div");
        dot.className = `timeline-point point-${{severity}}`;
        dot.style.left = x + "px";
        dot.style.top = y + "px";

        dot.addEventListener("mousemove", function (mouseEvent) {{
            showTooltip(mouseEvent, e);
        }});

        dot.addEventListener("mouseleave", hideTooltip);

        points.appendChild(dot);

        // Do not label every single dot if there are too many.
        // This keeps the chart readable.
        const labelEvery = timelineEvents.length > 80 ? 10 : timelineEvents.length > 40 ? 5 : 3;

        if (index === 0 || index === timelineEvents.length - 1 || index % labelEvery === 0) {{
            const label = document.createElement("div");
            label.className = "timeline-time-label";
            label.style.left = x + "px";
            label.innerText = shortClock(e.date_time);
            timeLabels.appendChild(label);
        }}
    }});

    // Keep the chart auto-scrolled to the newest events during live monitoring.
    // User can manually scroll left to inspect older events.
    wrapper.scrollLeft = wrapper.scrollWidth;
}}

async function postForm(url, fields) {{
    const formData = new FormData();

    for (const [key, value] of Object.entries(fields)) {{
        formData.append(key, value);
    }}

    const res = await fetch(url, {{
        method: "POST",
        body: formData
    }});

    return await res.json();
}}

function percentText(value) {{
    if (value === undefined || value === null || value === "-") return "-";
    return Math.round(Number(value) * 100) + "%";
}}

function healthClass(metric, value) {{
    const num = Number(value);

    if (metric === "temperature") {{
        if (num >= 80) return "health-bad";
        if (num >= 70) return "health-warning";
        return "health-ok";
    }}

    if (num >= 0.90) return "health-bad";
    if (num >= 0.75) return "health-warning";
    return "health-ok";
}}

function renderSystemHealth(latest, history) {{
    const historyBox = document.getElementById("system-health-history");

    if (!latest) {{
        historyBox.innerHTML = '<div class="empty">Waiting for system health...</div>';
        return;
    }}

    historyBox.innerHTML = "";

    history.slice(-30).reverse().forEach(h => {{
        const row = document.createElement("div");

        const cpu = Number(h.cpu_usage);
        const ram = Number(h.ram_usage);
        const temp = Number(h.temperature);
        const status = h.camera_status || "-";

        let rowClass = "health-row-ok";

        if (status !== "ok" || cpu >= 0.75 || ram >= 0.75 || temp >= 70) {{
            rowClass = "health-row-warning";
        }}

        if (cpu >= 0.90 || ram >= 0.90 || temp >= 80) {{
            rowClass = "health-row-bad";
        }}

        row.className = `health-row ${{rowClass}}`;

        row.innerHTML = `
            <div style="font-weight:bold; font-size:13px;">
                ${{h.camera_id || "-"}} | ${{status}}
            </div>
            <div class="small">${{shortTime(h.date_time)}}</div>
            <div class="small">Topic: ${{h.topic || "-"}}</div>
            <div class="small">
                CPU: ${{percentText(h.cpu_usage)}} |
                RAM: ${{percentText(h.ram_usage)}} |
                Temp: ${{h.temperature ?? "-"}}°C
            </div>
        `;

        historyBox.appendChild(row);
    }});
}}

async function loadData() {{
    const res = await fetch("/api/events");
    const data = await res.json();

    updateAlertBell(data.active_alerts || []);
    drawTimeline(data.events);

    const tbody = document.getElementById("events-table");
    tbody.innerHTML = "";

    data.events.slice(-40).reverse().forEach(e => {{
        const severity = e.severity || "safe";

        const tr = document.createElement("tr");
        tr.className = "timeline-row";
        tr.style.cursor = "pointer";

        tr.addEventListener("click", function () {{
            window.location.href = `/alerts/${{e.db_id}}`;
        }});

        tr.addEventListener("mousemove", function (mouseEvent) {{
            showTooltip(mouseEvent, e);
        }});

        tr.addEventListener("mouseleave", hideTooltip);

        tr.innerHTML = `
            <td>${{shortTime(e.date_time)}}</td>
            <td><span class="small">${{e.topic || "-"}}</span></td>
            <td>${{e.camera_id || "-"}}<br><span class="small">${{e.location || ""}}</span></td>
            <td>${{e.event || "-"}}<br><span class="small">${{e.caption || ""}}</span></td>
            <td>${{e.hot_words || "-"}}</td>
            <td>${{e.confidence_level ?? "-"}}</td>
            <td><span class="pill ${{severity}}">${{severity}}</span></td>
            <td>${{e.light_level ?? "-"}}</td>
            <td>${{e.fps ?? "-"}}</td>
            <td>
                ${{
                    e.video_path
                    ? (e.video_available_on_dashboard
                        ? `<a class="small" style="color:#93c5fd;" href="/static/${{e.video_path}}" target="_blank" onclick="event.stopPropagation();">Open Video</a>`
                        : (["high", "critical"].includes(String(e.severity || "").toLowerCase())
                            ? `<span class="small">Auto-upload pending<br>Open details</span>`
                            : `<span class="small">Stored on camera<br>Details to HTTP retrieve</span>`))
                    : `<span class="small">-</span>`
                }}
            </td>
            <td><a class="small" style="color:#93c5fd;" href="/alerts/${{e.db_id}}" onclick="event.stopPropagation();">Details</a></td>
        `;

        tbody.appendChild(tr);
    }});

    const priorityAlerts = document.getElementById("priority-alerts");
    priorityAlerts.innerHTML = "";

    if (data.active_alerts.length === 0) {{
        priorityAlerts.innerHTML = '<div class="empty">No high severity alerts.</div>';
    }} else {{
        data.active_alerts.slice().reverse().forEach(e => {{
            const div = document.createElement("a");
            div.className = "alert-box";
            div.href = `/alerts/${{e.db_id}}`;

            div.innerHTML = `
                <div class="alert-title">${{e.event || "-"}} | ${{e.severity}}</div>
                <div>${{e.camera_id || "-"}} - ${{e.location || "-"}}</div>
                <div class="small">Topic: ${{e.topic || "-"}}</div>
                <div class="small">Confidence: ${{e.confidence_level ?? "-"}}</div>
                <div class="small">Light Level: ${{e.light_level ?? "-"}}</div>
                <div class="small">${{shortTime(e.date_time)}}</div>
                <div class="small">${{e.caption || ""}}</div>
            `;

            priorityAlerts.appendChild(div);
        }});
    }}

    renderSystemHealth(data.latest_system_health, data.system_health || []);
}}

document.getElementById("rule-form").addEventListener("submit", async function (e) {{
    e.preventDefault();

    const statusBox = document.getElementById("rule-status");
    statusBox.innerText = "Sending rule to camera...";

    try {{
        const data = await postForm("/api/add-detection-rule", {{
            camera_id: document.getElementById("rule_camera_id").value,
            detect: document.getElementById("rule_detect").value,
            severity: document.getElementById("rule_severity").value
        }});

        statusBox.innerText = data.message;
    }} catch (err) {{
        statusBox.innerText = "Failed: " + err;
    }}
}});

document.getElementById("add-topic-form").addEventListener("submit", async function (e) {{
    e.preventDefault();

    const statusBox = document.getElementById("add-topic-status");
    statusBox.innerText = "Adding topic...";

    try {{
        const data = await postForm("/api/add-topic", {{
            camera_id: document.getElementById("add_camera_id").value,
            topic_name: document.getElementById("add_topic_name").value
        }});

        statusBox.innerText = data.message;
    }} catch (err) {{
        statusBox.innerText = "Failed: " + err;
    }}
}});

document.getElementById("delete-topic-form").addEventListener("submit", async function (e) {{
    e.preventDefault();

    const statusBox = document.getElementById("delete-topic-status");
    statusBox.innerText = "Deleting topic...";

    try {{
        const data = await postForm("/api/delete-topic", {{
            camera_id: document.getElementById("delete_camera_id").value,
            topic_name: document.getElementById("delete_topic_name").value
        }});

        statusBox.innerText = data.message;
    }} catch (err) {{
        statusBox.innerText = "Failed: " + err;
    }}
}});

document.getElementById("rename-topic-form").addEventListener("submit", async function (e) {{
    e.preventDefault();

    const statusBox = document.getElementById("rename-topic-status");
    statusBox.innerText = "Renaming topic...";

    try {{
        const data = await postForm("/api/rename-topic", {{
            camera_id: document.getElementById("rename_camera_id").value,
            old_topic_name: document.getElementById("old_topic_name").value,
            new_topic_name: document.getElementById("new_topic_name").value
        }});

        statusBox.innerText = data.message;
    }} catch (err) {{
        statusBox.innerText = "Failed: " + err;
    }}
}});

loadData();
setInterval(loadData, 2000);
</script>

</body>
</html>
    """
