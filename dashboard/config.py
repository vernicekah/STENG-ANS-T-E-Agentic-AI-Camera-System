KAFKA_BOOTSTRAP_SERVERS = "127.0.0.1:9092"

DB_FILE = "camera_events.db"

CAMERA_ID = "Camera01"
BUILDING_NAME = "JurongEast"
CAMERA_LOCATION = "PMOOffice"

DEFAULT_CAMERA_EVENT_TOPIC = "JurongEast-Camera01-PMOOffice-CameraEvent"
DEFAULT_SYSTEM_HEALTH_TOPIC = "JurongEast-Camera01-PMOOffice-SystemHealth"
TOPIC_CAMERA_COMMANDS = "camera-commands"

TOPICS = [
    DEFAULT_CAMERA_EVENT_TOPIC,
    DEFAULT_SYSTEM_HEALTH_TOPIC,
    TOPIC_CAMERA_COMMANDS,
]

SNIPPET_DIR = "snippets"

# Dashboard HTTP API that camera agents upload video snippets to.
# If camera and dashboard are on different laptops, replace 127.0.0.1 with the dashboard laptop IP.
DASHBOARD_HTTP_BASE_URL = "http://127.0.0.1:8000"

# Webcam recording settings used by multi_agent_producer_http_snippets_fixed.py
# Try [1, 0, 2, 3] if index 0 does not open on your laptop.
WEBCAM_INDEXES = [0, 1, 2, 3]
SNIPPET_SECONDS = 5

# Event snippet length: 2 seconds before event + 3 seconds after event.
PRE_EVENT_SECONDS = 2
POST_EVENT_SECONDS = 3
