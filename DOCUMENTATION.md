# STENG ANS T&E — Agentic AI Camera System

**Status:** Living document · **Last rewritten:** 2026-08-31
**Scope:** written by reading the current code (`docker-compose.yml`, `up.sh`,
`.env`, `services/*/main.py`, `services/*/*.py`, `services/*/config.cfg`,
`services/npu_handler/README.md` + `RECOVERY.md`, the systemd units) and the
running host's network config (ZeroTier — see §2.7). Where this disagrees with
the older sections of this file's history, trust this version.

---

## 1. What this is

An **edge camera-analytics pipeline** for on-premises security / safety
monitoring. One physical camera machine runs the whole stack locally:

* captures video from a webcam (or a looped test clip),
* runs a stack of vision / audio / vision-language models on a **Sakura2 NPU**
  (via EdgeCortix **MERA**), with CPU / ONNX-Runtime fallbacks,
* fuses the model outputs into a single **event** with a natural-language
  summary,
* publishes events + alerts to a **Kafka** broker on a separate "dashboard"
  machine, and uploads the raw MP4/JPEG media to that dashboard over HTTP.

Design principles visible throughout the code:

* **Small single-responsibility services**, each a bare `http.server` HTTP API
  (no web framework) plus a `set_status()` / `GET /health` pattern.
* **Graceful degradation everywhere.** A missing model → "placeholder mode".
  An unreachable Kafka broker → outbox / retry, never a crash. A missing
  camera device → test mode.
* **Portability by copying folders.** Each service resolves Hugging Face / model
  paths to its *own* `models/` dir (`HF_HUB_OFFLINE=1`), never a host-global
  cache.

### Non-goals / what it is *not*

* Not multi-camera — one `CAMERA_ID` per machine, one capture device.
* Not a UI — the dashboard (Kafka consumer + FastAPI ingest + MediaMTX) lives
  in a **separate repo** and is only referenced here.
* No authentication between services — they trust the local Docker network and
  `host.docker.internal`. `CAMERA_API_KEY` is the *only* shared secret and it
  only guards the dashboard HTTP ingest.
* `ai_agent` is **not** an LLM agent (see §5.2).

---

## 2. Architecture

### 2.1 Process topology

| Process | Runs as | Port(s) | Notes |
|---|---|---|---|
| `camera` | docker-compose service | 8081 (health + MJPEG), 8085 (overlay clips) | owns `/dev/video0`, also RTSP-publishes to MediaMTX |
| `ai_agent` | docker-compose service | 8083 | front of the pipeline; attaches "domain" config and forwards |
| `event_handler` | docker-compose service | 8082 | the orchestrator: buffers, calls every NPU engine, builds the event, publishes to Kafka |
| `npu_handler` | **bare-metal host process** (systemd or manual), *not* compose | 8084 | all model inference; needs `mera-env/` + the Sakura2 card |
| `event_broker` (Kafka) | **external** — on the dashboard host | 9092 | not in this compose file |
| dashboard / MediaMTX / Mongo | **external repo**, dashboard host | 80, 8554, … | consumes Kafka, stores media, serves UI |

`npu_handler` is deliberately **outside Docker**: containerized Sakura2 PCIe
passthrough was tried and hung indefinitely while loading the fusion model's
split graphs (see the long comment at the bottom of `docker-compose.yml`).
Running on bare metal fixed it, at the cost of Docker's `restart:` — replaced
by `npu-handler.service` + `watchdog.py` (see §7).

### 2.2 Data flow

```
 /dev/video0  ──cv2.VideoCapture──►  [camera]
                                       │  • 5s rolling MP4 clips  (CLIP_DURATION_SEC)
                                       │  • background-subtraction "unattended object" detector
                                       │  • RTSP live feed ──────────────► MediaMTX (dashboard)
                                       │  • MP4 + middle-frame JPEG ─────► dashboard /api/ingest (HTTP, Voyage embed)
                                       ▼
                POST /clips  (every clip)  ┐
                POST /frames (only on a new unattended-object hit)
                                       ▼
                                   [ai_agent]         attaches domain_config
                                       │              {yoloe_classes, internvl_prompt}
                                       │  (202 Accepted, fire-and-forget)
                                       ▼
                                 [event_handler]
                                       │  scored buffer (max 8 items, novelty-ranked)
                                       │  npu_worker drains one item at a time:
                                       ▼
                    ┌──────────────  POST to [npu_handler] :8084  ──────────────┐
                    │  /infer/internvl   scene caption (first, always)          │
                    │  /infer/yoloe      open-vocab detection  → overlay clip → camera:8085
                    │  /infer/fusion     DINOv3-YOLO11 detector (usually placeholder)
                    │  clips only:                                              │
                    │    /infer/videomae  8-class action recognition (CPU)      │
                    │    /infer/xclip     zero-shot action recognition (CPU)    │
                    │    /infer/yamnet    audio event tags (if clip has audio)  │
                    │    /infer/whisper   transcription (only if speech heard)  │
                    │    /infer/aggregator  LLM event summary                   │
                    └──────────────────────────────────────────────────────────┘
                                       │
                     ┌─────────────────┼─────────────────────────────┐
                     ▼                 ▼                             ▼
             Kafka events.detected   Kafka alerts.severity     Kafka camera.frames /
             (full JSON evidence     (PPE / fight / gunshot     camera.clips (raw bytes,
              + event_summary)        pages, throttled)          on under shipped compose)
```

### 2.3 Live control planes (Kafka → services)

| Topic | Consumed by | Effect |
|---|---|---|
| `model.config` | `event_handler` | dashboard "Management Console" overrides: InternVL prompt/max-tokens, YOLOE class list, X-CLIP prompts. Revision-numbered, newest wins. |
| `operator.decisions` | `event_handler` → `camera` | operator's `ignore` / `claimed` verdict on an unattended-object report |
| `buffer.mode` | `event_handler` | switch internal buffer between `scored` and `single` |
| `models.yoloe` | `npu_handler` | hot-swap the YOLOE `.pt` checkpoint (raw bytes on the topic) |
| `agent.domain` | `ai_agent` | switch domain (street/construction/road) — **currently disabled in code**, FD-leak on unreachable broker; use `AGENT_DOMAIN` env at startup |

### 2.4 Service-to-service relationships (every edge)

**HTTP edges** (all JSON over `http.server`; no auth; container↔host via
`host.docker.internal`):

| From | To | Call | Purpose | Failure behaviour |
|---|---|---|---|---|
| `camera` | `ai_agent:8083` | `POST /clips` (every clip), `POST /frames` (only on a new unattended-object hit) | submit media for analysis | logged; clip still uploaded to dashboard independently |
| `ai_agent` | `event_handler:8082` | `POST /frames`, `POST /clips` (+ `domain_config`) | forward, on a background thread after `202` | `set_status("degraded")`, logged; camera already ack'd |
| `event_handler` | `npu_handler:8084` | `POST /infer/{internvl,yoloe,fusion,videomae,xclip,yamnet,whisper,aggregator}` | all inference | per-call try/except → `degraded`, that engine's result is `None`, pipeline continues |
| `event_handler` | `camera:8085` | `POST /overlay` (YOLOE-annotated clip frames), `POST /unattended/verdict` | push overlays / relay operator verdicts | logged, dropped |
| `camera` | `dashboard/api` | `POST /ingest/clips`, `POST /ingest/snapshots` (multipart, `X-Camera-Key`) | authoritative media storage + Voyage embedding | bounded retry w/ backoff, idempotent by `event_id`; 2 worker threads, queue backpressure |
| `camera` | MediaMTX `:8554` | RTSP publish (ffmpeg libx264) | live feed for the dashboard | auto-reconnect every `RTSP_RESTART_DELAY_SEC` |
| `npu_handler` | *(internal)* | YAMNet hands the mic to Whisper in-process | one live mic stream at a time | — |
| `watchdog.py` | `npu_handler:8084` | `GET /health` every 15s | freeze detection → `systemctl reboot` | pause file suspends it |

Health endpoints (`GET /health`) exist on all four services and are
**not** wired into `depends_on` health gating (compose `depends_on` here is
start-order only).

**Kafka edges** — `event_handler` is the only real Kafka *producer*;
`event_handler`, `ai_agent`, and `npu_handler` are *consumers*. `camera` never
touches Kafka. The broker is external (`dashboard.local:9092`), and every
consumer/producer connects with retry+backoff so an unreachable broker never
crashes a service.

### 2.5 Kafka topic reference

Default names from `event_handler/config.cfg [kafka]` / env. `event_handler`'s
`KafkaProducer` uses `acks="all"`, `retries=5`,
`max_request_size = MAX_KAFKA_MESSAGE_BYTES` (20 MB — the broker's
`message.max.bytes` must match).

| Topic | Producer | Consumer(s) | Key | Payload | Emitted when |
|---|---|---|---|---|---|
| `events.detected` | `event_handler` | dashboard (external) | none | JSON: `event_type`, `frame_b64` (last frame), `internvl`/`videomae`/`xclip`/`yamnet`/`whisper` blocks, `primary_visual`, `model_outputs` (raw, media stripped — nests `internvl`, `primary_visual`, `yolo_dino` (fusion), `videomae`, `xclip`, `yamnet`, `whisper`, `action_fusion`), `confidence`, `event_summary`, `event_id`/`camera_id`/`recorded_at`/`location`/`building_name`/`region` | a clip yields an `event_type` (videomae→xclip→`audio:*`); in `single` (live) mode a **frame** yields one too when InternVL's caption matches a phrase group (`intern_alert.py`: fall / weapon→`fight` / fire→`fire`), `event_source="internvl"` |
| `alerts.severity` | `event_handler` | dashboard (external) | none | JSON: `{ts, kind, level: warning\|alert, source: ppe\|severity\|yamnet\|weapon\|internvl, …}` | PPE violation → warning; VideoMAE top label fight/arson/explosion → alert, fall/roadaccidents → warning (`severity.py` also lists fire/smoke as alert-worthy, but they aren't in VideoMAE's 8-class vocab so they never fire); X-CLIP alert-worthy label → warning; YAMNet P1 sound → alert; visible weapon → warning; **`single`-mode InternVL caption match** (`source:internvl`, `{event_type, matched_phrase, internvl_text}`) → fire/fight alert, fall warning, deduped per `event_type` by `INTERNVL_ALERT_COOLDOWN_SEC`=30s. Alert-level throttled `SEVERE_ALERT_COOLDOWN_SEC`=15s |
| `unattended.detected` | `event_handler` | dashboard (external) | `camera_id` | JSON: `{detection_id, ts, camera_id, location, building_name, region, unattended_keys, count}` | a `/frames` request carried `unattended_keys` |
| `camera.frames` | `event_handler` | dashboard (external) | none | raw JPEG bytes (no envelope) | `PUBLISH_RAW_MEDIA_TO_KAFKA=true` — hard-coded **on** in `docker-compose.yml`; the `.env` `false` is not wired to it |
| `camera.clips` | `event_handler` | dashboard (external) | `camera_id` | raw MP4 bytes | same flag as `camera.frames` — on under the shipped compose file |
| `model.config` | dashboard (external) | `event_handler` (group `event-handler-model-config-<CAMERA_ID>`, `auto_offset_reset=earliest`) | — | JSON: `{type:"model_config", scope:"global"\|<camera_id>, revision, internvl_prompt, internvl_max_tokens, yoloe_items:[…], xclip_actions:[{action,description}]}` | dashboard Management Console change; revision-numbered, older revisions ignored |
| `operator.decisions` | dashboard (external) | `event_handler` (group `event_handler`, `latest`) → relays HTTP to `camera` | — | JSON: `{key:[grid_x,grid_y], verdict:"ignore"\|"claimed"}` | operator reviews an unattended-object report |
| `buffer.mode` | dashboard/operator (external) | `event_handler` (group `event_handler`, `latest`) | — | JSON: `{mode:"scored"\|"single"}` | live buffer-strategy switch |
| `models.yoloe` | dashboard/ops (external) | `npu_handler` (group `npu_handler-yoloe-models`) | filename (or `filename` header) | **raw `.pt`/`.pth` bytes**; optional `activate` header (`false` = stage only) | YOLOE checkpoint hot-swap. ⚠ untrusted-pickle RCE on load |
| `agent.domain` | dashboard/ops (external) | `ai_agent` (group `ai_agent`) | — | UTF-8 string: `street`\|`construction`\|`road` | domain switch — **consumer disabled in `main.py`** (FD leak); use `AGENT_DOMAIN` env |
| `agent.results` | *(named in `.env` as `RESULTS_TOPIC`, nothing produces or consumes it)* | — | — | — | legacy — reserved for the never-deployed `ai_agent` reasoning loop |

**Consumer-group implications**
* `event_handler` uses one shared group `event_handler` for
  `operator.decisions` + `buffer.mode` (broadcast semantics don't matter —
  one consumer per camera machine), but a **per-camera** group for
  `model.config` so config is broadcast to every camera rather than
  load-balanced away from it.
* Multiple camera machines pointed at the same broker each run their own
  `event_handler` → they all publish to the same `events.detected` /
  `alerts.severity` (fine, keyed/unkeyed as above) and each independently
  consumes `model.config` / `operator.decisions` / `buffer.mode`.

### 2.6 Failure isolation summary

| If this is down | What still works | What stops |
|---|---|---|
| Kafka broker | capture, clips, all inference, overlay clips, dashboard HTTP upload, RTSP | `events.detected`/`alerts.severity` (queued to bounded outbox, oldest dropped past `KAFKA_OUTBOX_MAX_RECORDS`=1000), `model.config`/`operator.decisions`/`buffer.mode`/`models.yoloe` control |
| `npu_handler` | capture, clips, dashboard upload, RTSP, `unattended.detected` | every `/infer/*` result is `None` → no `events.detected`, no overlays, no PPE/severity alerts; watchdog reboots the host after 180s if it was healthy then froze |
| `ai_agent` | capture, dashboard upload, RTSP | nothing reaches `event_handler` (camera POSTs fail, logged) |
| `event_handler` | capture, dashboard upload, RTSP | all analysis + all Kafka output |
| dashboard host | capture, local clip storage, inference | Kafka (same host), MediaMTX, media upload, Management Console |
| ZeroTier overlay (see §2.7) | capture, local clip storage/pruning, all local inference, `camera:8081/8085` streams | **everything camera↔dashboard**: Kafka, RTSP to MediaMTX, dashboard HTTP ingest, `model.config`/`operator.decisions`/`buffer.mode`/`models.yoloe` control, `dashboard.local` name resolution |

### 2.7 Host networking — ZeroTier overlay

The camera machine and the dashboard host are **not on the same physical LAN**.
All cross-host traffic rides a **ZeroTier** layer-2 overlay VPN:

* This host joins the ZeroTier network at boot (`zerotier-one` systemd
  service); the managed interface here is **`zt2lrsrjy7`**, address
  **`192.168.194.37/24`**, MTU 2800.
* The dashboard host sits on the same managed subnet —
  **`dashboard.local` currently resolves to `192.168.194.244`** (over the
  bind-mounted host Avahi/mDNS socket; the `10.61.176.70` note in `.env`'s
  header comment is stale). Kafka `:9092`, MediaMTX `:8554`, and the dashboard
  HTTP API `:80` are all reached at that overlay address.
* Every container that talks to the dashboard mounts `/run/avahi-daemon` and
  uses the host's mDNS resolver (see each `Dockerfile`'s `nsswitch.conf`
  edit), so `dashboard.local` resolves *inside* the containers to the same
  ZeroTier address the host sees.
* `npu_handler` runs on the host and is reached by the containers over
  `host.docker.internal` (the Docker bridge, not ZeroTier).

Operational implication: if ZeroTier is down or this node is de-authorized
from the network, the camera keeps capturing, pruning, streaming locally, and
running all on-box inference, but **no events, alerts, media, live feed, or
control messages move between camera and dashboard**. The Kafka outbox and
the dashboard media-upload queue absorb short outages (bounded — see §2.6).
Network membership/health: `sudo zerotier-cli info` and
`sudo zerotier-cli listnetworks` on the host.

---

## 3. Repository layout

```
docker-compose.yml            camera + ai_agent + event_handler (NOT npu_handler)
docker-compose.test.yml       override: drop the /dev/video0 device mapping
up.sh                         wrapper: auto-picks test override if CAMERA_DEVICE is absent
.env / envfile.txt            per-machine config (gitignored .env is authoritative;
                              .env.example was removed — copy .env from a working machine)
mera-env/                     EdgeCortix MERA SDK venv — gitignored, host-specific
mobileclip_blt.ts             MobileCLIP-BLT text encoder for YOLOE (~572MB when populated)
                              — gitignored; currently a dangling self-symlink, must be
                              re-obtained (see §4.1)

services/camera/
  main.py                     capture loop, clip saving, RTSP, dashboard upload, overlay server
  unattended_object_algo.py   background-subtraction static-object detector (Dwivedi et al. 2020)
  siglip_verifier.py          SigLIP zero-shot second-pass filter for the detector's boxes
  config.cfg                  [camera] [detector] [siglip_verifier]

services/ai_agent/
  main.py                     ACTIVE: domain-config proxy (perceive→decide→act→report)
  ml_tree.py                  EXPERIMENTAL, not deployed: LightGBM router + DistilBERT classifier
  main_depreciated.py         old version
  final_classifier/           EXPERIMENTAL zero-shot event classifier + evidence splicer
  router_model/               trained LightGBM router artifacts (joblib, metrics)

services/event_handler/
  main.py                     the orchestrator (~1900 lines) — buffer, npu_worker, Kafka, alerts
  video_helper.py             mp4 → frames, motion-centered window extraction
  audio_helper.py             mp4 → mono f32 PCM @ 16kHz (ffmpeg)
  ppe_tracking.py             per-person PPE compliance across a clip (IoU tracking + streak lock)
  severity.py                 post-inference compliance / severity-level checks
  action_fusion.py            rolling videomae+xclip verdict (calibrated per-class gates)
  test_case.py                standalone smoke test against a live npu_handler
  config.cfg                  [server] [kafka] [npu] [camera] [clip_classifier(.prompts)]

services/npu_handler/
  main.py                     HTTP server + engine registry / dispatch (~2300 lines)
  internvl_engine.py          InternVL3.5-4B adapter (4 MERA sub-models + tokenizer)
  yoloe.py                    Ultralytics YOLOE adapter (plain PyTorch, no NPU)
  xclip_engine.py             X-CLIP zero-shot (CPU/transformers, no NPU)
  videomae_engine.py          VideoMAE 8-class (CPU/ONNX — rank-5 tensor can't compile for NPU)
  fusion_engine.py            DINOv3-YOLO11 split-graph detector (NPU + CPU pieces)
  dino_npu_glue.py c2psa_detect_cpu.py   fusion's CPU-resident graph pieces
  aggregator.py               local LLM event summarizer (NPU or ONNX)
  event_pipeline.py           parse+normalize multi-model text → LLM prompt
  kd/                         shared helpers imported by the engine modules
  yamnet_utils.py live_audio.py whisper_utils.py distilbert_utils.py   audio stack
  watchdog.py                 standalone freeze-detector that reboots the host
  quick_run.py                ad-hoc single-route CLI probe (dev only)
  npu-handler.service / npu-handler-watchdog.service   systemd units
  Dockerfile / .dockerignore  stale — npu_handler runs bare-metal now (see §2.1)
  config.cfg                  [yoloe] [videomae] [xclip] [aggregator] [fusion] [xclip.prompts]
  config/live_config.yaml     YAMNet + Whisper live-audio params
  config/audio_lookup.yaml    AudioSet class → category/priority (P1..P4) map
  models/                     gitignored — all weights live here
  README.md / RECOVERY.md     the authoritative npu_handler docs
```

---

## 4. Running it

### 4.1 Prerequisites that don't come from `git clone`

| Path | What | How to obtain |
|---|---|---|
| ZeroTier membership | overlay VPN to the dashboard host (see §2.7) | install `zerotier-one`, `sudo zerotier-cli join <network-id>`, then authorize this node in the ZeroTier controller; verify `dashboard.local` pings before starting the stack |
| `.env` | secrets + per-machine config | copy from a working machine; `CAMERA_API_KEY` must equal the dashboard's `CAMERA_INGEST_API_KEY` |
| `mera-env/` | MERA SDK venv | EdgeCortix `mera_package_v2.6.0` installer → `uv venv` cp310, then `pip install` the extras listed in `services/npu_handler/README.md` |
| `services/npu_handler/models/` | all model weights | copy from another machine / model artifact store |
| `services/camera/models/` | cached `google/siglip-base-patch16-224` | auto-downloads on first run **only if** you temporarily set `HF_HUB_OFFLINE=0` and make the mount writable |
| `mobileclip_blt.ts` | YOLOE text encoder (~572MB) | currently a dangling self-symlink — let Ultralytics download it on first `yoloe` init, then `mv` the real file to repo root + symlink back |

### 4.2 Normal start

```bash
# 1. Start npu_handler on the host FIRST (it takes minutes to load MERA deployments)
cd services/npu_handler
../../mera-env/bin/python3 main.py           # or: sudo systemctl start npu-handler.service

# 2. Start the compose services
cd ../..
./up.sh -d                                    # auto-selects test mode if /dev/video0 is absent
#   equivalently:  docker compose up --build -d
```

`up.sh` exists because Docker resolves the `devices:` mapping at container
creation regardless of `CAMERA_TEST_MODE`, so `docker compose up` fails
outright on a host with no `/dev/video0` unless `docker-compose.test.yml` is
also passed. The script makes that choice for you.

### 4.3 Test mode (no physical camera)

Set in `.env`:
```
CAMERA_TEST_MODE=true
TEST_VIDEO_HOST_PATH=./services/camera/test.mp4       # a real file that exists (matches the local .env on this machine)
CAMERA_DEVICE=/dev/null                                # so the devices: mapping resolves
```
`camera` then loops the test video as a simulated live feed, and in test mode
it also muxes the video's own audio track into each saved clip (real webcam
capture has no audio), so the YAMNet / Whisper path can be exercised.

Optionally load a virtual v4l2 device instead:
```bash
sudo modprobe v4l2loopback video_nr=0 card_label="TestCam" exclusive_caps=1
```

### 4.4 Unattended / auto-recovering deployment

See **`services/npu_handler/RECOVERY.md`**. In short:

* `npu-handler.service` — runs `npu_handler` as user `genai-pc-1`,
  `Restart=always`, `TimeoutStartSec=600`.
* `npu-handler-watchdog.service` — runs `watchdog.py` as root; polls
  `:8084/health` every 15s and, if it was healthy once and then goes silent
  for `WATCHDOG_FREEZE_THRESHOLD_SEC` (180s), runs `systemctl reboot`.
* Docker's own `restart: unless-stopped` covers `camera` / `ai_agent` /
  `event_handler` across a reboot.
* `touch /run/npu-handler-watchdog.pause` before planned maintenance.

### 4.5 Smoke-testing the model routes

```bash
cd services/event_handler
python test_case.py                       # hits the image/clip routes: internvl, yoloe, xclip, videomae, fusion
python test_case.py --routes yoloe,xclip
```
Results are written to `services/event_handler/test_case/results/*.json`; each
route's response tells you whether it ran a real model or a placeholder. The
audio routes (`yamnet`, `whisper`) and `aggregator` are not exercised by this
script.

---

## 5. Services in detail

### 5.1 `camera`

**Purpose:** the only producer. Capture frames, assemble clips, run a
lightweight local "unattended object" detector, publish the live feed, and push
media to the dashboard.

**Inputs**
* `CAMERA_DEVICE` (`/dev/video0`) or `TEST_VIDEO_PATH` when `CAMERA_TEST_MODE`.
* `POST /overlay` `{frames_b64:[...]}` — annotated clip frames from
  `event_handler`; assembled into `overlay_clips/latest.mp4`.
* `POST /unattended/verdict` `{key:[gx,gy], verdict:"ignore"|"claimed"}` —
  relayed by `event_handler` from the `operator.decisions` topic.

**Outputs**
* `POST {EVENT_HANDLER_CLIPS_URL}` (→ `ai_agent:8083/clips`) — every clip:
  `{clip_b64, camera_id, audio, event_id, recorded_at, location, building_name, region}`.
* `POST {EVENT_HANDLER_URL}` (→ `ai_agent:8083/frames`) — **only** when the
  detector newly confirms a static object: `{image_b64, camera_id, …,
  unattended_keys:[[gx,gy],…]}`.
* Dashboard HTTP (`multipart`, `X-Camera-Key`): `ingest/clips` (MP4) and
  `ingest/snapshots` (the clip's exact middle frame → Voyage embedding on the
  dashboard). Bounded retry, idempotent by `event_id`. Runs on 2 worker threads
  off the capture path.
* RTSP `libx264 ultrafast zerolatency` → `{RTSP_BASE_URL}/{CAMERA_ID}` on
  MediaMTX. Reuses `capture_loop`'s frames (never opens the device twice).
* `GET :8081/health`, `GET :8081/stream` (MJPEG of the annotated feed),
  `GET :8085/stream` (downloads the latest overlay clip).

**Key internals**
* `capture_loop`: fills a `CLIP_DURATION_SEC` buffer at `CAPTURE_INTERVAL_SEC`
  per frame, writes the MP4 at the *actual* measured FPS (not `CLIP_FPS`, which
  would slow-mo the playback), then idles `CAPTURE_DELAY_SEC` (still streaming +
  detecting, just not accumulating a clip).
* `unattended_object_algo.py`: grayscale → hist-eq → blur → background subtract
  → binarize → morphology → Canny → contours → static-across-frame-offsets
  check → area filter. A confirmed box is optionally passed to
  `siglip_verifier.py` (SigLIP zero-shot: object / person / background) before
  it's reported. `claimed` verdict bakes the box into the background;
  `ignore` suppresses that grid key permanently.
* Clip retention: prune folders older than `CLIP_RETENTION_DAYS` (once/day) and
  delete oldest files past `CLIPS_MAX_SIZE_GB`.

### 5.2 `ai_agent`

**Purpose:** "agentic" only in the sense of *perceive → decide → act → report*.
It holds the active **deployment domain** and, on every request, attaches that
domain's config and forwards to `event_handler`. **No natural-language
reasoning.** (`ml_tree.py` / `final_classifier/` are an undeployed experiment
for a real router+classifier; the Dockerfile only ships `main.py`.)

**Inputs**
* `POST /frames`, `POST /clips` from `camera` (camera's body verbatim).
* `AGENT_DOMAIN` env at startup — `street` (default) | `construction` | `road`.
  Live switching via `agent.domain` Kafka is coded but disabled.

**Outputs**
* `POST {EVENT_HANDLER_FRAMES_URL|CLIPS_URL}` — the original payload plus
  `domain_config = {domain, yoloe_classes, internvl_prompt}`.
* Responds **`202 Accepted` immediately** and does the forward on a background
  thread (camera never reads the body; this stops camera's socket timing out
  during the long NPU chain).
* `GET /health`, `GET /activity/stream` (SSE of perceive/decide/act/report).

**Domain table** (`main.py`):
| domain | YOLOE classes | InternVL prompt focus |
|---|---|---|
| `street` | person, backpack, bag, handbag, suitcase, knife, gun, phone | generic one-sentence description |
| `construction` | person, helmet, hard hat, vest, safety vest, knife, gun | PPE violations / falls |
| `road` | person, car, truck, motorcycle, bicycle, bus | collisions / traffic hazards |

Startup guard: refuses to run if `EVENT_HANDLER_*_URL` points back at its own
port (that misconfiguration once caused an unbounded self-forward loop — hence
the deliberately different `CAMERA_EVENT_HANDLER_CLIPS_URL` /
`AI_AGENT_EVENT_HANDLER_CLIPS_URL` host-var names in `docker-compose.yml`).

### 5.3 `event_handler`

**Purpose:** the orchestrator. Everything model-related and every Kafka
publish happens here.

**Inputs**
* `POST /frames` `{image_b64, camera_id, …, unattended_keys?, domain_config?}`.
* `POST /clips` `{clip_b64, camera_id, audio, event_id, recorded_at, …, domain_config?}`.
* Kafka consumers: `model.config`, `operator.decisions`, `buffer.mode`.

**Outputs (Kafka)**
| Topic | When | Payload |
|---|---|---|
| `events.detected` | a clip produced an `event_type` (videomae → xclip → `audio:*` fallback) | full JSON: `event_type`, `frame_b64` (last frame), per-model blocks, `model_outputs` (raw, media stripped), `confidence`, `event_summary`, correlation fields (`event_id`, `camera_id`, `recorded_at`, `location`…) |
| `alerts.severity` | PPE violation → warning; VideoMAE top label fight/arson/explosion (also fire/smoke, unused) → alert, fall/roadaccidents → warning; X-CLIP alert-worthy label → warning; YAMNet P1 sound → alert; visible weapon → warning; `single`-mode InternVL caption match (`source:internvl`) → fire/fight alert, fall warning | `{ts, kind, level, source, …}`, alert-level throttled by `SEVERE_ALERT_COOLDOWN_SEC` (15s); InternVL matches deduped per `event_type` by `INTERNVL_ALERT_COOLDOWN_SEC` (30s) |
| `unattended.detected` | a `/frames` request carried `unattended_keys` | `{detection_id, camera_id, location, unattended_keys, count}` |
| `camera.frames` / `camera.clips` | `PUBLISH_RAW_MEDIA_TO_KAFKA=true` — hard-coded on in `docker-compose.yml` | raw JPEG / MP4 bytes |

**Outputs (HTTP)**
* Annotated `yoloe_clip` overlay frames → `camera:8085/overlay`.
* `operator.decisions` verdicts → `camera:8085/unattended/verdict`.
* `GET /health`, `GET /activity/stream` (traffic events),
  `GET /predictions/stream` (every model's raw result as it returns).

**The `npu_worker` loop** (one buffered item at a time, ~40s/clip):
1. `call_internvl` — scene caption first, using the active prompt
   (`model.config` > `domain_config` > default). In `single` (live) mode the
   caption is run through `intern_alert.classify_internvl_text` (fall /
   weapon→`fight` / fire→`fire`); a match fires `raise_internvl_alert` and
   becomes the frame's `events.detected` `event_type`.
2. `/infer/yoloe` — **only when reviewing recorded footage in the construction
   domain** (buffer mode `scored` + domain `construction`, see
   `yoloe_enabled_for_current_state`); skipped entirely on the live feed and in
   any other domain. When it runs: `raise_ppe_warning` + `raise_weapon_alert`,
   and if a clip, send overlay frames back to camera.
3. `/infer/fusion` (DINOv3-YOLO11) — motion-centered for clips.
4. Clips only: `/infer/videomae`, `/infer/xclip` (both motion-centered),
   `/infer/yamnet` (if `audio`), `/infer/whisper` (if YAMNet flags
   `call_whisper`), then `severity.check_severity`, `action_fusion` rolling
   verdict.
5. `determine_event_type` (videomae label → xclip label → `audio:<cat>`).
6. `build_aggregator_raw_model_output` → `/infer/aggregator` → `event_summary`.
7. Publish `events.detected`.

**The scored buffer** (`add_to_internal_buffer`): max
`BUFFER_QUEUE_MAXSIZE` (8) items. Score = `unattended flag (0/1)` + `novelty
(1 − max dHash similarity to what's already buffered)`. When full, the
lowest-scoring of {occupants ∪ incoming} is dropped — so a redundant new frame
can drop itself. `single` mode = capacity 1, always overwrite.

**PPE logic:** only runs when YOLOE runs — `yoloe_enabled_for_current_state()`
gates the whole YOLOE call on buffer mode `scored` **and** the active domain
equalling `YOLOE_DOMAIN` (default `construction`). So PPE (and weapon alerts,
the overlay clip, YOLOE event evidence) is live-feed-off, recorded-review-on,
construction-only. Still needs `helmet` + `vest` in the *active* YOLOE class
list, which the `construction` domain config supplies (npu_handler's
`config.cfg` list is just the fallback when a request carries no classes). Two
dedupe layers: `ppe_tracking.track_frames` (IoU tracking + sticky "compliant"
streak lock within a clip) and `_dedupe_ppe_violations` (grid-cell cooldown
`PPE_COOLDOWN_SEC` = 300s across clips).

### 5.4 `npu_handler`

**Purpose:** all inference. One process, one port (8084). HTTP is served by
`ThreadingHTTPServer`, so `/health` and `/infer/*` calls aren't serialized at
the socket layer — but inference is still effectively serial (Python GIL + a
single Sakura2 card), and `/health` can lag behind a busy engine, which is why
the watchdog's per-request timeout is a generous 30s. Each engine loads
independently at import; a failed load becomes a `FailedEngine` returning
`{"mode":"placeholder"}` rather than taking the process down.

Every response: `{"status":"success", "mode": <...>, "outputs": {...},
"overlay_b64"?: ..., "latency_ms": float}`. Errors → HTTP 400
`{"status":"error","message":...}`.

| Route | Method | Model / runtime | Input | Output `outputs` | Notes |
|---|---|---|---|---|---|
| `/infer/yoloe` | POST | Ultralytics YOLOE (PyTorch, CPU/GPU) | `image_b64` or `frames_b64`; optional `classes`, `model_path` | `{detections:[{bbox,class_id,class_name,confidence}]}` (+ per-frame `frames` for clips, `mode:"yoloe_clip"`) | open-vocab; `overlay_b64` drawn. Config-only request (no image) hot-swaps classes/checkpoint. |
| `/infer/internvl` | POST | InternVL3.5-4B (finetuned LM), 4 sub-models on **MERA/Sakura2** | `image_b64`, `text?`, `model_flags?` (`max_tokens` 50–500) | `{text, prompt, max_tokens, generated_tokens}` | placeholder unless all 4 sub-models + tokenizer are present |
| `/infer/videomae` | POST | VideoMAE 8-class, **CPU/ONNX** | `frames_b64` (≥ 8) | `{predictions:[{label,score}]}` | classes: arson, explosion, fall, fight, normal, roadaccidents, run, shoot. Below `VIDEOMAE_ALERT_THRESHOLD` (0.3) → reported `normal`. Rank-5 Conv3d tensor → cannot compile for Sakura2. |
| `/infer/xclip` | POST | `microsoft/xclip-base-patch32`, **CPU** | `frames_b64`; optional `prompts` (`action→description`) | `{label, scores:{...}}` | zero-shot; edit `[xclip.prompts]` to change classes, no retraining |
| `/infer/fusion` | POST | DINOv3-YOLO11 split graph (DINOv3 + injector + YOLO stem + neck on NPU, C2PSA + Detect on CPU) | `image_b64` / `frames_b64`; optional `conf`, `iou` | `{detections:[…]}` | needs the physical Sakura2 card → **placeholder on any card-less box**. The `mera==2.6.0+pkg.4876`+ RoPE requirement is met by the vendored build (`config.cfg [fusion]`). Containerizing hung loading `yolo_stem` (see `docker-compose.yml` history), hence bare-metal. |
| `/infer/yamnet` | POST | YAMNet (TF-Hub), CPU | `audio_b64` (mono f32 PCM @ 16kHz) | `{speech_detected, call_whisper, high_priority_detected, detections:[{class_name,score,category,priority}]}` | one-shot over a whole clip; `category`/`priority` from `audio_lookup.yaml` |
| `/infer/whisper` | POST | Whisper base.en on **MERA/Sakura2** | `audio_b64` | `{transcript, audio_level, inference_ms}` (+ `classification` if DistilBERT present) | only called after YAMNet says `call_whisper`; silence → `skipped_silence` |
| `/infer/aggregator` | POST | local causal LM (Qwen3-1.7B-class) on **MERA/Sakura2** or ONNX | `{raw_model_output: <dict|text>, model_flags?, event_instruction?}` | `{summary, status, …}` | turns all model evidence into a 2–3 sentence observer summary |
| `/audio/yamnet` | GET | — | — | latest result of the background live-mic YAMNet loop | continuous; polled |
| `/audio/whisper` | GET | — | — | latest live transcription segment (+ DistilBERT `classification`) | Whisper's own mic + energy VAD; started on demand when YAMNet hears speech (only one mic stream open at a time) |
| `/models/yoloe` | POST | — | `{filename, checkpoint_b64, activate?}` | `{saved_to, bytes, …}` | ⚠ loads an untrusted pickle — arbitrary code execution on load. Private network only. |
| `/health` | GET | — | — | `{status, last_update, detail:{models_loaded:{route:bool}}}` | |

`DINO` (`/infer/dino`, patch-similarity: point mode / query-image mode) also
exists and is fully implemented, but nothing in the live pipeline calls it —
`event_handler` uses `/infer/yoloe` + `/infer/fusion` for detection.

---

## 6. Configuration reference

Resolution order for every setting: **environment variable → service
`config.cfg` → in-code default**. `.env` values win over
`docker-compose.yml` defaults.

### 6.1 `camera` (compose env + `[camera]`/`[detector]`/`[siglip_verifier]`)

| Var | Default | Meaning |
|---|---|---|
| `CAMERA_ID` | `Camera02` | identity; RTSP path + `event_id` prefix |
| `CAMERA_DEVICE` | `/dev/video0` | capture device (still resolved by Docker in test mode) |
| `CAMERA_TEST_MODE` / `TEST_VIDEO_HOST_PATH` | `false` / `True Test.mp4` | loop a file instead of the device; muxes its audio into clips |
| `CAPTURE_INTERVAL_SEC` | `0.05` (`.env`) | seconds between captured frames (~20 fps) |
| `CLIP_DURATION_SEC` / `CLIP_FPS` | `5` / `10` | rolling clip length; `CLIP_FPS` is only a fallback rate |
| `CAPTURE_DELAY_SEC` | `10` (`.env`) | idle gap between clips (still streaming/detecting) |
| `CLIP_RETENTION_DAYS` / `CLIPS_MAX_SIZE_GB` | `7` / `10` | disk pruning |
| `EVENT_HANDLER_URL` / `EVENT_HANDLER_CLIPS_URL` | `http://ai_agent:8083/frames` / `/clips` | where camera posts |
| `NPU_HANDLER_URL` / `NPU_VIDEOMAE_URL` | `host.docker.internal:8084/infer/{yoloe,videomae}` | only used by the deprecated direct-to-NPU debug helpers |
| `UPLOAD_TO_DASHBOARD` / `DASHBOARD_API_BASE_URL` / `CAMERA_API_KEY` | `true` / `http://dashboard.local/api` / — | dashboard HTTP ingest; key must match `CAMERA_INGEST_API_KEY` there |
| `RTSP_STREAM_ENABLED` / `RTSP_BASE_URL` / `RTSP_{WIDTH,HEIGHT,FPS,BITRATE}` | `true` / `rtsp://dashboard.local:8554` / `1280×720@15 2000k` | MediaMTX publish |
| `FRAME_SUBMIT_TIMEOUT_SEC` / `CLIP_SUBMIT_TIMEOUT_SEC` | `35` | must stay above `ai_agent`'s `EVENT_HANDLER_TIMEOUT` (30) |
| `[detector]` | see `config.cfg` | background-subtraction params (`offsets`, `min/max_object_area`, `confirm_frames`, `warmup_frames`…) |
| `[siglip_verifier] enabled` | `true` | SigLIP second-pass; `accept_threshold=0.02` |

### 6.2 `ai_agent`

| Var | Default | Meaning |
|---|---|---|
| `AGENT_DOMAIN` | `street` | startup domain |
| `EVENT_HANDLER_FRAMES_URL` / `EVENT_HANDLER_CLIPS_URL` | `http://event_handler:8082/{frames,clips}` | forward targets (fed from distinct host vars — see §5.2) |
| `EVENT_HANDLER_TIMEOUT` | `30` | forward timeout |

### 6.3 `event_handler` (`[kafka]` / `[npu]` / `[clip_classifier]`)

| Var | Default | Meaning |
|---|---|---|
| `KAFKA_BOOTSTRAP_SERVERS` | `dashboard.local:9092` | external broker |
| `CAMERA_TOPIC`/`CLIPS_TOPIC`/`EVENTS_TOPIC`/`ALERTS_TOPIC` | `camera.frames`/`camera.clips`/`events.detected`/`alerts.severity` | |
| `OPERATOR_DECISIONS_TOPIC`/`BUFFER_MODE_TOPIC`/`MODEL_CONFIG_TOPIC`/`UNATTENDED_TOPIC` | `operator.decisions`/`buffer.mode`/`model.config`/`unattended.detected` | |
| `NPU_*_URL` | `host.docker.internal:8084/infer/*` | one per engine + `aggregator` |
| `NPU_REQUEST_TIMEOUT` | `30` | per NPU call |
| `PUBLISH_RAW_MEDIA_TO_KAFKA` | `true` — hard-coded in `docker-compose.yml`; `.env`'s `false` is **not** wired to it | also put raw MP4/JPEG bytes on Kafka (`camera.frames`/`camera.clips`), on top of the HTTP upload |
| `BUFFER_QUEUE_MAXSIZE` / `BUFFER_HASH_FRAMES` | `8` / `8` | scored buffer |
| `SEVERE_ALERT_COOLDOWN_SEC` | `15` | alert-level throttle |
| `PPE_COOLDOWN_SEC` / `PPE_GRID_SIZE_PX` | `300` / `150` | cross-clip PPE dedupe |
| `MAX_KAFKA_MESSAGE_BYTES` | `20MB` | must match broker `message.max.bytes` |

### 6.4 `npu_handler` — see `services/npu_handler/README.md` for the full table

Highlights: `SERVICE_PORT` (8084), `*_MODEL_PATH` per engine, `*_TARGET`/`*_DEVICE`
(`ip`/`sakura2`), `NPU_HANDLER_THREADS` (4 — caps torch/TF/ORT thread
oversubscription), `YOLOE_CLASSES`, `VIDEOMAE_ALERT_THRESHOLD`,
`DISTILBERT_ALERT_THRESHOLD` (0.80), `WHISPER_FLAGS`. Audio timing is in
`config/live_config.yaml`.

---

## 7. Observability & operations

* **Health:** every service has `GET /health` → `{status, last_update, detail}`.
  `status` is `starting`/`running`/`degraded`/`stopped`. `npu_handler`'s
  `detail.models_loaded` is the per-route real-vs-placeholder map — check it,
  because "the stack is up" ≠ "every model loaded".
* **`event_handler:8082/activity/stream`** (SSE) — every in/out event: frame/clip
  received, sent to npu, npu result mode+latency, buffer drops, overlay sends,
  event type, alerts.
* **`event_handler:8082/predictions/stream`** (SSE) — each model's full raw
  output as it returns.
* **`camera:8081/stream`** — MJPEG of the annotated live feed.
  **`camera:8085/stream`** — download the latest YOLOE-overlaid clip.
* **Logs:** all services log to stdout with a `[service]` prefix
  (`docker compose logs -f`; `journalctl -u npu-handler.service -f`).
* **Watchdog:** `journalctl -u npu-handler-watchdog.service -f`; pause with
  `sudo touch /run/npu-handler-watchdog.pause`.

---

## 8. Limitations & known issues

**Architectural**
* **Single camera, single NPU.** No horizontal scaling; `npu_handler` needs the
  physical Sakura2 card + host `mera-env`.
* **No auth between services.** Only safe on an isolated network.
  `/models/yoloe` and the `models.yoloe` topic both deserialize untrusted
  pickles (RCE on load).
* **`npu_handler` inference is effectively serial.** The HTTP layer is
  `ThreadingHTTPServer`, but the Python GIL plus a single Sakura2 card mean
  concurrent `/infer/*` calls don't really run in parallel, and `/health` can
  lag behind a busy engine. `event_handler`'s `npu_worker` is strictly serial
  by design (~40s per clip). `camera` emits a clip every
  `CLIP_DURATION_SEC` + `CAPTURE_DELAY_SEC` (~15s with the shipped defaults),
  so `npu_worker` mostly keeps up; if `CAPTURE_DELAY_SEC` is lowered or
  detection load spikes, arrivals outrun it and only the best
  `BUFFER_QUEUE_MAXSIZE` (8) of each backlog get processed (the scored buffer
  is the mitigation).
* **`ai_agent` acks `202` before inference runs** — camera never learns if the
  downstream chain failed; only the logs / activity stream show it.

**Model coverage**
* **`/infer/fusion` (DINOv3-YOLO11) needs the physical Sakura2 card** — it runs
  placeholder on any card-less box, and even with the card its four MERA pieces
  load slowly (minutes). The `mera==2.6.0+pkg.4876`+ RoPE requirement is met by
  the vendored build (`npu_handler/config.cfg [fusion]`); containerized PCIe
  passthrough hung loading `yolo_stem`, so `npu_handler` runs bare-metal. When
  placeholder it contributes nothing to the event. *(See memory note: fusion
  under-detects PPE and `/infer/fusion` has been observed to stall.)*
* **`/infer/internvl`, `/infer/whisper`, `/infer/aggregator`, `/audio/yamnet`**
  all stay in placeholder mode without their model dirs *and* the Sakura2 card.
  In practice only `videomae` / `yoloe` / `xclip` (all CPU) work end-to-end on
  a machine without the card.
* **VideoMAE runs on CPU only** — rank-5 Conv3d patch embedding can't compile
  for Sakura2; no `Conv3d→Conv2d` rewrite has been applied.
* **`shoot` and `run` are weak** in both videomae and xclip (~4–24% recall on
  the holdout); `action_fusion` gates them but doesn't trust them.
* **PPE detection depends on `helmet`/`vest` being in the YOLOE prompt list**,
  and YOLOE has been seen to mistake hair for a helmet (mitigated by
  `HELMET_MIN_CONF = 0.35`); the compliance streak lock is intentionally
  sticky ("was compliant for a while", not "is compliant now").
* **Zero-shot scores (X-CLIP, DistilBERT-MNLI, aggregator) are not calibrated
  probabilities** — thresholds were tuned against small local holdouts and
  should be re-validated on real footage.

**Operational**
* **Camera↔dashboard runs entirely over a ZeroTier overlay VPN** (§2.7). The
  two hosts share no physical LAN; if ZeroTier is down or this node is
  de-authorized, `dashboard.local` stops resolving and every cross-host path
  (Kafka, RTSP, media upload, control topics) is dead while local capture and
  inference carry on. The `.env` header comment still names a stale
  `10.61.176.70` address; the live overlay address is `192.168.194.0/24`.
* **Kafka is external and assumed on `dashboard.local:9092`.** If unreachable,
  event publishing / model hot-swap / operator decisions degrade to
  logged-and-queued (bounded outbox, oldest dropped past
  `KAFKA_OUTBOX_MAX_RECORDS`), and clips over ~1MB need the broker's
  `message.max.bytes` raised to match `MAX_KAFKA_MESSAGE_BYTES`.
* **Live domain switching (`agent.domain`) is disabled** — the consumer leaked
  FDs against an unreachable broker. Domain is fixed at startup.
* **Docker silently recreates a missing bind-mount as an empty root-owned
  directory** — if `mobileclip_blt.ts` or `services/camera/models` get deleted,
  the app then fails reading a "directory" where it wants a file. Fix: `rm -rf`
  the stray dir, disable the mount, let it re-download, restore.
* **`v4l2loopback` does not persist across reboots** — re-run `modprobe`.
* **The `ai_agent` router/classifier (`ml_tree.py`, `final_classifier/`) is not
  deployed** — only `main.py` (the domain proxy) ships in the image.

**Test / CI**
* No unit or integration test suite. `services/event_handler/test_case.py` is a
  manual smoke test against a live `npu_handler`. `docker-compose.test.yml` only
  toggles camera test mode.

---

## 9. Troubleshooting quick reference

| Symptom | Likely cause / fix |
|---|---|
| `../../mera-env/bin/python3: No such file or directory` | `mera-env/` not populated on this host — see `npu_handler/README.md` |
| `dashboard.local` won't resolve / Kafka + RTSP + upload all failing at once | ZeroTier overlay down or node de-authorized — `sudo zerotier-cli listnetworks`, check the `zt*` interface has a `192.168.194.x` address (§2.7) |
| `RuntimeError('Have not enough available Sakura Card')` | NPU engine loading without the physical card — expected on a card-less box; that route stays placeholder |
| Overlay clips stop appearing at `camera:8085/stream` | `NPU_HANDLER_URL` must be `/infer/yoloe` (the pipeline only reacts to `mode=="yoloe_clip"`); check both `.env` and `docker-compose.yml` |
| `docker compose up` fails on `/dev/video0` | use `./up.sh` (or pass `-f docker-compose.test.yml`) |
| Watchdog rebooted the box during maintenance | you didn't `touch /run/npu-handler-watchdog.pause` first |
| `events.detected` never published | only clips with a `videomae`/`xclip`/`audio` verdict produce an event; a quiet scene legitimately produces none |
| `ai_agent` `BrokenPipeError` in logs | camera timed out before the (slow) NPU chain finished — harmless if `FRAME/CLIP_SUBMIT_TIMEOUT_SEC` > `EVENT_HANDLER_TIMEOUT` |
| InternVL/Whisper/aggregator always `placeholder` | model dir missing and/or no Sakura2 card |

---

## 10. Glossary

* **MERA** — EdgeCortix's Sakura2 NPU compiler + runtime SDK. A "deployment" is
  a compiled model directory; `target=ip`, `device=sakura2`.
* **Sakura2** — the on-device NPU (PCIe card).
* **Domain** — `ai_agent`'s notion of deployment context (street / construction
  / road); selects YOLOE classes + InternVL prompt.
* **Placeholder mode** — an engine whose model didn't load returns
  `{"mode":"placeholder"}` with basic image stats instead of crashing.
* **Scored buffer** — `event_handler`'s bounded, novelty-ranked queue in front
  of the serial `npu_worker`.
* **Unattended object** — a contour that stays static and correctly-sized for
  N frame-offsets in `camera`'s background-subtraction detector.
* **Motion-centered window** — the highest-motion sub-span of a clip, sent to
  videomae/xclip/fusion instead of every frame.
* **P1–P4** — YAMNet audio-category priorities from `audio_lookup.yaml`
  (P1 = gunshot / scream / alarm / explosion).
