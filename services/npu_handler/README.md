# npu_handler

HTTP service that runs vision/vision-language models (DINO, InternVL, YOLOE,
X-CLIP) on Sakura2 NPU hardware via MERA, VideoMAE on CPU via ONNX Runtime
(see below for why), falling back to plain ONNX Runtime, CPU (X-CLIP/YOLOE),
or a placeholder response when a model isn't mounted. One process serves
health checks and all inference routes on a single port (`SERVICE_PORT`,
default `8084`).

## Setting up `mera-env` (required on every machine that runs this)

The MERA SDK (`mera`, `mera2-runtime`, `mera-tvm-runtime`, `mera-models`) is
EdgeCortix's proprietary wheel bundle, not on PyPI, and not committed to
this repo (see `.gitignore`). `npu_handler` runs directly against this
venv's own interpreter (`mera-env/bin/python3 main.py`) rather than a
system Python, so `mera-env/` is host-specific and does **not** travel with
`git pull` -- every machine that runs `npu_handler` needs its own populated
copy at the repo root.

**Symptom if this isn't set up**: `../../mera-env/bin/python3: No such
file or directory` when starting `npu_handler`.

To populate `mera-env` on a new machine:

1. Get EdgeCortix's `mera_package_v2.6.0_linux_x86_64_*` download and run
   its own installer (`install_mera/`) to produce a `mera-env` venv (cp310,
   via `uv venv --seed --python 3.10`) with `mera`, `mera2-runtime`,
   `mera-tvm-runtime`, `mera-models`, `torch`, `transformers`, `onnxruntime`,
   `opencv`, etc. already installed.
2. Place it at the repo root (`mera-env/`, alongside `docker-compose.yml`).
   If copied from a machine where it was built at a different path, its
   console scripts still have shebangs baked to that *original* path (e.g.
   `mera-env/bin/pip`'s shebang points at wherever `uv venv` first created
   it) -- use `mera-env/bin/python3 -m pip install ...`, never the `pip`
   script directly, or installs silently land in the wrong (original)
   venv instead of the copy.
3. Install the packages this repo's code needs beyond the base SDK (not
   part of EdgeCortix's bundle):
   ```bash
   mera-env/bin/python3 -m pip install --no-cache-dir \
     kafka-python-ng==2.2.3 "sounddevice>=0.4.6" tensorflow==2.21.0 ultralytics
   mera-env/bin/python3 -m pip install --no-cache-dir \
     "git+https://github.com/ultralytics/CLIP.git"
   ```
   (versions should match `requirements.txt` in this directory.)

## Getting `mobileclip_blt.ts`

`yoloe.py`'s `set_classes()` call triggers Ultralytics to lazily download
MobileCLIP-BLT's text encoder (~572MB TorchScript file) into its current
working directory the first time the yoloe engine initializes. This
directory has `mobileclip_blt.ts` as a symlink to the repo-root copy
(`../../mobileclip_blt.ts`) so it's never re-fetched on every restart (and
never corrupted by a restart interrupting the download mid-transfer).

If that file is missing on a new machine, there's no separate
download/conversion step to run manually -- just let Ultralytics do its
normal first-run download with network access (watch the logs for
`Downloading ... mobileclip_blt.ts`), then move the result to the repo root
and symlink it back:

```bash
mv mobileclip_blt.ts ../../mobileclip_blt.ts
ln -s ../../mobileclip_blt.ts mobileclip_blt.ts
```

## Running it

`npu_handler` runs as a plain local process on the host, not a container --
this gives the MERA toolchain direct, un-virtualized access to `mera-env`
and the Sakura2 hardware (see the PCIe-passthrough note in
`docker-compose.yml`'s history for why device passthrough into a container
was tried and reverted). From this directory, using `mera-env`'s own
interpreter:

```bash
../../mera-env/bin/python3 main.py
```

All model/config paths default to locations relative to this directory
(`./models`, `./models_uploaded`, `./config`) regardless of the caller's
cwd, so no extra env vars are needed beyond what `.env`/`config.cfg`
already set. Override any of them (e.g. `SERVICE_PORT`, `YOLOE_MODEL_PATH`)
the same way as before, via environment variables -- see the table below.

`camera`, `event_handler`, and `ai_agent` still run in docker-compose and
reach this process over `host.docker.internal:8084` (see their
`NPU_HANDLER_URL`/`NPU_HANDLER_BASE_URL` defaults in `docker-compose.yml`),
so start this process before or alongside `docker compose up`.

### Running it unattended (survives reboot, no login required)

For a box that has to recover on its own, run npu_handler as a systemd
service instead of a manual background process, paired with a watchdog
that reboots the host if it ever freezes. See
**[RECOVERY.md](RECOVERY.md)** for the full setup, the reboot decision
logic, testing steps, and maintenance/uninstall instructions.

## Configuration

Set via environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `SERVICE_PORT` | `8084` | Port the HTTP server listens on |
| `DINO_MODEL_PATH` | `./models/deploy_dino3-vitb` | DINO model (dir = MERA deployment, file = ONNX) |
| `DINO_TARGET` / `DINO_DEVICE` | `ip` / `sakura2` | MERA target/device for DINO |
| `VISION_MODEL_PATH`, `EMBED_MODEL_PATH`, `MLP_MODEL_PATH`, `LANGUAGE_MODEL_PATH` | `./models/internvl/...` | InternVL's four sub-models |
| `INTERNVL_TARGET` / `INTERNVL_DEVICE` | `ip` / `sakura2` | MERA target/device for InternVL |
| `VIDEOMAE_MODEL_PATH` | from `config.cfg` | ONNX model file, runs on CPU |
| `VIDEOMAE_CLASSES_PATH` | from `config.cfg` | Class labels (`.json` id→label or newline-separated) |
| `VIDEOMAE_ALERT_THRESHOLD` | from `config.cfg` (`0.3`) | Below this confidence, the top predicted action is reported as `"normal"` instead |
| `YOLOE_MODEL_PATH` | from `config.cfg` | YOLOE checkpoint (`.pt`) |
| `YOLOE_CONF` | from `config.cfg` | Minimum detection confidence |
| `YOLOE_CLASSES` | from `config.cfg` | Comma-separated open-vocabulary class prompts |
| `XCLIP_MODEL_ID` | from `config.cfg` | HuggingFace model id (downloaded on first run) |
| `XCLIP_DEVICE` | from `config.cfg` | `cpu` or a CUDA device string |
| `WHISPER_MODEL_PATH` | `./models/deploy_whisper_base_en` | Whisper model (MERA deployment dir) |
| `WHISPER_TARGET` / `WHISPER_DEVICE` | `ip` / `sakura2` | MERA target/device for Whisper |
| `WHISPER_DEVICE_IDS` | unset | Comma-separated device ids, e.g. `0,1` |
| `WHISPER_FLAGS` | `multi=False` | `flags_to_dict`-style string; `multi=True` sets `generate_kwargs={"language": ..., "task": "transcribe"}` |
| `WHISPER_CONFIG_PATH` | `./config/live_config.yaml` | Reads the same `audio`/`live_inference` sections as YAMNet plus a `whisper` section (`pre_roll_s`, `post_roll_s`, `max_segment_s`, `min_segment_s`, `minimum_audio_level`) |
| `WHISPER_WARMUP` | `true` | Run one dummy inference at startup |
| `WHISPER_WARMUP_DURATION_S` | `1.0` | Length (seconds) of the warm-up silence clip |
| `DISTILBERT_MODEL_PATH` | `./models/distilbert-finetuned` | Fine-tuned DistilBERT text-classifier directory |
| `DISTILBERT_MAX_LENGTH` | `128` | Tokenizer truncation length |
| `DISTILBERT_ALERT_THRESHOLD` | `0.80` | Minimum confidence (on a non-`normal` label) for `should_alert` |
| `DISTILBERT_DEVICE` | auto (`cuda` if available, else `cpu`) | Torch device string |

YOLOE, VideoMAE, and X-CLIP's settings all live in `config.cfg` (`[yoloe]`,
`[videomae]`, `[xclip]` / `[xclip.prompts]` sections) so they can be edited
without touching `docker-compose.yml`; any of the env vars above, if set,
takes precedence over the file. An empty YOLOE `classes` value (env or
config) falls back to `yoloe.py`'s `DEFAULT_CLASSES`; an empty
`[xclip.prompts]` section falls back to `xclip_engine.py`'s
`DEFAULT_PROMPTS`.

If a model path doesn't exist, that engine runs in **placeholder mode**
(returns `{"mode": "placeholder", ...}` with basic image stats) instead of
failing to start. X-CLIP has no local model file to check for placeholder
mode — it downloads from the HuggingFace Hub, so it falls back to placeholder
only if that download/load fails (e.g. no network on first run).

### Why VideoMAE runs on CPU, not the NPU

VideoMAE's tubelet patch embedding is a `Conv3d` over `(frames, channels, H,
W)` — a rank-5 input tensor. MERA's Sakura II compiler only handles 4D
tensors; feeding it this model crashes the compiler frontend outright
(`Could not find layout value H in layout abcde`), not a subtler accuracy
bug. A `Conv3d`→`Conv2d` patch-embedding rewrite (splitting the tubelet into
per-frame-pair `Conv2d`s, which removes the rank-5 tensor) is the documented
fix for deploying VideoMAE-style models to this hardware, but isn't applied
here — `VIDEOMAE_MODEL_PATH` ("videomaeV2") is exported as-is and just runs
on CPU via ONNX Runtime, where the rank-5 input is a non-issue. The bundled
model is fine-tuned on 5 classes: `fall`, `fight`, `run`, `shoot`, `throw` —
a superset of `event_handler`'s existing `[clip_classifier.prompts]`
(`shoot`/`fall`/`run`/`fight`), and the same vocabulary the `/infer/xclip`
route's default prompts use.

## API

### `POST /infer/dino`

Patch-similarity inference. Two modes, both on the same route:

**Point mode** (default) — compare every patch in the frame against the
patch under a given pixel:
```json
{"image_b64": "<base64 jpg/png>", "point": [x, y], "model_flags": "input_width=518,input_height=518"}
```
`point` and `model_flags` are optional (`point` defaults to the image
center).

Response:
```json
{"status": "success", "mode": "dino", "outputs": [...], "overlay_b64": "<base64 jpg>", "latency_ms": 42.1}
```

**Query-image mode** — supply a separate reference image (`query_image_b64`)
of the object to find; its mean-pooled patch embedding is compared against
every patch in the target frame, so it finds the object anywhere in the
frame instead of at one fixed point:
```json
{"image_b64": "<base64 jpg/png>", "query_image_b64": "<base64 jpg/png>", "model_flags": "threshold=0.75"}
```
`model_flags.threshold` (default `0.75`) sets the cosine-similarity cutoff
used to draw the bounding box.

Response:
```json
{
  "status": "success",
  "mode": "dino_query",
  "outputs": {"bbox": [x, y, w, h], "max_similarity": 0.91, "threshold": 0.75},
  "overlay_b64": "<base64 jpg>",
  "latency_ms": 55.3
}
```
`bbox` is `null` if nothing in the frame clears the threshold.

For multi-frame clips (either mode), send `frames_b64` (a list of base64
images) instead of `image_b64` — DINO runs per-frame and returns one result
per frame under `"mode": "dino_clip"`.

### `POST /infer/internvl`

Vision-language Q&A over a single image.

Request body:
```json
{"image_b64": "<base64 jpg/png>", "text": "Describe the image.", "model_flags": "max_tokens=200"}
```
`text` and `model_flags` are optional (`text` defaults to `"Describe the image."`).

Response:
```json
{"status": "success", "mode": "internvl", "outputs": {"text": "...", "prompt": "..."}, "latency_ms": 812.4}
```

### `POST /infer/videomae`

Clip-based action recognition (fall/fight/run/shoot/throw by default, runs
on CPU — see [why VideoMAE runs on CPU, not the NPU](#why-videomae-runs-on-cpu-not-the-npu)).
**Requires** `frames_b64` (a list of at least `NUM_FRAMES` = 8 base64
frames); sending `image_b64` instead raises an error, since VideoMAE can't
classify a single frame.

Request body:
```json
{"frames_b64": ["<base64 jpg>", "<base64 jpg>", ...]}
```

Response:
```json
{
  "status": "success",
  "mode": "videomae",
  "outputs": {"predictions": [{"label": "...", "score": 0.87}, ...]},
  "latency_ms": 93.4
}
```

If fewer than 8 frames are sent, the response is
`{"mode": "insufficient_frames", "outputs": {"frames_received": N, "frames_needed": 8}}`
instead.

### `POST /infer/yoloe`

Open-vocabulary object detection/segmentation (see `config.cfg`'s `[yoloe]`
section for the class list and confidence threshold).

Request body:
```json
{"image_b64": "<base64 jpg/png>"}
```

Response:
```json
{
  "status": "success",
  "mode": "yoloe",
  "outputs": {"detections": [{"bbox": [x, y, w, h], "class_id": 2, "class_name": "backpack", "confidence": 0.81}, ...]},
  "overlay_b64": "<base64 jpg>",
  "latency_ms": 48.2
}
```

Also accepts `frames_b64` for a clip — runs per-frame and returns one result
per frame under `"mode": "yoloe_clip"`.

### `POST /infer/xclip`

Zero-shot clip classification via X-CLIP (`microsoft/xclip-base-patch32` by
default) — scores a clip against the text prompts in `config.cfg`'s
`[xclip.prompts]` section. No fine-tuning or NPU deployment needed; add or
change classes by editing the prompts. **Requires** `frames_b64`.

Request body:
```json
{"frames_b64": ["<base64 jpg>", "<base64 jpg>", ...]}
```

Response:
```json
{
  "status": "success",
  "mode": "xclip",
  "outputs": {"label": "fall", "scores": {"fall": 0.62, "fight": 0.11, "run": 0.09, "shoot": 0.10, "throw": 0.08}},
  "latency_ms": 210.5
}
```

### `GET /audio/whisper`

Polls the background live-transcription loop's most recent result (mirrors
`GET /audio/yamnet`'s polling shape). Whisper owns its own microphone
capture, independent of YAMNet's, gated by a simple RMS-energy VAD
(`whisper.minimum_audio_level` in `live_config.yaml`, default `0.01`)
instead of YAMNet's classifier: a segment starts once a hop's audio level
clears that threshold (prefixed with `whisper.pre_roll_s` of buffered
audio), and finalizes after `whisper.post_roll_s` of silence or at
`whisper.max_segment_s`, whichever comes first.

Response while idle:
```json
{"status": "waiting_for_speech", "mode": "live_whisper", "transcript": ""}
```

Response after a segment is transcribed:
```json
{
  "status": "running",
  "mode": "live_whisper",
  "segment_number": 3,
  "duration_s": 2.4,
  "audio_level": 0.043,
  "transcript": "someone is on the loading dock",
  "inference_ms": 610.2,
  "classification": {
    "text": "someone is on the loading dock",
    "label": "intrusion",
    "confidence": 0.91,
    "scores": {"intrusion": 0.91, "normal": 0.06, "...": "..."},
    "device": "cpu",
    "alert_threshold": 0.8,
    "should_alert": true
  },
  "timestamp": 1732000000.0
}
```
`classification` is only present when `DISTILBERT_MODEL_PATH` resolved to a
real model directory at startup and the transcript was non-empty; otherwise
the transcript-only fields above are returned without it. `should_alert` is
`true` when the predicted label isn't `"normal"` and its confidence clears
`DISTILBERT_ALERT_THRESHOLD`. If the audio level never clears
`minimum_audio_level`, the segment is returned as
`{"status": "skipped_silence", "transcript": ""}` instead of being
transcribed.

### Error responses

Any exception during decoding or inference returns HTTP 400:
```json
{"status": "error", "message": "..."}
```

## Example

```bash
IMG_B64=$(base64 -w0 photo.jpg)
curl -X POST http://localhost:8084/infer/dino \
  -H "Content-Type: application/json" \
  -d "{\"image_b64\": \"$IMG_B64\"}"
```

## Watchdog (auto-reboot on freeze)

A separate process (`watchdog.py`) polls npu_handler's health and reboots
the host if it freezes while in use. See **[RECOVERY.md](RECOVERY.md)** for
how it works, installation, testing, and configuration.
