# npu_handler

HTTP service that runs vision/vision-language models (DINO, InternVL, VideoMAE)
on Sakura2 NPU hardware via MERA, falling back to plain ONNX Runtime or a
placeholder response when a model isn't mounted. One process serves health
checks and all inference routes on a single port (`SERVICE_PORT`, default
`8084`).

## Running it

Via docker-compose (from the repo root):

```bash
docker compose up npu_handler
```

This builds the image, bind-mounts `./services/npu_handler/models` into
`/app/models`, and bind-mounts the host's `mera-env` venv + uv Python
interpreter so the container can use MERA without baking it into the image
(see comments in `Dockerfile` and `docker-compose.yml`). Override the host
paths with a `.env` file if yours differ from the defaults:

```
MERA_ENV_HOST_PATH=/path/to/mera-env
MERA_UV_PYTHON_HOST_PATH=/path/to/uv/python/cpython-3.10-linux-x86_64-gnu
```

Standalone (without docker), from this directory:

```bash
python main.py
```

## Configuration

Set via environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `SERVICE_PORT` | `8084` | Port the HTTP server listens on |
| `DINO_MODEL_PATH` | `/app/models/dino.onnx` | DINO model (dir = MERA deployment, file = ONNX) |
| `DINO_TARGET` / `DINO_DEVICE` | `ip` / `sakura2` | MERA target/device for DINO |
| `VISION_MODEL_PATH`, `EMBED_MODEL_PATH`, `MLP_MODEL_PATH`, `LANGUAGE_MODEL_PATH` | `/app/models/internvl/...` | InternVL's four sub-models |
| `INTERNVL_TARGET` / `INTERNVL_DEVICE` | `ip` / `sakura2` | MERA target/device for InternVL |
| `VIDEOMAE_MODEL_PATH` | `/app/models/videomae` | VideoMAE MERA deployment dir |
| `VIDEOMAE_CLASSES_PATH` | `/app/models/videomae/classes.txt` | Newline-separated class labels |
| `VIDEOMAE_TARGET` / `VIDEOMAE_DEVICE` | `ip` / `sakura2` | MERA target/device for VideoMAE |
| `YAMNET_MODEL_PATH` | `/app/models/yamnet` | YAMNet TensorFlow SavedModel dir |
| `YAMNET_CLASS_MAP_PATH` | `/app/models/yamnet_class_map.csv` | YAMNet class-name CSV |
| `YAMNET_LOOKUP_PATH` | `/app/config/audio_lookup.yaml` | Class → category/priority lookup |
| `YAMNET_CONFIG_PATH` | `/app/config/live_config.yaml` | Live-inference tuning (windowing, thresholds, `whisper` section) |
| `WHISPER_MODEL_PATH` | `/app/models/deploy_whisper_base_en` | Compiled Whisper MERA deployment dir |
| `WHISPER_TARGET` / `WHISPER_DEVICE` | `ip` / `sakura2` | MERA target/device for Whisper |
| `WHISPER_DEVICE_IDS` | unset | Optional comma-separated MERA device IDs |
| `WHISPER_FLAGS` | `multi=False` | `flags_to_dict` string; set `multi=True,language=...` for multilingual generation |
| `WHISPER_CONFIG_PATH` | `/app/config/live_config.yaml` | Reads the same file's `whisper` section for segment timing |
| `WHISPER_WARMUP` / `WHISPER_WARMUP_DURATION_S` | `true` / `1.0` | Run a silent warm-up inference on load |
| `DISTILBERT_MODEL_PATH` | `/app/models/distilbert-finetuned` | Fine-tuned DistilBERT classifier dir |
| `DISTILBERT_MAX_LENGTH` | `128` | Tokenizer truncation length |
| `DISTILBERT_ALERT_THRESHOLD` | `0.80` | Minimum confidence (on a non-`normal` label) to set `should_alert` |
| `DISTILBERT_DEVICE` | unset (auto: cuda if available, else cpu) | Torch device override |

If a model path doesn't exist, that engine runs in **placeholder mode**
(returns `{"mode": "placeholder", ...}` with basic image stats) instead of
failing to start. YAMNet and Whisper instead log a message and simply don't
start their live loop.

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

Clip-based action recognition. **Requires** `frames_b64` (a list of at least
`NUM_FRAMES` = 16 base64 frames); sending `image_b64` instead raises an
error, since VideoMAE can't classify a single frame.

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
  "latency_ms": 305.7
}
```

If fewer than 16 frames are sent, the response is
`{"mode": "insufficient_frames", "outputs": {"frames_received": N, "frames_needed": 16}}`
instead.

### `GET /audio/yamnet`

Polls the latest decision from YAMNet's live background loop, which
continuously classifies microphone audio shared through one `AudioHub`
(see below). Each decision aggregates the last few classifier windows and
checks them against `audio_lookup.yaml`'s per-category priority thresholds.

Response:
```json
{
  "status": "running",
  "mode": "live_yamnet",
  "decision_number": 42,
  "speech_detected": true,
  "call_whisper": true,
  "high_priority_detected": false,
  "detections": [{"class_name": "Speech", "score": 0.81, "category": "human_speech", "priority": "P2"}],
  "inference_ms": 12.4,
  "timestamp": 1755000000.0
}
```

### `GET /audio/whisper`

Polls the latest transcription from Whisper's live background loop.
YAMNet and Whisper subscribe to the same `AudioHub`-owned microphone stream
(one physical device, no duplicate capture) rather than each opening their
own. Whisper doesn't run continuously: whenever YAMNet flags
`human_speech`, `YamnetEngine.on_speech_detected` calls
`WhisperEngine.notify_speech_detected()`, which opens a segment. The
segment is seeded with `whisper.pre_roll_s` seconds of audio buffered
*before* the trigger, keeps extending for as long as YAMNet keeps
reporting speech, and is closed and transcribed once `whisper.post_roll_s`
seconds pass with no further speech detections (or `whisper.max_segment_s`
is hit, as a safety cap) — so the transcribed clip includes a few seconds
of context on both sides of the detected speech. All of this is tuned in
`config/live_config.yaml`'s `whisper` section.

If `DISTILBERT_MODEL_PATH` points to a fine-tuned model (ported into
`distilbert_utils.py` from the sibling `DistilBERT` project, so no
cross-repo import at runtime -- only its trained model directory needs to
be mounted), every non-empty transcript is classified automatically,
in-process, right after Whisper produces it -- no separate call needed.

Response:
```json
{
  "status": "running",
  "mode": "live_whisper",
  "segment_number": 7,
  "duration_s": 4.32,
  "audio_level": 0.041,
  "transcript": "there is smoke coming from the second floor",
  "inference_ms": 610.2,
  "classification": {
    "text": "there is smoke coming from the second floor",
    "label": "fire",
    "confidence": 0.93,
    "scores": {"fire": 0.93, "normal": 0.04, "hazard_report": 0.02, "...": 0.01},
    "device": "cpu",
    "alert_threshold": 0.8,
    "should_alert": true
  },
  "timestamp": 1755000002.0
}
```
`status` is `"waiting_for_speech"` before the first segment, `"skipped_silence"`
if a closed segment didn't clear `whisper.minimum_audio_level`, or `"error"`
with a `message` field if transcription failed. `classification` is omitted
if `DISTILBERT_MODEL_PATH` wasn't mounted, and becomes
`{"status": "error", "message": "..."}` if classification itself raised.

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
