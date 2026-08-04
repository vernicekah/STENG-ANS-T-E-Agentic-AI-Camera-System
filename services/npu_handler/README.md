# npu_handler

HTTP service that runs vision/vision-language models (DINO, InternVL,
VideoMAE, YOLOE, X-CLIP) on Sakura2 NPU hardware via MERA, falling back to
plain ONNX Runtime, CPU (X-CLIP/YOLOE), or a placeholder response when a
model isn't mounted. One process serves health checks and all inference
routes on a single port (`SERVICE_PORT`, default `8084`).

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
| `VIDEOMAE_MODEL_PATH` | from `config.cfg` | MERA deployment dir (whole model, single stage) |
| `VIDEOMAE_CLASSES_PATH` | from `config.cfg` | Newline-separated class labels |
| `VIDEOMAE_TARGET` / `VIDEOMAE_DEVICE` | from `config.cfg` | MERA target/device for VideoMAE |
| `YOLOE_MODEL_PATH` | from `config.cfg` | YOLOE checkpoint (`.pt`) |
| `YOLOE_CONF` | from `config.cfg` | Minimum detection confidence |
| `YOLOE_CLASSES` | from `config.cfg` | Comma-separated open-vocabulary class prompts |
| `XCLIP_MODEL_ID` | from `config.cfg` | HuggingFace model id (downloaded on first run) |
| `XCLIP_DEVICE` | from `config.cfg` | `cpu` or a CUDA device string |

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

### VideoMAE's Conv3d→Conv2d patch-embedding rewrite

MERA's Sakura II compiler miscompiles VideoMAE's tubelet patch embedding
when it's a `Conv3d` (or a `Conv2d` followed by the usual `Reshape`/
`Transpose` chain): the sequence gets fused into a flat permutation that
computes the wrong element ordering, which silently drops a ~68% top-1 model
to ~4% if deployed as-is. Since the tubelet embedding is a non-overlapping
`Conv3d` (kernel == stride), it's algebraically identical to one `Conv2d`
per consecutive frame-pair — rewriting it that way at export time removes
every rank-5 tensor and avoids the buggy fusion, so the whole model (patch
embedding included) compiles correctly as a single MERA deployment
(`VIDEOMAE_MODEL_PATH`), restoring ~70%+ top-1. The export also uses ONNX
opset 14 (not 17) so `LayerNorm` stays in its decomposed form, which the
MERA matcher fuses onto the accelerator instead of leaving on CPU. The
bundled model is fine-tuned on 5 classes: `fall`, `fight`, `run`, `shoot`,
`throw` — a superset of `event_handler`'s existing
`[clip_classifier.prompts]` (`shoot`/`fall`/`run`/`fight`), and the same
vocabulary the `/infer/xclip` route's default prompts use.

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

Clip-based action recognition (fall/fight/run/shoot/throw by default, see
[VideoMAE's Conv3d→Conv2d patch-embedding rewrite](#videomaes-conv3dconv2d-patch-embedding-rewrite)).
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
