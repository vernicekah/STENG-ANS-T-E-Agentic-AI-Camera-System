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

If a model path doesn't exist, that engine runs in **placeholder mode**
(returns `{"mode": "placeholder", ...}` with basic image stats) instead of
failing to start.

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
