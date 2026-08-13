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
this repo (see `.gitignore`). It's **bind-mounted from the host at run
time**, not baked into the image at build time (that used to be the case;
baking it in made every `docker build` reinstall the entire SDK + torch +
transformers from scratch, several minutes even with layer caching -- see
git history around "remove mera-env" / the switch back for the full
reasoning). The tradeoff: this is fast to rebuild, but `mera-env/` is
host-specific and does **not** travel with `git pull` or `docker build` --
every machine that runs `npu_handler` needs its own populated copy.

**Symptom if this isn't set up**: `npu_handler` fails to start with
`exec: "python": executable file not found in $PATH` -- the bind mount is
empty/missing, `PATH="/mera-env/bin:${PATH}"` resolves to nothing, and the
bare `ubuntu:24.04` base image never gets its own Python installed (it
relies entirely on the mounted venv).

To populate `mera-env` on a new machine:

1. Get EdgeCortix's `mera_package_v2.6.0_linux_x86_64_*` download and run
   its own installer (`install_mera/`) to produce a `mera-env` venv (cp310,
   via `uv venv --seed --python 3.10`) with `mera`, `mera2-runtime`,
   `mera-tvm-runtime`, `mera-models`, `torch`, `transformers`, `onnxruntime`,
   `opencv`, etc. already installed.
2. Copy (or leave in place and point `MERA_ENV_HOST_PATH` at) that venv.
   If copied to a different path than where it was originally built, its
   console scripts still have shebangs baked to the *original* path (e.g.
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
4. In `.env` at the repo root, set `MERA_ENV_HOST_PATH` to that venv's path,
   and `MERA_UV_PYTHON_HOST_PATH` to the **parent** directory of the uv
   python install it points to (e.g. `~/.local/share/uv/python`, not one
   specific `cpython-3.10.20-...` subdir) -- `mera-env/bin/python` is a
   symlink chain through an unversioned alias directory that needs its
   sibling real-version directory present alongside it to resolve.

## Getting `mobileclip_blt.ts`

`yoloe.py`'s `set_classes()` call triggers Ultralytics to lazily download
MobileCLIP-BLT's text encoder (~572MB TorchScript file) into its current
working directory (`/app` in-container) the first time the yoloe engine
initializes. `docker-compose.yml` bind-mounts an already-downloaded copy at
`./mobileclip_blt.ts:/app/mobileclip_blt.ts:ro` so it's never re-fetched on
every container recreate (and never corrupted by a recreate interrupting the
download mid-transfer).

If that file is missing on a new machine, there's no separate
download/conversion step to run manually -- just let Ultralytics do its
normal first-run download, then capture the result for the mount:

1. Comment out the `mobileclip_blt.ts` line in `docker-compose.yml`'s
   `npu_handler` volumes (the mount would otherwise be a read-only
   directory pointing nowhere, and Docker will auto-create an empty
   directory there if the host file doesn't exist -- blocking the write).
2. `docker compose up -d npu_handler` with network access; watch the logs
   for `Downloading ... mobileclip_blt.ts` to confirm it's fetching.
3. Once it's loaded (`[npu_handler] loaded yoloe model from ...` in the
   logs), copy it out: `docker cp npu_handler:/app/mobileclip_blt.ts
   ./mobileclip_blt.ts` (run from the repo root).
4. Uncomment the volume line and `docker compose up -d npu_handler` again
   to pick up the mount.

## Running it

Via docker-compose (from the repo root):

```bash
docker compose up npu_handler
```

This builds the image (system libs + app code only, no SDK) and bind-mounts
`mera-env`, the uv python it points to, and `./services/npu_handler/models`
into the container.

Standalone (without docker), from this directory, using the venv's own
interpreter:

```bash
../../mera-env/bin/python3 main.py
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
| `VIDEOMAE_MODEL_PATH` | from `config.cfg` | ONNX model file, runs on CPU |
| `VIDEOMAE_CLASSES_PATH` | from `config.cfg` | Class labels (`.json` id→label or newline-separated) |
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
