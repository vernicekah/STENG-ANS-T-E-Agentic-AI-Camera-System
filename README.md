# STENG-ANS-T-E-Agentic-AI-Camera-System
STENG ANS T&amp;E Agentic AI Camera System

## Services

`docker compose up --build` starts three services: `camera`, `event_handler`,
`ai_agent`. `npu_handler` runs separately as a local host process (not in
docker-compose) -- see `services/npu_handler/README.md` ("Running it") for
why and how to start it. See each service's own README for details
(`services/npu_handler/README.md` is the most detailed).

## Setting up a fresh machine (or recovering from a wipe)

Several large or host-specific files are gitignored and do **not** come
from `git clone` or `docker build` — every machine that runs this stack
needs to (re)populate them itself:

| Path | What it is | How to get it |
|---|---|---|
| `.env` | Secrets + per-machine config (see `.env` comments) | Copy from another working machine, or recreate from `docker-compose.yml`'s env var defaults; `CAMERA_API_KEY` must match the dashboard's `CAMERA_INGEST_API_KEY` |
| `mera-env/` | EdgeCortix MERA SDK venv for `npu_handler`'s NPU inference | Manual, see "Setting up `mera-env`" in `services/npu_handler/README.md` — proprietary, not downloadable automatically |
| `services/npu_handler/models/` | ONNX/`.pt` model weights (dino, videomae, yoloe, etc.) | Copy from another machine or wherever this project's model artifacts are hosted |
| `services/camera/models/` | Cached `google/siglip-base-patch16-224` (HF Hub) | Auto-downloads on first `camera` startup **if** `HF_HUB_OFFLINE` is temporarily `"0"` and the `services/camera/models` volume mount is temporarily writable (both default to locked-down in `docker-compose.yml`) — see "Fresh-machine gotchas" below |
| `mobileclip_blt.ts` | Ultralytics' MobileCLIP-BLT text encoder (~572MB), used by `yoloe`'s `set_classes()` | Auto-downloads into `npu_handler`'s `/app` on first use **if** the `mobileclip_blt.ts` bind mount in `docker-compose.yml` is temporarily commented out (see below) |

### Fresh-machine gotchas

- **`docker-compose.yml` bind-mounts a path that doesn't exist on the host
  as an empty directory**, not an error. If `mobileclip_blt.ts` or
  `services/camera/models` get deleted, Docker silently recreates them as
  empty (root-owned) directories on next `docker compose up`, which then
  breaks the app trying to read/write a *file* at that path
  (`ValueError: ... is a directory` / HF Hub download failures). Fix: `rm
  -rf` the stray directory, temporarily disable the mount (or drop `:ro` +
  set `HF_HUB_OFFLINE=0` for the siglip case) so the app can download fresh,
  then restore the mount/env and recreate the container.

- **No physical webcam on this host?** Load a virtual one:
  ```bash
  sudo modprobe v4l2loopback video_nr=0 card_label="TestCam" exclusive_caps=1
  ```
  and set `CAMERA_TEST_MODE=true` in `.env` — `camera` will loop
  `services/camera/True Test.mp4` (or `${TEST_VIDEO_HOST_PATH}`) as a
  simulated feed instead of reading `CAMERA_DEVICE`. Note `v4l2loopback`
  doesn't persist across reboots; `modprobe` has to be re-run.

- **`NPU_HANDLER_URL` must point at `/infer/yoloe`**, not `/infer/dino` —
  `event_handler`'s overlay-clip pipeline (`camera:8085/stream`) only fires
  on `mode == "yoloe_clip"` results. Both `docker-compose.yml` and `.env`
  set this independently (`.env` wins); check both if overlay clips stop
  appearing.

- **Kafka** (`KAFKA_BOOTSTRAP_SERVERS`) is an external broker, not part of
  this compose file — `event_handler`/`ai_agent`/`npu_handler`'s Kafka
  features (event publishing, model hot-swap) degrade to "logged and
  dropped" rather than crashing if it's unreachable, so the rest of the
  pipeline (camera capture, yoloe/videomae/xclip inference, overlay clips)
  works fine without it.

- **`npu_handler` coming up doesn't mean every engine loaded.** Each route
  falls back to `{"mode": "placeholder", ...}` independently if its model
  file is missing, rather than failing service startup — check the logs for
  each of `dino`, `internvl`, `videomae`, `yoloe`, `xclip`, YAMNet, `fusion`
  individually. In practice, after re-populating only
  `services/npu_handler/models/videomaeV2` and `.../yoloe-v8s-seg.pt` (plus
  `mobileclip_blt.ts`), `videomae`/`yoloe`/`xclip` load fine and the live
  camera → overlay-clip pipeline (`camera:8085/stream`) works end-to-end —
  but `dino`, `internvl`, and YAMNet stay in placeholder mode without their
  own model files, and `fusion` needs the actual Sakura2 NPU hardware
  (`RuntimeError('Have not enough available Sakura Card')` otherwise). "The
  stack is up" and "every model is loaded" are different states — confirm
  which routes you actually need before calling it done.

### Recovery order

1. Recreate `.env`
2. `docker compose up --build -d` (expect `camera` to fail on missing
   `/dev/video0` and/or siglip cache — that's expected at this point)
3. Rebuild `mera-env` (see `services/npu_handler/README.md`)
4. Re-populate `services/npu_handler/models/`
5. Handle the `mobileclip_blt.ts` and `services/camera/models` gotchas above
6. `docker compose up -d` to bring the compose services back up with
   mounts/env restored, and start `npu_handler` separately (`cd
   services/npu_handler && ../../mera-env/bin/python3 main.py`) — the other
   services reach it over `host.docker.internal:8084`
