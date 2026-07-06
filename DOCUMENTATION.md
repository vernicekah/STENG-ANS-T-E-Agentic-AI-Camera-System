# STENG ANS T&E Agentic AI Camera System — Technical Documentation

**Author:** LuckyMcLucks
**Status:** Draft / In Review
**Last Updated:** 2026-07-06
**Version:** 0.1

---

## 1. Overview

**One-line summary:** An edge camera pipeline that captures video, runs on-device NPU vision inference (DINO patch-similarity, InternVL VLM, VideoMAE action recognition), and streams detections through Kafka to an LLM agent for reasoning.

**Problem statement:** STENG ANS T&E needs local, on-premises camera monitoring with AI-based detection/reasoning that runs on Sakura2 NPU hardware rather than sending imagery to the cloud, and that can escalate interesting events to an LLM agent for higher-level interpretation.

**Goals**
- Continuously capture frames and short video clips from a local camera.
- Run vision/vision-language inference (DINO, InternVL, VideoMAE) on the NPU without requiring the models to be present (graceful placeholder mode).
- Republish captured frames/clips onto Kafka topics for decoupled downstream consumption.
- Forward inference results to an agentic reasoning layer (`ai_agent`) that can act on `events.detected`.
- Run entirely via `docker compose` with per-service health checks.

**Non-goals**
- Multi-camera support (current `camera` service is hard-wired to a single `/dev/video0` device).
- A user-facing dashboard/UI — all interfaces are HTTP/JSON APIs and Kafka topics.
- AuthN/AuthZ or network hardening — services currently trust their local Docker network.
- `ai_agent` reasoning logic itself is **not yet implemented** (see §5, §7).

---

## 2. Background & Context

No prior design docs exist in-repo; this document was written by reading the current codebase (`docker-compose.yml`, `services/*/main.py`, `services/npu_handler/README.md`) rather than from historical tickets.

- Related doc: [services/npu_handler/README.md](services/npu_handler/README.md) — detailed `npu_handler` API reference.
- Repo: STENG-ANS-T-E-Agentic-AI-Camera-System (this repository).

---

## 3. Requirements

### Functional Requirements
| ID | Requirement | Priority |
|----|-------------|----------|
| FR-1 | Capture a frame from `/dev/video0` at a configurable interval (`CAPTURE_INTERVAL_SEC`) and buffer frames into rolling `CLIP_DURATION_SEC`-long clips | Must |
| FR-2 | Save each clip to disk as `.mp4` under `CLIPS_DIR/<DD_MM_YYYY>/` and prune folders older than `CLIP_RETENTION_DAYS` | Must |
| FR-3 | POST captured clips (and optionally single frames) to `event_handler` over HTTP | Must |
| FR-4 | `event_handler` must buffer incoming frames/clips and forward them to `npu_handler` for inference, tagging each item by kind (`frame` vs `clip`) | Must |
| FR-5 | Single frames are sent to `npu_handler` as `image_b64` (→ `DinoEngine.infer`); clips are decoded into constituent frames and sent as `frames_b64` (→ `DinoEngine.infer_clip`) | Must |
| FR-6 | `npu_handler` must expose `POST /infer/dino`, `POST /infer/internvl`, `POST /infer/videomae`, each falling back to a placeholder response if its model isn't mounted | Must |
| FR-7 | Every service must expose `GET /health` returning a JSON status blob (`status`, `last_update`, `detail`) | Must |
| FR-8 | `event_handler` must republish frames/clips onto Kafka (`camera.frames` / `camera.clips`) and forward AI results (`events.detected`) | Should |
| FR-9 | `ai_agent` should consume `events.detected`, reason over detections via an LLM (Anthropic API), and publish to `agent.results` | Should *(not yet implemented — stub only)* |
| FR-10 | All services should shut down cleanly on `SIGTERM`/`SIGINT` (stop worker threads, close sockets/producers) | Should |

### Non-Functional Requirements
- **Performance:** Vision inference runs on Sakura2 NPU via MERA when a compiled deployment is mounted, falling back to ONNX Runtime (CPU) otherwise; `latency_ms` is reported in every `npu_handler` response.
- **Security:** `ANTHROPIC_API_KEY` is supplied via `.env` (see `.env.example`) and never committed. No authentication is implemented between services — acceptable only because they communicate over an isolated Docker network.
- **Scalability:** Single-instance, single-camera design; `npu_handler` bind-mounts a host NPU toolchain (`mera-env`) so it is not horizontally scalable across arbitrary hosts without that toolchain present.
- **Reliability/Uptime:** `camera`, `event_handler`, `ai_agent`, and `npu_handler` all run with `restart: unless-stopped`; `event_broker` (Kafka) has a Docker healthcheck that other services depend on via `condition: service_healthy`.

---

## 4. Design / Architecture

**High-level approach:** A chain of small, single-responsibility Python services communicating over plain HTTP (control/data plane) and Kafka (event plane), orchestrated by `docker-compose.yml`. Each service exposes a minimal `http.server`-based HTTP API (no framework dependency) and a shared `set_status()`/`GET /health` pattern for observability.

**Architecture / data flow (textual diagram):**
```
/dev/video0
   |  cv2.VideoCapture
   v
[camera] --POST /clips (mp4 bytes)--> [event_handler] --Kafka: camera.clips--> (future consumers)
                                            |
                                            | decode mp4 -> frames_b64 (clip) or image_b64 (frame)
                                            v
                                      [npu_handler] --POST /infer/dino (or /internvl, /videomae)
                                            |
                                            v
                                   {mode, outputs, overlay_b64, latency_ms}
                                            |
                              (currently logged only; not yet published)
                                            v
                                    Kafka: events.detected  --->  [ai_agent] (stub, not implemented)
                                                                        |
                                                                        v
                                                                 Kafka: agent.results
```

**Key components**
| Component | Responsibility | Notes |
|-----------|----------------|-------|
| `event_broker` | Kafka (KRaft mode, single node) message bus | `bitnami/kafka:3.7`; topics `camera.frames`, `camera.clips`, `events.detected`, `agent.results` |
| `camera` | Capture frames from `/dev/video0`, assemble rolling clips, POST them to `event_handler`; exposes `/health` | `services/camera/main.py` |
| `event_handler` | Receive frames/clips over HTTP, buffer them, forward to `npu_handler` for inference, republish to Kafka | `services/event_handler/main.py` |
| `npu_handler` | Run DINO / InternVL / VideoMAE inference on Sakura2 NPU (via MERA) or ONNX Runtime fallback | `services/npu_handler/main.py`, see its own README |
| `ai_agent` | Consume `events.detected`, reason with an LLM (Anthropic), publish `agent.results` | `services/ai_agent/main.py` — **currently an empty stub** |

**Data model / key entities**
- Frame: raw JPEG bytes, base64-encoded over the wire (`image_b64`).
- Clip: an `.mp4` file (H.264/mp4v via `cv2.VideoWriter`), base64-encoded as `clip_b64` for transport; decoded back into individual frames (`frames_b64`) before NPU inference.
- Inference result: `{"status": "success", "mode": "dino"|"dino_query"|"dino_clip"|"internvl"|"videomae"|"placeholder", "outputs": {...}, "latency_ms": float}`.

**API surface**
```
Service         Method  Endpoint            Description
camera          GET     /health             Liveness/status JSON
event_handler   GET     /health             Liveness/status JSON
event_handler   POST    /frames             {"image_b64": "..."} — single frame ingest
event_handler   POST    /clips              {"clip_b64": "..."}  — mp4 clip ingest
npu_handler     GET     /health             Liveness/status JSON
npu_handler     POST    /infer/dino         {"image_b64"|"frames_b64", "point"?, "query_image_b64"?, "model_flags"?}
npu_handler     POST    /infer/internvl     {"image_b64", "text"?, "model_flags"?}
npu_handler     POST    /infer/videomae     {"frames_b64": [...]} (>= 16 frames)
ai_agent        —       (not implemented)   Intended to consume events.detected / produce agent.results
```

**Alternatives considered**

Not formally documented prior to this write-up; no alternatives-considered record exists in the repo. *(Open question — see §7.)*

---

## 5. Implementation Plan

| Task | Owner | Estimate | Status |
|------|-------|----------|--------|
| Camera capture + clip saving + upload to event_handler | — | — | Done |
| event_handler `/frames`, `/clips`, `/health` HTTP routes | — | — | Done |
| event_handler → npu_handler forwarding (`send_to_npu`, frame vs. clip routing) | — | — | Done |
| event_handler graceful shutdown (SIGTERM/SIGINT, thread join, producer close) | — | — | Done |
| npu_handler DINO / InternVL / VideoMAE engines + placeholder fallback | — | — | Done |
| Publish NPU inference results onto `events.detected` Kafka topic | — | — | Not started (currently only logged in `event_handler`) |
| `ai_agent` service (consume events, call Anthropic API, publish `agent.results`) | — | — | Not started (stub file only) |
| Automated tests (unit/integration) | — | — | Not started |

**Dependencies:** `npu_handler` depends on a host-provided `mera-env` (uv-managed venv) and matching uv Python interpreter bind-mounted at runtime — not baked into its image (see `docker-compose.yml` comments and `services/npu_handler/Dockerfile`).

**Risks & mitigations:**
- *NPU toolchain portability* — `mera-env`/uv Python paths are host-specific; mitigated via `.env` overrides (`MERA_ENV_HOST_PATH`, `MERA_UV_PYTHON_HOST_PATH`).
- *No auth between services* — acceptable only while confined to a private Docker network; would need revisiting before any external exposure.
- *`ai_agent` not implemented* — `events.detected`/`agent.results` topics exist in config but nothing currently produces/consumes them end-to-end.

---

## 6. Testing & Validation

- **Unit test coverage plan:** None currently exists. Suggested first targets: `event_handler._extract_clip_frames_b64`, `npu_handler` engines' placeholder-mode paths (no model mounted), `camera.save_clips`/`prune_old_clips`.
- **Integration/E2E scenarios:** `docker compose up` end-to-end with a real or virtual camera device; POST synthetic frames/clips directly to `event_handler` and assert `npu_handler` receives the expected `image_b64`/`frames_b64` shape.
- **Rollout / feature-flag plan:** N/A — single-environment, docker-compose deployment; no staged rollout mechanism exists.
- **Rollback plan:** `git revert` / redeploy previous image tags; no data migrations involved.

---

## 7. Open Questions

- [ ] What is the intended implementation of `ai_agent` (prompt design, which Anthropic model, how it consumes `events.detected`)?
- [ ] Should `npu_handler` inference results be published onto `events.detected`, or is `event_handler`'s current log-only behavior intentional for now?
- [ ] Is multi-camera support a future requirement, or is single-camera (`/dev/video0`) permanent by design?
- [ ] What are the actual latency/throughput targets for the NPU inference path (no SLOs currently documented)?
- [ ] Should service-to-service calls be authenticated/encrypted, or is the private Docker network considered sufficient isolation long-term?

---

## 8. Work Journal / Changelog

### 2026-07-06
**Worked on:**
- Implemented `send_to_npu` in `event_handler` (previously an empty `try` block) to forward buffered frames/clips to `npu_handler` over HTTP.
- Fixed a dead-code bug in `event_handler.main()` where the buffer-draining loop sat after the blocking `server.serve_forever()` call and could never run; moved it into a dedicated `npu_worker` daemon thread.
- Added graceful shutdown to `event_handler`: `SIGTERM`/`SIGINT` now trigger `server.shutdown()`, stop the worker thread via a `threading.Event`, close the Kafka producer, and mark status `"stopped"`.
- Added kind-aware routing (`frame` vs `clip`) through the buffer so single frames hit `DinoEngine.infer` (`image_b64`) while mp4 clips are decoded into per-frame JPEGs and sent as `frames_b64`, hitting `DinoEngine.infer_clip` on `npu_handler`.
- Added `opencv-python-headless` to `event_handler/requirements.txt` to support clip decoding.
- Fixed a stray/broken line in `npu_worker` that referenced undefined `result`/`latency_ms`; now the return value of `send_to_npu` is captured and its `mode`/`latency_ms` logged when present.

**Decisions made:**
- Clips are decoded to frames in `event_handler` (not `npu_handler`), keeping `npu_handler`'s API surface (`frames_b64`) unchanged and framework-agnostic to the clip container format.
- NPU inference results are logged only for now, not yet published to Kafka's `events.detected` — left as an open question pending product direction on `ai_agent`.

**Blockers / open issues:**
- `ai_agent` remains an empty stub; the `events.detected` → agent → `agent.results` leg of the pipeline is unimplemented.

**Next steps:**
- Decide on and implement the `events.detected` publishing path from `event_handler`.
- Implement `ai_agent` consumption/reasoning loop.
- Add automated tests for the frame/clip decode-and-route logic.

---

## 9. Appendix

**Glossary of terms**
- **DINO** — self-supervised vision transformer used here for patch-similarity ("find this point/object elsewhere in the frame").
- **InternVL** — vision-language model used for open-ended image Q&A/description.
- **VideoMAE** — video transformer used for clip-level action recognition.
- **MERA** — the Sakura2 NPU compiler/runtime SDK used to run compiled model deployments on-device.
- **Kind** (`frame` / `clip`) — internal tag `event_handler` attaches to buffered items so downstream code knows whether to treat the payload as a single image or a multi-frame video.

**References / external links**
- [services/npu_handler/README.md](services/npu_handler/README.md) — full `npu_handler` API reference with request/response examples.
- `.env.example` — required environment variables (`ANTHROPIC_API_KEY`, optional `MERA_ENV_HOST_PATH`/`MERA_UV_PYTHON_HOST_PATH` overrides).
