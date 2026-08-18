# Unattended recovery: npu_handler + watchdog

This document covers the system that lets this camera stack recover from an
npu_handler freeze **without anyone physically present** -- no login, no
manual restart. It's three pieces working together:

| Piece | What it is | Runs as |
|---|---|---|
| `npu-handler.service` | npu_handler itself, as a systemd service instead of a manual background process | `genai-pc-1` (regular user) |
| `npu-handler-watchdog.service` | `watchdog.py` -- polls npu_handler's `/health`, reboots the host if it goes unresponsive after having been healthy | `root` |
| Docker (`docker.service`) + `restart: unless-stopped` | Already-existing autostart for `camera`/`event_handler`/`ai_agent` | `root` (daemon), containers per `docker-compose.yml` |

None of these three depend on a desktop login. They're system-level
`systemd` units that start at boot as soon as the OS reaches
`multi-user.target` -- the machine can sit at the GDM lock screen
indefinitely and the full pipeline still runs underneath it.

## Why this exists

npu_handler moved out of Docker and onto bare metal (see git history / the
main [README.md](README.md)) so the MERA toolchain gets direct,
un-virtualized access to the Sakura2 NPU -- containerized PCIe passthrough
was tried and hung indefinitely (see `docker-compose.yml`'s comments).
Running on bare metal removed that hang, but traded away Docker's own
`restart: unless-stopped` recovery for that one service. This system
replaces it: a systemd unit for the process itself, plus a watchdog that
escalates to a full reboot if the process hangs (not just crashes) --
mirroring what a hardware watchdog timer does, since there's no lower-level
way to unstick a hung NPU driver from userspace.

## The full recovery chain, step by step

**1. Steady state.** `npu-handler.service` is up and answering `GET
/health`. The watchdog has seen at least one successful response, so it's
*armed* -- it now knows npu_handler is genuinely "in use," not just never
started.

**2. npu_handler freezes.** Something hangs inside it (e.g. the Sakura2
driver locks up). Its HTTP server is single-threaded
(`http.server.HTTPServer`, not `ThreadingHTTPServer`), so `/health` stops
answering too -- same outward symptom as "busy," which is why the
watchdog's per-request timeout is generously set (30s, comfortably above
the ~10s a real `yoloe_clip` inference call takes under normal camera
traffic).

**3. Watchdog notices.** Next poll (every 15s), `/health` doesn't answer
within the timeout. The watchdog logs "stopped responding, starting freeze
timer" and starts a clock from that first failure. It keeps polling every
15s; as long as it keeps failing, the clock keeps running -- it does not
reset on individual retries, only on an actual successful response.

**4. Threshold reached -> reboot.** Once continuous unresponsiveness hits
`WATCHDOG_FREEZE_THRESHOLD_SEC` (default 180s / 3 minutes), the watchdog
logs `REBOOT TRIGGERED` and runs `systemctl reboot`. Because the watchdog
runs as root via systemd, this needs no interactive sudo password.

**5. Reboot, then full autonomous recovery:**
- `docker.service` (already `enabled`) starts at boot, no login needed.
- Docker restarts `camera`, `event_handler`, `ai_agent`
  (`restart: unless-stopped` in `docker-compose.yml`).
- `npu-handler.service` (`enabled`) starts the same way, as `genai-pc-1`.
- `npu-handler-watchdog.service` (`enabled`) starts, begins polling again,
  and re-arms itself on the first successful `/health` response.

**What does *not* trigger a reboot:** npu_handler never having started at
all, or being cleanly stopped before ever answering once. Only "was
healthy, then went silent" counts -- this is deliberate, so the watchdog
doesn't reboot the box every time someone stops npu_handler on purpose for
maintenance (see the pause-file mechanism below for a cleaner way to do
that).

**Known gap:** if npu_handler comes back after a reboot but then
crash-loops (never successfully answers `/health` even once, as opposed to
hanging), the watchdog just sits un-armed and waits -- it will not reboot
again. This is intentional: a second reboot can't fix a startup crash, and
rebooting forever in that situation would be worse than doing nothing. Use
`journalctl -u npu-handler.service` to diagnose that case by hand.

## Installing

Both need `sudo`, which requires an interactive password on this machine,
so run these yourself (not scriptable from an unattended context):

```bash
# npu_handler itself, as a systemd service
sudo cp services/npu_handler/npu-handler.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now npu-handler.service

# the watchdog
sudo cp services/npu_handler/npu-handler-watchdog.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now npu-handler-watchdog.service
```

If a manual (`nohup .../main.py &`) npu_handler process is already running
when you install `npu-handler.service`, stop it first (`kill <pid>`) --
otherwise the new unit fails to bind port 8084 and systemd's
`Restart=always` will crash-loop it until the port frees up.

Check status / watch decisions live:
```bash
sudo systemctl status npu-handler.service npu-handler-watchdog.service
sudo journalctl -u npu-handler.service -f
sudo journalctl -u npu-handler-watchdog.service -f
```

## Testing before trusting it with a real reboot

1. Edit `/etc/systemd/system/npu-handler-watchdog.service`, uncomment
   `Environment=WATCHDOG_DRY_RUN=1`, then:
   ```bash
   sudo systemctl daemon-reload
   sudo systemctl restart npu-handler-watchdog.service
   ```
2. Simulate a freeze: `sudo kill -STOP <npu_handler PID>` (find the PID via
   `systemctl status npu-handler.service`) -- this suspends the process
   without killing it, so `/health` stops answering exactly like a real
   hang.
3. Watch `sudo journalctl -u npu-handler-watchdog.service -f` for
   `stopped responding, starting freeze timer`, then (~3 minutes later)
   `REBOOT TRIGGERED` / `DRY RUN: would run \`systemctl reboot\` here`.
4. `sudo kill -CONT <npu_handler PID>` to unfreeze it, and confirm the
   watchdog logs a recovery (`npu_handler recovered after ...`) on its next
   poll instead of continuing to threaten a reboot.
5. Once that round-trip looks right, remove/comment out `WATCHDOG_DRY_RUN`
   and `daemon-reload` + `restart` again to arm it for real.

## Maintenance: stopping npu_handler on purpose

Stopping it cleanly (`sudo systemctl stop npu-handler.service`) before it's
ever answered again after a restart won't trigger a reboot (see "what does
not trigger a reboot" above) -- but if the watchdog is mid-poll-cycle and
still counts it as "armed" from before you stopped it, you'll still eat the
3-minute freeze timer before anything happens, and then a reboot *will*
fire, since from the watchdog's point of view a clean stop and a hang both
just look like "stopped answering." To avoid that during planned
maintenance, pause the watchdog first:

```bash
sudo touch /run/npu-handler-watchdog.pause   # or $WATCHDOG_PAUSE_FILE if overridden
# ... do maintenance, restart npu_handler, etc ...
sudo rm /run/npu-handler-watchdog.pause
```

While the pause file exists, the watchdog skips health checks entirely and
resets any in-progress freeze timer -- no reboot risk during the window.

## Configuration reference

`npu-handler.service` -- see the main [README.md](README.md)'s
Configuration table for npu_handler's own env vars (model paths, ports,
etc.); set them via `Environment=` lines in the unit file.

`npu-handler-watchdog.service` (`watchdog.py`):

| Variable | Default | Purpose |
|---|---|---|
| `NPU_HEALTH_URL` | `http://localhost:8084/health` | Endpoint polled |
| `WATCHDOG_POLL_INTERVAL_SEC` | `15` | Seconds between checks |
| `WATCHDOG_FREEZE_THRESHOLD_SEC` | `180` | Consecutive unresponsive seconds before rebooting |
| `WATCHDOG_REQUEST_TIMEOUT_SEC` | `30` | Per-request timeout -- kept well above observed in-flight inference latency (~10s for a `yoloe_clip` call), since npu_handler's HTTP server is single-threaded and `/health` queues behind whatever request is already running |
| `WATCHDOG_PAUSE_FILE` | `/run/npu-handler-watchdog.pause` | If this file exists, freeze detection is suspended |
| `WATCHDOG_LOG_FILE` | `/var/log/npu-handler-watchdog.log` | Persisted log, in addition to stdout/journald |
| `WATCHDOG_DRY_RUN` | `0` | Set to `1` to log "would reboot" instead of actually rebooting |

## Uninstalling

```bash
sudo systemctl disable --now npu-handler-watchdog.service npu-handler.service
sudo rm /etc/systemd/system/npu-handler-watchdog.service /etc/systemd/system/npu-handler.service
sudo systemctl daemon-reload
```
