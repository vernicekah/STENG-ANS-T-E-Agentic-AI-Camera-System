"""Watchdog for npu_handler: reboots the host if npu_handler has been seen
running (its /health endpoint answered at least once) and then stops
answering for FREEZE_THRESHOLD_SEC straight. A npu_handler that was never
started, or one that's been cleanly stopped before ever answering, is not
"frozen" -- no reboot happens in either case, only once-healthy-then-silent
counts.

Runs as a standalone process (stdlib only, no repo dependencies) so it
survives npu_handler itself hanging -- see npu-handler-watchdog.service for
running this under systemd as root, which is required for the reboot to
work without an interactive sudo password prompt.
"""

import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

HEALTH_URL = os.environ.get("NPU_HEALTH_URL", "http://localhost:8084/health")
POLL_INTERVAL_SEC = float(os.environ.get("WATCHDOG_POLL_INTERVAL_SEC", "15"))
FREEZE_THRESHOLD_SEC = float(os.environ.get("WATCHDOG_FREEZE_THRESHOLD_SEC", "180"))
# npu_handler's HTTP server is single-threaded (http.server.HTTPServer, not
# ThreadingHTTPServer) -- /health queues behind whatever inference request
# is already in flight. Observed yoloe_clip requests alone take ~10s under
# normal camera traffic, so a short timeout here risks a false "unhealthy"
# reading from a server that's merely busy, not frozen.
REQUEST_TIMEOUT_SEC = float(os.environ.get("WATCHDOG_REQUEST_TIMEOUT_SEC", "30"))
# Touch this file to suspend freeze detection during planned maintenance
# (e.g. intentionally stopping npu_handler to swap models) -- otherwise a
# clean stop looks identical to a hang from this watchdog's point of view.
PAUSE_FILE = os.environ.get("WATCHDOG_PAUSE_FILE", "/run/npu-handler-watchdog.pause")
LOG_FILE = os.environ.get("WATCHDOG_LOG_FILE", "/var/log/npu-handler-watchdog.log")
# Set to "1" to log "would reboot" instead of actually rebooting -- for
# observing the watchdog's behavior before trusting it with real reboots.
DRY_RUN = os.environ.get("WATCHDOG_DRY_RUN", "0") == "1"

_running = True


def _log(msg: str) -> None:
    line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    try:
        with open(LOG_FILE, "a") as f:
            f.write(line + "\n")
    except OSError:
        pass  # LOG_FILE may not be writable (e.g. not running as root) -- stdout/journald still has it


def _check_health() -> bool:
    try:
        with urllib.request.urlopen(HEALTH_URL, timeout=REQUEST_TIMEOUT_SEC) as resp:
            return resp.status == 200
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
        return False
    except Exception as exc:  # noqa: BLE001 -- any failure here means "unhealthy", not a crash
        _log(f"WARN health check raised unexpected {exc!r}, treating as unhealthy")
        return False


def _reboot(reason: str) -> None:
    _log(f"REBOOT TRIGGERED: {reason}")
    if DRY_RUN:
        _log("DRY RUN: would run `systemctl reboot` here, but WATCHDOG_DRY_RUN=1")
        return
    try:
        subprocess.run(["systemctl", "reboot"], check=True)
    except Exception as exc:  # noqa: BLE001
        _log(f"ERROR: reboot command failed: {exc!r}")


def _handle_signal(signum, _frame):
    global _running
    _log(f"received signal {signum}, shutting down")
    _running = False


def main() -> None:
    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    _log(
        f"npu_handler watchdog starting: url={HEALTH_URL} "
        f"poll={POLL_INTERVAL_SEC}s freeze_threshold={FREEZE_THRESHOLD_SEC}s "
        f"dry_run={DRY_RUN}"
    )

    ever_healthy = False
    unhealthy_since = None
    reboot_already_triggered = False  # only relevant in DRY_RUN, where the process keeps running

    while _running:
        if os.path.exists(PAUSE_FILE):
            if unhealthy_since is not None:
                _log(f"paused via {PAUSE_FILE}, resetting freeze timer")
            unhealthy_since = None
            reboot_already_triggered = False
            time.sleep(POLL_INTERVAL_SEC)
            continue

        healthy = _check_health()

        if healthy:
            if not ever_healthy:
                _log("npu_handler healthy for the first time, freeze detection now armed")
            elif unhealthy_since is not None:
                _log(f"npu_handler recovered after {time.time() - unhealthy_since:.0f}s unresponsive")
            ever_healthy = True
            unhealthy_since = None
            reboot_already_triggered = False
        else:
            if not ever_healthy:
                # Never seen it come up -- not "in use" yet, nothing to do.
                pass
            else:
                if unhealthy_since is None:
                    unhealthy_since = time.time()
                    _log("npu_handler stopped responding, starting freeze timer")
                elapsed = time.time() - unhealthy_since
                if elapsed >= FREEZE_THRESHOLD_SEC and not reboot_already_triggered:
                    _reboot(f"{HEALTH_URL} unresponsive for {elapsed:.0f}s (threshold {FREEZE_THRESHOLD_SEC:.0f}s)")
                    reboot_already_triggered = True

        time.sleep(POLL_INTERVAL_SEC)

    _log("npu_handler watchdog stopped")


if __name__ == "__main__":
    main()
