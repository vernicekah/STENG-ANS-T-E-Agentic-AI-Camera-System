#!/usr/bin/env bash
# Wrapper around `docker compose up` that auto-falls-back to test mode.
#
# Docker resolves `devices:` mappings at container-creation time regardless
# of whether the app ends up touching them -- so `docker compose up` fails
# outright on any host without CAMERA_DEVICE (default /dev/video0), even if
# CAMERA_TEST_MODE=true is set (see docker-compose.yml and
# docker-compose.test.yml's comments). Compose itself has no "optional
# device" support in the version pinned here, so the choice of which
# compose files to pass has to happen before `docker compose up` runs, not
# inside the yaml. This script makes that choice automatically instead of
# requiring `-f docker-compose.test.yml` to be typed by hand.
set -euo pipefail

CAMERA_DEVICE="${CAMERA_DEVICE:-/dev/video0}"

if [ -e "$CAMERA_DEVICE" ]; then
    echo "[up.sh] found $CAMERA_DEVICE -- starting with the real camera"
    exec docker compose -f docker-compose.yml up "$@"
else
    echo "[up.sh] no $CAMERA_DEVICE on this host -- starting in CAMERA_TEST_MODE instead"
    exec docker compose -f docker-compose.yml -f docker-compose.test.yml up "$@"
fi
