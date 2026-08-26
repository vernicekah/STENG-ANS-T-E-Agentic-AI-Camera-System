#!/usr/bin/env bash
# Manual launcher for npu_handler -- sets the InternVL3 path overrides that
# main.py's own defaults don't match (embed/mlp are the deploy_arm_internvl3_*
# builds -- genuinely ARM aarch64 .so's, verified with `file`, matching this
# Pi's arch. The deploy_internvl3_5-4B_* names main.py defaults to are a
# DIFFERENT, x86-64-compiled build on KINGSTON that fails to dlopen here
# with a misleading "cannot open shared object file: No such file or
# directory" -- don't be fooled into thinking that means a missing file).
# LANGUAGE_MODEL_PATH needs no override -- that directory was renamed to
# match main.py's own default (deploy_internvl3_5-4B_finetuned_language_sl16_kv1024).
# Runs mera-env's own interpreter directly (not `python3`/activate), which
# sidesteps mera-env/bin/activate's stale-baked-path issue.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Without this, Python fully buffers stdout whenever it isn't a TTY (e.g.
# redirected to a log file or piped) -- main.py's print()s, including the
# "engine failed to load" messages, then sit unflushed instead of showing
# up in real time or ever, if the process is killed before its next flush.
export PYTHONUNBUFFERED=1

export EMBED_MODEL_PATH="${SCRIPT_DIR}/models/internvl/deploy_arm_internvl3_embed"
export MLP_MODEL_PATH="${SCRIPT_DIR}/models/internvl/deploy_arm_internvl3_mlp"

exec "${SCRIPT_DIR}/../../mera-env/bin/python3" "${SCRIPT_DIR}/main.py"
