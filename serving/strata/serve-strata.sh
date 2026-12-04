#!/bin/bash
# ENGINEatHome: launch the pinned Strata Qwen4 runtime for one gateway profile.
# usage: serve-strata.sh <strata run config .json>
# The gateway runs this as its backend (port 18081). exec: SIGTERM from the gateway goes straight to server.py,
# which stops the engine child (verified 2026-12-04: both gone and VRAM free within 5 s).
# Under engineathome-api.service, LimitMEMLOCK=infinity lets Strata lock the engram table and the KV/expert buffers.
set -e
R=/home/marvin/llm/runtimes/strata-qwen4-ac85058
CFG="$1"
[ -f "$CFG" ] || { echo "config not found: $CFG" >&2; exit 2; }
ulimit -l unlimited 2>/dev/null || true
[ "$(ulimit -l)" = unlimited ] || echo "warning: RLIMIT_MEMLOCK is $(ulimit -l) KiB: the engram will not be locked (slower)" >&2
export PYTHONPATH="$R/terminal" PYTHONDONTWRITEBYTECODE=1
TOK=$("$R/venv/bin/python" -c 'import json,sys;print(json.load(open(sys.argv[1]))["tokenizer"])' "$CFG")
cd "$R/terminal"
exec "$R/venv/bin/python" "$R/terminal/serve/server.py" --engine strata --config "$CFG" --host 127.0.0.1 --port 18081 --tokenizer "$TOK"
