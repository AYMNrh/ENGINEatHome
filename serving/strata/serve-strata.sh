#!/bin/bash
# ENGINEatHome: launch a pinned Strata Qwen4 runtime for one gateway profile.
# usage: serve-strata.sh <strata run config .json>
# The runtime is the parent of the config's "cwd" (RUNTIME/terminal), so each profile pins its own engine:
#   qwen4-256k -> ~/llm/runtimes/strata-qwen4-0.1.77 (Strata v0.2.29 release, engine + serving layer 0.1.77; since 2026-12-09;
#                 0.1.74 from 2026-12-05 kept at ~/llm/runtimes/strata-qwen4-0.1.74 for rollback)
#   qwen4-1m   -> ~/llm/runtimes/strata-qwen4-ac85058 (PR #7774 build)
# All use the ac85058 runtime's venv (the 0.1.74 and 0.1.77 runtimes link it: same requirements except zstandard, which only
# the .strata-format converters need).
# The gateway runs this as its backend (port 18081). exec: SIGTERM from the gateway goes straight to server.py,
# which stops the engine child (verified 2026-12-04: both gone and VRAM free within 5 s).
# Under engineathome-api.service, LimitMEMLOCK=infinity lets Strata lock the engram table and the KV/expert buffers.
set -e
CFG="${1:?Pass a rendered Strata run configuration}"
[ -f "$CFG" ] || { echo "config not found: $CFG" >&2; exit 2; }
CFG=$(realpath -- "$CFG")
R=$(/usr/bin/python3 -c 'import json,os,sys;print(os.path.dirname(json.load(open(sys.argv[1]))["cwd"].rstrip("/")))' "$CFG")
[ -f "$R/terminal/serve/server.py" ] || { echo "runtime without terminal/serve/server.py: $R" >&2; exit 2; }
[ -x "$R/venv/bin/python" ] || { echo "runtime without venv: $R" >&2; exit 2; }
ulimit -l unlimited 2>/dev/null || true
[ "$(ulimit -l)" = unlimited ] || echo "warning: RLIMIT_MEMLOCK is $(ulimit -l) KiB: the engram will not be locked (slower)" >&2
export PYTHONPATH="$R/terminal" PYTHONDONTWRITEBYTECODE=1
TOK=$("$R/venv/bin/python" -c 'import json,sys;print(json.load(open(sys.argv[1]))["tokenizer"])' "$CFG")
cd "$R/terminal"
exec "$R/venv/bin/python" "$R/terminal/serve/server.py" --engine strata --config "$CFG" --host 127.0.0.1 --port 18081 --tokenizer "$TOK"
