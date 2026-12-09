#!/bin/bash
# Desktop Strata launcher (native Windows, Git Bash). Default since 2026-12-09 (user-approved): gsq-fast.
#   bash F:/q4lab/win_serve.sh [PROFILE] [PORT]   start PROFILE on PORT (default gsq-fast on 8097); whatever already serves PORT
#                                                 is stopped first, so this is also how to switch models
#   bash F:/q4lab/win_serve.sh stop [PORT]
# Profiles (maxq/serve_profile.sh; each writes maxq/logs/serve-<profile>.json and .server.log / .engine.log):
#   gsq-fast          DEFAULT coding profile: GSQ-RCO IQ3_XXS, Strata 0.1.77 engine + serving layer, official 2026-12-07 MTP
#                     depth 2 (--spec 3), Q8_0 Engram read directly from the SSD, INT8 KV, 262,144 ctx, prompt lookup off.
#                     Exactly the configuration of the 6/6 frozen SWE-bench run (28.1 min).
#   q4kxl-0177        higher-fidelity general-purpose alternative: UD-Q4_K_XL with the same engine and settings (6/6, 42.6 min)
#   max-intelligence  maximum numerical fidelity: custom Q6_K + BF16, Strata 0.1.74 (512 MiB VRAM reserve: dedicated GPU)
#   max-context       custom Q6 + BF16 at 1,048,576 tokens (q4_0 KV)
# Rollback: win_serve-legacy-pr7774.sh is the previous launcher, unchanged (UD-Q4_K_XL, Strata PR #7774 engine ac85058 and its
# serving layer, IQ4_NL Engram in RAM, 2026-12-07 MTP depth 2):
#   bash F:/q4lab/win_serve-legacy-pr7774.sh NAME F:/q4lab/art/q4kxl "" [port]
# Calling this script with the old arguments (a model directory as the second argument) forwards to it.
LAB=${QWEN4_LAB_ROOT:-F:/q4lab}
if [ -n "$2" ] && [ -d "$2" ]; then exec bash "$LAB/win_serve-legacy-pr7774.sh" "$@"; fi
PROFILE=${1:-gsq-fast}; PORT=${2:-8097}

stop_port() {   # the serve/server.py process(es) for this port (venv launcher + interpreter) and their engine children
  powershell -NoProfile -Command "\$s = @(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | ? { \$_.CommandLine -like '*serve/server.py*--port $1*' }); foreach (\$p in \$s) { Get-CimInstance Win32_Process -Filter \"ParentProcessId=\$(\$p.ProcessId)\" | % { Stop-Process -Id \$_.ProcessId -Force -ErrorAction SilentlyContinue } }; foreach (\$p in \$s) { Stop-Process -Id \$p.ProcessId -Force -ErrorAction SilentlyContinue }; \$s.Count"
}

n=$(stop_port $PORT | tr -d '\r')
[ "${n:-0}" != 0 ] && echo "stopped the server on port $PORT ($n processes)"
for i in $(seq 1 30); do curl -s -m 1 http://127.0.0.1:$PORT/health >/dev/null || break; sleep 1; done
[ "$PROFILE" = stop ] && exit 0
left=$(powershell -NoProfile -Command "(Get-Process strata -ErrorAction SilentlyContinue | Measure-Object).Count" | tr -d '\r')
[ "${left:-0}" != 0 ] && echo "warning: $left strata engine process(es) still running (another port?) - the GPU may not fit a second model"
exec bash "$LAB/maxq/serve_profile.sh" "$PROFILE" "$PORT"
