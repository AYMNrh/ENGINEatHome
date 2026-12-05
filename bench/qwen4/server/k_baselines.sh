#!/bin/bash
# Existing production profiles, launched with their exact gateway argv (port changed to 8094), same q4bench workload.
H=$HOME/llm/q4lab; cd $H; mkdir -p logs results
for PROF in ${PROFILES:-inkling-obliterated}; do
  while ss -ltn | grep -q ":8094 "; do echo "port 8094 busy, waiting"; sleep 5; done
  ARGV=$(python3 - "$PROF" <<'PY'
import json,shlex,sys
from pathlib import Path
p=json.load((Path.home() / 'llm/serving/config.json').open())['profiles'][sys.argv[1]]
a=list(p['argv'])
for flag in ('--port',):
    if flag in a: a[a.index(flag)+1]='8094'
a=[x for x in a if x!='--log-disable']
print(' '.join(shlex.quote(x) for x in a))
PY
)
  echo "=== baseline $PROF $(date +%T)"; echo "$ARGV" | cut -c1-400
  bash -c "exec $ARGV" > logs/base-$PROF.log 2>&1 &
  SP=$!
  ok=0; for i in $(seq 1 200); do curl -s -m 2 http://127.0.0.1:8094/health | grep -q ok && { ok=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 3; done
  echo "ready=$ok vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
  [ $ok = 1 ] && ./svenv/bin/python q4bench.py --url http://127.0.0.1:8094 --label base-$PROF --out results/baselines.jsonl --corpus $H/strata-pr7774/engine/src --depths 4096,32768,131072 --pid $SP --disk sda --effort-off ${EFFORT_OFF:-none} --tools --agent --agent-turns 8 --agent-chunk 3000
  kill $SP; for i in $(seq 1 30); do kill -0 $SP 2>/dev/null || break; sleep 1; done; kill -9 $SP 2>/dev/null; sleep 4
done
echo BASELINES_DONE
