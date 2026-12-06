#!/bin/bash
# usage (inside kgpu): k_rt_run.sh NAME RUNTIME_DIR DEPTHS "<extra engine args, appended: last flag wins>" [q4bench args]
# Runs the production qwen4-256k Strata config (serving/strata/strata-qwen4-256k.json) on another runtime:
#   RUNTIME_DIR/strata or RUNTIME_DIR/bin/strata as the engine, RUNTIME_DIR/terminal as the serving layer,
#   the production runtime's venv. Port 8097; RAM watchdog as in k_strata_run.sh.
H=$HOME/llm/q4lab; NAME=$1; RT=$2; DEPTHS=$3; EXTRA=$4; shift 4
PY=$HOME/llm/runtimes/strata-qwen4-ac85058/venv/bin/python
cd $H; mkdir -p logs results
sudo -n prlimit --pid $$ --memlock=unlimited:unlimited && echo "memlock: $(ulimit -l)"
[ "$(ulimit -l)" = unlimited ] || { echo "MEMLOCK NOT RAISED - refusing to run (the engram would not be locked)"; exit 3; }
EXE=$RT/bin/strata; [ -x $EXE ] || EXE=$RT/strata
$PY - "$NAME" "$RT" "$EXE" "$EXTRA" <<'PY'
import json, os, sys
from pathlib import Path
name, rt, exe, extra = sys.argv[1:5]
root = Path.home() / 'llm'
config = Path(os.environ.get('QWEN4_SERVER_CONFIG', root / 'serving/strata-qwen4-256k.runtime.json'))
c = json.loads(config.read_text())
c.update(exe=exe, cwd=rt + '/terminal', port=8097, model_name='qwen4-35b-a3b', display_name=name,
         log=str(root / 'q4lab/logs' / f'{name}.engine.log'))
c['args'] = c['args'] + extra.split()
Path(f'logs/{name}.json').write_text(json.dumps(c, indent=1) + '\n')
print('engine', exe, '| extra:', extra or '(none)')
PY
echo "=== $NAME $(date +%T) depths=$DEPTHS"
export PYTHONPATH=$RT/terminal PYTHONDONTWRITEBYTECODE=1
TOK=$($PY -c "import json;print(json.load(open('logs/$NAME.json'))['tokenizer'])")
$PY $RT/terminal/serve/server.py --engine strata --config logs/$NAME.json --host 127.0.0.1 --port 8097 --tokenizer $TOK > logs/$NAME.server.log 2>&1 &
SP=$!
ok=0; for i in $(seq 1 240); do curl -s -m 2 http://127.0.0.1:8097/health | grep -q '"loaded": *true' && curl -s -m 2 http://127.0.0.1:8097/v1/models | grep -q '"id"' && { ok=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 3; done
EP=$(pgrep -P $SP | head -1)
echo "ready=$ok after $((i*3))s  engine_pid=$EP ($(ps -o comm= -p $EP 2>/dev/null))  vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader) rss=$(ps -o rss= -p $EP 2>/dev/null | awk '{printf "%.1fG",$1/1e6}')"
grep -a -iE "expert cache [0-9]|PLE table|KV streaming|locked|mtp|draft layer|version|0\.1\.7" logs/$NAME.engine.log 2>/dev/null | head -12 | cut -c1-200
( while kill -0 $SP 2>/dev/null; do a=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo); if [ "$a" -lt "${MEMGUARD_MIB:-2048}" ]; then echo "MEMGUARD: MemAvailable ${a} MiB -> stopping the engine" | tee -a logs/$NAME.memguard; kill $SP; sleep 5; [ -n "$EP" ] && kill -9 $EP 2>/dev/null; fi; sleep 2; done ) &
if [ $ok = 1 ]; then
  $PY $H/q4bench.py --url http://127.0.0.1:8097 --label $NAME --out results/strata-v074.jsonl --corpus $H/strata-pr7774/engine/src --depths $DEPTHS --pid $EP --disk sda "$@"
  echo "--- engine stats tail"; grep -a -iE "hit rate|accept|tok/s" logs/$NAME.engine.log | tail -6 | cut -c1-200
else echo "LOAD_FAILED"; tail -25 logs/$NAME.server.log | cut -c1-230; tail -15 logs/$NAME.engine.log 2>/dev/null | cut -c1-230; fi
kill $SP 2>/dev/null; for i in $(seq 1 30); do kill -0 $SP 2>/dev/null || break; sleep 1; done; kill -9 $SP 2>/dev/null; [ -n "$EP" ] && kill $EP 2>/dev/null
sleep 5; echo "=== end $NAME $(date +%T) vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
