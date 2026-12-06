#!/bin/bash
# usage (inside kgpu): k_strata_run.sh NAME DEPTHS "<engine args>" [q4bench extra args]
H=$HOME/llm/q4lab; NAME=$1; DEPTHS=$2; EARGS=$3; shift 3
cd $H; mkdir -p logs results
sudo -n prlimit --pid $$ --memlock=unlimited:unlimited && echo "memlock: $(ulimit -l)"
[ "$(ulimit -l)" = unlimited ] || { echo "MEMLOCK NOT RAISED - refusing to run (the engram would not be locked)"; exit 3; }
export PYTHONPATH=$H/strata-pr7774/terminal
./svenv/bin/python strata/mkcfg.py logs/$NAME.json $NAME $EARGS > logs/$NAME.args
echo "=== $NAME $(date +%T) depths=$DEPTHS :: $(cat logs/$NAME.args)"
./svenv/bin/python $H/strata-pr7774/terminal/serve/server.py --engine strata --config logs/$NAME.json --port 8097 \
    --tokenizer $(./svenv/bin/python -c "import json;print(json.load(open('logs/$NAME.json'))['tokenizer'])") > logs/$NAME.server.log 2>&1 &
SP=$!
ok=0; for i in $(seq 1 240); do curl -s -m 2 http://127.0.0.1:8097/v1/models | grep -q '"id"' && { ok=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 3; done
EP=$(pgrep -P $SP -f build-sm75/strata | head -1); [ -z "$EP" ] && EP=$(pgrep -f "build-sm75/strata --" | head -1)
echo "ready=$ok after $((i*3))s  engine_pid=$EP  vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader) rss=$(ps -o rss= -p $EP 2>/dev/null | awk '{printf "%.1fG",$1/1e6}')"
grep -a -iE "expert cache|expert-cache|slots|resident|ple|pinned|arena|vram|kv |placement|mtp|draft" logs/$NAME.engine.log logs/$NAME.server.log 2>/dev/null | grep -viE "warn.*deprecat" | head -40 | cut -c1-230
# RAM watchdog: protect the rest of the server (Home Assistant, gateway) - stop this engine if MemAvailable < MEMGUARD_MIB
( while kill -0 $SP 2>/dev/null; do a=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo); if [ "$a" -lt "${MEMGUARD_MIB:-2048}" ]; then echo "MEMGUARD: MemAvailable ${a} MiB -> stopping the engine" | tee -a logs/$NAME.memguard; kill $SP; sleep 5; kill -9 $EP 2>/dev/null; fi; sleep 2; done ) &
if [ $ok = 1 ]; then
  curl -s -m 300 http://127.0.0.1:8097/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"A bat and a ball cost 1.10 total; the bat costs 1.00 more than the ball. What does the ball cost? Answer briefly."}],"max_tokens":400,"temperature":0}' | python3 -c "import json,sys;d=json.load(sys.stdin);m=d['choices'][0]['message'];print('SMOKE:',repr((m.get('content') or '')[:200]),'| reasoning chars',len(m.get('reasoning_content') or ''),'| usage',d.get('usage'))"
  ./svenv/bin/python $H/q4bench.py --url http://127.0.0.1:8097 --label $NAME --out results/strata.jsonl --corpus $H/strata-pr7774/engine/src --depths $DEPTHS --pid $EP --disk sda "$@"
  echo "--- engine stats tail"; grep -a -iE "hit|stage|attn|qsa|accept|tok/s|pcie|miss" logs/$NAME.engine.log | tail -25 | cut -c1-230
else echo "LOAD_FAILED"; tail -25 logs/$NAME.server.log | cut -c1-230; tail -15 logs/$NAME.engine.log 2>/dev/null | cut -c1-230; fi
kill $SP 2>/dev/null; for i in $(seq 1 30); do kill -0 $SP 2>/dev/null || break; sleep 1; done; kill -9 $SP 2>/dev/null; [ -n "$EP" ] && kill $EP 2>/dev/null
sleep 3; echo "=== end $NAME $(date +%T) vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
