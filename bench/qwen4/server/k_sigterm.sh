#!/bin/bash
# Does SIGTERM to server.py alone stop the Strata engine child and free the GPU? (gateway semantics: TERM, 20 s, KILL)
H=$HOME/llm/q4lab; cd $H
sudo -n prlimit --pid $$ --memlock=unlimited:unlimited
export PYTHONPATH=$H/strata-pr7774/terminal
./svenv/bin/python strata/mkcfg.py logs/SIGT.json SIGT --expert-cache auto --prefill 4096 --max-context 262144 --yarn-orig-ctx 1048576 --kv int8 --kv-resident 20480 --vram-reserve-mib 512 --ple-io ram --resident-experts --spec 3 --mtp-q4 all > /dev/null
./svenv/bin/python strata-pr7774/terminal/serve/server.py --engine strata --config logs/SIGT.json --port 8097 --tokenizer $H/models/iq4xs/pack-trunk40/tokenizer > logs/SIGT.server.log 2>&1 &
SP=$!
for i in $(seq 1 240); do curl -s -m 2 http://127.0.0.1:8097/health | grep -q . && curl -s -m 2 http://127.0.0.1:8097/v1/models | grep -q '"id"' && break; sleep 3; done
EP=$(pgrep -f "build-sm75/strata --" | head -1)
echo "ready server=$SP engine=$EP vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader) health=$(curl -s -m 2 http://127.0.0.1:8097/health | head -c 150) slots=$(curl -s -m 2 http://127.0.0.1:8097/slots | head -c 150)"
kill -TERM $SP; t0=$(date +%s)
for i in $(seq 1 40); do kill -0 $SP 2>/dev/null || break; sleep 0.5; done
echo "server exited after $(( $(date +%s)-t0 ))s: $(kill -0 $SP 2>/dev/null && echo NO || echo yes)"
for i in $(seq 1 40); do kill -0 $EP 2>/dev/null || break; sleep 0.5; done
echo "engine gone: $(kill -0 $EP 2>/dev/null && echo NO-still-running || echo yes) after $(( $(date +%s)-t0 ))s; vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
kill -9 $EP 2>/dev/null; true
