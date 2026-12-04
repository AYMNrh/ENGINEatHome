#!/bin/bash
# 200 W thermal soak: the best config under sustained agent load for ~15 min; watchdog drops to 175 W at 83 C.
H=$HOME/llm/q4lab; cd $H
sudo -n prlimit --pid $$ --memlock=unlimited:unlimited
export PYTHONPATH=$H/strata-pr7774/terminal
NAME=SOAK-200W
./svenv/bin/python strata/mkcfg.py logs/$NAME.json $NAME --expert-cache auto --prefill 4096 --max-context 262144 --yarn-orig-ctx 1048576 --kv int8 --kv-resident 20480 --vram-reserve-mib 512 --ple-io ram --resident-experts --spec 3 --mtp-q4 all > logs/$NAME.args
./svenv/bin/python strata-pr7774/terminal/serve/server.py --engine strata --config logs/$NAME.json --port 8097 --tokenizer $H/models/iq4xs/pack-trunk40/tokenizer > logs/$NAME.server.log 2>&1 &
SP=$!
for i in $(seq 1 240); do curl -s -m 2 http://127.0.0.1:8097/v1/models | grep -q '"id"' && break; sleep 3; done
EP=$(pgrep -f "build-sm75/strata --" | head -1)
sudo -n nvidia-smi -pl 200 >/dev/null && echo "=== soak at 200 W $(date +%T)"
( while kill -0 $SP 2>/dev/null; do nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,clocks.sm,clocks_throttle_reasons.active --format=csv,noheader >> logs/$NAME.temps.csv; t=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits); [ "$t" -ge 83 ] && { sudo -n nvidia-smi -pl 175 >/dev/null; echo "WATCHDOG ${t}C"; }; sleep 5; done ) &
for r in 1 2 3; do ./svenv/bin/python q4bench.py --url http://127.0.0.1:8097 --label $NAME-r$r --out results/soak.jsonl --corpus $H/strata-pr7774/engine/src --depths 32768 --gen 1024 --agent --agent-turns 10 --agent-chunk 3000 --agent-gen 4096 --pid $EP --disk sda | grep -E '"kind"' | cut -c1-200; done
sudo -n nvidia-smi -pl 175 >/dev/null; echo "restored 175 W $(date +%T)"
python3 - <<PY
import csv
rows=[r for r in csv.reader(open('logs/$NAME.temps.csv')) if len(r)>=4]
t=[float(r[1]) for r in rows]; p=[float(r[2].split()[0]) for r in rows]
print('samples',len(t),'temp max',max(t),'temp last-5min mean',round(sum(t[-60:])/len(t[-60:]),1),'power mean',round(sum(p)/len(p),1))
PY
kill $SP; sleep 10; kill -9 $SP 2>/dev/null; kill $EP 2>/dev/null
