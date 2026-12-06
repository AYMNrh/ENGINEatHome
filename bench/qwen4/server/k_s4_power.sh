#!/bin/bash
# Power scaling on the stable server config (S3: IQ4_XS, Q5_1 engram locked, resident experts, compact MTP 2).
# 175 -> 200 -> 225 -> 250 W (stock default; the modded card's VRAM temperature cannot be read, so nothing above 250).
# Watchdog: GPU >= 83 C sets 175 W and stops the ladder. The guard restarts the gateway afterwards, whose ExecStartPre sets 175 W.
H=$HOME/llm/q4lab; cd $H; mkdir -p logs results
sudo -n prlimit --pid $$ --memlock=unlimited:unlimited
export PYTHONPATH=$H/strata-pr7774/terminal Q4PLE=$H/models/engram/engram-Q5_1.gguf_file
NAME=S4-power
./svenv/bin/python strata/mkcfg.py logs/$NAME.json $NAME --expert-cache auto --prefill 4096 --max-context 270336 --kv int8 --vram-reserve-mib 512 --ple-io ram --resident-experts --spec 2 --mtp-q4 all --stats > logs/$NAME.args
./svenv/bin/python strata-pr7774/terminal/serve/server.py --engine strata --config logs/$NAME.json --port 8097 --tokenizer $H/models/iq4xs/pack-trunk40/tokenizer > logs/$NAME.server.log 2>&1 &
SP=$!
for i in $(seq 1 240); do curl -s -m 2 http://127.0.0.1:8097/v1/models | grep -q '"id"' && break; sleep 3; done
EP=$(pgrep -f "build-sm75/strata --" | head -1); echo "ready engine=$EP"
( while kill -0 $SP 2>/dev/null; do t=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits); if [ "$t" -ge 83 ]; then sudo -n nvidia-smi -pl 175 >/dev/null; echo "WATCHDOG: ${t}C -> 175 W" | tee -a logs/$NAME.watchdog; touch logs/$NAME.hot; fi; sleep 2; done ) &
WD=$!
for PL in 175 200 225 250; do
  [ -f logs/$NAME.hot ] && { echo "stopped: thermal"; break; }
  sudo -n nvidia-smi -pl $PL > /dev/null && echo "=== power limit $PL W $(date +%T)"
  sleep 20
  ./svenv/bin/python q4bench.py --url http://127.0.0.1:8097 --label $NAME-${PL}W --out results/power.jsonl --corpus $H/strata-pr7774/engine/src --depths 4096,32768 --gen 1024 --pid $EP --disk sda
done
sudo -n nvidia-smi -pl 175 > /dev/null; echo "restored 175 W"
kill $WD 2>/dev/null; kill $SP; for i in $(seq 1 30); do kill -0 $SP 2>/dev/null || break; sleep 1; done; kill -9 $SP 2>/dev/null; kill $EP 2>/dev/null
echo "=== end $NAME $(date +%T)"
