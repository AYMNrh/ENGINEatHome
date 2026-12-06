#!/bin/bash
# usage (inside kgpu, which stops the gateway and always restores it (default qwen4-256k) afterwards):
#   kgpu.sh ~/llm/q4lab/strata/k_mag_hold.sh [max_hours]
# Runs `magnitude serve` (CLI 0.3.17, ~/.magnitude) with the GPU to itself until ~/llm/q4lab/mag.stop appears or
# max_hours pass, so the Magnitude benchmark can be driven step by step over ssh. RAM watchdog as in k_strata_run.sh.
H=$HOME/llm/q4lab; M=$HOME/.magnitude/bin/magnitude; MAXH=${1:-5}
cd $H; mkdir -p logs; rm -f mag.stop
LOG=logs/magnitude-serve-$(date +%Y%m%d-%H%M%S).log
echo "=== magnitude hold $(date +%T) max ${MAXH}h, log $LOG"
$M serve > $LOG 2>&1 &
SP=$!
echo $SP > mag.pid
for i in $(seq 1 120); do $M status 2>/dev/null | grep -q "Runtime *Ready" && break; kill -0 $SP 2>/dev/null || break; sleep 2; done
$M status
( while kill -0 $SP 2>/dev/null; do a=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    if [ "$a" -lt "${MEMGUARD_MIB:-2048}" ]; then echo "MEMGUARD: MemAvailable ${a} MiB -> stopping magnitude $(date +%T)" | tee -a logs/magnitude.memguard
      $M models stop >/dev/null 2>&1; sleep 5; for c in $(ps -o pid= --ppid $SP); do kill $c; done; kill $SP; fi; sleep 2; done ) &
end=$(( $(date +%s) + MAXH * 3600 ))
while kill -0 $SP 2>/dev/null && [ ! -f mag.stop ] && [ $(date +%s) -lt $end ]; do sleep 5; done
echo "=== stopping magnitude $(date +%T)"
tree() { local p=$1; echo $p; for c in $(ps -o pid= --ppid $p); do tree $c; done; }
TREE=$(tree $SP)   # serve and every process it started (the inference engine), by PID only
$M models stop >/dev/null 2>&1
kill $SP 2>/dev/null; for i in $(seq 1 60); do kill -0 $SP 2>/dev/null || break; sleep 1; done; kill -9 $SP 2>/dev/null
sleep 3; for p in $TREE; do kill -0 $p 2>/dev/null && { echo "leftover pid $p: $(ps -o comm= -p $p)"; kill -9 $p; }; done
rm -f mag.pid
echo "=== end magnitude hold $(date +%T) vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
