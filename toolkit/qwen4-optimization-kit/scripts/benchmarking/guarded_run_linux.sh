#!/bin/bash
# Guarded benchmark runner for Linux (from the 2026-12-09 server campaign; the version that fixed the runtime-KLD swap incident).
# One server start per call: optional correctness gate, q4bench depths (per request VRAM, engine RSS, system RAM, disk reads,
# power, PCIe), optional HOLD (keep serving on 127.0.0.1:$PORT until $WORK/release.<NAME> appears), then optional runtime KLD.
#
# usage: RT=<strata runtime dir> BASE_CONFIG=<rendered profile .json> CORPUS=<source tree> guarded_run_linux.sh NAME DEPTHS [extra engine args]
#   RT          folder made by install_strata.py (engine at $RT/engine/.../strata; python $RT/venv/bin/python; terminal $RT/src/terminal)
#   BASE_CONFIG a config rendered by scripts/launch/render_profile.py (its exe/cwd/args are the starting point)
#   CORPUS      a source tree q4bench builds prompts from (e.g. $RT/src/engine/src)
#   WORK        output folder (default ./guarded-runs): logs/, results/
#   Overrides on top of BASE_CONFIG: PACK, NATIVE, DENSE_GGUF, TOKDIR (model files), SPEC (--spec; 3 = MTP depth 2),
#   SD (--suffix-draft; 0 = prompt lookup off), KVRES (--kv-resident; 0 = whole KV in VRAM), KV (--kv), PREFILL (--prefill),
#   RESERVE (--vram-reserve-mib), BF16TC=1 (STRATA_BF16_TC=1), CORRECT=1 (+CORRECT_ARGS), NOBENCH=1, QB_ARGS (extra
#   q4bench args, e.g. "--tools --agent ..."), KLD_CHUNKS=0,1,... with KLD_BASE=<llama.cpp KLD base file>, HOLD=minutes, PORT.
# Run it under whatever pauses your production service (it must own the GPU); it never touches other services.
#
# Memory safety (2026-12-09 fix: the IQ3_S runtime-KLD step loaded a second engine next to the still-resident benchmark
# server and swapped ~30 GB for 66 min):
#   * Only one model is ever resident. A KLD-only call (NOBENCH=1, no CORRECT, no HOLD) never starts the server; otherwise
#     the server is stopped and RELEASED before KLD: no `strata` process left, GPU memory back to idle (<= VRAM_IDLE_MIB)
#     and MemAvailable >= the stopped engine's measured peak RSS + KLD_MARGIN_MIB (or KLD_BUDGET_MIB when nothing ran).
#     If release is not confirmed within RELEASE_TIMEOUT s the KLD step is refused (KLD_REFUSED, exit 5).
#   * Pre-load budget: the server is started only with no other `strata` process, an idle GPU and
#     MemAvailable >= LOAD_BUDGET_MIB (PRELOAD_REFUSED, exit 4).
#   * Guards on the server and on the KLD process group: MemAvailable < MEMGUARD_MIB, more than SWAP_GUARD_MIB swapped out
#     within SWAP_WINDOW s, or more than SWAP_TOTAL_MIB swapped out since the guard started, stops the workload
#     (MEMGUARD / SWAPGUARD lines; KLD_ABORTED, exit 6). The incident averaged ~440 MiB per 60 s; clean runs swap out < 10 MiB.
#   * Fail-safe cleanup: an EXIT/INT/TERM trap always kills the KLD process group, the server, the engine and the watchers.
NAME=${1:?usage: guarded_run_linux.sh NAME DEPTHS [extra engine args]}; DEPTHS=$2; EXTRA=$3
RT=${RT:?set RT to the Strata runtime folder}; PY=${PY:-$RT/venv/bin/python}; PORT=${PORT:-8097}
BASE_CONFIG=${BASE_CONFIG:?set BASE_CONFIG to a rendered profile json}; export BASE_CONFIG
K=$(cd "$(dirname "$0")" && pwd); G=${WORK:-$PWD/guarded-runs}; mkdir -p $G; G=$(cd $G && pwd); export G
LOAD_BUDGET_MIB=${LOAD_BUDGET_MIB:-24576}; KLD_BUDGET_MIB=${KLD_BUDGET_MIB:-24576}; KLD_MARGIN_MIB=${KLD_MARGIN_MIB:-2048}
VRAM_IDLE_MIB=${VRAM_IDLE_MIB:-1024}; RELEASE_TIMEOUT=${RELEASE_TIMEOUT:-120}; MEMGUARD_MIB=${MEMGUARD_MIB:-2048}
SWAP_GUARD_MIB=${SWAP_GUARD_MIB:-128}; SWAP_WINDOW=${SWAP_WINDOW:-60}; SWAP_TOTAL_MIB=${SWAP_TOTAL_MIB:-1024}
KLD_BASE=${KLD_BASE:-}
mkdir -p $G/logs $G/results $G/kld; rm -f $G/logs/$NAME.memguard
sudo -n prlimit --pid $$ --memlock=unlimited:unlimited 2>/dev/null   # optional: needs passwordless sudo; otherwise run `ulimit -l unlimited` as root first
[ "$(ulimit -l)" = unlimited ] || { echo "MEMLOCK NOT RAISED - refusing to run (the engram would not be locked)"; exit 3; }
EXE=${EXE:-$(python3 -c "import json;print(json.load(open('$BASE_CONFIG'))['exe'])")}

avail_mib() { awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo; }
vram_mib() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '; }
swapout() { awk '/^pswpout/{print $2}' /proc/vmstat; }
engines() { pgrep -x strata | tr '\n' ' '; }          # every Strata engine process (comm name), ours or not

SP=; EP=; KP=; WATCHERS=
stop_server() {   # idempotent: server wrapper, then its engine; TERM first, KILL after a grace period
  [ -n "$SP" ] && { kill $SP 2>/dev/null; for i in $(seq 1 30); do kill -0 $SP 2>/dev/null || break; sleep 1; done; kill -9 $SP 2>/dev/null; }
  [ -n "$EP" ] && { kill $EP 2>/dev/null; for i in $(seq 1 20); do kill -0 $EP 2>/dev/null || break; sleep 1; done; kill -9 $EP 2>/dev/null; }
  SP=; EP=
}
stop_kld() { [ -n "$KP" ] && { kill -TERM -- -$KP 2>/dev/null; sleep 3; kill -9 -- -$KP 2>/dev/null; }; KP=; }
cleanup() { stop_kld; stop_server; [ -n "$WATCHERS" ] && kill $WATCHERS 2>/dev/null; WATCHERS=; }
trap cleanup EXIT; trap 'echo "SIGNAL: cleaning up"; exit 130' INT TERM

released() {      # released NEED_MIB: wait until no engine, idle GPU and enough MemAvailable; 0 = released
  local need=$1 t0=$(date +%s)
  while :; do
    local e=$(engines) v=$(vram_mib) a=$(avail_mib)
    if [ -z "$e" ] && [ "$v" -le $VRAM_IDLE_MIB ] && [ "$a" -ge "$need" ]; then
      echo "RELEASED after $(( $(date +%s)-t0 ))s: engines none, VRAM ${v} MiB, MemAvailable ${a} MiB (need ${need})"; return 0; fi
    if [ $(( $(date +%s)-t0 )) -ge $RELEASE_TIMEOUT ]; then
      echo "NOT RELEASED after ${RELEASE_TIMEOUT}s: engines [${e}], VRAM ${v} MiB (idle <= $VRAM_IDLE_MIB), MemAvailable ${a} MiB (need ${need})"; return 1; fi
    sleep 2
  done
}

guard() {         # guard TAG KILLCMD...: background watcher; runs KILLCMD on low MemAvailable or sustained swap-out
  local tag=$1; shift
  ( local n=$(( SWAP_WINDOW / 2 )) hist=() lim=$(( SWAP_GUARD_MIB * 256 )) tot=$(( SWAP_TOTAL_MIB * 256 )) s0=$(swapout)
    while :; do
      a=$(avail_mib); s=$(swapout); hist+=("$s"); [ ${#hist[@]} -gt $n ] && hist=("${hist[@]:1}")
      why=; [ "$a" -lt $MEMGUARD_MIB ] && why="MEMGUARD: MemAvailable ${a} MiB < $MEMGUARD_MIB"
      [ -z "$why" ] && [ $(( s - hist[0] )) -gt $lim ] && why="SWAPGUARD: $(( (s - hist[0]) / 256 )) MiB swapped out in ${SWAP_WINDOW}s (> $SWAP_GUARD_MIB)"
      [ -z "$why" ] && [ $(( s - s0 )) -gt $tot ] && why="SWAPGUARD: $(( (s - s0) / 256 )) MiB swapped out since start (> $SWAP_TOTAL_MIB)"
      if [ -n "$why" ]; then echo "$why -> stopping $tag" | tee -a $G/logs/$NAME.memguard; "$@"; exit 0; fi
      sleep 2
    done ) &
  WATCHERS="$WATCHERS $!"
}

$PY - "$NAME" "$RT" "$EXE" "$EXTRA" <<'PY'
import json, os, sys
name, rt, exe, extra = sys.argv[1:5]
G = os.environ['G']
c = json.load(open(os.environ['BASE_CONFIG']))
c.update(exe=exe, port=int(os.environ.get('PORT', 8097)), model_name='qwen4-35b-a3b', display_name=name,
         log=f'{G}/logs/{name}.engine.log')
c.pop('python', None)
a = c['args']; E = os.environ
def put(flag, val):
    if flag in a: a[a.index(flag) + 1] = val
    else: a.extend([flag, val])
if E.get('PACK'): put('--pack', E['PACK'])
if E.get('NATIVE'): put('--native', E['NATIVE']); put('--native-dense-gguf', E['NATIVE'])
if E.get('DENSE_GGUF'): put('--native-dense-gguf', E['DENSE_GGUF'])
if E.get('TOKDIR'): c['tokenizer'] = E['TOKDIR']
for env, flag in (('SPEC', '--spec'), ('KVRES', '--kv-resident'), ('KV', '--kv'), ('PREFILL', '--prefill'),
                  ('RESERVE', '--vram-reserve-mib'), ('SD', '--suffix-draft')):
    if E.get(env, '') != '': put(flag, E[env])
if E.get('BF16TC') == '1': c.setdefault('env', {})['STRATA_BF16_TC'] = '1'
c['args'] = a + extra.split()
json.dump(c, open(f'{G}/logs/{name}.json', 'w'), indent=1)
print('engine', exe, '| args:', ' '.join(c['args']), '| env:', c.get('env'))
PY
echo "=== $NAME $(date +%T) depths=$DEPTHS"
TERMINAL=$($PY -c "import json;print(json.load(open('$G/logs/$NAME.json'))['cwd'])")
export PYTHONPATH=$TERMINAL PYTHONDONTWRITEBYTECODE=1
TOK=$($PY -c "import json;print(json.load(open('$G/logs/$NAME.json'))['tokenizer'])")
V0=$(awk '/^pswpin|^pswpout/{printf "%s ",$2}' /proc/vmstat); D0=$(awk '$3=="sda"{print $6, $10}' /proc/diskstats); t0=$(date +%s)
SERVE=1; [ "${NOBENCH:-0}" = 1 ] && [ "${CORRECT:-0}" != 1 ] && [ -z "${HOLD:-}" ] && SERVE=0
ok=0; rc=0; PEAK_RSS_MIB=
if [ $SERVE = 1 ]; then
  released $LOAD_BUDGET_MIB || { echo "PRELOAD_REFUSED: memory or GPU not free - not starting $NAME"; exit 4; }
  $PY $TERMINAL/serve/server.py --engine strata --config $G/logs/$NAME.json --host 127.0.0.1 --port $PORT --tokenizer $TOK > $G/logs/$NAME.server.log 2>&1 &
  SP=$!
  for i in $(seq 1 300); do curl -s -m 2 http://127.0.0.1:$PORT/health | grep -q '"loaded": *true' && curl -s -m 2 http://127.0.0.1:$PORT/v1/models | grep -q '"id"' && { ok=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 3; done
  EP=$(pgrep -P $SP | head -1)
  echo "ready=$ok after $(( $(date +%s)-t0 ))s  engine_pid=$EP  vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader) rss=$(ps -o rss= -p $EP 2>/dev/null | awk '{printf "%.1fG",$1/1e6}') power_limit=$(nvidia-smi --query-gpu=power.limit --format=csv,noheader)"
  grep -a -iE "expert cache [0-9]|KV streaming|resident|complement|locked|free with|session is up|cells" $G/logs/$NAME.engine.log 2>/dev/null | head -14 | cut -c1-230
  guard server stop_server
  ( while kill -0 $SP 2>/dev/null; do echo "$(date +%s) $(nvidia-smi --query-gpu=memory.used,power.draw --format=csv,noheader,nounits | tr -d ' ') $(awk '/MemAvailable/{printf "%d",$2/1024}' /proc/meminfo) $(ps -o rss= -p $EP 2>/dev/null) $(awk '/^pswpin|^pswpout/{printf "%s ",$2}' /proc/vmstat)$(awk '$3=="sda"{print $6, $10}' /proc/diskstats)"; sleep 2; done > $G/logs/$NAME.telemetry ) &
  WATCHERS="$WATCHERS $!"
fi
gate=1
if [ $ok = 1 ] && [ "${CORRECT:-0}" = 1 ]; then
  echo "--- correctness $(date +%T)"
  $PY -I $K/correctness.py --url http://127.0.0.1:$PORT --label $NAME --out $G/results/correct.jsonl --qeval-dir $K ${CORRECT_ARGS:-} > $G/logs/$NAME.correct.out 2>&1 || gate=0
  grep -E '"(fence_answers|fence_code_pass|fence_empty_by_cause|multi_ok|result_ok|stream_identical|stream_real_diffs|parser_failures|gate_pass)"|IF [0-9]' $G/logs/$NAME.correct.out | tr -s ' ' | head -12
  [ $gate = 0 ] && echo "CORRECTNESS GATE FAILED (timing still runs; recorded)"
fi
if [ $ok = 1 ] && [ "${NOBENCH:-0}" != 1 ] && [ -n "$DEPTHS" ]; then
  $PY $K/q4bench.py --url http://127.0.0.1:$PORT --label $NAME --out $G/results/q4bench.jsonl --corpus ${CORPUS:?set CORPUS} --depths $DEPTHS --pid $EP --disk ${DISK:-sda} ${QB_ARGS:-}
  echo "--- engine stats tail"; grep -a -iE "hit rate|prompt .* tokens = " $G/logs/$NAME.engine.log | tail -10 | cut -c1-220
fi
if [ $ok = 1 ] && [ -n "${HOLD:-}" ]; then
  echo "HOLD_READY $NAME $(date +%s)" | tee $G/hold.$NAME
  end=$(( $(date +%s) + HOLD * 60 )); while [ $(date +%s) -lt $end ] && [ ! -f $G/release.$NAME ] && kill -0 $SP 2>/dev/null; do sleep 5; done
  echo "HOLD_END $NAME $(date +%T) released=$([ -f $G/release.$NAME ] && echo yes || echo no) alive=$(kill -0 $SP 2>/dev/null && echo yes || echo no)"
  rm -f $G/hold.$NAME
fi
if [ $SERVE = 1 ]; then
  [ $ok != 1 ] && { echo "LOAD_FAILED"; rc=2; tail -25 $G/logs/$NAME.server.log | cut -c1-230; tail -15 $G/logs/$NAME.engine.log 2>/dev/null | cut -c1-230; }
  stop_server; kill $WATCHERS 2>/dev/null; WATCHERS=
  PEAK_RSS_MIB=$(awk '{if($4+0>r)r=$4+0} END{printf "%d", r/1024}' $G/logs/$NAME.telemetry 2>/dev/null)
fi
if [ -n "${KLD_CHUNKS:-}" ] && { [ $SERVE = 0 ] || [ $ok = 1 ]; }; then
  need=$KLD_BUDGET_MIB; [ -n "$PEAK_RSS_MIB" ] && [ "$PEAK_RSS_MIB" -gt 0 ] && need=$(( PEAK_RSS_MIB + KLD_MARGIN_MIB ))
  echo "--- runtime KLD $(date +%T): one model resident at a time; need MemAvailable >= ${need} MiB"
  if ! released $need; then
    echo "KLD_REFUSED: memory not released - runtime KLD not started"; rc=5
  else
    S0=$(swapout)
    setsid $PY -I $K/runtime_kld.py --base ${KLD_BASE:?set KLD_BASE} --config $G/logs/$NAME.json --chunks $KLD_CHUNKS --work $G/kld/work \
       --label rt-$NAME --out $G/results/runtime_kld.jsonl > $G/logs/$NAME.kld.out 2>&1 &
    KP=$!
    guard kld stop_kld
    ( while kill -0 $KP 2>/dev/null; do echo "$(date +%s) $(nvidia-smi --query-gpu=memory.used,power.draw --format=csv,noheader,nounits | tr -d ' ') $(avail_mib) $(swapout)"; sleep 2; done > $G/logs/$NAME.kld.telemetry ) &
    WATCHERS="$WATCHERS $!"
    wait $KP; krc=$?; KP=
    kill $WATCHERS 2>/dev/null; WATCHERS=
    tail -2 $G/logs/$NAME.kld.out
    grep -q -E "MEMGUARD|SWAPGUARD" $G/logs/$NAME.memguard 2>/dev/null && [ $krc != 0 ] && { echo "KLD_ABORTED by the memory guard"; rc=6; }
    [ $krc != 0 ] && [ $rc = 0 ] && { echo "KLD_FAILED rc=$krc"; rc=7; }
    awk -v s0=$S0 'BEGIN{ma=1e9;mv=0} {split($2,g,","); if(g[1]+0>mv)mv=g[1]+0; if($3+0<ma)ma=$3+0; s=$4} END{printf "KLD_PEAK: VRAM %d MiB, min MemAvailable %d MiB, swapped out %d MiB\n", mv, ma, (s-s0)/256}' $G/logs/$NAME.kld.telemetry
  fi
fi
V1=$(awk '/^pswpin|^pswpout/{printf "%s ",$2}' /proc/vmstat); D1=$(awk '$3=="sda"{print $6, $10}' /proc/diskstats)
echo "SYS $NAME: swap in/out pages $V0-> $V1; sda read/write sectors $D0 -> $D1"
[ -f $G/logs/$NAME.telemetry ] && [ $SERVE = 1 ] && awk 'BEGIN{mv=0;mp=0;ma=1e9;mr=0;e=0;pt=0} {split($2,g,","); v=g[1]+0; p=g[2]+0; if(v>mv)mv=v; if(p>mp)mp=p; if($3+0<ma)ma=$3+0; if($4+0>mr)mr=$4+0; if(pt>0)e+=p*($1-pt); pt=$1} END{printf "PEAK '$NAME': VRAM %d MiB, power %.0f W, min MemAvailable %d MiB, engine RSS %.1f GiB, energy %.1f Wh\n", mv, mp, ma, mr/1048576, e/3600}' $G/logs/$NAME.telemetry
sleep 5; echo "=== end $NAME $(date +%T) vram=$(vram_mib) MiB engines=[$(engines)] MemAvailable=$(avail_mib) MiB rc=$rc"
exit $rc
