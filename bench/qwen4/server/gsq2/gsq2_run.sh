#!/bin/bash
# GSQ-RCO on the 2080 Ti, second investigation (2026-12-09). Derived from bench/qwen4/gsq/server/k_gsq_run.sh; runs inside
# gpuexec (gateway paused, GPU exclusive, 175 W). One server start per call: optional correctness gate, q4bench depths
# (q4bench records per request VRAM, engine RSS, system RAM, disk reads, power and PCIe rx/tx), optional runtime KLD,
# optional HOLD (keep serving on 127.0.0.1:8097 for the desktop SWE-bench batch until release.<NAME> appears).
# usage: gsq2_run.sh NAME DEPTHS [extra engine args]
# Base = the live production qwen4-256k config (serving/strata/strata-qwen4-256k.json: UD-IQ4_XS, IQ4_NL engram LOCKED in RAM,
# uniform profile, --resident-experts, 2026-12-07 MTP, int8 KV, 262,144 ctx, prefill 4096, reserve 512) on Strata 0.1.77, with:
#   PACK, NATIVE, DENSE_GGUF, TOKDIR  model files (GSQ: its pack + trunk; selective BF16: its pack + dense gguf)
#   SPEC (--spec; 3 = MTP depth 2), SD (prompt lookup: --suffix-draft SD; unset = engine default), KVRES (--kv-resident;
#   0 = whole KV in VRAM), KV (--kv), PREFILL (--prefill), RESERVE (--vram-reserve-mib), BF16TC=1 (STRATA_BF16_TC=1),
#   CORRECT=1 (+CORRECT_ARGS), NOBENCH=1, KLD_CHUNKS=0,1,... (runtime KLD vs the 16-chunk Q8_K_XL reference), HOLD=minutes.
H=$HOME/llm/q4lab; G=$H/gsq2; NAME=$1; DEPTHS=$2; EXTRA=$3
RT=${RT:-$HOME/llm/runtimes/strata-qwen4-0.1.77}; PY=$HOME/llm/runtimes/strata-qwen4-ac85058/venv/bin/python
cd $H; mkdir -p $G/logs $G/results
sudo -n prlimit --pid $$ --memlock=unlimited:unlimited
[ "$(ulimit -l)" = unlimited ] || { echo "MEMLOCK NOT RAISED - refusing to run (the engram would not be locked)"; exit 3; }
EXE=$RT/bin/strata
$PY - "$NAME" "$RT" "$EXE" "$EXTRA" <<'PY'
import json, os, sys
name, rt, exe, extra = sys.argv[1:5]
c = json.load(open(os.path.expanduser('~/llm/serving/strata/strata-qwen4-256k.json')))
c.update(exe=exe, cwd=rt + '/terminal', port=8097, model_name='qwen4-35b-a3b', display_name=name,
         log=os.path.expanduser(f'~/llm/q4lab/gsq2/logs/{name}.engine.log'))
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
json.dump(c, open(os.path.expanduser(f'~/llm/q4lab/gsq2/logs/{name}.json'), 'w'), indent=1)
print('engine', exe, '| args:', ' '.join(c['args']), '| env:', c.get('env'))
PY
echo "=== $NAME $(date +%T) depths=$DEPTHS"
export PYTHONPATH=$RT/terminal PYTHONDONTWRITEBYTECODE=1
TOK=$($PY -c "import json;print(json.load(open('$G/logs/$NAME.json'))['tokenizer'])")
V0=$(awk '/^pswpin|^pswpout/{printf "%s ",$2}' /proc/vmstat); D0=$(awk '$3=="sda"{print $6, $10}' /proc/diskstats); t0=$(date +%s)
$PY $RT/terminal/serve/server.py --engine strata --config $G/logs/$NAME.json --host 127.0.0.1 --port 8097 --tokenizer $TOK > $G/logs/$NAME.server.log 2>&1 &
SP=$!
ok=0; for i in $(seq 1 300); do curl -s -m 2 http://127.0.0.1:8097/health | grep -q '"loaded": *true' && curl -s -m 2 http://127.0.0.1:8097/v1/models | grep -q '"id"' && { ok=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 3; done
EP=$(pgrep -P $SP | head -1)
echo "ready=$ok after $(( $(date +%s)-t0 ))s  engine_pid=$EP  vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader) rss=$(ps -o rss= -p $EP 2>/dev/null | awk '{printf "%.1fG",$1/1e6}') power_limit=$(nvidia-smi --query-gpu=power.limit --format=csv,noheader)"
grep -a -iE "expert cache [0-9]|KV streaming|resident|complement|locked|free with|session is up|cells" $G/logs/$NAME.engine.log 2>/dev/null | head -14 | cut -c1-230
( while kill -0 $SP 2>/dev/null; do a=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo); if [ "$a" -lt "${MEMGUARD_MIB:-2048}" ]; then echo "MEMGUARD: MemAvailable ${a} MiB -> stopping the engine" | tee -a $G/logs/$NAME.memguard; kill $SP; sleep 5; [ -n "$EP" ] && kill -9 $EP 2>/dev/null; fi; sleep 2; done ) &
( while kill -0 $SP 2>/dev/null; do echo "$(date +%s) $(nvidia-smi --query-gpu=memory.used,power.draw --format=csv,noheader,nounits | tr -d ' ') $(awk '/MemAvailable/{printf "%d",$2/1024}' /proc/meminfo) $(ps -o rss= -p $EP 2>/dev/null) $(awk '/^pswpin|^pswpout/{printf "%s ",$2}' /proc/vmstat)$(awk '$3=="sda"{print $6, $10}' /proc/diskstats)"; sleep 2; done > $G/logs/$NAME.telemetry ) &
gate=1
if [ $ok = 1 ] && [ "${CORRECT:-0}" = 1 ]; then
  echo "--- correctness $(date +%T)"
  $PY -I $G/correctness.py --url http://127.0.0.1:8097 --label $NAME --out $G/results/correct.jsonl --qeval-dir $G ${CORRECT_ARGS:-} > $G/logs/$NAME.correct.out 2>&1 || gate=0
  grep -E '"(fence_answers|fence_code_pass|fence_empty_by_cause|multi_ok|result_ok|stream_identical|stream_real_diffs|parser_failures|gate_pass)"|IF [0-9]' $G/logs/$NAME.correct.out | tr -s ' ' | head -12
  [ $gate = 0 ] && echo "CORRECTNESS GATE FAILED (timing still runs; recorded)"
fi
if [ $ok = 1 ] && [ "${NOBENCH:-0}" != 1 ] && [ -n "$DEPTHS" ]; then
  $PY $H/q4bench.py --url http://127.0.0.1:8097 --label $NAME --out $G/results/q4bench.jsonl --corpus $H/strata-pr7774/engine/src --depths $DEPTHS --pid $EP --disk sda
  echo "--- engine stats tail"; grep -a -iE "hit rate|prompt .* tokens = " $G/logs/$NAME.engine.log | tail -10 | cut -c1-220
fi
if [ $ok = 1 ] && [ -n "${KLD_CHUNKS:-}" ]; then
  echo "--- runtime KLD $(date +%T)"
  $PY -I $G/kld/runtime_kld.py --base $G/kld/base-q8kxl-sub16.kld --config $G/logs/$NAME.json --chunks $KLD_CHUNKS --work $G/kld/work \
     --label rt-$NAME --out $G/results/runtime_kld.jsonl 2>&1 | tail -2
fi
if [ $ok = 1 ] && [ -n "${HOLD:-}" ]; then
  echo "HOLD_READY $NAME $(date +%s)" | tee $G/hold.$NAME
  end=$(( $(date +%s) + HOLD * 60 )); while [ $(date +%s) -lt $end ] && [ ! -f $G/release.$NAME ] && kill -0 $SP 2>/dev/null; do sleep 5; done
  echo "HOLD_END $NAME $(date +%T) released=$([ -f $G/release.$NAME ] && echo yes || echo no) alive=$(kill -0 $SP 2>/dev/null && echo yes || echo no)"
  rm -f $G/hold.$NAME
fi
[ $ok != 1 ] && { echo "LOAD_FAILED"; tail -25 $G/logs/$NAME.server.log | cut -c1-230; tail -15 $G/logs/$NAME.engine.log 2>/dev/null | cut -c1-230; }
kill $SP 2>/dev/null; for i in $(seq 1 30); do kill -0 $SP 2>/dev/null || break; sleep 1; done; kill -9 $SP 2>/dev/null; [ -n "$EP" ] && kill $EP 2>/dev/null
V1=$(awk '/^pswpin|^pswpout/{printf "%s ",$2}' /proc/vmstat); D1=$(awk '$3=="sda"{print $6, $10}' /proc/diskstats)
echo "SYS $NAME: swap in/out pages $V0-> $V1; sda read/write sectors $D0 -> $D1"
awk 'BEGIN{mv=0;mp=0;ma=1e9;mr=0;e=0;pt=0} {split($2,g,","); v=g[1]+0; p=g[2]+0; if(v>mv)mv=v; if(p>mp)mp=p; if($3+0<ma)ma=$3+0; if($4+0>mr)mr=$4+0; if(pt>0)e+=p*($1-pt); pt=$1} END{printf "PEAK '$NAME': VRAM %d MiB, power %.0f W, min MemAvailable %d MiB, engine RSS %.1f GiB, energy %.1f Wh\n", mv, mp, ma, mr/1048576, e/3600}' $G/logs/$NAME.telemetry
sleep 5; echo "=== end $NAME $(date +%T) vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
