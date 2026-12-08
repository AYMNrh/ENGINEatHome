#!/bin/bash
# GSQ-RCO campaign (2026-12-08), server (RTX 2080 Ti 22 GB, 175 W). Derived from q4lab/strata/k_rt_run.sh; runs inside gpuexec.
# usage: k_gsq_run.sh NAME RUNTIME_DIR DEPTHS "<extra engine args, appended: last flag wins>" [q4bench args]
# Base = the production qwen4-256k config (serving/strata/strata-qwen4-256k.json: IQ4_NL engram LOCKED in RAM, uniform profile,
# --resident-experts, int8 KV, 262,144 ctx, prefill 4096, reserve 512), with these env overrides:
#   PACK, NATIVE (trunk gguf; --native and, unless DENSE_GGUF, --native-dense-gguf), DENSE_GGUF, TOKDIR (tokenizer dir),
#   MTP=none (strip --mtp/--mtp-draft-vocab/--mtp-hnorm/--mtp-q4) or MTP=<dir> (replace), BF16TC=1 (STRATA_BF16_TC=1),
#   CORRECT=1 (correctness gate before any timing; GATE_ADVISORY=1 keeps timing after a failed gate), NOBENCH=1.
H=$HOME/llm/q4lab; G=$H/gsq; NAME=$1; RT=$2; DEPTHS=$3; EXTRA=$4; shift 4
PY=$HOME/llm/runtimes/strata-qwen4-ac85058/venv/bin/python
cd $H; mkdir -p $G/logs $G/results
sudo -n prlimit --pid $$ --memlock=unlimited:unlimited && echo "memlock: $(ulimit -l)"
[ "$(ulimit -l)" = unlimited ] || { echo "MEMLOCK NOT RAISED - refusing to run (the engram would not be locked)"; exit 3; }
EXE=$RT/bin/strata; [ -x $EXE ] || EXE=$RT/strata
$PY - "$NAME" "$RT" "$EXE" "$EXTRA" <<'PY'
import json, os, sys
name, rt, exe, extra = sys.argv[1:5]
c = json.load(open(os.path.expanduser('~/llm/serving/strata/strata-qwen4-256k.json')))
c.update(exe=exe, cwd=rt + '/terminal', port=8097, model_name='qwen4-35b-a3b', display_name=name,
         log=os.path.expanduser(f'~/llm/q4lab/gsq/logs/{name}.engine.log'))
a = c['args']; E = os.environ
def put(flag, val): a[a.index(flag) + 1] = val
if E.get('PACK'): put('--pack', E['PACK'])
if E.get('NATIVE'): put('--native', E['NATIVE']); put('--native-dense-gguf', E['NATIVE'])
if E.get('DENSE_GGUF'): put('--native-dense-gguf', E['DENSE_GGUF'])
if E.get('TOKDIR'): c['tokenizer'] = E['TOKDIR']
mtp = E.get('MTP', '')
if mtp == 'none':
    for f in ('--mtp', '--mtp-draft-vocab', '--mtp-hnorm', '--mtp-q4'):
        if f in a: i = a.index(f); del a[i:i + 2]
elif mtp:
    put('--mtp', mtp); put('--mtp-draft-vocab', mtp + '/draft_vocab.bin')
if E.get('BF16TC') == '1': c.setdefault('env', {})['STRATA_BF16_TC'] = '1'
c['args'] = a + extra.split()
json.dump(c, open(os.path.expanduser(f'~/llm/q4lab/gsq/logs/{name}.json'), 'w'), indent=1)
print('engine', exe, '| args:', ' '.join(c['args']), '| env:', c.get('env'))
PY
echo "=== $NAME $(date +%T) depths=$DEPTHS"
export PYTHONPATH=$RT/terminal PYTHONDONTWRITEBYTECODE=1
TOK=$($PY -c "import json;print(json.load(open('$G/logs/$NAME.json'))['tokenizer'])")
V0=$(awk '/^pswpin|^pswpout/{printf "%s ",$2}' /proc/vmstat); D0=$(awk '$3=="sda"{print $6, $10}' /proc/diskstats); t0=$(date +%s)
$PY $RT/terminal/serve/server.py --engine strata --config $G/logs/$NAME.json --host 127.0.0.1 --port 8097 --tokenizer $TOK > $G/logs/$NAME.server.log 2>&1 &
SP=$!
ok=0; for i in $(seq 1 240); do curl -s -m 2 http://127.0.0.1:8097/health | grep -q '"loaded": *true' && curl -s -m 2 http://127.0.0.1:8097/v1/models | grep -q '"id"' && { ok=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 3; done
EP=$(pgrep -P $SP | head -1)
echo "ready=$ok after $(( $(date +%s)-t0 ))s  engine_pid=$EP ($(ps -o comm= -p $EP 2>/dev/null))  vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader) rss=$(ps -o rss= -p $EP 2>/dev/null | awk '{printf "%.1fG",$1/1e6}') power_limit=$(nvidia-smi --query-gpu=power.limit --format=csv,noheader)"
grep -a -iE "expert cache [0-9]|PLE table|KV streaming|locked|mtp|draft|version|0\.1\.7|resident|complement" $G/logs/$NAME.engine.log 2>/dev/null | head -16 | cut -c1-220
( while kill -0 $SP 2>/dev/null; do a=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo); if [ "$a" -lt "${MEMGUARD_MIB:-2048}" ]; then echo "MEMGUARD: MemAvailable ${a} MiB -> stopping the engine" | tee -a $G/logs/$NAME.memguard; kill $SP; sleep 5; [ -n "$EP" ] && kill -9 $EP 2>/dev/null; fi; sleep 2; done ) &
( while kill -0 $SP 2>/dev/null; do echo "$(date +%T) $(nvidia-smi --query-gpu=memory.used,power.draw --format=csv,noheader,nounits) $(awk '/MemAvailable/{printf "%d",$2/1024}' /proc/meminfo) $(ps -o rss= -p $EP 2>/dev/null)"; sleep 3; done > $G/logs/$NAME.telemetry ) &
gate=1
if [ $ok = 1 ] && [ "${CORRECT:-0}" = 1 ]; then
  echo "--- correctness $(date +%T)"
  $PY -I $G/correctness.py --url http://127.0.0.1:8097 --label $NAME --out $G/results/correct.jsonl --qeval-dir $G ${CORRECT_ARGS:-} > $G/logs/$NAME.correct.out 2>&1 || gate=0
  grep -E '"(fence_answers|fence_code_pass|fence_empty_by_cause|multi_ok|result_ok|stream_identical|stream_real_diffs|parser_failures|gate_pass)"|IF [0-9]' $G/logs/$NAME.correct.out | tr -s ' ' | head -12
  [ $gate = 0 ] && echo "CORRECTNESS GATE FAILED"
  [ "${GATE_ADVISORY:-0}" = 1 ] && gate=1
fi
if [ $ok = 1 ] && [ $gate = 1 ] && [ "${NOBENCH:-0}" != 1 ]; then
  $PY $H/q4bench.py --url http://127.0.0.1:8097 --label $NAME --out $G/results/q4bench.jsonl --corpus $H/strata-pr7774/engine/src --depths $DEPTHS --pid $EP --disk sda "$@"
  echo "--- engine stats tail"; grep -a -iE "hit rate|accept|tok/s" $G/logs/$NAME.engine.log | tail -6 | cut -c1-200
elif [ $ok != 1 ]; then echo "LOAD_FAILED"; tail -25 $G/logs/$NAME.server.log | cut -c1-230; tail -15 $G/logs/$NAME.engine.log 2>/dev/null | cut -c1-230; fi
if [ $ok = 1 ] && [ "${EQUIV:-0}" = 1 ]; then   # output-equivalence probe (bench/qwen4/gsq/equiv.py)
  $PY -I $G/equiv.py --url http://127.0.0.1:8097 --label $NAME --out $G/results/equiv.jsonl --qeval-dir $G
fi
kill $SP 2>/dev/null; for i in $(seq 1 30); do kill -0 $SP 2>/dev/null || break; sleep 1; done; kill -9 $SP 2>/dev/null; [ -n "$EP" ] && kill $EP 2>/dev/null
V1=$(awk '/^pswpin|^pswpout/{printf "%s ",$2}' /proc/vmstat); D1=$(awk '$3=="sda"{print $6, $10}' /proc/diskstats)
echo "SYS $NAME: swap in/out pages $V0-> $V1; sda read/write sectors $D0 -> $D1"
awk 'BEGIN{mv=0;mp=0;ma=1e9;mr=0} {split($2,g,","); v=g[1]+0; p=$3+0; if(v>mv)mv=v; if(p>mp)mp=p; if($4+0<ma)ma=$4+0; if($5+0>mr)mr=$5+0} END{printf "PEAK '$NAME': VRAM %d MiB, power %.0f W, min MemAvailable %d MiB, engine RSS %.1f GiB\n", mv, mp, ma, mr/1048576}' $G/logs/$NAME.telemetry
sleep 5; echo "=== end $NAME $(date +%T) vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
