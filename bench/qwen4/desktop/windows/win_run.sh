#!/bin/bash
: "${QWEN4_LAB_ROOT:?Set QWEN4_LAB_ROOT to the prepared benchmark directory}"
# Native Windows Strata run (Git Bash driver): win_run.sh NAME DEPTHS "<extra engine args>" [q4bench args]
# Desktop production config: UD-Q4_K_XL, IQ4_NL engram, compact MTP depth 2 (--spec 3), learned expert profile, 256K.
NAME=$1; DEPTHS=$2; EXTRA=$3; shift 3; MDIR=${MDIR:-${QWEN4_LAB_ROOT}/art/q4kxl}
F=$QWEN4_LAB_ROOT; cd "$QWEN4_LAB_ROOT" || exit 1; mkdir -p winlogs
./winvenv/Scripts/python - "$NAME" "$EXTRA" "$MDIR" <<'PY'
import json,os,sys
name,extra,mdir=sys.argv[1],sys.argv[2],sys.argv[3]
F=os.environ['QWEN4_LAB_ROOT']; trunk=f'{mdir}/qwen4-35b-a3b-trunk40.gguf'
args=['--pack',f'{mdir}/pack-trunk40','--native',trunk,'--native-dense-gguf',trunk,
      '--ple-gguf',f'{F}/hf/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf','--ple-io','ram',
      '--expert-profile',f'{F}/art/learned-D4.bin','--expert-cache','auto',
      '--mtp',f'{F}/art/mtp-rt-iq4nl','--mtp-draft-vocab',f'{F}/art/mtp-rt-iq4nl/draft_vocab.bin','--mtp-hnorm','stream','--mtp-q4','all','--spec','3',
      '--kv','int8','--kv-resident','20480','--max-context','262144','--yarn-orig-ctx','1048576','--prefill','4096','--vram-reserve-mib','1024','--stats']+extra.split()
json.dump(dict(exe=f'{F}/strata-pr7774/build-win/strata.exe',args=args,cwd=f'{F}/strata-pr7774/terminal',tokenizer=f'{mdir}/pack-trunk40/tokenizer',
  model_name='qwen4-35b-a3b',display_name=name,log=f'{F}/winlogs/{name}.engine.log',gpu=0,gpus_asked=True,host='127.0.0.1',port=8097,
  open_browser=False,preserve_thinking=False,lib_dirs=[f'{F}/wintools/cuda13.3/bin/x64'],env={'STRATA_NO_ARENA_THP':'1'}),open(f'{F}/winlogs/{name}.json','w'),indent=1)
PY
echo "=== $NAME $(date +%T) depths=$DEPTHS :: $EXTRA"
t0=$(date +%s)
PYTHONPATH=${QWEN4_LAB_ROOT}/strata-pr7774/terminal ./winvenv/Scripts/python ${QWEN4_LAB_ROOT}/strata-pr7774/terminal/serve/server.py --engine strata --config ${QWEN4_LAB_ROOT}/winlogs/$NAME.json --port 8097 --tokenizer $MDIR/pack-trunk40/tokenizer > winlogs/$NAME.server.log 2>&1 &
ok=0; for i in $(seq 1 600); do [ winlogs/memguard.log -nt winlogs/$NAME.json ] && { echo "MEMGUARD stopped the engine"; break; }; curl -s -m 2 http://127.0.0.1:8097/health | grep -q '"loaded": true' && curl -s -m 2 http://127.0.0.1:8097/v1/models | grep -q '"id"' && { ok=1; break; }; sleep 2; done
EP=$(powershell -NoProfile -Command "(Get-Process strata -ErrorAction SilentlyContinue | Select -First 1).Id")
echo "ready=$ok after $(( $(date +%s)-t0 ))s engine_pid=$EP vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader) ws=$(powershell -NoProfile -Command "[math]::Round((Get-Process -Id $EP).WorkingSet64/1GB,1)")G"
grep -a -iE "PLE table|expert cache [0-9]|arena|resident RAM|KV streaming|not locked|VirtualLock|free with" winlogs/$NAME.engine.log | head -10 | cut -c1-200
if [ $ok = 1 ]; then
  ./winvenv/Scripts/python q4bench.py --url http://127.0.0.1:8097 --label $NAME --out winlogs/results-win.jsonl --corpus ${QWEN4_LAB_ROOT}/strata-pr7774/engine/src --depths $DEPTHS --pid $EP "$@"
  grep -a "hit rate" winlogs/$NAME.engine.log | tail -2 | cut -c1-160
else tail -15 winlogs/$NAME.server.log | cut -c1-200; tail -8 winlogs/$NAME.engine.log 2>/dev/null | cut -c1-200; fi
powershell -NoProfile -Command "Get-Process strata -ErrorAction SilentlyContinue | Stop-Process -Force; Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | ? { \$_.CommandLine -like '*serve/server.py*' -or \$_.CommandLine -like '*serve\server.py*' } | % { Stop-Process -Id \$_.ProcessId -Force }"
echo "=== end $NAME $(date +%T)"
