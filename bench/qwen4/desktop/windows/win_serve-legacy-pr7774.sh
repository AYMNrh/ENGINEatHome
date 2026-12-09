#!/bin/bash
: "${QWEN4_LAB_ROOT:?Set QWEN4_LAB_ROOT to the prepared benchmark directory}"
# Start (and leave running) the native Windows Strata server: win_serve.sh NAME MODELDIR "<extra engine args>" [port]
# Desktop production: IQ4_NL engram, official 1207 MTP pack, depth 2 (--spec 3), learned profile, 256K.
NAME=$1; MDIR=$2; EXTRA=$3; PORT=${4:-8097}
cd "$QWEN4_LAB_ROOT" || exit 1; mkdir -p winlogs
./winvenv/Scripts/python - "$NAME" "$MDIR" "$EXTRA" "$PORT" <<'PY'
import json,os,sys
name,mdir,extra,port=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4])
F=os.environ['QWEN4_LAB_ROOT']; trunk=f'{mdir}/qwen4-35b-a3b-trunk40.gguf'
args=['--pack',f'{mdir}/pack-trunk40','--native',trunk,'--native-dense-gguf',trunk,
      '--ple-gguf',f'{F}/hf/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf','--ple-io','ram',
      '--expert-profile',f'{F}/art/learned-D4.bin','--expert-cache','auto',
      '--mtp',f'{F}/art/mtp-rt-iq4nl-1207','--mtp-draft-vocab',f'{F}/art/mtp-rt-iq4nl-1207/draft_vocab.bin','--mtp-hnorm','stream','--mtp-q4','all','--spec','3',
      '--kv','int8','--kv-resident','20480','--max-context','262144','--yarn-orig-ctx','1048576','--prefill','4096','--vram-reserve-mib','1024']+extra.split()
json.dump(dict(exe=f'{F}/strata-pr7774/build-win/strata.exe',args=args,cwd=f'{F}/strata-pr7774/terminal',tokenizer=f'{mdir}/pack-trunk40/tokenizer',
  model_name='qwen4-35b-a3b',display_name=name,log=f'{F}/winlogs/{name}.engine.log',gpu=0,gpus_asked=True,host='127.0.0.1',port=port,
  open_browser=False,preserve_thinking=False,lib_dirs=[f'{F}/wintools/cuda13.3/bin/x64'],env={'STRATA_NO_ARENA_THP':'1'}),open(f'{F}/winlogs/{name}.json','w'),indent=1)
PY
PYTHONPATH=${QWEN4_LAB_ROOT}/strata-pr7774/terminal nohup ./winvenv/Scripts/python ${QWEN4_LAB_ROOT}/strata-pr7774/terminal/serve/server.py --engine strata --config ${QWEN4_LAB_ROOT}/winlogs/$NAME.json --port $PORT --tokenizer $MDIR/pack-trunk40/tokenizer > winlogs/$NAME.server.log 2>&1 &
t0=$(date +%s); for i in $(seq 1 600); do curl -s -m 2 http://127.0.0.1:$PORT/health | grep -q '"loaded": true' && curl -s -m 2 http://127.0.0.1:$PORT/v1/models | grep -q '"id"' && break; sleep 2; done
echo "ready after $(( $(date +%s)-t0 ))s vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
