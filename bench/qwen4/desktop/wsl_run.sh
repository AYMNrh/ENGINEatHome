#!/bin/bash
: "${QWEN4_LAB_ROOT:?Set QWEN4_LAB_ROOT to the prepared benchmark directory}"
# Desktop (WSL2) Strata run: wsl_run.sh NAME MODELDIR PLE DEPTHS "<engine args>" [q4bench args]
NAME=$1; MDIR=$2; PLE=$3; DEPTHS=$4; EARGS=$5; shift 5
H=$HOME/q4lab; F=${QWEN4_LAB_ROOT}; cd "$H" || exit 1; mkdir -p logs results
[ -x svenv/bin/python ] || { python3 -m venv svenv && ./svenv/bin/pip -q install -r strata-pr7774/terminal/requirements.txt; }
echo "memlock: $(ulimit -l)  ram: $(free -g | awk 'NR==2{print $2" total, "$7" avail"}')"
TRUNK=$MDIR/qwen4-35b-a3b-trunk40.gguf; MTP=$F/art/mtp-rt-iq4nl
python3 - "$NAME" "$TRUNK" "$MDIR" "$PLE" "$MTP" "$EARGS" <<'PY'
import json,os,sys
name,trunk,mdir,ple,mtp,eargs=sys.argv[1:7]
args=['--pack',f'{mdir}/pack-trunk40','--native',trunk,'--native-dense-gguf',trunk,'--ple-gguf',ple,
      '--expert-profile',os.environ.get('Q4PROFILE',os.environ['QWEN4_LAB_ROOT']+'/art/expert-profile-uniform-40x256.bin'),'--mtp',mtp,'--mtp-draft-vocab',f'{mtp}/draft_vocab.bin','--mtp-hnorm','stream']+eargs.split()
h=os.path.expanduser('~/q4lab')
json.dump(dict(exe=f'{h}/strata-pr7774/build-sm120/strata',args=args,cwd=f'{h}/strata-pr7774/terminal',tokenizer=f'{mdir}/pack-trunk40/tokenizer',
  model_name='qwen4-35b-a3b',display_name=name,log=f'{h}/logs/{name}.engine.log',gpu=0,gpus_asked=True,host='127.0.0.1',port=8097,
  open_browser=False,preserve_thinking=False,env={'STRATA_NO_ARENA_THP':'1'}),open(f'{h}/logs/{name}.json','w'),indent=1)
PY
export PYTHONPATH=$H/strata-pr7774/terminal
echo "=== $NAME $(date +%T) depths=$DEPTHS :: $EARGS"
./svenv/bin/python $H/strata-pr7774/terminal/serve/server.py --engine strata --config logs/$NAME.json --port 8097 --tokenizer $MDIR/pack-trunk40/tokenizer > logs/$NAME.server.log 2>&1 &
SP=$!
ok=0; for i in $(seq 1 600); do curl -s -m 2 http://127.0.0.1:8097/v1/models | grep -q '"id"' && { ok=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 3; done
EP=$(pgrep -f "build-sm120/strata --" | head -1)
echo "ready=$ok after $((i*3))s engine_pid=$EP vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader) rss=$(ps -o rss= -p $EP 2>/dev/null | awk '{printf "%.1fG",$1/1e6}')"
grep -a -iE "PLE table|expert cache|resident|arena|free with|draft layer|lend" logs/$NAME.engine.log | head -14 | cut -c1-220
if [ $ok = 1 ]; then
  ./svenv/bin/python "$QWEN4_LAB_ROOT/q4bench.py" --url http://127.0.0.1:8097 --label "$NAME" --out results/strata-desk.jsonl --corpus "$H/strata-pr7774/engine/src" --depths "$DEPTHS" --pid "$EP" "$@"
  grep -a "hit rate" logs/$NAME.engine.log | tail -3
else tail -20 logs/$NAME.server.log | cut -c1-220; tail -10 logs/$NAME.engine.log 2>/dev/null | cut -c1-220; fi
kill $SP; for i in $(seq 1 30); do kill -0 $SP 2>/dev/null || break; sleep 1; done; kill -9 $SP 2>/dev/null; [ -n "$EP" ] && kill $EP 2>/dev/null
echo "=== end $NAME $(date +%T)"
