#!/bin/bash
# Start (and leave running) one of the desktop profiles found by the 2026-12-05 max-quality campaign.
#   bash F:/q4lab/maxq/serve_profile.sh max-intelligence|balanced|max-context|basalt-speed|gsq-fast|q4kxl-0177 [port]
# gsq-fast (2026-12-08): the exact configuration of the 6/6 GSQ-RCO IQ3_XXS SWE-bench run - Strata 0.1.77 (C:/q4lab/rt-0177,
#   engine + its serving layer), GSQ trunk/pack, official 2026-12-07 MTP iq4_nl pack depth 2 (--spec 3), Q8_0 Engram read
#   direct from the SSD, int8 KV, 262,144 ctx, 1,024 MiB reserve, prompt lookup off (--suffix-draft 0). q4kxl-0177: the
#   same settings with the UD-Q4_K_XL trunk (the controlled SWE-bench comparison). DRY=1 writes the config only.
# Strata 0.1.74 (v0.2.26 Windows cuda13 package, engine commit 4b13772d7b0a) at F:\q4lab\rt-0174, serving layer from the
# v0.2.26 tag (rt-0174\src\terminal), Python F:\q4lab\winvenv. Stop: Stop-Process -Name strata; then the server.py python.
PROFILE=${1:?profile}; PORT=${2:-8097}
F=F:/q4lab; cd /f/q4lab
E8=F:/q4lab/hf/engram-q8/Qwen4-35B-A3B-engram-Q8_0.gguf         # Unsloth Q8_0 n-gram table (= UD-Q8_K_XL shard 2), read from the SSD
RT=$F/rt-0174; TRUNKF=qwen4-35b-a3b-trunk40.gguf; MTPD=$F/art/mtp-rt-iq4nl-1207   # defaults (0.1.74 profiles)
case $PROFILE in
  max-intelligence) MDIR=F:/q4lab/art/mixq6; PLE=$E8; KV=int8;  CTX=262144;  EXTRA="--vram-reserve-mib 512" ;;   # 15.3 GB VRAM: dedicated GPU only
  balanced)         MDIR=$F/art/q6kxl;      PLE=$E8; KV=int8;  CTX=262144;  EXTRA="" ;;
  max-context)      MDIR=F:/q4lab/art/mixq6; PLE=$E8; KV=q4_0;  CTX=1048576; EXTRA="--conversation-cache-mib 1024" ;;
  gsq-fast)         MDIR=C:/q4lab/gsq/IQ3_XXS; TRUNKF=qwen4-35b-a3b-gsq-iq3xxs-trunk40.gguf; RT=C:/q4lab/rt-0177; PLE=$E8; KV=int8; CTX=262144; EXTRA="--stats --suffix-draft 0" ;;
  q4kxl-0177)       MDIR=$F/art/q4kxl;      RT=C:/q4lab/rt-0177; PLE=$E8; KV=int8; CTX=262144; EXTRA="--stats --suffix-draft 0" ;;
  basalt-speed)
    export PATH="/f/q4lab/wintools/cuda13.3/bin/x64:$PATH"; cd /f/q4lab/basalt-src
    nohup ./bin/basalt.exe serve F:/q4lab/basalt/Qwen4-35B-A3B-NVFP4.basalt --python F:/q4lab/basalt-venv/Scripts/python.exe \
      --port $PORT --max-context 262144 --kv int8 --drafter mtp > $F/maxq/logs/serve-basalt-speed.log 2>&1 &
    echo "basalt starting on port $PORT (log maxq/logs/serve-basalt-speed.log)"; exit 0 ;;
  *) echo "unknown profile $PROFILE"; exit 2 ;;
esac
./winvenv/Scripts/python - "$PROFILE" "$MDIR" "$PLE" "$KV" "$CTX" "$PORT" "$EXTRA" "$RT" "$TRUNKF" "$MTPD" <<'PY'
import json, sys
name, mdir, ple, kv, ctx, port, extra, rt, trunkf, mtpd = sys.argv[1:11]
F = 'F:/q4lab'; trunk = f'{mdir}/{trunkf}'
args = ['--pack', f'{mdir}/pack-trunk40', '--native', trunk, '--native-dense-gguf', trunk, '--ple-gguf', ple, '--ple-io', 'direct',
        '--expert-profile', f'{F}/art/learned-D4.bin', '--expert-cache', 'auto',
        '--mtp', mtpd, '--mtp-draft-vocab', f'{mtpd}/draft_vocab.bin', '--mtp-hnorm', 'stream',
        '--mtp-q4', 'all', '--spec', '3', '--kv', kv, '--kv-resident', '20480', '--max-context', ctx, '--yarn-orig-ctx', '1048576',
        '--prefill', '4096', '--vram-reserve-mib', '1024'] + extra.split()   # last flag wins
json.dump(dict(exe=f'{rt}/pkg/strata.exe', args=args, cwd=f'{rt}/src/terminal', tokenizer=f'{mdir}/pack-trunk40/tokenizer',
               model_name='qwen4-35b-a3b', display_name=f'qwen4-{name}', log=f'{F}/maxq/logs/serve-{name}.engine.log', gpu=0, gpus_asked=True,
               host='127.0.0.1', port=int(port), open_browser=False, preserve_thinking=False, lib_dirs=[f'{rt}/pkg'],
               env={'STRATA_NO_ARENA_THP': '1'}), open(f'{F}/maxq/logs/serve-{name}.json', 'w'), indent=1)
PY
[ "${DRY:-0}" = 1 ] && { echo "config written: maxq/logs/serve-$PROFILE.json"; exit 0; }
PYTHONPATH=$RT/src/terminal nohup ./winvenv/Scripts/python $RT/src/terminal/serve/server.py --engine strata \
  --config $F/maxq/logs/serve-$PROFILE.json --port $PORT --tokenizer $MDIR/pack-trunk40/tokenizer > maxq/logs/serve-$PROFILE.server.log 2>&1 &
t0=$(date +%s); for i in $(seq 1 300); do curl -s -m 2 http://127.0.0.1:$PORT/health | grep -q '"loaded": true' && break; sleep 2; done
echo "$PROFILE ready after $(( $(date +%s)-t0 ))s on port $PORT, vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
