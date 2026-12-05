#!/bin/bash
: "${QWEN4_LAB_ROOT:?Set QWEN4_LAB_ROOT to the prepared benchmark directory}"
# SGLang Qwen4 NVFP4 on the 5070 Ti (WSL2 Docker), the cookbook's "16 GB GPU (Experimental)" recipe verbatim, then q4bench inside the container.
# usage: sgl_run.sh NAME CONTEXT "<extra/override sglang args>" "<q4bench args>"
NAME=$1; CTX=${2:-16384}; EXTRA=$3; QB=$4
docker rm -f sgl-qwen4 >/dev/null 2>&1
docker run -d --name sgl-qwen4 --gpus all --ipc=host --shm-size 16g --ulimit memlock=-1 -p 30000:30000 \
  -v ${QWEN4_LAB_ROOT}/nvfp4:/models/nvfp4:ro -v ${QWEN4_LAB_ROOT}/dflash2:/models/dflash2:ro -v ${QWEN4_LAB_ROOT}:/q4lab \
  lmsysorg/sglang:qwen4 python3 -m sglang.launch_server --model-path /models/nvfp4 --served-model-name qwen4-35b-a3b \
  --trust-remote-code --tp 1 --qsa-indexer-dtype fp8_e4m3 --mamba-ssm-dtype bfloat16 \
  --linear-attn-prefill-backend flashinfer --linear-attn-decode-backend flashinfer \
  --enable-paged-experts --paged-experts-num-resident 30 --paged-experts-host-memory-gb 24 --ple-offload-embedding \
  --disable-shared-experts-fusion --disable-radix-cache --moe-runner-backend marlin --speculative-moe-runner-backend triton \
  --speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 \
  --context-length $CTX --max-total-tokens $CTX --max-running-requests 1 --chunked-prefill-size 512 --mem-fraction-static ${MEMFRAC:-0.78} \
  --cuda-graph-backend-prefill disabled --cuda-graph-backend-decode disabled --reasoning-parser qwen4 --tool-call-parser qwen4 \
  --host 0.0.0.0 --port 30000 $EXTRA > /dev/null
echo "=== $NAME ctx=$CTX $(date +%T) :: $EXTRA"
t0=$(date +%s)
until curl -s -m 2 http://localhost:30000/v1/models | grep -q qwen4; do
  if [ "$(docker inspect -f '{{.State.Running}}' sgl-qwen4 2>/dev/null)" != "true" ]; then echo "CONTAINER EXITED"; docker logs --tail 40 sgl-qwen4 2>&1 | cut -c1-240; exit 1; fi
  [ $(( $(date +%s) - t0 )) -gt 3600 ] && { echo "TIMEOUT"; docker logs --tail 30 sgl-qwen4 2>&1 | cut -c1-240; exit 1; }
  sleep 10
done
echo "ready after $(( $(date +%s) - t0 ))s  vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
docker logs sgl-qwen4 2>&1 | grep -iE "paged|resident|ple|max_total_num_tokens|KV|avail mem|memory|cuda graph|weight" | tail -15 | cut -c1-240
docker exec sgl-qwen4 bash -c "cd /q4lab && python3 q4bench.py --url http://127.0.0.1:30000 --label $NAME --out /q4lab/results-sglang.jsonl --corpus /q4lab/strata-pr7774/engine/src $QB"
docker logs sgl-qwen4 2>&1 | grep -iE "accept|decode batch|gen throughput|#token" | tail -6 | cut -c1-240
echo "=== end $NAME $(date +%T)"
