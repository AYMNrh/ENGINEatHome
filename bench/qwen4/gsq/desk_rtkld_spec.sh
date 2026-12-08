#!/bin/bash
# Desktop: runtime KLD (all 64 corpus chunks, each config's own phase-A engine arguments), then phase B and C.
REPO=${REPO:?set REPO to the ENGINEatHome checkout (Git Bash path)}
cd /f/q4lab
for n in A77-gsq3xxs-r2 A77-q4kxl-r2 A77-mixq6-r2; do
  echo "=== rtkld $n $(date +%T)"
  ./winvenv/Scripts/python -I $REPO/bench/qwen4/gsq/runtime_kld.py --base F:/q4lab/maxq/kld/base-q8kxl-mix64.kld \
    --config F:/q4lab/maxq/logs/$n.json --chunks $(seq -s, 0 63) --work C:/q4lab/gsq/rtkld --label rt-$n --out F:/q4lab/maxq/results/runtime_kld.jsonl 2>&1 | tail -1
done
echo RTKLD_DONE
PHASE=B bash $REPO/bench/qwen4/gsq/desk_spec.sh
PHASE=C bash $REPO/bench/qwen4/gsq/desk_spec.sh
echo ALL_DESK_DONE
