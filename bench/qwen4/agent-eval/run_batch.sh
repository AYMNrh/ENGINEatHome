#!/bin/bash
# run_batch.sh LABEL MODEL_ID UPSTREAM CONTEXT PROXYPORT [keyfile]  -> runs tasks 0..5 sequentially
LABEL=$1; MID=$2; UP=$3; CTX=$4; PP=$5; KF=$6
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)" || exit 1
for t in ${TASKS:-0 1 2 3 4 5}; do
  echo "=== $LABEL task $t $(date +%T)"
  py -3.9 bench/qwen4/agent_eval.py --task-index $t --label $LABEL --model-id $MID --upstream $UP --context $CTX --proxy-port $PP ${KF:+--api-key-file $KF} 2>&1 | tail -3
done
echo "BATCH_DONE $LABEL $(date +%T)"
