#!/bin/bash
# GSQ-RCO IQ3_XXS agentic coding check (2026-12-08): the six frozen SWE-bench Verified tasks, solved by the DSH agent
# (bench/qwen4/agent_eval.py, unchanged: same prompt, 40-min per-task limit, max_tokens 32768, 262,144 context, strict =
# held-out tests pass AND the agent finished on its own), one task at a time against the already running desktop server
# (maxq/srun.sh SWE-gsq3xxs-serve, KEEP=1). Same invocation as agent-eval/run_batch.sh, plus --output-root so the run lands
# next to the historical ones in F:/q4lab/agent-eval/results.jsonl.
REPO=${REPO:?set REPO to the ENGINEatHome checkout (Git Bash path)}
LABEL=${1:-qwen4-gsq3xxs-desktop}; PORT=${PORT:-8097}
cd $REPO
for t in ${TASKS:-0 1 2 3 4 5}; do
  echo "=== $LABEL task $t $(date +%T) avail=$(tail -1 /f/q4lab/maxq/logs/memwatch.csv | cut -d, -f2) GiB C:$(df -BG /c | awk 'NR==2{print $4}') F:$(df -BG /f | awk 'NR==2{print $4}')"
  [ "${DROPCACHE:-0}" = 1 ] && wsl -d docker-desktop -u root sh -c "sync; echo 1 > /proc/sys/vm/drop_caches"   # Docker VM page cache, between tasks (untimed)
  curl -s -m 5 http://127.0.0.1:$PORT/health | grep -q '"loaded": true' || { echo "SERVER DOWN before task $t"; break; }
  py -3.9 bench/qwen4/agent_eval.py --task-index $t --label $LABEL --model-id qwen4-35b-a3b --upstream http://127.0.0.1:$PORT \
     --context 262144 --proxy-port 18092 --output-root F:/q4lab/agent-eval 2>&1 | tail -3
done
echo "BATCH_DONE $LABEL $(date +%T)"
