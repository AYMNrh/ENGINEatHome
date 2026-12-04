#!/bin/bash
# MTP draft depth on the server's best placement (S6): 0 (no MTP, no lookup drafting), 1, 2, 4. Same workload each.
BASE="--expert-cache auto --prefill 4096 --max-context 270336 --kv int8 --kv-resident 20480 --vram-reserve-mib 512 --ple-io ram --resident-experts --mtp-q4 all --stats"
Q4MTP=none ~/llm/q4lab/strata/k_strata_run.sh S8-mtp0 4096,32768 "$BASE --spec 1 --suffix-draft 0" --agent --agent-turns 6 --agent-chunk 3000 --agent-gen 4096
for N in 1 2 4; do
  ~/llm/q4lab/strata/k_strata_run.sh S8-mtp$N 4096,32768 "$BASE --spec $N" --agent --agent-turns 6 --agent-chunk 3000 --agent-gen 4096
done
