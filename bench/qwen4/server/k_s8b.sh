#!/bin/bash
# MTP draft depth, corrected: --spec is the verify window INCLUDING the anchor (native packs need >= 2).
# depth 0 = no MTP layer and no prompt-lookup drafts; depth 1/2/4 = --spec 2/3/5. S6 placement, native 1M RoPE flag.
BASE="--expert-cache auto --prefill 4096 --max-context 262144 --yarn-orig-ctx 1048576 --kv int8 --kv-resident 20480 --vram-reserve-mib 512 --ple-io ram --resident-experts --mtp-q4 all --stats"
Q4MTP=none ~/llm/q4lab/strata/k_strata_run.sh S8b-depth0 4096,32768 "$BASE --spec 2 --suffix-draft 0" --agent --agent-turns 6 --agent-chunk 3000 --agent-gen 4096
for W in 2 3 5; do
  ~/llm/q4lab/strata/k_strata_run.sh S8b-depth$((W-1)) 4096,32768 "$BASE --spec $W" --agent --agent-turns 6 --agent-chunk 3000 --agent-gen 4096
done
