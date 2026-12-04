#!/bin/bash
# Adaptive MTP vs fixed depth 2 on the server's best placement (IQ4_XS, all experts in VRAM), native 1M RoPE flag.
BASE="--expert-cache auto --prefill 4096 --max-context 262144 --yarn-orig-ctx 1048576 --kv int8 --kv-resident 20480 --vram-reserve-mib 512 --ple-io ram --resident-experts --mtp-q4 all --stats"
~/llm/q4lab/strata/k_strata_run.sh S10-adaptive-spec5-minp04-lc2 4096,32768 "$BASE --spec 5 --spec-min-p 0.4 --lookup-chain 2" --agent --agent-turns 6 --agent-chunk 3000 --agent-gen 4096
~/llm/q4lab/strata/k_strata_run.sh S10-fixed-spec3 4096,32768 "$BASE --spec 3" --agent --agent-turns 6 --agent-chunk 3000 --agent-gen 4096
