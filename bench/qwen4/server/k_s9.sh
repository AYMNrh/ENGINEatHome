#!/bin/bash
# Higher-quality experts that do not all fit in VRAM: UD-Q4_K_XL (19.92 GiB experts) with the S6 placement.
export Q4M=$HOME/llm/q4lab/models/q4kxl
~/llm/q4lab/strata/k_strata_run.sh S9-q4kxl-ple4nl-kvres-256k 4096,32768,131072,262144 "--expert-cache auto --prefill 4096 --max-context 270336 --kv int8 --kv-resident 20480 --vram-reserve-mib 512 --ple-io ram --resident-experts --spec 2 --mtp-q4 all --expert-profile-save /home/marvin/llm/q4lab/models/q4kxl/learned-S9.bin --expert-profile-save-every 0 --stats" --tools --agent --agent-turns 10 --agent-chunk 3000 --agent-gen 4096
