#!/bin/bash
~/llm/q4lab/strata/k_strata_run.sh S2-iq4xs-ple4nl-lock-resexp-mtp2-deep 131072,262144 "--expert-cache auto --prefill 4096 --max-context 270336 --kv int8 --vram-reserve-mib 512 --ple-io ram --resident-experts --spec 2 --mtp-q4 all --stats" --tools --agent --agent-turns 8 --agent-chunk 3000
