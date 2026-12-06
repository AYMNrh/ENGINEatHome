#!/bin/bash
export Q4PLE=$HOME/llm/q4lab/models/engram/engram-Q5_1.gguf_file
~/llm/q4lab/strata/k_strata_run.sh S3-iq4xs-ple51-lock-resexp-mtp2 4096,131072,262144 "--expert-cache auto --prefill 4096 --max-context 270336 --kv int8 --vram-reserve-mib 512 --ple-io ram --resident-experts --spec 2 --mtp-q4 all --stats" --tools --agent --agent-turns 8 --agent-chunk 3000
