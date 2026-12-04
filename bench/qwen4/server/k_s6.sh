#!/bin/bash
# Server candidate: IQ4_XS, IQ4_NL engram locked, resident experts, KV streamed from pinned RAM (frees VRAM for experts),
# compact MTP 2, 270K context. Saves the learned expert profile from this coding workload.
~/llm/q4lab/strata/k_strata_run.sh S6-iq4xs-ple4nl-kvres-256k 4096,32768,131072,262144 "--expert-cache auto --prefill 4096 --max-context 270336 --kv int8 --kv-resident 20480 --vram-reserve-mib 512 --ple-io ram --resident-experts --spec 2 --mtp-q4 all --expert-profile-save /home/marvin/llm/q4lab/models/iq4xs/learned-S6.bin --expert-profile-save-every 0 --stats" --tools --agent --agent-turns 10 --agent-chunk 3000 --agent-gen 4096
