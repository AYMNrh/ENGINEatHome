#!/bin/bash
# 1M on the server with the engram LOCKED and a 4-bit KV (Hadamard-rotated q4_0, ~half of int8's pinned RAM).
~/llm/q4lab/strata/k_strata_run.sh S7-iq4xs-ple4nl-1M-kvq4 600000,1200000 "--expert-cache auto --prefill 4096 --max-context 1048576 --yarn-orig-ctx 1048576 --kv q4_0 --kv-resident 20480 --vram-reserve-mib 512 --ple-io ram --resident-experts --spec 2 --mtp-q4 all --conversation-cache-mib 1024 --stats"
