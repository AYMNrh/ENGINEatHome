#!/bin/bash
# 1M context on the server: KV streamed from pinned RAM, IQ4_NL engram (no measurable PPL loss vs Q8_0), memguard on.
~/llm/q4lab/strata/k_strata_run.sh S5b-iq4xs-ple4nl-1M-kvres 600000,1200000 "--expert-cache auto --prefill 4096 --max-context 1048576 --yarn-orig-ctx 1048576 --kv int8 --kv-resident 20480 --vram-reserve-mib 512 --ple-io ram --resident-experts --spec 2 --mtp-q4 all --conversation-cache-mib 1024 --stats"
