#!/bin/bash
# Strata 0.1.74 (v0.2.26 release) vs the production ac85058 build, qwen4-256k config only, one guarded session.
# A = production control, B = new engine same config, C = new engine --kv fp8, B2 = repeat of B (noise).
R=~/llm/q4lab/strata/k_rt_run.sh
OLD=$HOME/llm/runtimes/strata-qwen4-ac85058
NEW=$HOME/llm/runtimes/strata-qwen4-0.1.74
D=4096,32768,131072,262144
A="--tools --agent --agent-turns 6 --agent-chunk 3000 --agent-gen 4096"
$R V0-A-ac85058-prod   $OLD $D "" $A
$R V1-B-0174-prod      $NEW $D "" $A
$R V2-C-0174-kvfp8     $NEW $D "--kv fp8" $A
$R V3-B2-0174-prod-rep $NEW $D "" $A
