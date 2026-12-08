#!/bin/bash
# GSQ-RCO campaign, desktop (RTX 5070 Ti 16 GB), phase A: controlled NON-speculative comparison on Strata 0.1.77,
# plus the engine control (stock Q4_K_XL on 0.1.74 with the same settings).
# Identical for every run: IQ4_NL engram (Unsloth UD-Q4_K_XL shard 2) read from the SSD (--ple-io direct), learned expert
# profile art/learned-D4.bin, int8 KV, 262,144 allocated context, prefill 4096, --vram-reserve-mib 1024, thinking off,
# greedy, the same q4bench prompts. Speculation fully off: no --mtp, --suffix-draft 0 (prompt lookup), --spec 2
# (the native pack needs a window >= 2 even for plain decode; with no drafter nothing is proposed: draft_n must be 0).
# Timing: 3x 4.3K and 2x 29K actual tokens in one server session; correctness gate first (bench/qwen4/gsq/correctness.py).
cd /f/q4lab
export PLEIO=direct SPEC=2 MTP=none KV=int8 CTX=262144
NS="--suffix-draft 0"
D="4096,4096,4096,32768,32768"
G=C:/q4lab/gsq/IQ3_XXS
run() { bash maxq/perfrun.sh "$@"; }
run A77-gsq3xxs   env ENG=0177 MDIR=$G TRUNK=$G/qwen4-35b-a3b-gsq-iq3xxs-trunk40.gguf CORRECT=1 bash maxq/srun.sh A77-gsq3xxs $D "$NS"
run A77-q4kxl     env ENG=0177 MDIR=F:/q4lab/art/q4kxl CORRECT=1 bash maxq/srun.sh A77-q4kxl $D "$NS"
run A77-mixq6     env ENG=0177 MDIR=F:/q4lab/art/mixq6 CORRECT=1 bash maxq/srun.sh A77-mixq6 $D "$NS"
run A74-q4kxl     env ENG=0174 MDIR=F:/q4lab/art/q4kxl CORRECT=1 GATE_ADVISORY=1 bash maxq/srun.sh A74-q4kxl $D "$NS"
echo PHASE_A_DONE
