#!/bin/bash
# Phase A, second session for each desktop config (same settings as desk_nospec.sh): GSQ's timing (its first session was
# stopped by a too-strict stream check, fixed) and session-to-session repeats of Q4_K_XL and the Q6+BF16 mix.
cd /f/q4lab
export PLEIO=direct SPEC=2 MTP=none KV=int8 CTX=262144
NS="--suffix-draft 0"; D="4096,4096,4096,32768,32768"; G=C:/q4lab/gsq/IQ3_XXS
run() { bash maxq/perfrun.sh "$@"; }
run A77-gsq3xxs-r2 env ENG=0177 MDIR=$G TRUNK=$G/qwen4-35b-a3b-gsq-iq3xxs-trunk40.gguf CORRECT=1 bash maxq/srun.sh A77-gsq3xxs-r2 $D "$NS"
run A77-q4kxl-r2   env ENG=0177 MDIR=F:/q4lab/art/q4kxl CORRECT=1 bash maxq/srun.sh A77-q4kxl-r2 $D "$NS"
run A77-mixq6-r2   env ENG=0177 MDIR=F:/q4lab/art/mixq6 CORRECT=1 bash maxq/srun.sh A77-mixq6-r2 $D "$NS"
echo PHASE_A2_DONE
