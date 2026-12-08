#!/bin/bash
# GSQ-RCO campaign, desktop phase B: drafters on GSQ-RCO IQ3_XXS, Strata 0.1.77, everything else as phase A
# (IQ4_NL engram direct, learned profile, int8 KV, 262,144 ctx, prefill 4096, reserve 1024, thinking off, greedy,
# prompt lookup off: --suffix-draft 0 so each run measures one drafter alone).
#   MTP runs: --mtp-hnorm stream --mtp-q4 all, verify window --spec 3 (depth 2, desktop production) for all three packs:
#     old       art/mtp-rt-iq4nl        Qwen's 2026-12-04 MTP (Unsloth Q8_0 sidecar -> iq4_nl experts pack)
#     new-iq4nl art/mtp-rt-iq4nl-1207   Qwen's 2026-12-07 MTP, same pack format as old (isolates the weights)
#     new-file  gsq/mtp-rt-blk40        the 2026-12-07 MTP inside the GSQ file (blk.40, Q4_K, packed native): Strata's GSQ default
#   DFlash2: RadixArk/Qwen4-35B-A3B-Dflash2 @e2d57346 (Q4_0 + Q4_0-selector pack, sha 5998c272...), tap block-input,
#     window 8 / conf 0.5 = Strata 0.1.77's own choice for this card (drafting.window_for: Blackwell >= 15 GB; conf_for_slots: 8,083 slots).
# Phase C (EQUIV=1, --deterministic, no timing): the same four drafters plus none, for the output-equivalence check.
cd /f/q4lab
G=C:/q4lab/gsq/IQ3_XXS; A=F:/q4lab/art
export PLEIO=direct KV=int8 CTX=262144 ENG=0177 MDIR=$G TRUNK=$G/qwen4-35b-a3b-gsq-iq3xxs-trunk40.gguf
D="4096,4096,4096,32768,32768"
DF2="--draft dflash2 --draft-model C:/q4lab/gsq/dflash2/qwen4-35b-a3b-dflash2.q4_0-selq4.pack --draft-fallback none --mtp-draft-vocab C:/q4lab/rt-0177/src/terminal/data/draft_vocab.bin --draft-tap block-input --spec 8 --draft-conf 0.5"
run() { bash maxq/perfrun.sh "$@"; }
if [ "${PHASE:-B}" = B ]; then
run B77-gsq-mtpold    env MTP=$A/mtp-rt-iq4nl      SPEC=3 CORRECT=1 bash maxq/srun.sh B77-gsq-mtpold    $D "--suffix-draft 0"
run B77-gsq-mtp1207   env MTP=$A/mtp-rt-iq4nl-1207 SPEC=3 CORRECT=1 bash maxq/srun.sh B77-gsq-mtp1207   $D "--suffix-draft 0"
run B77-gsq-mtpfile   env MTP=$G/mtp-rt-blk40      SPEC=3 CORRECT=1 bash maxq/srun.sh B77-gsq-mtpfile   $D "--suffix-draft 0"
run B77-gsq-dflash2   env MTP=none                 SPEC=8 CORRECT=1 bash maxq/srun.sh B77-gsq-dflash2   $D "--suffix-draft 0 $DF2"
echo PHASE_B_DONE
fi
if [ "${PHASE:-B}" = C ]; then
for spec in "none|2|" "$A/mtp-rt-iq4nl|3|" "$A/mtp-rt-iq4nl-1207|3|" "$G/mtp-rt-blk40|3|" "none|8|$DF2"; do
  IFS='|' read -r m k x <<< "$spec"
  n=C77-gsq-det-$( [ "$m" = none ] && { [ -n "$x" ] && echo dflash2 || echo nospec; } || basename $m )
  env MTP=$m SPEC=$k EQUIV=1 NOBENCH=1 bash maxq/srun.sh $n 4096 "--suffix-draft 0 --deterministic $x"
done
echo PHASE_C_DONE
fi
