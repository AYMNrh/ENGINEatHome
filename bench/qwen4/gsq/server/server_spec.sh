#!/bin/bash
# Runs inside gpuexec. GSQ-RCO campaign, server phases B and C on GSQ-RCO IQ3_XXS, Strata 0.1.77, everything else as
# phase A (production qwen4-256k settings, STRATA_BF16_TC=1, prompt lookup off: --suffix-draft 0).
#   B: one drafter per run, timing + correctness gate. MTP: production flags (--mtp-hnorm stream --mtp-q4 all) and the
#      server's production window --spec 4 (depth 3) for all three packs (old / 1207 iq4_nl pack / 1207 in-file blk.40).
#      DFlash2: RadixArk/Qwen4-35B-A3B-Dflash2 @e2d57346 (selq4 pack), tap block-input, window 6 / conf 0.5
#      (Strata 0.1.77's choice for this card: drafting.window_for = 6 off Blackwell, conf_for_slots(10240) = 0.5).
#   C: the same drafters and none, started with --deterministic, equivalence probe only (no timing).
G=$HOME/llm/q4lab/gsq; R=$G/k_gsq_run.sh; R77=$HOME/llm/runtimes/strata-qwen4-0.1.77
M=$HOME/llm/models; Q=$M/qwen4-35b-a3b-iq4xs; GS=$M/qwen4-35b-a3b-gsq-iq3xxs
export BF16TC=1 PACK=$GS/pack-trunk40 NATIVE=$GS/qwen4-35b-a3b-gsq-iq3xxs-trunk40.gguf TOKDIR=$GS/pack-trunk40/tokenizer
D=4096,4096,4096,32768,32768
DF2="--draft dflash2 --draft-model $GS/dflash2/qwen4-35b-a3b-dflash2.q4_0-selq4.pack --draft-fallback none --mtp-draft-vocab $R77/terminal/data/draft_vocab.bin --draft-tap block-input --spec 6 --draft-conf 0.5"
run() { local n=$1; shift; echo "START $n $(date +%s)" >> $G/progress.txt; env "$@" > $G/logs/$n.out 2>&1; echo "END $n $? $(date +%s)" >> $G/progress.txt; }
if [ "${PHASE:-BC}" != C ]; then
run B77s-gsq-mtpold  MTP=$Q/mtp-rt-iq4nl      CORRECT=1 bash $R B77s-gsq-mtpold  $R77 $D "--suffix-draft 0 --spec 4"
run B77s-gsq-mtp1207 MTP=$Q/mtp-rt-iq4nl-1207 CORRECT=1 bash $R B77s-gsq-mtp1207 $R77 $D "--suffix-draft 0 --spec 4"
run B77s-gsq-mtpfile MTP=$GS/mtp-rt-blk40     CORRECT=1 bash $R B77s-gsq-mtpfile $R77 $D "--suffix-draft 0 --spec 4"
run B77s-gsq-dflash2 MTP=none                 CORRECT=1 bash $R B77s-gsq-dflash2 $R77 $D "--suffix-draft 0 $DF2"
echo PHASE_B_DONE >> $G/progress.txt
fi
if [ "${PHASE:-BC}" != B ]; then
run C77s-gsq-det-nospec  MTP=none                 EQUIV=1 NOBENCH=1 bash $R C77s-gsq-det-nospec  $R77 4096 "--suffix-draft 0 --spec 2 --deterministic"
run C77s-gsq-det-mtpold  MTP=$Q/mtp-rt-iq4nl      EQUIV=1 NOBENCH=1 bash $R C77s-gsq-det-mtpold  $R77 4096 "--suffix-draft 0 --spec 4 --deterministic"
run C77s-gsq-det-mtp1207 MTP=$Q/mtp-rt-iq4nl-1207 EQUIV=1 NOBENCH=1 bash $R C77s-gsq-det-mtp1207 $R77 4096 "--suffix-draft 0 --spec 4 --deterministic"
run C77s-gsq-det-mtpfile MTP=$GS/mtp-rt-blk40     EQUIV=1 NOBENCH=1 bash $R C77s-gsq-det-mtpfile $R77 4096 "--suffix-draft 0 --spec 4 --deterministic"
run C77s-gsq-det-dflash2 MTP=none                 EQUIV=1 NOBENCH=1 bash $R C77s-gsq-det-dflash2 $R77 4096 "--suffix-draft 0 $DF2 --deterministic"
echo PHASE_C_DONE >> $G/progress.txt
fi
