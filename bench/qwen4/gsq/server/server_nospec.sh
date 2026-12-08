#!/bin/bash
# Runs inside gpuexec (gateway paused, GPU exclusive). GSQ-RCO campaign phase A on the server: controlled NON-speculative
# comparison on Strata 0.1.77 + the engine control (stock IQ4_XS on 0.1.74, same settings).
# Identical for every run: production qwen4-256k settings (IQ4_NL engram locked in RAM, uniform profile, --resident-experts,
# int8 KV, 262,144 ctx, prefill 4096, reserve 512) with speculation fully off (no --mtp, --suffix-draft 0, --spec 2) and
# STRATA_BF16_TC=1 for all (the selective-BF16 pack needs it on sm_75; it also applies to the BF16 hyper-connection copies
# every pack has, so it is set everywhere). 3x 4.3K + 2x 29K actual tokens per session; correctness gate first.
G=$HOME/llm/q4lab/gsq; R=$G/k_gsq_run.sh
R77=$HOME/llm/runtimes/strata-qwen4-0.1.77; R74=$HOME/llm/runtimes/strata-qwen4-0.1.74
M=$HOME/llm/models; Q=$M/qwen4-35b-a3b-iq4xs; S=$M/qwen4-35b-a3b-iq4xs-bf16; GS=$M/qwen4-35b-a3b-gsq-iq3xxs
export MTP=none BF16TC=1
NS="--suffix-draft 0 --spec 2"; D=4096,4096,4096,32768,32768
run() { local n=$1; shift; echo "START $n $(date +%s)" >> $G/progress.txt; env "$@" > $G/logs/$n.out 2>&1; echo "END $n $? $(date +%s)" >> $G/progress.txt; }
run A77s-gsq3xxs  PACK=$GS/pack-trunk40 NATIVE=$GS/qwen4-35b-a3b-gsq-iq3xxs-trunk40.gguf TOKDIR=$GS/pack-trunk40/tokenizer CORRECT=1 bash $R A77s-gsq3xxs $R77 $D "$NS"
run A77s-iq4xs    CORRECT=1 bash $R A77s-iq4xs $R77 $D "$NS"
run A77s-selbf16  PACK=$S/pack-selective DENSE_GGUF=$S/native-dense-selective.gguf CORRECT=1 bash $R A77s-selbf16 $R77 $D "$NS"
run A74s-iq4xs    CORRECT=1 GATE_ADVISORY=1 bash $R A74s-iq4xs $R74 $D "$NS"
echo PHASE_A_DONE >> $G/progress.txt
