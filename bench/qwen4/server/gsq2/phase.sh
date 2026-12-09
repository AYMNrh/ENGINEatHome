#!/bin/bash
# Runs inside gpuexec: phase.sh PHASE [args]. Every run: Strata 0.1.77, the official 2026-12-07 MTP pack (iq4_nl, the
# production drafter for every model), IQ4_NL engram locked in RAM, 262,144 context, STRATA_BF16_TC=1 (the selective-BF16
# pack needs it on sm_75; set for every model so the settings stay identical).
# Identical settings (ID): MTP depth 2 (--spec 3), prompt lookup off (--suffix-draft 0), int8 KV, --kv-resident 20480,
# prefill 4096, reserve 512 MiB (= production except depth 2 / lookup off).
G=$HOME/llm/q4lab/gsq2; R="bash $G/gsq2_run.sh"; M=$HOME/llm/models
Q=$M/qwen4-35b-a3b-iq4xs; S=$M/qwen4-35b-a3b-iq4xs-bf16
XXS=$M/qwen4-35b-a3b-gsq-iq3xxs; IQ3S=$M/qwen4-35b-a3b-gsq-iq3s
export BF16TC=1
ID="SPEC=3 SD=0 KV=int8 KVRES=20480 PREFILL=4096 RESERVE=512"
M_IQ4=""
M_SEL="PACK=$S/pack-selective DENSE_GGUF=$S/native-dense-selective.gguf"
M_XXS="PACK=$XXS/pack-trunk40 NATIVE=$XXS/qwen4-35b-a3b-gsq-iq3xxs-trunk40.gguf TOKDIR=$XXS/pack-trunk40/tokenizer"
M_IQ3S="PACK=$IQ3S/pack-trunk40 NATIVE=$IQ3S/qwen4-35b-a3b-gsq-iq3s-trunk40.gguf TOKDIR=$IQ3S/pack-trunk40/tokenizer"
D4="4096,4096,32768,32768,131072,262144"      # actual ~4.3K x2, ~29K x2, ~106K, ~213K
run() { local n=$1; shift; echo "START $n $(date +%s)" >> $G/progress.txt; env "$@" > $G/logs/$n.out 2>&1; echo "END $n $? $(date +%s)" >> $G/progress.txt; }
P=$1; shift
case $P in
  probe-xxs)      # load only: where the VRAM goes for each KV choice (no requests)
    for k in "20480 int8" "0 int8" "0 fp16"; do set -- $k
      run P1-xxs-kvres$1-$2 $M_XXS $ID KVRES=$1 KV=$2 NOBENCH=1 $R P1-xxs-kvres$1-$2 ""; done
    run P1-iq4-kvres0-int8 $M_IQ4 $ID KVRES=0 NOBENCH=1 $R P1-iq4-kvres0-int8 "" ;;
  probe-iq3s)
    for k in "20480 int8" "0 int8" "0 fp16"; do set -- $k
      run P1-iq3s-kvres$1-$2 $M_IQ3S $ID KVRES=$1 KV=$2 NOBENCH=1 $R P1-iq3s-kvres$1-$2 ""; done ;;
  id)             # identical settings, correctness + tool gate (with qeval) then the four depths: phase.sh id iq4|sel|xxs|iq3s
    for m in "$@"; do v=M_$(echo $m | tr a-z A-Z); [ $m = iq4 ] && v=M_IQ4; [ $m = sel ] && v=M_SEL
      run P2-$m-id ${!v} $ID CORRECT=1 $R P2-$m-id $D4; done ;;
  kvexp)          # GSQ: KV residency / precision at long depth, everything else identical: phase.sh kvexp xxs|iq3s
    m=$1; v=M_$(echo $m | tr a-z A-Z)
    for k in "0 int8" "0 fp16"; do set -- $k
      run P3-$m-kvres$1-$2 ${!v} $ID KVRES=$1 KV=$2 $R P3-$m-kvres$1-$2 "4096,32768,131072,262144"; done ;;
  optm)           # a model with overrides on top of ID (later assignments win): phase.sh optm NAME MODEL "ENV=..." [DEPTHS]
    n=$1; m=$2; v=M_$(echo $m | tr a-z A-Z)
    run $n ${!v} $ID $3 $R $n ${4:-4096,32768,131072,262144} ;;
  holdm)          # SWE-bench: serve MODEL with ID + overrides until released (max 300 min): phase.sh holdm NAME MODEL ["ENV=..."]
    n=$1; m=$2; v=M_$(echo $m | tr a-z A-Z)
    run $n ${!v} $ID $3 HOLD=300 NOBENCH=1 $R $n "" ;;
  kldm)           # runtime KLD for MODEL with ID settings (no server is started): phase.sh kldm NAME MODEL CHUNKS
    n=$1; m=$2; v=M_$(echo $m | tr a-z A-Z)
    run $n ${!v} $ID NOBENCH=1 KLD_CHUNKS=$3 $R $n "" ;;
  kldtest)        # runner-fix validation: (1) an impossible memory budget must refuse KLD without loading anything;
                  # (2) serve IQ4_XS + one 4K request, then KLD on chunk 0 only after the server is unloaded and released
    run T-kld-refuse $ID KLD_BUDGET_MIB=999999 RELEASE_TIMEOUT=10 NOBENCH=1 KLD_CHUNKS=0 KLD_BASE=$G/kld/base-q8kxl-c0.kld $R T-kld-refuse ""
    run T-kld-iq4 $ID KLD_CHUNKS=0 KLD_BASE=$G/kld/base-q8kxl-c0.kld $R T-kld-iq4 "4096" ;;
  draftab)        # drafting A/B on the unchanged production qwen4-256k config (stock IQ4_XS, no STRATA_BF16_TC): only MTP depth
                  # and prompt lookup vary. phase.sh draftab PASS CFG... with CFG in d2off d2on d3off d3on (d3on = production)
    pass=$1; shift
    for c in "$@"; do case $c in d2off) e="SPEC=3 SD=0";; d2on) e="SPEC=3 SD=3";; d3off) e="SPEC=4 SD=0";; d3on) e="SPEC=4 SD=3";; esac
      run A-$c-$pass BF16TC=0 $e QB_ARGS="--tools --agent --agent-turns 6 --agent-chunk 3000 --agent-gen 4096" $R A-$c-$pass $D4; done ;;
  custom)         # phase.sh custom NAME "ENV=..." DEPTHS
    run $1 $2 $R $1 $3 ;;
  hold)           # SWE-bench: serve config NAME until released (max 300 min): phase.sh hold NAME "ENV=..."
    run $1 $2 HOLD=300 NOBENCH=1 $R $1 "" ;;
  kld)            # phase.sh kld NAME "ENV=..." CHUNKS
    run $1 $2 NOBENCH=1 KLD_CHUNKS=$3 $R $1 "" ;;
  m1)             # qwen4-1m migration check (2026-12-09): the unchanged 1M launch config (old MTP pack, --spec 3, q4_0 KV, 1,048,576
                  # ctx, conversation cache 1 GiB, no STRATA_BF16_TC) on its validated ac85058 engine (short control) and on Strata 0.1.77
                  # (correctness + tool gate, then 4.3K..983K; 1200000 -> 983,021 actual tokens as in the 2026-12-04 S7 capture)
    B1=$HOME/llm/serving/strata/strata-qwen4-1m.json; AC=$HOME/llm/runtimes/strata-qwen4-ac85058
    run M1-ac85058 BF16TC=0 BASE_CONFIG=$B1 RT=$AC EXE=$AC/strata CORRECT=1 $R M1-ac85058 4096,4096,32768,32768,131072,262144
    run M1-0177 BF16TC=0 BASE_CONFIG=$B1 CORRECT=1 $R M1-0177 4096,4096,32768,32768,131072,262144,600000,1200000 ;;
  *) echo "unknown phase $P"; exit 2 ;;
esac
echo "PHASE_DONE $P $(date +%s)" >> $G/progress.txt
