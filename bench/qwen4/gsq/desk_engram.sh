#!/bin/bash
# Step 7, desktop: engram precision on the GSQ candidate. Same as A77-gsq3xxs (non-speculative, direct reads, int8 KV,
# 262,144 ctx, learned profile) with the Q8_0 n-gram table (hf/engram-q8, same bytes as ISTA's ngram Q8_0 per Strata's
# catalog) instead of the IQ4_NL one; timing + correctness, then runtime KLD on all 64 chunks.
REPO=${REPO:?set REPO to the ENGINEatHome checkout (Git Bash path)}
cd /f/q4lab
G=C:/q4lab/gsq/IQ3_XXS
# B77-gsq-mtpfile again: its first session overlapped with a stray client (queueing mistake, 18:10-18:12)
bash maxq/perfrun.sh B77-gsq-mtpfile-r2 env ENG=0177 MDIR=$G TRUNK=$G/qwen4-35b-a3b-gsq-iq3xxs-trunk40.gguf MTP=$G/mtp-rt-blk40 PLEIO=direct SPEC=3 CORRECT=1   bash maxq/srun.sh B77-gsq-mtpfile-r2 4096,4096,4096,32768,32768 "--suffix-draft 0"
# Control for phase B: production Q4_K_XL with the 1207 MTP pack under exactly the phase-B settings (0.1.77, --spec 3,
# prompt lookup off, IQ4_NL engram direct), so GSQ + MTP is compared with Q4_K_XL + MTP on equal terms.
bash maxq/perfrun.sh B77-q4kxl-mtp1207 env ENG=0177 MDIR=F:/q4lab/art/q4kxl MTP=F:/q4lab/art/mtp-rt-iq4nl-1207 PLEIO=direct SPEC=3 CORRECT=1   bash maxq/srun.sh B77-q4kxl-mtp1207 4096,4096,4096,32768,32768 "--suffix-draft 0"
bash maxq/perfrun.sh A77-gsq3xxs-e8 env ENG=0177 MDIR=$G TRUNK=$G/qwen4-35b-a3b-gsq-iq3xxs-trunk40.gguf PLE=F:/q4lab/hf/engram-q8/Qwen4-35B-A3B-engram-Q8_0.gguf \
  PLEIO=direct SPEC=2 MTP=none CORRECT=1 bash maxq/srun.sh A77-gsq3xxs-e8 4096,4096,4096,32768,32768 "--suffix-draft 0"
./winvenv/Scripts/python -I $REPO/bench/qwen4/gsq/runtime_kld.py --base F:/q4lab/maxq/kld/base-q8kxl-mix64.kld \
  --config F:/q4lab/maxq/logs/A77-gsq3xxs-e8.json --chunks $(seq -s, 0 63) --work C:/q4lab/gsq/rtkld --label rt-A77-gsq3xxs-e8 --out F:/q4lab/maxq/results/runtime_kld.jsonl 2>&1 | tail -1
echo ENGRAM_DONE
# phase C again (the first pass split Windows paths on ":")
PHASE=C bash $REPO/bench/qwen4/gsq/desk_spec.sh
