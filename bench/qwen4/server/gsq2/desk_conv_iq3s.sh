#!/bin/bash
# Desktop conversion of GSQ-RCO IQ3_S for the server (same recipe as the 2026-12-08 IQ3_XXS conversion, Strata 0.1.77 tools):
# trunk view (qwen4_split_gguf.py) + pack (iq_pack.py --compat-bf16), format check against the published allocation, sha256.
# No MTP pack: every server run uses the production 2026-12-07 MTP pack (mtp-rt-iq4nl-1207), so the drafter is identical.
set -e
cd /c/q4lab/gsq/IQ3_S
T=/c/q4lab/rt-0177/src/terminal/tools; PY=/f/q4lab/winvenv/Scripts/python
S=Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf; TR=qwen4-35b-a3b-gsq-iq3s-trunk40.gguf
grep -q DL_SHA_OK dl.log || { echo "download not verified"; exit 2; }
date +%T; $PY $T/qwen4_split_gguf.py --gguf $S --out $TR
date +%T; $PY $T/iq_pack.py --gguf $TR --out pack-trunk40 --compat-bf16
date +%T; $PY -I $REPO/bench/qwen4/gsq/format_check.py --tools $T --alloc Qwen4-35B-A3B-GSQ-RCO-IQ3_S.rco-allocation.txt --orig $S --trunk $TR \
  --pack pack-trunk40 --out format_check.json | tail -8
sha256sum $TR pack-trunk40/dense.bin > converted.sha256; cat converted.sha256
date +%T; echo CONV_OK
