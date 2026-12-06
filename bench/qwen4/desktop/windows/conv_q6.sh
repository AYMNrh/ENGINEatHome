#!/bin/bash
: "${QWEN4_LAB_ROOT:?Set QWEN4_LAB_ROOT to the prepared benchmark directory}"
# Wait for the verified Q6_K_XL download and convert it to Strata form.
cd "${QWEN4_LAB_ROOT}" || exit 1
S=hf/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf
until [ -f $S.ok ]; do sleep 60; done
mkdir -p art/q6kxl; T=strata-phosphor/terminal/tools
echo "convert start $(date +%T)"
./venv/Scripts/python -u $T/qwen4_split_gguf.py --gguf $S --out art/q6kxl/qwen4-35b-a3b-trunk40.gguf > art/q6kxl/split.log 2>&1 && \
./venv/Scripts/python -u $T/iq_pack.py --gguf art/q6kxl/qwen4-35b-a3b-trunk40.gguf --out art/q6kxl/pack-trunk40 --compat-bf16 > art/q6kxl/pack.log 2>&1 && \
echo CONVERT_OK >> art/q6kxl/pack.log && echo "convert done $(date +%T)"
tail -4 art/q6kxl/pack.log
