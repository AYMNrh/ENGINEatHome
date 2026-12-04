#!/bin/bash
# Wait for the Q6_K_XL shard-1 download, convert to Strata form (trunk40 + compat-bf16 pack), then drop the original shard.
cd /f/q4lab; S=hf/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf
until [ -f $S.ok ]; do sleep 60; done
mkdir -p art/q6kxl; T=strata-phosphor/terminal/tools
echo "convert start $(date +%T)"
./venv/Scripts/python -u $T/qwen4_split_gguf.py --gguf $S --out art/q6kxl/qwen4-35b-a3b-trunk40.gguf > art/q6kxl/split.log 2>&1 && \
./venv/Scripts/python -u $T/iq_pack.py --gguf art/q6kxl/qwen4-35b-a3b-trunk40.gguf --out art/q6kxl/pack-trunk40 --compat-bf16 > art/q6kxl/pack.log 2>&1 && \
echo CONVERT_OK >> art/q6kxl/pack.log && rm -f $S && echo "convert done $(date +%T); original removed"
tail -4 art/q6kxl/pack.log; df -h /f | tail -1
