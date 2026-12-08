#!/bin/bash
# Runs inside gpuexec. Server runtime KLD (16 of the 64 corpus chunks: 0,4,...,60, cut from the desktop's Q8_K_XL + Q8_0
# engram reference file), each config with its own phase-A engine arguments and environment (STRATA_BF16_TC=1).
G=$HOME/llm/q4lab/gsq; PY=$HOME/llm/runtimes/strata-qwen4-ac85058/venv/bin/python
sudo -n prlimit --pid $$ --memlock=unlimited:unlimited
for n in A77s-gsq3xxs A77s-iq4xs A77s-selbf16; do
  echo "START rtkld-$n $(date +%s)" >> $G/progress.txt
  LD_LIBRARY_PATH=$(dirname $($PY -c "import json;print(json.load(open('$G/logs/$n.json'))['exe'])")):$LD_LIBRARY_PATH \
  $PY -I $G/kld/runtime_kld.py --base $G/kld/base-q8kxl-sub16.kld --config $G/logs/$n.json --chunks $(seq -s, 0 15) \
    --work $G/kld/work --label rt-$n --out $G/results/runtime_kld.jsonl > $G/logs/rtkld-$n.out 2>&1
  echo "END rtkld-$n $? $(date +%s)" >> $G/progress.txt
done
echo RTKLD_DONE >> $G/progress.txt
