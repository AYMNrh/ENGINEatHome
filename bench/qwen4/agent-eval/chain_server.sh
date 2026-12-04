#!/bin/bash
cd /f/q4lab/agent-eval
until grep -q "BATCH_DONE qwen4-iq4xs-server" batch-qwen4-iq4xs-server.log 2>/dev/null; do sleep 30; done
python gw_apply.py swift > chain_server.log 2>&1
bash run_batch.sh swift-server swift-1.5-qwen3.8-27b http://100.75.206.4:8080 262144 18092 F:/q4lab/agent-eval/.gwkey > batch-swift-server.log 2>&1
python gw_apply.py inkling-maximum >> chain_server.log 2>&1
bash run_batch.sh inkling-max-server inkling-2-mini-maximum http://100.75.206.4:8080 262144 18092 F:/q4lab/agent-eval/.gwkey > batch-inkling-max-server.log 2>&1
python gw_apply.py swift >> chain_server.log 2>&1
echo CHAIN_SERVER_DONE >> chain_server.log
