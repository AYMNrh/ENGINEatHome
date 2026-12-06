#!/bin/bash
# Historical comparison on a dedicated gateway with the retired Swift profile installed.
set -e
cd "$(dirname "$0")" || exit 1
until grep -q "BATCH_DONE qwen4-iq4xs-server" batch-qwen4-iq4xs-server.log 2>/dev/null; do sleep 30; done
python gw_apply.py swift > chain_server.log 2>&1
bash run_batch.sh swift-server swift-1.5-qwen3.8-27b "${ENGINEATHOME_GATEWAY:?Set the gateway base URL}" 262144 18092 "${ENGINEATHOME_AGENT_KEY_FILE:?Set the inference key file}" > batch-swift-server.log 2>&1
python gw_apply.py inkling-maximum >> chain_server.log 2>&1
bash run_batch.sh inkling-max-server inkling-2-mini-maximum "${ENGINEATHOME_GATEWAY:?Set the gateway base URL}" 262144 18092 "${ENGINEATHOME_AGENT_KEY_FILE:?Set the inference key file}" > batch-inkling-max-server.log 2>&1
python gw_apply.py swift >> chain_server.log 2>&1
echo CHAIN_SERVER_DONE >> chain_server.log
