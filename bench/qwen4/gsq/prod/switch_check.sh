#!/bin/bash
# 2026-12-09 promotion: model-switching check of the desktop launcher. For each profile: win_serve.sh PROFILE (stops the running
# server first), then one tool-call request and one plain request; reports load time, engine version, VRAM and the answers.
PORT=${PORT:-8097}
ask() {   # $1 = json body
  curl -s -m 300 http://127.0.0.1:$PORT/v1/chat/completions -H 'Content-Type: application/json' -d "$1"
}
TOOL='{"model":"qwen4-35b-a3b","max_tokens":256,"temperature":0,"reasoning_effort":"off","messages":[{"role":"user","content":"What is the weather in Paris? Use the tool."}],"tools":[{"type":"function","function":{"name":"get_weather","description":"Current weather for a city","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]}'
PLAIN='{"model":"qwen4-35b-a3b","max_tokens":64,"temperature":0,"reasoning_effort":"off","messages":[{"role":"user","content":"Reply with exactly: switch ok"}]}'
for p in ${PROFILES:-q4kxl-0177 max-intelligence gsq-fast}; do
  t0=$(date +%s)
  bash F:/q4lab/win_serve.sh $p $PORT | tail -1
  ver=$(grep -a -o "engine 0\.[0-9.]*" F:/q4lab/maxq/logs/serve-$p.engine.log | tail -1)
  tc=$(ask "$TOOL" | py -3 -c "import sys,json;m=json.load(sys.stdin)['choices'][0]['message'];c=(m.get('tool_calls') or [{}])[0].get('function',{});print(c.get('name'),c.get('arguments'))")
  pl=$(ask "$PLAIN" | py -3 -c "import sys,json;print(repr(json.load(sys.stdin)['choices'][0]['message'].get('content')))")
  echo "SWITCH $p: $(( $(date +%s)-t0 ))s total, $ver, tool_call=[$tc] plain=$pl"
done
