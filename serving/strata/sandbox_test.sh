#!/bin/bash
# Run serve-strata.sh exactly as engineathome-api.service would (same sandbox), then SIGTERM the main PID only.
U=strata-sandbox-test; CFG=${1:?Provide a rendered Strata config}
WRAPPER=$(cd "$(dirname "$0")" && pwd)/serve-strata.sh
sudo -n systemctl reset-failed $U 2>/dev/null
sudo -n systemd-run --unit=$U -p "User=$(id -un)" -p "Group=$(id -gn)" -p LimitMEMLOCK=infinity -p NoNewPrivileges=true \
  -p ProtectSystem=strict -p ProtectHome=read-only -p PrivateTmp=true -p StateDirectory=engineathome -p UMask=0077 \
  -p ProtectKernelTunables=true -p ProtectKernelModules=true -p ProtectControlGroups=true -p RestrictSUIDSGID=true -p LockPersonality=true \
  -E "HOME=$HOME" -E PYTHONDONTWRITEBYTECODE=1 "$WRAPPER" "$CFG"
t0=$(date +%s); ok=0
for i in $(seq 1 200); do
  h=$(curl -s -m 2 http://127.0.0.1:18081/health); echo "$h" | grep -q '"loaded": true' && { ok=1; break; }
  systemctl is-active --quiet $U || break; sleep 3; done
echo "loaded=$ok after $(( $(date +%s)-t0 ))s vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
MP=$(systemctl show -p MainPID --value $U); EP=$(pgrep -f "strata-qwen4-ac85058/strata --" | head -1)
echo "main=$MP ($(ps -o cmd= -p $MP | cut -c1-80)) engine=$EP memlock=$(grep 'locked memory' /proc/$EP/limits | awk '{print $4}')"
grep -a -E "PLE table|resident RAM mode|expert cache [0-9]|KV streaming|not locked" /var/lib/engineathome/strata/*.engine.log | tail -5 | cut -c1-200
for eff in off high; do
  curl -s -m 300 http://127.0.0.1:18081/v1/chat/completions -H 'Content-Type: application/json' -d "{\"model\":\"$(python3 -c "import json;print(json.load(open('$CFG'))['model_name'])")\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 17*23? Answer with just the number.\"}],\"max_tokens\":600,\"temperature\":0,\"chat_template_kwargs\":{\"reasoning_effort\":\"$eff\"}}" | python3 -c "import json,sys;d=json.load(sys.stdin);m=d['choices'][0]['message'];print('effort=$eff answer',repr((m.get('content') or '')[:60]),'reasoning chars',len(m.get('reasoning_content') or ''),'finish',d['choices'][0]['finish_reason'])"
done
journalctl -u $U --no-pager | grep -iE "error|denied|read-only|permission|Traceback" | head -5 | cut -c1-200
kill -TERM $MP; t1=$(date +%s)
for i in $(seq 1 50); do kill -0 $EP 2>/dev/null || break; sleep 0.5; done
echo "after SIGTERM to main pid: engine gone=$(kill -0 $EP 2>/dev/null && echo NO || echo yes) in $(( $(date +%s)-t1 ))s; unit=$(systemctl is-active $U); vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
sudo -n systemctl stop $U 2>/dev/null; sudo -n systemctl reset-failed $U 2>/dev/null; true
