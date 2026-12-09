#!/bin/sh
# Print (default) or perform (--apply, as root) the steps to install the Qwen4 systemd units.
# It never enables anything on a public interface and never writes a key to stdout.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
RUN=echo
[ "${1:-}" = "--apply" ] && RUN=""
$RUN install -d -m 750 -g llm /etc/qwen4
$RUN install -d -m 750 -o llm -g llm /var/log/qwen4
[ -f /etc/qwen4/qwen4.env ] || $RUN install -m 640 -g llm "$HERE/qwen4.env.example" /etc/qwen4/qwen4.env
$RUN install -m 644 "$HERE/qwen4-mode.service" "$HERE/qwen4-gateway.service" /etc/systemd/system/
$RUN systemctl daemon-reload
echo "# next: edit /etc/qwen4/qwen4.env and /etc/qwen4/gateway.json, create keys with:"
echo "#   sudo -u llm python3 \$KIT/scripts/hosting/new_api_key.py /etc/qwen4/backend-key.txt   (and client-keys.txt, admin-keys.txt)"
echo "# then: systemctl enable --now qwen4-mode ; systemctl enable --now qwen4-gateway"
[ -z "$RUN" ] || echo "# (plan only: re-run with --apply as root)"
