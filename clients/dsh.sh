#!/bin/bash
# DeepSeek Harness on the local Qwen4, in the browser: dsh's web interface under its own profile "qwen4", so the other
# dsh profiles and DeepSeek Desktop keep their models. Reasoning xhigh by default, the method after dsh's own prompt.
#
#   qwen4 dsh                              opens the browser (dsh's default port, 3080)
#   qwen4 dsh --port 3081 --no-open        arguments of dsh's web app (dsh --profile web --help)
#   qwen4 dsh --host "$(tailscale ip -4)" --no-open     from your phone, over Tailscale
set -u
PROFILE="${DSH_HOME:-$HOME/.dsh}/profiles/qwen4"
command -v dsh >/dev/null || { echo "DeepSeek Harness is not installed (dsh)"; exit 1; }
[ -f "$PROFILE/qwen4.patch.yml" ] || { echo "DeepSeek Harness is not set up for Qwen4: qwen4 clients add dsh"; exit 1; }
curl -s -o /dev/null --max-time 1 "http://127.0.0.1:${PORT:-8091}/v1/models" || echo "The Qwen4 server is not answering yet: qwen4 serve"
exec dsh --profile qwen4 --patch "$PROFILE/qwen4.patch.yml" "$@"
