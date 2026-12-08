#!/bin/bash
# pi on the local Qwen4, with the method (clients/method.md) appended to pi's own system prompt: without it, pi wrote
# its file three times and never ran it; with it, it checked the installed libraries and ran its code.
#
#   qwen4 pi [pi's arguments …]        EFFORT=high qwen4 pi     (default xhigh)
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
command -v pi >/dev/null || { echo "pi is not installed"; exit 1; }
python3 -I "$HERE/clients.py" | grep -q "^pi .*set up for Qwen4" || { echo "pi is not set up for Qwen4: qwen4 clients add pi"; exit 1; }
exec pi --model "qwen4/qwen4-35b-a3b" --thinking "${EFFORT:-xhigh}" --append-system-prompt "$HERE/method.md" "$@"
