#!/bin/bash
# `qwen4 serve` against serve/fake_splash.py: the server script and its view, with no model loaded, in a temporary
# data folder and home, so no real file or agent config is touched. q or Ctrl-C stops it.
#
#   serve/try-fake.sh              UI=lines serve/try-fake.sh              FAKE_SECONDS=5 serve/try-fake.sh
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/Qwen4-35B-A3B-Dflash2" "$TMP/home"
: > "$TMP/Qwen4-35B-A3B-Dflash2/model.safetensors"
: > "$TMP/model-00001-of-00002.gguf"
HOME="$TMP/home" QWEN4_MODELS="$TMP" SPLASH="$HERE/fake_splash.py" MODEL="$TMP/model-00001-of-00002.gguf" \
  PORT="${PORT:-8099}" GUARD=off "$HERE/serve.sh"
