#!/bin/bash
# The local Qwen4 server: an OpenAI- and Anthropic-compatible API on http://127.0.0.1:8091, run by Splash under the
# memory watchdog (memguard.sh), with a full-screen view of what it does (view.py). q or Ctrl-C stops it.
# Measured on a MacBook Pro M4 16 GB with the defaults below: 48.7 tok/s writing, 396 reading, 23 % of the RAM free,
# macOS memory pressure never at warning.
#
#   qwen4 serve                        the quant chosen with `qwen4 model`, 128K context
#   MAX_MEMORY=10G qwen4 serve         more room for other apps: 47 tok/s, 26 % of the RAM free
#   MAX_MEMORY=auto qwen4 serve        all Splash can take: 53 tok/s, 12 % free, memory pressure at warning at times
#   CTX=65536 qwen4 serve              another context size
#   EFFORT=xhigh qwen4 serve           reasoning of requests that set none: xhigh, high (Qwen4's default), low, off
#   LOOP=2 qwen4 serve                 Looped adapter: the middle layers run twice a token (38 tok/s)
#   GUARD=strict qwen4 serve           the cautious watchdog (see memguard.sh); GUARD=off: none
#   UI=lines qwen4 serve               one line an event instead of the full-screen view
# At each start it updates the context size in the agents set up with `qwen4 clients`.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SWAP_GROWTH_MB="${SWAP_GROWTH_MB:-2048}"   # long sessions: tolerate more swap drift than a benchmark
. "$HERE/memguard.sh"

DATA="${QWEN4_MODELS:-$HOME/models}"
SPLASH="${SPLASH:-$(ls "$DATA/splash-tuned/splash" 2>/dev/null || command -v splash || echo /opt/homebrew/bin/splash)}"
TUNED="$(dirname "$SPLASH")/VERSION"   # only the engine built by install/splash-build.sh has one
DRAFT="$DATA/Qwen4-35B-A3B-Dflash2"
MODEL="${MODEL:-$(python3 -I "$HERE/../install/models.py" --served-file)}"
PORT="${PORT:-8091}"
CTX="${CTX:-131072}"
MAX_MEMORY="${MAX_MEMORY:-10500M}"   # Splash's Metal memory: room for other apps at a steady speed
EFFORT="${EFFORT:-high}"
LOOP="${LOOP:-0}"
START_FREE_PCT="${START_FREE_PCT:-35}"
LOG="$DATA/qwen4-serve.log"
SAMPLES="$DATA/qwen4-serve.mem.tsv"
KILLED="$DATA/qwen4-serve.killed"
SPID=""; WPID=""

if [ -t 1 ]; then B=$'\033[1m'; D=$'\033[2m'; Y=$'\033[33m'; R=$'\033[31m'; X=$'\033[0m'
else B=""; D=""; Y=""; R=""; X=""; fi
die() { printf '%s\n' "${R}✗ $*${X}"; exit 1; }

[ -x "$SPLASH" ] || die "Splash is not installed: qwen4 install"
[ -f "$DRAFT/model.safetensors" ] || die "The DFlash2 draft is missing ($DRAFT): qwen4 install"
[ -f "$MODEL" ] || die "No model to serve: qwen4 model (list), qwen4 model UD-IQ2_XXS (install and choose)"
[ -f "$TUNED" ] && [ "$(cat "$TUNED")" != "$(basename "$(readlink "$(brew --prefix)/opt/splash" 2>/dev/null)")" ] &&
  printf '%s\n' "${Y}Splash was updated: run install/splash-build.sh to rebuild the tuned engine for this version.${X}"
other_model_running && die "A model is already running: one at a time."
curl -s -o /dev/null "http://127.0.0.1:$PORT/" && die "Port $PORT is already in use."
if [ "$GUARD" != off ] && { [ "$(pressure_level)" -ne 1 ] || [ "$(free_pct)" -lt "$START_FREE_PCT" ]; }; then
  printf '%s\n' "${R}✗ Memory is too busy: $(free_pct) % free, pressure $(level_word "$(pressure_level)"). Close some apps:${X}"
  top_apps
  exit 1
fi
python3 -I "$HERE/../clients/clients.py" sync --port "$PORT" --context "$CTX"

# One request at a time. The prompt cache stays on the SSD across restarts, so an agent's long system prompt is read
# once, not at every launch; the weights stay loaded for 30 minutes without a request. The SSD cache is held at 2 GiB:
# by default Splash turns it off when the disk has less than 14 GiB free, and then keeps 15 % fewer experts in memory
# (42 tok/s instead of 47). A 64 MiB row cache for the n-gram table instead of 198 leaves the routed experts 130 MiB
# more. Recurrent states in bf16 would free 70 MiB more but lost 1 to 3 of 28 verifiable tasks in three runs: not used.
cmd=("$SPLASH" serve --model local/qwen4 --served-model-name qwen4-35b-a3b --model-dir "$MODEL" --draft-model "$DRAFT"
  --port "$PORT" --max-context "$CTX" --max-concurrent-requests 1 --default-reasoning-effort "$EFFORT"
  --persistent-cache --max-cache-disk 2G --idle-release 30m --ple-memory 64M)
[ "$MAX_MEMORY" != auto ] && cmd+=(--max-memory "$MAX_MEMORY")
if [ "$LOOP" != 0 ]; then
  ADAPTER="$DATA/Looped-Qwen4-35B-A3B/mlx/default_t$LOOP"
  [ -f "$ADAPTER/loop_adapter_mlx.json" ] || die "Looped adapter missing: hf download sliderforthewin/Looped-Qwen4-35B-A3B --include 'mlx/default_t$LOOP/*' --local-dir $DATA/Looped-Qwen4-35B-A3B"
  cmd+=(--loop-adapter "$ADAPTER")
fi

stop() { # Splash is a launcher, a server and an engine: the whole group goes
  [ -n "$SPID" ] || return 0
  kill -TERM "$SPID" 2>/dev/null
  for _ in $(seq 1 15); do kill -0 "$SPID" 2>/dev/null || break; sleep 1; done
  kill -KILL -- "-$SPID" "$SPID" 2>/dev/null
  wait "$SPID" 2>/dev/null; [ -n "$WPID" ] && wait "$WPID" 2>/dev/null
}
trap 'printf "\n"; stop; printf "%s\n" "Server stopped."; exit 0' INT TERM

rm -f "$KILLED"; : > "$SAMPLES"
TITLE="Splash$([ -f "$TUNED" ] && echo " tuned") · $(basename "$(dirname "$MODEL")") · $((CTX / 1024))K context · reasoning $EFFORT · memory $MAX_MEMORY$([ "$LOOP" != 0 ] && echo " · $LOOP loops")"
printf '\n%s\n' "${B}Qwen4${X} ${D}$TITLE${X}"
perl -e 'setpgrp(0, 0); exec @ARGV or die "exec: $!"' "${cmd[@]}" < /dev/null > "$LOG" 2>&1 &   # its own process group
SPID=$!
exec 2>> "$LOG"   # bash's own job notices ("Killed: 9") go to the log, not the screen
[ "$GUARD" != off ] && { memguard_watch "$SPID" "$SAMPLES" "$KILLED" & WPID=$!; }

python3 -I "$HERE/view.py" --pid "$SPID" --log "$LOG" --samples "$SAMPLES" --port "$PORT" --title "$TITLE"
[ $? = 10 ] && { stop; printf '%s\n' "Server stopped."; exit 0; }   # q in the full-screen view
wait "$SPID" 2>/dev/null
[ -n "$WPID" ] && wait "$WPID" 2>/dev/null
if [ -f "$KILLED" ]; then
  printf '%s\n' "${R}✗ Stopped by the memory watchdog: $(cat "$KILLED")${X}"
else
  printf '%s\n' "${R}✗ The server stopped. End of its log ($LOG):${X}"; tail -5 "$LOG"
fi
exit 1
