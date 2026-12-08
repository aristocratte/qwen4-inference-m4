#!/bin/bash
# Runs bench.sh apart from the session that starts it: a run started from an agent's shell as a child of its
# session dies when that session restarts (three were lost that way on Dec 6-7).
#
#   VAR=value … research/background.sh start LOG CONFIG…   bench.sh CONFIG… in a session of its own, its output in LOG
#   research/background.sh status                          what runs, and the end of the latest log
#   research/background.sh stop                            stops the bench cleanly: it stops its engine and keeps the partial results
#
# It is still bench.sh, with its memory guard and its refusal to start a second model.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH="$HERE/bench.sh"
LAST="${QWEN4_MODELS:-$HOME/models}/bench/.last-log"
USAGE="usage: background.sh start LOG CONFIG… | status | stop"
running() { pgrep -fl "${BENCH//./\\.}|splash serve-native|server\\.server" | cut -c1-110; }   # dots escaped: adb's "fork-server server" matched

case "${1:-status}" in
  start)
    [ $# -ge 3 ] || { echo "$USAGE"; exit 2; }
    log=$2; shift 2
    if [ -n "$(running)" ]; then echo "A bench or an engine is already running:"; running; exit 3; fi
    mkdir -p "$(dirname "$log")" "$(dirname "$LAST")"
    echo "$log" > "$LAST"
    # a second fork, then a session of its own: nothing ties the bench to the caller any more
    python3 -I -c 'import os, sys
if os.fork():
    os._exit(0)
os.setsid()
os.execvp(sys.argv[1], sys.argv[1:])' "$BENCH" "$@" > "$log" 2>&1 < /dev/null
    echo "started apart; log: $log" ;;
  status)
    if [ -n "$(running)" ]; then running; else echo "nothing is running"; fi
    [ -f "$LAST" ] && { echo "--- $(cat "$LAST")"; tail -4 "$(cat "$LAST")" 2>/dev/null; } ;;
  stop)
    # the bench's process groups: bash runs its trap only once the request it waits on returns, so the request's
    # client, in the same group, is stopped too; the trap then stops the engine and keeps the partial results
    for group in $(ps -o pgid= -p "$(pgrep -d, -f "${BENCH//./\\.}")" 2>/dev/null | sort -u); do kill -TERM -"$group" 2>/dev/null; done
    for _ in $(seq 1 30); do [ -z "$(running)" ] && break; sleep 1; done
    if [ -n "$(running)" ]; then echo "still running:"; running; exit 1; else echo "stopped"; fi ;;
  *) echo "$USAGE"; exit 2 ;;
esac
