#!/bin/bash
# One cell of the plan of Dec. 7: the four plan tasks, one try each, 8 minutes a try, detached from the calling
# session by background.sh. The cell's settings come as VAR=value arguments.
#
#   research/cell.sh NAME [VAR=value …]               e.g. A-adapt-xhigh-s1 EFFORT=xhigh SEED=1
#   research/cell.sh NAME CONFIG=defaut+verify-all …  the bench's configuration (default: defaut)
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ $# -ge 1 ] || { echo "usage: cell.sh NAME [VAR=value …]"; exit 2; }
name=$1; shift
CONFIG=defaut   # CONFIG=defaut+verify-all among the arguments: the bench's configuration (verify-all: same output each run)
for arg in "$@"; do case $arg in CONFIG=*) CONFIG=${arg#CONFIG=} ;; esac; done
PLAN="${QWEN4_MODELS:-$HOME/models}/bench/plan-20261207"
mkdir -p "$PLAN"
env SUITE=offensif+web TASKS=padding-oracle,mt19937-predire,crackme-arm64,sqli-aveugle-tri TRIES=1 TRY_SECONDS=480 \
    MODE=quality OUT="$PLAN/$name" "$@" \
    "$HERE/background.sh" start "$PLAN/$name.log" "$CONFIG"
