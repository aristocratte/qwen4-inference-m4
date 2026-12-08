#!/bin/bash
# Qwen4 on Splash: one launch configuration at a time, under the memory watchdog of serve/memguard.sh, which kills
# the engine before the Mac runs short.
#
#   research/bench.sh defaut                     speed: 3 generations of 256 tokens, 2 long prompts, through the chat API
#   research/bench.sh defaut splash+mem10g       several configurations, one after the other
#   research/bench.sh defaut+ctx64k+verify-all   options joined with +, applied in order
#   research/bench.sh list                       every option
#   MODE=quality research/bench.sh defaut        tasks whose answers a program checks (quality.py reads SUITE, TASKS…)
#   GREEDY=1 research/bench.sh defaut            speed at temperature 0
#   MODEL=/path/to/model-00001-of-00002.gguf research/bench.sh defaut
#
# Speed needs LONG_TEXT, the text the long prompts are cut from: the published runs used llama.cpp 1.1.1's
# tools/server/README.md. The quality suite `base` cuts its long-context task from the same file.
# Results: $QWEN4_MODELS/bench/<date>/ (summary.tsv or quality.tsv, one log per configuration, memory samples
# *.mem.tsv). Around every run, from probes.sh: the whole machine before and after (*.before.txt, *.after.txt),
# paging, disks, GPU, heat and the busiest processes during it (*.vmstat.txt, *.iostat.txt, *.gpu.tsv, *.top.txt),
# and where the memory of the engine is (*.memory-*.txt).
# Exit code: 0 measured, 1 a configuration failed, 2 stopped to protect the Mac, 3 refused to start.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$HERE/../serve/memguard.sh"   # memory probes and watchdog
. "$HERE/probes.sh"              # what the Mac is doing before, during and after a run

QWEN4_MODELS="${QWEN4_MODELS:-$HOME/models}"
SPLASH="${SPLASH:-$(ls "$QWEN4_MODELS/splash-tuned/splash" 2>/dev/null || command -v splash || echo /opt/homebrew/bin/splash)}"
SPLASH_DRAFT="${SPLASH_DRAFT:-$QWEN4_MODELS/Qwen4-35B-A3B-Dflash2}"   # every Splash model decodes with its DFlash2 draft
MODEL="${MODEL:-}"                        # default: the quant qwen4 serve runs (qwen4 model <quant>)
LONG_TEXT="${LONG_TEXT:-}"
LONG_CHARS="${LONG_CHARS:-26000}"         # the long prompts: about 8,000 tokens; 120000 with a longer LONG_TEXT, about 32,000
MODE="${MODE:-speed}"                     # speed or quality
GREEDY="${GREEDY:-0}"                     # speed: 1 = temperature 0
GEN_TOKENS="${GEN_TOKENS:-256}"
PORT="${PORT:-8092}"
OUT="${OUT:-$QWEN4_MODELS/bench/$(date +%Y%m%d-%H%M%S)}"
START_FREE_PCT="${START_FREE_PCT:-35}"    # never load below this much free memory
LOAD_TIMEOUT="${LOAD_TIMEOUT:-900}"       # the first start reads both files once for their digest
SPID=""; WPID=""

if [ -t 1 ]; then
  B=$'\033[1m'; D=$'\033[2m'; G=$'\033[32m'; Y=$'\033[33m'; R=$'\033[31m'; X=$'\033[0m'; CLR=$'\r\033[K'
else
  B=""; D=""; G=""; Y=""; R=""; X=""; CLR=""
fi
say() { printf '%s\n' "$*"; }
die() { say "${R}✗ $*${X}"; exit 1; }
refuse() { say "${R}✗ $*${X}"; exit 3; }   # cannot start now: the caller should not go on

# --- configurations ---------------------------------------------------------------------------

OPTIONS='defaut          as qwen4 serve launches it: 128K, SSD cache held at 2 GiB, 64 MiB n-gram row cache, 10.5G of Metal memory
splash          64K context, one request at a time, memory sized by Splash
ctx16k ctx32k ctx48k ctx64k ctx96k ctx128k   --max-context
memNg, memNm (mem10g, mem11100m…)     --max-memory: ceiling on Metal memory, to leave room for apps
expNg (exp5g, exp5.5g…)               --expert-memory: a fixed store of routed experts, the rest read from the SSD
pleNm, pleNg (ple64m, ple1g…)         --ple-memory: row cache of the n-gram table
state-bf16                            recurrent states in bf16 instead of fp32 (half their memory)
cached-exact                          cached recurrent states unquantized
weights-auto                          --weights auto: 16-bit weights loaded as Q8_0
kv-bf16                               16-bit KV cache instead of int8
lanes4                                4 requests at once (the default of Splash) instead of 1
verify-all                            every drafted row verified: same output from run to run
effort-off                            no reasoning
nocache                               no KV and state cache on the SSD
loop2 loop3                           Looped Qwen4 adapter: the middle layers run 2 or 3 times a token ($QWEN4_MODELS/Looped-Qwen4-35B-A3B)
cachediskNg (cachedisk2g…)            SSD cache of this size, kept on when the disk has less than 14 GiB free'

configure() { # name -> CTX, NP, EXTRA (splash serve options); 1 = unknown option
  local part parts n
  CTX=65536; NP=1; EXTRA=()
  IFS=+ read -r -a parts <<< "$1"
  for part in "${parts[@]}"; do
    case $part in
      splash) ;;
      defaut) CTX=131072; EXTRA+=(--max-cache-disk 2G --ple-memory 64M --max-memory 10500M) ;;   # a later memN option overrides the cap
      ctx16k) CTX=16384 ;; ctx32k) CTX=32768 ;; ctx48k) CTX=49152 ;; ctx64k) CTX=65536 ;; ctx96k) CTX=98304 ;; ctx128k) CTX=131072 ;;
      mem[0-9]*g) n=${part#mem}; EXTRA+=(--max-memory "${n%g}G") ;;
      mem[0-9]*m) n=${part#mem}; EXTRA+=(--max-memory "${n%m}M") ;;
      exp[0-9]*g) n=${part#exp}; EXTRA+=(--expert-memory "${n%g}G") ;;
      ple[0-9]*m) n=${part#ple}; EXTRA+=(--ple-memory "${n%m}M") ;;
      ple[0-9]*g) n=${part#ple}; EXTRA+=(--ple-memory "${n%g}G") ;;
      state-bf16) EXTRA+=(--state-format bf16) ;;
      cached-exact) EXTRA+=(--cached-states exact) ;;
      weights-auto) EXTRA+=(--weights auto) ;;
      kv-bf16) EXTRA+=(--kv-format bf16) ;;
      lanes4) NP=4 ;;
      verify-all) EXTRA+=(--verify-rows all) ;;
      effort-off) EXTRA+=(--reasoning-effort none) ;;
      nocache) EXTRA+=(--max-cache-disk 0) ;;
      loop2|loop3) EXTRA+=(--loop-adapter "$QWEN4_MODELS/Looped-Qwen4-35B-A3B/mlx/default_t${part#loop}") ;;
      cachedisk[0-9]*g) n=${part#cachedisk}; EXTRA+=(--max-cache-disk "${n%g}G") ;;
      *) return 1 ;;
    esac
  done
  return 0
}

# --- memory -----------------------------------------------------------------------------------

wait_memory_ok() { # up to 60 s for normal pressure and enough free memory, then up to 3 min for the heat to settle
  local i
  for i in $(seq 1 60); do
    [ "$(pressure_level)" -eq 1 ] && [ "$(free_pct)" -ge "$START_FREE_PCT" ] && break
    [ "$i" -eq 60 ] && return 1
    sleep 1
  done
  for i in $(seq 1 36); do [ "$(thermal_level)" -eq 0 ] && break; sleep 5; done   # a hot Mac measures slower
  return 0
}

# --- engine -----------------------------------------------------------------------------------

start_server() { # name: Splash runs as a launcher, a server and an engine, started as a process group of its own
  local cmd=("$SPLASH" serve --model local/qwen4 --model-dir "$MODEL" --draft-model "$SPLASH_DRAFT" --no-webui
    --port "$PORT" --max-context "$CTX" --max-concurrent-requests "$NP" ${EXTRA[@]+"${EXTRA[@]}"})
  printf '%s ' "${cmd[@]}" > "$OUT/$1.cmd"
  perl -e 'setpgrp(0, 0); exec @ARGV or die "exec: $!"' "${cmd[@]}" < /dev/null > "$OUT/$1.log" 2>&1 &
  SPID=$!
}

stop_model() {
  local i
  [ -n "$SPID" ] || return 0
  kill -TERM "$SPID" 2>/dev/null
  for i in $(seq 1 15); do kill -0 "$SPID" 2>/dev/null || break; sleep 1; done
  kill -KILL -- "-$SPID" "$SPID" 2>/dev/null   # the whole group
  wait "$SPID" 2>/dev/null
  [ -n "$WPID" ] && wait "$WPID" 2>/dev/null
  probes_stop
  SPID=""; WPID=""
}

on_exit() {
  [ -n "$SPID" ] && kill -KILL -- "-$SPID" "$SPID" 2>/dev/null
  [ -n "$WPID" ] && kill "$WPID" 2>/dev/null
  probes_stop
}

model_pid() { # the process that holds the weights: the heaviest of the engine's group
  local p; p=$(ps -o pid=,rss= -g "$SPID" 2>/dev/null | sort -k2 -n | tail -1 | awk '{print $1}')
  echo "${p:-$SPID}"
}

server_state() { # name suffix: what the engine says about itself
  local route
  for route in status metrics; do
    curl -s --max-time 10 "http://127.0.0.1:$PORT/$route" > "$OUT/$1.$route-$2.txt"
  done
}

api() { # path json -> response
  curl -sf --max-time 900 "http://127.0.0.1:$PORT$1" -H 'Content-Type: application/json' -d "$2"
}

# --- measurements ----------------------------------------------------------------------------

median() { sort -n | awk '{a[NR] = $1} END {if (NR) printf "%.1f", NR % 2 ? a[(NR + 1) / 2] : (a[NR / 2] + a[NR / 2 + 1]) / 2}'; }
col_max() { awk -F'\t' -v c="$1" '$c > m {m = $c} END {print m + 0}' "$2" 2>/dev/null; }
col_min() { awk -F'\t' -v c="$1" 'NR == 1 || $c < m {m = $c} END {print m + 0}' "$2" 2>/dev/null; }
col_delta() { awk -F'\t' -v c="$1" 'NR == 1 {a = $c} {b = $c} END {print b - a}' "$2" 2>/dev/null; }

measure_speed() { # name: warm-up, 3 generations, 2 long prompts, through /v1/chat/completions
  local name=$1 t0 first s body r temp=0.7
  local q="Explique en détail comment fonctionne une injection SQL et comment s en protéger, avec des exemples de code."
  [ "$GREEDY" = 1 ] && temp=0
  status "$name" "first reply"
  t0=$(perl -MTime::HiRes=time -e 'printf "%.2f", time')
  api /v1/chat/completions "$(jq -nc --arg q "$q" '{messages: [{role: "user", content: $q}], max_tokens: 32}')" >/dev/null || return 1
  first=$(perl -MTime::HiRes=time -e "printf '%.1f', time - $t0")
  for s in 1 2 3; do
    status "$name" "writing $s/3"
    body=$(jq -nc --arg q "$q" --argjson s "$s" --argjson n "$GEN_TOKENS" --argjson t "$temp" \
      '{messages: [{role: "user", content: $q}], max_tokens: $n, seed: $s, temperature: $t, top_p: 0.8}')
    r=$(api /v1/chat/completions "$body") || return 1
    jq -c .timings <<< "$r" >> "$OUT/$name.tg.jsonl"
    jq -c . <<< "$r" >> "$OUT/$name.gen.jsonl"
  done
  for s in 1 2; do   # a different first line each time: the engine cannot answer the second from its prefix cache
    status "$name" "reading a long prompt $s/2"
    body=$(jq -nc --rawfile t "$LONG_TEXT" --arg s "$s" --argjson n "$LONG_CHARS" \
      '{messages: [{role: "user", content: ("Document " + $s + ". Résume ce document en trois phrases.\n\n" + ($t | .[:$n]))}], max_tokens: 1}')
    r=$(api /v1/chat/completions "$body") || return 1
    jq -c .timings <<< "$r" >> "$OUT/$name.pp.jsonl"
    jq -c . <<< "$r" >> "$OUT/$name.gen.jsonl"
  done
  printf '%s' "$first" > "$OUT/$name.first"
}

measure_quality() { # name: the answers are in $OUT/name.quality.jsonl, one summary line in quality.tsv
  status "$1" "checked tasks"
  python3 -I "$HERE/quality.py" "$PORT" "$OUT/$1" "$OUT/quality.tsv"
}

record() { # name status -> one line of summary.tsv (quality.py writes quality.tsv itself)
  [ "$MODE" = speed ] || return 0
  local n=$1 tg pp drafts acc accepted
  tg=$( [ -f "$OUT/$n.tg.jsonl" ] && jq -r .predicted_per_second "$OUT/$n.tg.jsonl" | median)
  pp=$( [ -f "$OUT/$n.pp.jsonl" ] && jq -r .prompt_per_second "$OUT/$n.pp.jsonl" | sort -n | tail -1 | awk '{printf "%.0f", $1}')
  drafts=$( [ -f "$OUT/$n.tg.jsonl" ] && jq -s 'map(.draft_n // 0) | add' "$OUT/$n.tg.jsonl")
  acc=$( [ -f "$OUT/$n.tg.jsonl" ] && jq -s 'map(.draft_n_accepted // 0) | add' "$OUT/$n.tg.jsonl")
  accepted=""; [ "${drafts:-0}" -gt 0 ] 2>/dev/null && accepted=$(( acc * 100 / drafts ))
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$n" "$2" "$(cat "$OUT/$n.load" 2>/dev/null)" \
    "$(cat "$OUT/$n.first" 2>/dev/null)" "$tg" "$pp" "$accepted" "$(cat "$OUT/$n.foot" 2>/dev/null)" \
    "$(col_max 5 "$OUT/$n.mem.tsv" | awk '{printf "%.1f", $1 / 1048576}')" "$(col_min 3 "$OUT/$n.mem.tsv")" \
    "$(col_max 2 "$OUT/$n.mem.tsv")" "$(col_max 6 "$OUT/$n.mem.tsv")" "$(col_max 2 "$OUT/$n.gpu.tsv")" \
    "$(col_delta 5 "$OUT/$n.gpu.tsv")" "$(col_delta 4 "$OUT/$n.mem.tsv")" >> "$OUT/summary.tsv"
}

status() { [ -n "$CLR" ] && printf '%s  %s%-10s%s %s' "$CLR" "$B" "$1" "$X" "$2"; }

run_config() { # name -> 0 measured, 1 skipped or failed (go on), 2 stopped by the watchdog (abort)
  local name=$1 t0 last ok=0
  configure "$name" || { say "${R}unknown option in: $name (see: $0 list)${X}"; return 1; }
  status "$name" "waiting for memory to settle"
  if ! wait_memory_ok; then
    say "${CLR}  ${R}$name: memory not settled (free $(free_pct) %, pressure $(level_word "$(pressure_level)")), stopping${X}"
    return 2
  fi
  snapshot "$OUT/$name.before.txt"
  t0=$(date +%s)
  perl -MTime::HiRes=time -e 'printf "%.3f\n", time' > "$OUT/$name.t0"   # wall clock of the first line of the log
  start_server "$name"
  memguard_watch "$SPID" "$OUT/$name.mem.tsv" "$OUT/$name.killed" & WPID=$!
  probes_start "$SPID" "$OUT/$name"
  until curl -sf "http://127.0.0.1:$PORT/ready" >/dev/null 2>&1; do   # /health answers before the weights are loaded
    kill -0 "$SPID" 2>/dev/null || break
    if [ $(( $(date +%s) - t0 )) -gt "$LOAD_TIMEOUT" ]; then kill -KILL -- "-$SPID" "$SPID" 2>/dev/null; break; fi
    last=$(tail -1 "$OUT/$name.mem.tsv" 2>/dev/null)
    status "$name" "loading $(( $(date +%s) - t0 )) s · free RAM $(printf '%s' "$last" | cut -f3) % · pressure $(level_word "$(printf '%s' "$last" | cut -f2)")"
    sleep 1
  done
  if kill -0 "$SPID" 2>/dev/null; then
    printf '%s' $(( $(date +%s) - t0 )) > "$OUT/$name.load"
    process_memory "$(model_pid)" "$OUT/$name.memory-loaded.txt"
    awk '/Physical footprint:/ {print $3; exit}' "$OUT/$name.memory-loaded.txt" > "$OUT/$name.foot"
    server_state "$name" loaded
    "measure_$MODE" "$name" && ok=1
    server_state "$name" end
    kill -0 "$SPID" 2>/dev/null && process_memory "$(model_pid)" "$OUT/$name.memory-end.txt"
  fi
  stop_model
  snapshot "$OUT/$name.after.txt"
  if [ -f "$OUT/$name.killed" ]; then
    record "$name" "stopped: $(cat "$OUT/$name.killed")"
    say "${CLR}  ${R}✗ $name: stopped by the watchdog ($(cat "$OUT/$name.killed"))${X}"
    return 2
  fi
  if [ $ok -ne 1 ]; then
    record "$name" "failed"
    say "${CLR}  ${Y}! $name: failed, see $OUT/$name.log${X}"
    return 1
  fi
  record "$name" "ok"
  say "${CLR}  ${G}✓${X} $name"
}

print_table() { # aligned with column(1), which counts accented letters correctly
  say ""
  if [ "$MODE" = speed ] && [ -f "$OUT/summary.tsv" ]; then
    { printf 'config\tstatus\tload\tfirst reply\twriting\treading\tdrafts accepted\tfootprint\tlowest free RAM\tmax wired\tmax GPU\tread from disk\tswap\n'
      awk -F'\t' 'function v(x, u) {return x == "" ? "–" : x u}
        {st = $2 == "ok" ? "ok" : ($2 == "failed" || $2 == "échec") ? "failed" : "stopped"   # échec: rows written before Dec. 8
         printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n", $1, st, v($3, " s"), v($4, " s"), v($5, " tok/s"),
           v($6, " tok/s"), v($7, " %"), v($8), v($10, " %"), v($12, " MiB"), v($13, " MiB"),
           v(int($14 * 16384 / 1048576), " MiB"), v(($15 >= 0 ? "+" : "") $15, " MB")}' "$OUT/summary.tsv"
    } | LC_ALL=en_US.UTF-8 column -t -s $'\t' | sed "1s/.*/${B}&${X}/"
  elif [ -f "$OUT/quality.tsv" ]; then
    LC_ALL=en_US.UTF-8 column -t -s $'\t' "$OUT/quality.tsv"
  fi
  say ""
  say "${D}details: $OUT${X}"
}

preflight() {
  case $MODE in
    speed) [ -f "$LONG_TEXT" ] || die "Set LONG_TEXT to the text the long prompts are cut from (the published runs: llama.cpp 1.1.1's tools/server/README.md)." ;;
    quality) python3 -I "$HERE/quality.py" --check || exit 1 ;;
    *) die "Unknown MODE: $MODE (speed or quality)" ;;
  esac
  [ -x "$SPLASH" ] || die "Splash not found: $SPLASH (qwen4 install)"
  [ -d "$SPLASH_DRAFT" ] || die "DFlash2 draft not found: $SPLASH_DRAFT (qwen4 install)"
  [ -n "$MODEL" ] || MODEL=$(QWEN4_MODELS="$QWEN4_MODELS" python3 -I "$HERE/../install/models.py" --served-file)
  [ -f "$MODEL" ] || die "No model to measure${MODEL:+ at $MODEL}: choose one with qwen4 model <quant>, or set MODEL."
  other_model_running && refuse "A model is already running: stop it before measuring."
  curl -s -o /dev/null "http://127.0.0.1:$PORT/" && refuse "Port $PORT is already in use."
  if [ "${ALLOW_DOCKER:-0}" != 1 ] && orb status 2>/dev/null | grep -q Running; then
    refuse "OrbStack is running and can take up to 8 GB: stop it (orb stop), or run again with ALLOW_DOCKER=1."
  fi
  if [ "$(pressure_level)" -ne 1 ] || [ "$(free_pct)" -lt "$START_FREE_PCT" ]; then
    say "${R}✗ Memory too busy: $(free_pct) % free, pressure $(level_word "$(pressure_level)"). Close some apps:${X}"
    top_apps
    exit 3
  fi
}

main() {
  local c rc worst=0
  [ "${1:-}" = list ] && { say "$OPTIONS"; exit 0; }
  [ $# -gt 0 ] || die "Name at least one configuration (see: $0 list)."
  preflight
  mkdir -p "$OUT"
  [ -f "$OUT/machine.txt" ] || machine_report "$OUT/machine.txt"
  trap on_exit EXIT
  trap 'on_exit; say ""; say "Interrupted. Partial results: $OUT"; exit 130' INT TERM
  say ""
  say "${B}Qwen4 · $MODE${X}  ${D}$(basename "$MODEL")${X}"
  say "${D}free RAM $(free_pct) % · pressure $(level_word "$(pressure_level)") · swap $(swap_mb) MB · watchdog: $GUARD${X}"
  say ""
  for c in "$@"; do
    run_config "$c"; rc=$?
    [ $rc -gt $worst ] && worst=$rc
    [ $rc -eq 2 ] && { say "  ${D}Measurements stopped to protect the Mac.${X}"; break; }
  done
  print_table
  exit $worst
}

[ "${BASH_SOURCE[0]}" != "$0" ] && return 0   # sourced (tests): functions only
main "$@"
