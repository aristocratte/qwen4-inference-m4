# memguard.sh: sourced by serve/serve.sh and research/bench.sh.
# Memory probes, and a watchdog that kills a process before macOS runs short of memory
# (the Mac froze on 5 Dec 2026 when a 23 GB model loaded next to busy apps).
# Loading this model briefly drives macOS to critical pressure while it squeezes the other apps, then
# it settles. So by default (GUARD=freeze) only a real freeze kills: the Mac not answering for 10 s.
# GUARD=strict also kills on critical pressure, low free memory, wired ceiling or swap growth.
# GUARD=off: no watchdog.
GUARD="${GUARD:-freeze}"
KILL_FREE_PCT="${KILL_FREE_PCT:-5}"      # kill below this much free memory
SWAP_GROWTH_MB="${SWAP_GROWTH_MB:-768}"  # kill if swap grows more than this while watching (0 = off)
WIRED_MAX_MB="${WIRED_MAX_MB:-$(( $(sysctl -n hw.memsize) / 1048576 - 1536 ))}"   # locked memory ceiling
STALL_SECS="${STALL_SECS:-$([ "$GUARD" = strict ] && echo 2.5 || echo 10)}"   # kill if one half-second sample takes longer

pressure_level() { sysctl -n kern.memorystatus_vm_pressure_level 2>/dev/null || echo 1; }   # 1 normal, 2 warn, 4 critical
free_pct() { local f; f=$(memory_pressure 2>/dev/null | awk -F': ' '/free percentage/ {print $2 + 0}'); echo "${f:-100}"; }
swap_mb() { sysctl -n vm.swapusage | awk '{v = $6; u = substr(v, length(v)); v += 0; print int(u == "G" ? v * 1024 : v)}'; }
wired_mb() { vm_stat | awk '/page size of/ {ps = $8} /Pages wired down/ {gsub(/\./, "", $4); print int($4 * ps / 1048576)}'; }
level_word() { case $1 in 1) echo "normal" ;; 2) echo "high" ;; *) echo "critical" ;; esac; }
other_model_running() { # by process name, so a command line that merely mentions one does not count
  pgrep -x llama-server >/dev/null || pgrep -x "LM Studio" >/dev/null ||
    pgrep -f "mlx_lm\.(server|generate|chat)|ollama runner|ollama_llama_server|/engine/splash( |\$)" >/dev/null
}
top_apps() { ps -axm -o rss=,comm= | head -6 | awk '{r = $1; $1 = ""; n = split($0, p, "/"); printf "    %4.1f GB  %s\n", r / 1048576, p[n]}'; }

memguard_watch() { # pid samples_file reason_file: samples twice a second until pid exits
  local pid=$1 samples=$2 reason_file=$3 swap0 lvl free swap rss wired now last gap reason=""
  swap0=$(swap_mb); last=$(perl -MTime::HiRes=time -e 'printf "%.2f", time')
  while kill -0 "$pid" 2>/dev/null; do
    now=$(perl -MTime::HiRes=time -e 'printf "%.2f", time')
    gap=$(awk -v a="$now" -v b="$last" 'BEGIN {printf "%.1f", a - b}'); last=$now
    lvl=$(pressure_level); free=$(free_pct); swap=$(swap_mb); wired=$(wired_mb)
    rss=$(ps -o rss= -p "$pid" 2>/dev/null | tr -d ' ')
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$(date +%s)" "$lvl" "$free" "$swap" "${rss:-0}" "$wired" >> "$samples"
    if awk -v g="$gap" -v m="$STALL_SECS" 'BEGIN {exit !(g > m)}'; then reason="the Mac stopped answering ($gap s for one sample)"
    elif [ "$GUARD" != strict ]; then :
    elif [ "$lvl" -ge 4 ]; then reason="critical memory pressure"
    elif [ "$wired" -gt "$WIRED_MAX_MB" ]; then reason="wired memory at $((wired / 1024)) GB of $(( $(sysctl -n hw.memsize) / 1073741824 ))"
    elif [ "$free" -lt "$KILL_FREE_PCT" ]; then reason="free memory at $free %"
    elif [ "$SWAP_GROWTH_MB" -gt 0 ] && [ $((swap - swap0)) -gt "$SWAP_GROWTH_MB" ]; then reason="swap +$((swap - swap0)) MB"
    fi
    if [ -n "$reason" ]; then
      kill -KILL -- "-$pid" 2>/dev/null   # an engine made of several processes runs as its own group
      kill -KILL "$pid" 2>/dev/null
      printf '%s\n' "$reason" > "$reason_file"
      return
    fi
    sleep 0.5
  done
}
