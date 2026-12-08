# probes.sh: sourced by bench.sh (after serve/memguard.sh).
# What the Mac is doing before, during and after a run, so that a number can be explained later.
# Read-only: nothing here changes a setting.

gpu_stats() { # GPU memory allocated and in use by every app (MiB), GPU load (%)
  ioreg -r -d 1 -c IOAccelerator 2>/dev/null | awk '
    function v(k,   a, b) { if (split($0, a, "\"" k "\"=") < 2) return 0; split(a[2], b, /[,}]/); return b[1] }
    /PerformanceStatistics/ { printf "%d\t%d\t%d", v("Alloc system memory") / 1048576, v("In use system memory") / 1048576, v("Device Utilization %"); f = 1; exit }
    END { if (!f) printf "0\t0\t0" }'
}
pageins() { vm_stat | awk '/^Pageins/ {gsub(/\./, "", $2); print $2}'; }
thermal_level() { notifyutil -g com.apple.system.thermalpressurelevel 2>/dev/null | awk '{print $2 + 0}'; }   # 0 = nominal
open_apps() { lsappinfo visibleProcessList 2>/dev/null | grep -oE '"[^"]+"' | tr -d '"' | tr '\n' ',' | sed 's/,$//'; }

section() { printf '\n===== %s =====\n' "$1"; }

snapshot() { # file: the whole machine at one instant
  {
    section "time"; date '+%Y-%m-%d %H:%M:%S %z'; uptime
    section "summary"
    printf 'free\t%s %%\npressure\t%s\nswap\t%s MB\nwired\t%s MiB\n' "$(free_pct)" "$(level_word "$(pressure_level)")" "$(swap_mb)" "$(wired_mb)"
    printf 'GPU (allocated MiB, in use MiB, load %%)\t%s\n' "$(gpu_stats | tr '\t' ' ')"
    printf 'thermal pressure (0 = nominal)\t%s\n' "$(thermal_level)"
    printf 'visible apps\t%s\n' "$(open_apps)"
    section "memory_pressure"; memory_pressure 2>&1
    section "vm_stat"; vm_stat
    section "sysctl"; sysctl vm.swapusage vm.loadavg kern.memorystatus_level kern.memorystatus_vm_pressure_level iogpu 2>&1
    section "swap files"; ls -la /private/var/vm/ 2>&1
    section "GPU (ioreg)"; ioreg -r -d 1 -c IOAccelerator 2>/dev/null | grep -E 'PerformanceStatistics|"model"'
    section "power and heat"; pmset -g therm 2>&1; pmset -g batt 2>&1; pmset -g 2>&1 | grep -E 'lowpowermode|powermode|hibernatemode|standby|displaysleep| sleep'
    section "what prevents sleep"; pmset -g assertions 2>&1 | head -40
    section "disks"; df -h / /Volumes/* 2>/dev/null
    section "Spotlight and Time Machine"; mdutil -s / 2>&1; tmutil status 2>&1 | grep -E 'Running|Percent|BackupPhase'
    section "top (30 largest in memory)"; top -l 1 -n 30 -o mem -stats pid,command,cpu,mem,cmprs,purg,pageins,faults,threads,state 2>&1
    section "all processes (by memory)"; ps -axm -o pid,ppid,pcpu,pmem,rss,vsz,etime,state,comm 2>&1
  } > "$1" 2>&1
}

machine_report() { # file: what does not change during a series of runs
  {
    section "system"; sw_vers; uname -a
    section "hardware"; system_profiler -detailLevel mini SPHardwareDataType SPMemoryDataType SPDisplaysDataType SPNVMeDataType SPStorageDataType SPPowerDataType SPUSBDataType 2>&1
    section "sysctl"; sysctl hw machdep.cpu kern.osversion kern.osproductversion vm.swapusage vm.compressor_mode iogpu 2>&1
    section "pmset"; pmset -g custom 2>&1
    section "Splash"; echo "$SPLASH"; "$SPLASH" --version 2>&1
    [ -f "$(dirname "$SPLASH")/VERSION" ] && echo "rebuilt engine (install/splash-build.sh) of $(cat "$(dirname "$SPLASH")/VERSION")"
    section "model"; ls -laL "$(dirname "$MODEL")" "$SPLASH_DRAFT" 2>&1; df -h "$MODEL" 2>&1
    section "scripts"; shasum -a 256 "$HERE"/*.sh "$HERE"/*.py "$HERE/../serve/memguard.sh" 2>&1
    section "variables"; env | grep -E '^(QWEN4_MODELS|SPLASH|MODE|GUARD|OUT|MODEL|LONG_|GREEDY|GEN_TOKENS|START_FREE_PCT|SWAP_|KILL_|WIRED_|STALL_|SUITE|TASKS|MAX_TOKENS|TRIES|AGENT|SETUP|EFFORT|THINK|TOOLS|TEMPERATURE|TOP_|MIN_P|PRESENCE|SEED|TRY_SECONDS|NEEDLE_CHARS|HARD|HARNESS|STEPS|MATHS_SEED)' | sort
  } > "$1" 2>&1
}

PROBE_PIDS=""

probes_start() { # pid prefix: samplers that live as long as pid
  local pid=$1 p=$2
  vm_stat 2 > "$p.vmstat.txt" 2>&1 & PROBE_PIDS="$PROBE_PIDS $!"        # every paging counter, every 2 s
  iostat -d -w 2 > "$p.iostat.txt" 2>&1 & PROBE_PIDS="$PROBE_PIDS $!"   # disk throughput, every 2 s
  ( # GPU memory, page-ins, heat, load and the model process, every 2 s
    while kill -0 "$pid" 2>/dev/null; do
      printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$(date +%s)" "$(gpu_stats)" "$(pageins)" "$(thermal_level)" \
        "$(sysctl -n vm.loadavg | awk '{print $2}')" "$(ps -o pcpu=,rss= -p "$pid" 2>/dev/null | awk '{print $1 "\t" $2}')" >> "$p.gpu.tsv"
      sleep 2
    done ) & PROBE_PIDS="$PROBE_PIDS $!"
  ( # who else uses the CPU, every 15 s (second sample of top: the first has no CPU figures)
    while kill -0 "$pid" 2>/dev/null; do
      top -l 2 -s 1 -n 12 -o cpu -stats pid,command,cpu,mem,cmprs,pageins,faults,threads,power 2>/dev/null |
        awk '/^Processes:/ {n++} n == 2' >> "$p.top.txt"
      sleep 14
    done ) & PROBE_PIDS="$PROBE_PIDS $!"
}

probes_stop() {
  local pid
  for pid in $PROBE_PIDS; do kill "$pid" 2>/dev/null; done
  for pid in $PROBE_PIDS; do wait "$pid" 2>/dev/null; done
  PROBE_PIDS=""
}

process_memory() { # pid file: where the memory of the model process is (pauses it for a second: never during a timing)
  { section "vmmap --summary"; vmmap --summary "$1" 2>&1; section "footprint"; footprint "$1" 2>&1; } > "$2"
}
