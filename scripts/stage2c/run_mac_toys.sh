#!/bin/bash
# Stage 2C T5 toys on the LAN Mac mini (user decision 2026-12-19: all 2160 toy calibrations recomputed on the Mac, so that every
# T5 toy comes from one platform; the laptop's 704 x86 files are kept as data/stage2c/toys_laptop_x86 for a platform comparison).
# Runs scripts/stage2c/toys2c.py --calib with $1 processes (default 2: one worker holds ~5.5 GB) and a memory watchdog: every
# 5 min it logs swap use and memory pressure; if swap use grows by more than 1 GB over its value at start, it stops the runner
# (toy files are written atomically, a killed job leaves no .pkl) and restarts it with 1 process.
# start (from ~/DEVIANT_worker):  nohup caffeinate -dims bash scripts/stage2c/run_mac_toys.sh 2 > logs/run_mac_toys.out 2>&1 < /dev/null &
cd ~/DEVIANT_worker || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONIOENCODING=utf-8
mkdir -p logs
L=logs/toys_calib_mac.log
M=logs/mem_mac.log
procs=${1:-2}
swap_mb() { sysctl -n vm.swapusage | awk '{v=$6; sub("M","",v); print int(v)}'; }
stamp() { date '+%m-%d %H:%M:%S'; }
start_runner() {
  echo "$(stamp) start toys2c --calib --procs $procs" >> "$M"
  .venv/bin/python scripts/stage2c/toys2c.py --calib --procs "$procs" >> "$L" 2>&1 &
  RP=$!
}
base=$(swap_mb)
echo "$(stamp) run_mac_toys pid $$, swap at start ${base} MB" >> "$M"
start_runner
while kill -0 "$RP" 2>/dev/null; do
  s=$(swap_mb)
  n=$(ls data/stage2c/toys | grep -c '\.pkl$')
  echo "$(stamp) swap_used_mb $s (start $base) procs $procs files $n $(memory_pressure | tail -n 1)" >> "$M"
  if [ "$procs" -gt 1 ] && [ $((s - base)) -gt 1024 ]; then
    echo "$(stamp) swap grew by more than 1 GB: stopping the runner and restarting with 1 process" >> "$M"
    pkill -TERM -P "$RP"; kill -TERM "$RP"; wait "$RP" 2>/dev/null
    rm -f data/stage2c/toys/*.tmp
    procs=1; base=$(swap_mb)
    start_runner
  fi
  sleep 300
done
wait "$RP"; rc=$?
echo "$(stamp) runner exit code $rc, files $(ls data/stage2c/toys | grep -c '\.pkl$')" >> "$M"
echo "$(stamp) RUN_MAC_TOYS_DONE rc $rc" >> "$M"
