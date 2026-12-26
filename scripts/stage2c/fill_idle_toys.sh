#!/usr/bin/env bash
# Stage 2C helper: use the 4 process slots that sit idle once main_lite (b = 51..300) and the swap closure have finished
# while main_full (b = 0..50, all variants + tasks, 2 procs) is still running.  Runs toy calibrations for toys 225..239
# (family F6, high j: the chain's early runner works through toy_order() from j = 0, so the two never meet), and stops
# its own process tree as soon as the chain logs "done calib" (the interface stage then starts its own toy runner and the
# budgets).  Toy files are written atomically; a killed job leaves no file and later runners redo it.
cd /e/DEVIANT || exit 1
L=logs/stage2c/fill_idle_toys.log
say() { echo "$(date '+%m-%d %H:%M:%S') $*" >> "$L"; }
calib_over() { grep -q -e "done calib" -e "CHAIN_FAILED" logs/stage2c/chain.log; }
say "helper start pid $$"
while :; do
  calib_over && { say "calib over before the idle window: nothing to do"; exit 0; }
  n=$(ls data/stage2c/replicas/main_*.pkl 2>/dev/null | sed -n 's/.*main_\([0-9]*\)\.pkl/\1/p' | awk '$1+0 >= 51' | wc -l)
  if [ "$n" -ge 250 ] && grep -q "end swap rc" logs/stage2c/chain.log; then break; fi
  sleep 120
done
say "main_lite 250/250 and swap done: starting toys2c --calib --procs 4 --toys 225-239"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONIOENCODING=utf-8 \
  python scripts/stage2c/toys2c.py --calib --procs 4 --toys 225-239 >> logs/stage2c/chain_toys_calib_idle.log 2>&1 &
P=$!
WPID=$(cat /proc/$P/winpid 2>/dev/null)
say "toy runner bash pid $P win pid $WPID"
while kill -0 $P 2>/dev/null; do
  if calib_over; then
    say "calib over: stopping toy runner tree $WPID"
    taskkill //PID "$WPID" //T //F >> "$L" 2>&1
    break
  fi
  sleep 60
done
wait $P 2>/dev/null
say "helper end"
