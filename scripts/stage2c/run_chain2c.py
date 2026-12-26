"""Stage 2C unattended chain after the K_S0-only stream (every stage resumable; a stage is skipped when its marker exists).
  0 stream     wait until all 180 manifest files are complete (re-run scripts/stage2c/run_ks_skim.py up to twice for failures)
  1 prepare    scripts/stage2c/prepare_ks_new.py
  2 calib      in parallel: main b = 0..50 all variants (+ tasks) [2 procs]; main b = 51..300 p = 4 + unbounded, no tasks [3 procs];
               closures null / swap b = 0..40 [1 proc]; toys calibration [1 proc] (keeps running in stage 4)
  3 interface  summarize_v2p2, export_interface_v2p2 (frozen), budget2c m40 / m15 x p4 / nom (two at a time)
  4 toys       toys2c --calib with 7 procs (resumes the stage-2 runner's files) and toys2c --ds every 30 min with 2 workers
  5 final      toys_summary2c, t2_summary, make_fig1/3/4_v3, assemble2c
python scripts/stage2c/run_chain2c.py      (log logs/stage2c/chain.log; markers logs/stage2c/chain_<stage>.done; CHAIN_DONE / CHAIN_FAILED)"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "logs" / "stage2c"
PY = sys.executable
S2C = "scripts/stage2c/"
ENV1 = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONIOENCODING="utf-8")
ENV4 = dict(os.environ, OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", MKL_NUM_THREADS="4", DEVIANT_LGBM_THREADS="6", PYTHONIOENCODING="utf-8")
for e in (ENV1, ENV4):
    e.pop("DEVIANT_2C_DEV", None)
    e.pop("DEVIANT_2C_K", None)


def log(*a):
    with open(LOG / "chain.log", "a", encoding="utf-8") as f:
        print(time.strftime("%m-%d %H:%M:%S"), *a, file=f, flush=True)


def start(args, name, env=ENV1):
    lf = open(LOG / f"chain_{name}.log", "a", encoding="utf-8")
    log("start", name, " ".join(args))
    return subprocess.Popen([PY, *args], cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT)


def wait_all(procs):
    bad = []
    for name, p in procs:
        rc = p.wait()
        log("end", name, "rc", rc)
        if rc != 0:
            bad.append(name)
    if bad:
        raise RuntimeError(f"failed: {bad}")


def run(args, name, env=ENV1):
    wait_all([(name, start(args, name, env))])


def kill_tree(p, name):
    """Windows: Popen.terminate() kills only the parent and orphans the ProcessPoolExecutor workers"""
    if p.poll() is None:
        subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)
    p.wait()
    log("stopped", name, "(process tree)")


def marker(stage):
    return LOG / f"chain_{stage}.done"


def stage(name):
    def deco(fn):
        def wrapped():
            if marker(name).exists():
                log("skip", name)
                return
            t0 = time.time()
            fn()
            marker(name).write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
            log("done", name, f"{(time.time() - t0) / 3600:.2f} h")
        return wrapped
    return deco


def n_complete():
    M = json.loads((ROOT / "configs" / "manifests" / "stage2c_dy_ks_extra.json").read_text(encoding="utf-8"))
    n = 0
    for f in M["files"]:
        p = ROOT / f["out"] / "stats.json"
        if p.exists() and json.loads(p.read_text()).get("integrity", {}).get("ok"):
            n += 1
    return n, len(M["files"])


def stream_running():
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { $_.CommandLine -like '*run_ks_skim.py*' } | "
                          "Measure-Object | Select-Object -ExpandProperty Count"], capture_output=True, text=True)
    try:
        return int(out.stdout.strip() or 0) > 0
    except ValueError:
        return True


@stage("stream")
def s_stream():
    retries = 0
    while True:
        n, tot = n_complete()
        if n == tot:
            log("stream complete", n, tot)
            return
        if not stream_running():
            if retries >= 2:
                raise RuntimeError(f"stream incomplete after {retries} retries: {n}/{tot}")
            retries += 1
            log("stream not running with", n, "of", tot, "complete: retry", retries)
            run([S2C + "run_ks_skim.py", "--procs", "6", "--streams", "8", "--budget", "16"], f"stream_retry{retries}")
            continue
        time.sleep(300)


@stage("prepare")
def s_prepare():
    run([S2C + "prepare_ks_new.py"], "prepare")


@stage("calib")
def s_calib():
    ps = [("main_full", start([S2C + "calibrate_v2p2.py", "--spec", "main", "--replicas", "0-51", "--procs", "2"], "main_full")),
          ("main_lite", start([S2C + "calibrate_v2p2.py", "--spec", "main", "--replicas", "51-301", "--procs", "3", "--variants", "nom,4",
                               "--no-tasks"], "main_lite"))]
    clo = start([S2C + "calibrate_v2p2.py", "--spec", "null", "--replicas", "0-41", "--procs", "1", "--variants", "nom,4"], "null")
    toy = start([S2C + "toys2c.py", "--calib", "--procs", "1"], "toys_calib_early")
    wait_all([("null", clo)])
    wait_all([("swap", start([S2C + "calibrate_v2p2.py", "--spec", "swap", "--replicas", "0-41", "--procs", "1", "--variants", "nom,4"], "swap"))])
    wait_all(ps)
    kill_tree(toy, "toys_calib_early")     # a killed toy job leaves no file (atomic writes); later stages resume


@stage("interface")
def s_interface():
    run([S2C + "summarize_v2p2.py"], "summarize")
    if not (ROOT / "outputs" / "stage2" / "calibration_interface_v2p2.json").exists():
        run([S2C + "export_interface_v2p2.py"], "export")
    toy = start([S2C + "toys2c.py", "--calib", "--procs", "4"], "toys_calib_mid")
    for pair in (((40, "4"), (40, "nom")), ((15, "4"), (15, "nom"))):
        wait_all([(f"budget_m{m}_{v}", start([S2C + "budget2c.py", "--mass", str(m), "--var", v, "--nrep", "200"], f"budget_m{m}_{v}", ENV4))
                  for m, v in pair])
    kill_tree(toy, "toys_calib_mid")


@stage("toys")
def s_toys():
    cal = start([S2C + "toys2c.py", "--calib", "--procs", "7"], "toys_calib")
    while True:   # wait up to 30 min for the calib runner, run the downstream on finished toys meanwhile (12-19: no idle wait
        try:      # when the calib jobs were already done elsewhere, e.g. on the Mac mini)
            cal.wait(timeout=1800)
            break
        except subprocess.TimeoutExpired:
            run([S2C + "toys2c.py", "--ds", "--workers", "2"], "toys_ds", ENV4)
    if cal.returncode != 0:
        raise RuntimeError("toys calib failed")
    run([S2C + "toys2c.py", "--ds", "--workers", "4"], "toys_ds", ENV4)


@stage("final")
def s_final():
    run([S2C + "toys_summary2c.py"], "toys_summary")
    if (ROOT / "data" / "stage2c" / "t2").exists():
        run([S2C + "t2_summary.py"], "t2_summary")
    for f in ("make_fig1_v3.py", "make_fig3_v3.py", "make_fig4_v3.py"):
        run([S2C + f], f[:-3])
    run([S2C + "assemble2c.py"], "assemble")


def main():
    LOG.mkdir(parents=True, exist_ok=True)
    log("chain start pid", os.getpid())
    try:
        for fn in (s_stream, s_prepare, s_calib, s_interface, s_toys, s_final):
            fn()
        log("CHAIN_DONE")
    except Exception as e:     # noqa: BLE001
        log("CHAIN_FAILED", repr(e))
        raise


if __name__ == "__main__":
    main()
