"""Stream every file of the frozen Stage 2C manifest (configs/manifests/stage2c_dy_ks_extra.json) through the K_S0-only
reader (deviant.skim_ks2c) into data/stage2c/ks_skims/<name8>/.
python scripts/stage2c/run_ks_skim.py --procs 6 --streams 8 --budget 16      (resumable; a run lock stops a second runner)
Resume: a file whose directory has stats.json with integrity ok is skipped; <dir>.partial of a killed run is redone."""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from deviant.frozen import load_frozen   # noqa: E402
from run_closure_skim import RunLock      # noqa: E402

MANIFEST = ROOT / "configs" / "manifests" / "stage2c_dy_ks_extra.json"
SK = ROOT / "data" / "stage2c" / "ks_skims"
LOG = ROOT / "logs" / "stage2c"
_GATE, _BUDGET = None, None


def _init_worker(gate, budget):
    global _GATE, _BUDGET
    _GATE, _BUDGET = gate, budget


def done(out: Path) -> bool:
    p = out / "stats.json"
    return p.exists() and json.loads(p.read_text()).get("integrity", {}).get("ok", False)


def job(f, streams, chunk):
    from deviant.skim_ks2c import skim_ks_file
    out = ROOT / f["out"]
    if done(out):
        return f, json.loads((out / "stats.json").read_text()), True
    LOG.mkdir(parents=True, exist_ok=True)
    with open(LOG / f"ks_{out.name}.log", "w") as lf:
        log = lambda *a: print(*a, file=lf, flush=True)   # noqa: E731
        log(f["name"], f["size"] / 1e9, "GB", f["url"])
        st = skim_ks_file(f["url"], out, key=f"{f['dataset']}__{out.name}", file_size=f["size"], chunk=chunk, streams=streams,
                          log=log, gate=_GATE, meta=dict(source=f["source"], recid=f["recid"], name=f["name"], manifest=MANIFEST.name,
                                                         budget=_BUDGET))
        log(f"done in {st['seconds']:.0f}s, fetched {st['bytes_fetched'] / 1e9:.2f} GB")
    return f, st, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--streams", type=int, default=8)
    ap.add_argument("--budget", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=4000)
    a = ap.parse_args()
    M = load_frozen(MANIFEST)
    files = sorted(M["files"], key=lambda f: -f["size"])
    SK.mkdir(parents=True, exist_ok=True)
    with RunLock(SK / ".run.lock"):
        todo = [f for f in files if not done(ROOT / f["out"])]
        print(f"manifest {M['name']} ({len(files)} files); {len(files) - len(todo)} complete, {len(todo)} to do, "
              f"{sum(f['size'] for f in todo) / 1e9:.1f} GB of files; procs {a.procs}, streams {a.streams}, budget {a.budget}", flush=True)
        ctx = mp.get_context("spawn")
        gate = ctx.BoundedSemaphore(a.budget) if a.budget else None
        t0, fetched, n_ok, n_fail = time.time(), 0.0, 0, 0
        with ProcessPoolExecutor(a.procs, mp_context=ctx, initializer=_init_worker, initargs=(gate, a.budget)) as ex:
            futs = {ex.submit(job, f, a.streams, a.chunk): f for f in todo}
            for fu in as_completed(futs):
                f = futs[fu]
                try:
                    _, st, cached = fu.result()
                    fetched += st["bytes_fetched"] / 1e9
                    n_ok += 1
                    el = time.time() - t0
                    print(f"[{el:6.0f}s] {f['name'][:8]}: {st['events']} ev, K_S0 sel10 {st['ks_sel10']}, fetched "
                          f"{st['bytes_fetched'] / 1e9:.2f} of {st['file_size'] / 1e9:.2f} GB in {st['seconds']:.0f}s; total {fetched:.1f} GB, "
                          f"{fetched * 1e3 / max(el, 1):.2f} MB/s; {n_ok}/{len(todo)} done{' (cached)' if cached else ''}", flush=True)
                except Exception as e:  # noqa: BLE001
                    n_fail += 1
                    print(f"[{time.time() - t0:6.0f}s] FAILED {f['name']}: {e!r}", flush=True)
        print(f"finished: {n_ok} ok, {n_fail} failed, {fetched:.1f} GB in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
