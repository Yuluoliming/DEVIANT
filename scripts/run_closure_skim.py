"""Stream every file of the frozen closure manifest (configs/manifests/gate0_closure.json) into data/skims/closure/.
python scripts/run_closure_skim.py --procs 6 --streams 8 --budget 16          # the whole manifest, resumable
python scripts/run_closure_skim.py --test dy_lo_mlm --max-events 2000          # one file into data/skims/closure/_test/

Resume: a file whose output directory has stats.json with integrity ok is skipped; a <dir>.partial left by a killed run
is deleted and that file redone.  A run lock (data/skims/closure/.run.lock, with the PID) stops a second runner from
touching the same directories.  is_mc and the dataset come from the manifest only."""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from deviant.frozen import load_frozen   # noqa: E402

MANIFEST = ROOT / "configs" / "manifests" / "gate0_closure.json"
SK = ROOT / "data" / "skims" / "closure"
LOG = ROOT / "logs" / "closure"
_GATE, _BUDGET = None, None


def _init_worker(gate, budget):
    global _GATE, _BUDGET
    _GATE, _BUDGET = gate, budget


def done(out: Path) -> bool:
    p = out / "stats.json"
    return p.exists() and json.loads(p.read_text()).get("integrity", {}).get("ok", False)


def job(f, streams, chunk, max_events=None, out_override=None):
    from deviant.skim_v2 import skim_electrons_only, skim_file_v2
    out = Path(out_override) if out_override else ROOT / f["out"]
    if out_override is None and done(out):
        return f, json.loads((out / "stats.json").read_text()), True
    LOG.mkdir(parents=True, exist_ok=True)
    tag = out.parent.name + "_" + out.name
    with open(LOG / f"{tag}{'_test' if out_override else ''}.log", "w") as lf:
        log = lambda *a: print(*a, file=lf, flush=True)   # noqa: E731
        log(f["dataset"], f["source"], f["job"], f["name"], f["size"] / 1e9, "GB", f["url"])
        meta = dict(source=f["source"], recid=f["recid"], name=f["name"], manifest=MANIFEST.name, budget=_BUDGET)
        if f["job"] == "skim_v2":
            st = skim_file_v2(f["url"], out, is_mc=f["is_mc"], dataset=f["dataset"], file_size=f["size"], chunk=chunk,
                              streams=streams, max_events=max_events, log=log, gate=_GATE, meta=meta)
        elif f["job"] == "electrons_only":
            st = skim_electrons_only(f["url"], out, dataset=f["dataset"], file_size=f["size"], streams=streams,
                                     max_events=max_events, log=log, gate=_GATE, meta=meta)
        else:
            raise ValueError(f"unknown job {f['job']}")
        log(f"done in {st['seconds']:.0f}s, fetched {st['bytes_fetched'] / 1e9:.2f} GB")
    return f, st, False


class RunLock:
    def __init__(self, path: Path):
        self.path = path

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            pid = int(self.path.read_text().split()[0])
            alive = False
            try:
                import psutil
                alive = psutil.pid_exists(pid)
            except ImportError:
                alive = True
            if alive:
                raise SystemExit(f"{self.path} held by PID {pid}: another runner is active")
        self.path.write_text(f"{os.getpid()} {time.strftime('%Y-%m-%d %H:%M:%S')}")
        return self

    def __exit__(self, *a):
        self.path.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--streams", type=int, default=8)
    ap.add_argument("--budget", type=int, default=16, help="max HTTP transfers in flight over all processes")
    ap.add_argument("--chunk", type=int, default=4000)
    ap.add_argument("--only", default=None, help="comma list of dataset:source:job keys to run (default: all)")
    ap.add_argument("--test", default=None, help="dataset: skim the first such file into data/skims/closure/_test/")
    ap.add_argument("--max-events", type=int, default=None)
    a = ap.parse_args()
    M = load_frozen(MANIFEST)
    files = M["files"]
    if a.test:
        f = [x for x in files if x["dataset"] == a.test][0]
        out = SK / "_test" / f"{a.test}_{f['job']}"
        if out.exists():
            import shutil
            shutil.rmtree(out)
        t0 = time.time()
        _, st, _ = job(f, a.streams, a.chunk, a.max_events, out_override=str(out))
        print(json.dumps({k: v for k, v in st.items() if k not in ("url", "integrity")}, indent=1), f"{time.time() - t0:.0f}s")
        print("integrity:", st["integrity"]["ok"], {k: v["rows"] for k, v in st["integrity"]["tables"].items()})
        return
    if a.only:
        keys = set(a.only.split(","))
        files = [f for f in files if f"{f['dataset']}:{f['source']}:{f['job']}" in keys]
    # pilot first (one Step 0B data file, for the v2-vs-0B consistency check, and two new data files), then big LO files,
    # then the other data (new before old), electrons-only patches last: the slow tail is short files
    order = {"lo_60": 0, "new_20": 1, "step0b_10": 2, "step0b_24": 3}
    pilot = ([sorted([f for f in files if f["source"] == "step0b_10"], key=lambda f: f["name"])[:1]]
             + [sorted([f for f in files if f["source"] == "new_20"], key=lambda f: f["name"])[:2]])
    pilot = {f["name"] for grp in pilot for f in grp}
    files = sorted(files, key=lambda f: (f["name"] not in pilot, order[f["source"]], -f["size"]))
    with RunLock(SK / ".run.lock"):
        todo = [f for f in files if not done(ROOT / f["out"])]
        print(f"manifest {M['name']} ({len(M['files'])} files); {len(files) - len(todo)} complete, {len(todo)} to do, "
              f"{sum(f['size'] for f in todo) / 1e9:.1f} GB of files", flush=True)
        ctx = mp.get_context("spawn")
        gate = ctx.BoundedSemaphore(a.budget) if a.budget else None
        print(f"procs {a.procs}, connections per file {a.streams}, transfer budget {a.budget}", flush=True)
        t0, fetched, n_ok, n_fail = time.time(), 0.0, 0, 0
        with ProcessPoolExecutor(a.procs, mp_context=ctx, initializer=_init_worker, initargs=(gate, a.budget)) as ex:
            futs = {ex.submit(job, f, a.streams, a.chunk): f for f in todo}
            for fu in as_completed(futs):
                f = futs[fu]
                try:
                    _, st, cached = fu.result()
                    fetched += st["bytes_fetched"] / 1e9; n_ok += 1
                    el = time.time() - t0
                    print(f"[{el:6.0f}s] {f['dataset']}:{f['source']} {f['name'][:8]}: {st['events']} ev, fetched "
                          f"{st['bytes_fetched'] / 1e9:.2f} of {st['file_size'] / 1e9:.2f} GB in {st['seconds']:.0f}s; "
                          f"total {fetched:.1f} GB, {fetched * 1e3 / max(el, 1):.2f} MB/s; {n_ok}/{len(todo)} done"
                          f"{' (cached)' if cached else ''}", flush=True)
                except Exception as e:  # noqa: BLE001
                    n_fail += 1
                    print(f"[{time.time() - t0:6.0f}s] FAILED {f['dataset']} {f['name']}: {e!r}", flush=True)
        print(f"finished: {n_ok} ok, {n_fail} failed, {fetched:.1f} GB in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
