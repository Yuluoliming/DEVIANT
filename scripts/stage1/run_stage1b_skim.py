"""Stage 1B re-stream: the frozen v2 skim (src/deviant/skim_v2.py, unchanged) over configs/manifests/stage1b_restream.json
(19 online signal files, then the 24 aMC@NLO DY 35668 files).  Streaming only (no raw MiniAOD on disk), resumable, one
runner at a time (data/skims/stage1b/.run.lock), total HTTP transfers bounded by --budget.
python scripts/stage1/run_stage1b_skim.py --only sig --procs 6 --streams 8 --budget 16
python scripts/stage1/run_stage1b_skim.py --test sig --max-events 300"""
import argparse
import json
import multiprocessing as mp
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import run_closure_skim as RC   # noqa: E402  (RunLock, done, worker gate)

MANIFEST = ROOT / "configs" / "manifests" / "stage1b_restream.json"
SK = ROOT / "data" / "skims" / "stage1b"
LOG = ROOT / "logs" / "stage1b_skim"


def job(f, streams, chunk, max_events=None, out_override=None):
    from deviant.skim_v2 import skim_file_v2
    out = Path(out_override) if out_override else ROOT / f["out"]
    if out_override is None and RC.done(out):
        return f, json.loads((out / "stats.json").read_text(encoding="utf-8")), True
    LOG.mkdir(parents=True, exist_ok=True)
    with open(LOG / f"{out.parent.name}_{out.name}{'_test' if out_override else ''}.log", "w", encoding="utf-8") as lf:
        log = lambda *a: print(*a, file=lf, flush=True)   # noqa: E731
        log(f["dataset"], f["name"], f["size"] / 1e9, "GB", f["url"])
        meta = dict(source=f["source"], recid=f["recid"], name=f["name"], manifest=MANIFEST.name, budget=RC._BUDGET)
        st = skim_file_v2(f["url"], out, is_mc=f["is_mc"], dataset=f["dataset"], file_size=f["size"], chunk=chunk,
                          streams=streams, max_events=max_events, log=log, gate=RC._GATE, meta=meta)
        log(f"done in {st['seconds']:.0f}s, fetched {st['bytes_fetched'] / 1e9:.2f} GB")
    return f, st, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--streams", type=int, default=8)
    ap.add_argument("--budget", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=4000)
    ap.add_argument("--only", default=None, help="dataset to run (sig or dy_amcnlo); default all")
    ap.add_argument("--test", default=None)
    ap.add_argument("--max-events", type=int, default=None)
    a = ap.parse_args()
    files = json.loads(MANIFEST.read_text(encoding="utf-8"))["files"]
    if a.test:
        f = sorted([x for x in files if x["dataset"] == a.test], key=lambda x: x["size"])[0]
        out = SK / "_test" / f"{a.test}"
        if out.exists():
            shutil.rmtree(out)
        t0 = time.time()
        _, st, _ = job(f, a.streams, a.chunk, a.max_events, out_override=str(out))
        print(f["name"], json.dumps({k: v for k, v in st.items() if k not in ("url", "integrity")})[:1500], f"{time.time() - t0:.0f}s")
        print("integrity:", st["integrity"]["ok"], {k: v["rows"] for k, v in st["integrity"]["tables"].items()})
        return
    if a.only:
        files = [f for f in files if f["dataset"] == a.only]
    files = sorted(files, key=lambda f: (f["dataset"] != "sig", -f["size"]))
    with RC.RunLock(SK / ".run.lock"):
        todo = [f for f in files if not RC.done(ROOT / f["out"])]
        print(f"{len(files) - len(todo)} complete, {len(todo)} to do, {sum(f['size'] for f in todo) / 1e9:.1f} GB of files", flush=True)
        ctx = mp.get_context("spawn")
        gate = ctx.BoundedSemaphore(a.budget) if a.budget else None
        t0, fetched, n_ok, n_fail = time.time(), 0.0, 0, 0
        with ProcessPoolExecutor(a.procs, mp_context=ctx, initializer=RC._init_worker, initargs=(gate, a.budget)) as ex:
            futs = {ex.submit(job, f, a.streams, a.chunk): f for f in todo}
            for fu in as_completed(futs):
                f = futs[fu]
                try:
                    _, st, cached = fu.result()
                    fetched += st["bytes_fetched"] / 1e9; n_ok += 1
                    el = time.time() - t0
                    print(f"[{el:6.0f}s] {f['dataset']} {f['name'][:8]}: {st['events']} ev, fetched {st['bytes_fetched'] / 1e9:.2f} of "
                          f"{st['file_size'] / 1e9:.2f} GB in {st['seconds']:.0f}s; total {fetched:.1f} GB, "
                          f"{fetched * 1e3 / max(el, 1):.2f} MB/s; {n_ok}/{len(todo)} done{' (cached)' if cached else ''}", flush=True)
                except Exception as e:  # noqa: BLE001
                    n_fail += 1
                    print(f"[{time.time() - t0:6.0f}s] FAILED {f['dataset']} {f['name']}: {e!r}", flush=True)
        print(f"finished: {n_ok} ok, {n_fail} failed, {fetched:.1f} GB in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
