"""Stream the Step 0B files (DoubleMuon data, DY MC) into data/skims/0b/<tag>_<file>/.
python scripts/run_skim_0b.py --tags data_G:5,data_H:5,dy_amcnlo:6 --procs 3 --streams 6
python scripts/run_skim_0b.py --test data_G --max-events 3000
python scripts/run_skim_0b.py --tags "dy_amcnlo:24~" --procs 5 --streams 8 --budget 16

--budget N caps the number of HTTP transfers in flight over all processes together (a shared semaphore); each file then
has up to --streams persistent connections, of which only the ones holding a permit transfer.  Without --budget each
file transfers on up to --streams connections."""
import argparse
import json
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "data" / "skims" / "0b"
LOG = ROOT / "logs"
_GATE, _BUDGET = None, None


def _init_worker(gate, budget):
    global _GATE, _BUDGET
    _GATE, _BUDGET = gate, budget


def pick(cat, tag, k):
    """k files spread over the record (sorted by name), deterministic.  'tag:k' uses the integer step len//k (the first
    Step 0B batch); 'tag:k~' uses index round(i*len/k), which for DY with k = 24 is a superset of the k = 6 batch."""
    even = str(k).endswith("~")
    k = int(str(k).rstrip("~"))
    files = sorted(cat[tag]["files"], key=lambda f: f["name"])
    if even:
        return [files[int(round(i * len(files) / k))] for i in range(k)]
    step = max(len(files) // k, 1)
    return [files[i * step] for i in range(k)]


# explicit sample metadata: is_mc is never inferred from a tag prefix.  The LO madgraphMLM DY (35670) is not a Step 0B
# sample and is refused here; it is skimmed only by scripts/run_closure_skim.py into data/skims/closure/dy_lo_mlm/.
IS_MC = {"data_G": False, "data_H": False, "dy_amcnlo": True}


def job(tag, f, streams, chunk, max_events, outname=None):
    if tag not in IS_MC:
        raise ValueError(f"tag {tag!r} has no explicit is_mc entry in run_skim_0b.IS_MC")
    from deviant.skim0b import skim_file_0b
    name = outname or f"{tag}_{f['name'].split('.')[0][:8]}"
    out = OUT / name
    if (out / "stats.json").exists() and max_events is None:
        return name, json.loads((out / "stats.json").read_text()), True
    lf = open(LOG / f"skim0b_{name}.log", "w")
    log = lambda *a: (print(*a, file=lf, flush=True))   # noqa: E731
    log(tag, f["name"], f["size"] / 1e9, "GB", f["url"])
    st = skim_file_0b(f["url"], out, is_mc=IS_MC[tag], file_size=f["size"], chunk=chunk, streams=streams,
                      max_events=max_events, log=log, gate=_GATE)
    st.update(tag=tag, name=f["name"], budget=_BUDGET)
    (out / "stats.json").write_text(json.dumps(st, indent=1))
    return name, st, False


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default="data_G:5,data_H:5,dy_amcnlo:6")
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--streams", type=int, default=6)
    ap.add_argument("--chunk", type=int, default=4000)
    ap.add_argument("--test", default=None)
    ap.add_argument("--max-events", type=int, default=None)
    ap.add_argument("--budget", type=int, default=None, help="max transfers in flight over all processes")
    a = ap.parse_args()
    cat = {r["tag"]: r for r in json.loads((ROOT / "configs" / "step0b_catalog.json").read_text())}
    if a.test:
        f = pick(cat, a.test, 1)[0]
        t0 = time.time()
        name, st, _ = job(a.test, f, a.streams, a.chunk, a.max_events, outname=f"_test_{a.test}")
        print(json.dumps({k: v for k, v in st.items() if k != "url"}, indent=1), f"{time.time() - t0:.0f}s")
        sys.exit()
    per_tag = []
    for spec in a.tags.split(","):
        tag, k = spec.split(":")
        per_tag.append([(tag, f) for f in pick(cat, tag, k)])
    jobs = [x for grp in __import__("itertools").zip_longest(*per_tag) for x in grp if x is not None]   # round robin
    print(f"{len(jobs)} files, {sum(f['size'] for _, f in jobs) / 1e9:.1f} GB", flush=True)
    t0 = time.time()
    ctx = mp.get_context("spawn")
    gate = ctx.BoundedSemaphore(a.budget) if a.budget else None
    print(f"procs {a.procs}, connections per file {a.streams}, transfer budget {a.budget or a.procs * a.streams}", flush=True)
    with ProcessPoolExecutor(a.procs, mp_context=ctx, initializer=_init_worker, initargs=(gate, a.budget)) as ex:
        futs = {ex.submit(job, tag, f, a.streams, a.chunk, None): (tag, f) for tag, f in jobs}
        for fu in as_completed(futs):
            tag, f = futs[fu]
            try:
                name, st, cached = fu.result()
                print(f"[{time.time() - t0:6.0f}s] {name}: {st['events']} ev, fetched {st['bytes_fetched'] / 1e9:.2f} of "
                      f"{st['file_size'] / 1e9:.2f} GB, skim {st['skim_bytes'] / 1e6:.0f} MB{' (cached)' if cached else ''}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[{time.time() - t0:6.0f}s] FAILED {tag} {f['name']}: {e!r}", flush=True)
