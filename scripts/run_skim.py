"""Stream every online signal MiniAOD file of the wanted (mS, ctau) points into data/skims/sig/.

  python scripts/run_skim.py                 # mS 40 and 15, ctau 10 and 100 mm, all production modes
  python scripts/run_skim.py --procs 3 --streams 6
Files already skimmed (stats.json present) are skipped.
"""
import argparse
import concurrent.futures as cf
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def job(args):
    url, out, streams, chunk = args
    from deviant.skim import skim_file
    lines = []
    s = skim_file(url, Path(out), chunk=chunk, streams=streams, log=lines.append)
    return out, s, lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--streams", type=int, default=6)
    ap.add_argument("--chunk", type=int, default=2500)
    ap.add_argument("--mS", type=int, nargs="*", default=[40, 15])
    ap.add_argument("--ctau", type=float, nargs="*", default=[10.0, 100.0])
    a = ap.parse_args()
    cat = json.loads((ROOT / "configs" / "signal_catalog.json").read_text())
    todo = []
    for r in sorted(cat, key=lambda r: (-r["mS"], r["ctau_mm"], r["mode"])):
        if r["mS"] not in a.mS or r["ctau_mm"] not in a.ctau:
            continue
        for f in r["files"]:
            if f["availability"] != "online":
                continue
            out = ROOT / "data" / "skims" / "sig" / f"{r['recid']}_{r['mode']}_mS{r['mS']}_ct{r['ctau_mm']:g}_{f['name'][:8]}"
            if (out / "stats.json").exists():
                continue
            todo.append((f["url"], str(out), a.streams, a.chunk))
    print(f"{len(todo)} files to skim, {a.procs} in parallel x {a.streams} streams", flush=True)
    t0 = time.time()
    with cf.ProcessPoolExecutor(a.procs) as ex:
        for out, s, lines in ex.map(job, todo):
            print(f"{Path(out).name}: {s['events']} events, fetched {s['bytes_fetched'] / 1e6:.0f} of {s['file_size'] / 1e6:.0f} MB,"
                  f" skim {s['skim_bytes'] / 1e6:.1f} MB, lostTracks {s['n_reco_by_src'][1]}, decode errors {s['decode_errors']},"
                  f" {s['seconds']:.0f} s  [elapsed {time.time() - t0:.0f} s]", flush=True)
            for ln in lines:
                print(ln, flush=True)


if __name__ == "__main__":
    main()
