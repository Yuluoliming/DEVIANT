"""Self-built K_S0 candidates (loose preselection) for every finished Step 0B skim, matched to V0Producer
(slimmedKshortVertices) by the identity of both daughter tracks.
python scripts/ks_build.py [--procs N]   ->  outputs/gate0/ks/<skim>.parquet   (skips skims already done)
python scripts/ks_build.py --skims data/skims/closure --out outputs/gate0/closure/ks --procs 4
    closure skims are nested <dataset>/<file>/ and give <dataset>__<file>.parquet; only skims whose stats.json records
    passed integrity checks are used, <dir>.partial (in progress) never"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from deviant.ks import DxySigma, pairs_event   # noqa: E402

SK = ROOT / "data" / "skims" / "0b"
OUT = ROOT / "outputs" / "gate0" / "ks"
SIG = DxySigma()
TK = 10_000_000          # track key = src * TK + idx


def build(d: Path):
    ev = pd.read_parquet(d / "events.parquet").set_index("ev")
    trk = pd.read_parquet(d / "trk.parquet", columns=["ev", "src", "idx", "pt", "eta", "phi", "q", "vx", "vy", "vz", "dxy", "hp", "npix"])
    trk = trk[(trk.hp == 1) & (trk.pt > 0.7) & (trk.eta.abs() < 2.4)]
    trk["sig"] = np.abs(trk.dxy.to_numpy()) / SIG(trk.pt.to_numpy(), trk.eta.to_numpy(), trk.npix.to_numpy())
    cols = ("pt", "eta", "phi", "q", "vx", "vy", "vz", "dxy", "hp", "src", "idx", "npix", "sig")
    A = {c: trk[c].to_numpy() for c in cols}
    e_arr = trk.ev.to_numpy()
    bounds = np.flatnonzero(np.r_[True, e_arr[1:] != e_arr[:-1], True])
    bsx, bsy = ev.bs_x, ev.bs_y
    parts = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a < 2:
            continue
        e = e_arr[a]
        p = pairs_event({c: A[c][a:b] for c in cols}, bsx.at[e], bsy.at[e])
        if p is not None:
            p["ev"] = np.full(len(p["mass"]), e)
            parts.append(p)
    C = pd.DataFrame({k: np.concatenate([p[k] for p in parts]) for k in parts[0]})
    # V0Producer match: same two daughter tracks
    v0 = pd.read_parquet(d / "v0.parquet")
    v0 = v0[(v0.ndau == 2) & (v0.d1_src >= 0) & (v0.d2_src >= 0)]
    k1 = v0.d1_src.to_numpy().astype(np.int64) * TK + v0.d1_idx.to_numpy()
    k2 = v0.d2_src.to_numpy().astype(np.int64) * TK + v0.d2_idx.to_numpy()
    vkey = pd.DataFrame(dict(ev=v0.ev.to_numpy(), ka=np.minimum(k1, k2), kb=np.maximum(k1, k2), v0_mass=v0.mass.to_numpy(),
                             v0_r=np.hypot(v0.vx.to_numpy() - bsx.loc[v0.ev].to_numpy(), v0.vy.to_numpy() - bsy.loc[v0.ev].to_numpy()),
                             v0_chi2=v0.chi2.to_numpy()))
    if vkey.duplicated(["ev", "ka", "kb"]).any():
        raise RuntimeError(f"{d.name}: two V0Producer candidates share both daughters")
    c1 = C.src1.to_numpy().astype(np.int64) * TK + C.idx1.to_numpy()
    c2 = C.src2.to_numpy().astype(np.int64) * TK + C.idx2.to_numpy()
    C["ka"], C["kb"] = np.minimum(c1, c2), np.maximum(c1, c2)
    C = C.merge(vkey, on=["ev", "ka", "kb"], how="left")
    C["v0_matched"] = C.v0_mass.notna()
    for c in ("weight", "third", "z_pass", "trig_dz", "ngoodpv", "run", "lumi"):
        C[c] = ev[c].loc[C.ev].to_numpy()
    return C, len(v0)


def skim_dirs(root: Path) -> dict:
    """{output name: skim dir}: flat (Step 0B) or nested <dataset>/<file> (closure); finished skims only."""
    out = {}
    for d in sorted(root.iterdir()):
        if not d.is_dir() or d.name.startswith(("_", ".")) or d.name.endswith(".partial"):
            continue
        if (d / "stats.json").exists():
            out[d.name] = d
            continue
        for e in sorted(d.iterdir()):
            if e.is_dir() and not e.name.endswith(".partial") and (e / "stats.json").exists():
                st = json.loads((e / "stats.json").read_text())
                if st.get("integrity", {}).get("ok") and "-electrons-only" not in st.get("skim_version", ""):
                    out[f"{d.name}__{e.name}"] = e
    return out


def run_one(name: str, d: Path, out_dir: Path):
    t0 = time.time()
    C, nv = build(d)
    tmp = out_dir / f"{name}.parquet.tmp"
    C.to_parquet(tmp)
    tmp.replace(out_dir / f"{name}.parquet")   # atomic: a killed run never leaves a partial file that would be skipped
    return (f"{name}: {len(C)} candidates, {int(C.v0_matched.sum())} matched to V0Producer ({nv} V0 with resolved "
            f"daughters), {time.time() - t0:.0f}s")


if __name__ == "__main__":
    import argparse
    from concurrent.futures import ProcessPoolExecutor, as_completed
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--skims", type=Path, default=SK)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    todo = {n: d for n, d in skim_dirs(a.skims).items() if not (a.out / f"{n}.parquet").exists()}
    print(f"{len(todo)} skims to build, {a.procs} processes", flush=True)
    if a.procs <= 1:
        for n, d in todo.items():
            print(run_one(n, d, a.out), flush=True)
    else:
        with ProcessPoolExecutor(a.procs) as ex:
            for fu in as_completed([ex.submit(run_one, n, d, a.out) for n, d in todo.items()]):
                print(fu.result(), flush=True)
