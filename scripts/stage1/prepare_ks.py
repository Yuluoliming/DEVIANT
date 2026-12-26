"""Stage 1A input tables: frozen-cut K_S0 candidates of the 30 DoubleMuon files (golden-JSON masked) and of the 60 LO DY
35670 files, sf_denom third only (event % 3 == 0; train and eval rows are filtered out at read time and never loaded).

Per candidate, besides the K_S0 table columns: the event number (odd/even split), the beam spot, the vertex azimuth, the
3D opening angle and the (eta, phi) distance of the two legs at the decay vertex, and the local track density
(stored tracks, i.e. pT > 0.7 GeV and |dxy| > 100 um, within dR < 0.4 of the K_S0 direction, legs excluded).
Two selections are kept: legs pT > 1 GeV (sel10, main) and legs pT > 0.7 GeV (sel07, ramp-crossing check); each is
deduplicated on its own exactly as in the Gate 0 closure (scripts/gate0_closure.py select()).

python scripts/stage1/prepare_ks.py --procs 12  ->  data/stage1/ks_{data,mc}.parquet"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from deviant.frozen import load_frozen   # noqa: E402
from deviant.lumimask import LumiMask   # noqa: E402

MAN = load_frozen(ROOT / "configs" / "manifests" / "gate0_closure.json")
KSC = ROOT / "outputs" / "gate0" / "closure" / "ks"
OUT = ROOT / "data" / "stage1"
M_PI = 0.13957
KEEP = ["mass", "r", "x", "y", "z", "doca", "cos2d", "pt", "eta", "pt1", "eta1", "dxy1", "sig1", "npix1", "src1", "idx1",
        "pt2", "eta2", "dxy2", "sig2", "npix2", "src2", "idx2", "ev", "v0_matched", "weight", "third", "z_pass", "ngoodpv",
        "run", "lumi"]


def opening(S):
    """3D opening angle and (eta, phi) distance of the legs at the vertex, from the pi pi mass and the leg momenta
    (|p| and eta do not change along a helix; the mass was computed from the momenta at the crossing point)."""
    p1, p2 = S.pt1 * np.cosh(S.eta1), S.pt2 * np.cosh(S.eta2)
    e1, e2 = np.sqrt(p1 ** 2 + M_PI ** 2), np.sqrt(p2 ** 2 + M_PI ** 2)
    cth = np.clip((e1 * e2 - (S.mass ** 2 - 2 * M_PI ** 2) / 2) / (p1 * p2), -1, 1)
    cdphi = np.clip(cth * np.cosh(S.eta1) * np.cosh(S.eta2) - np.sinh(S.eta1) * np.sinh(S.eta2), -1, 1)
    dphi = np.arccos(cdphi)
    return np.arccos(cth), np.hypot(S.eta1 - S.eta2, dphi)


def density(S, trk, cone=0.4):
    """Number of stored tracks (any quality) within dR < cone of the K_S0 direction (eta, vertex azimuth), legs excluded."""
    c = pd.DataFrame(dict(i=np.arange(len(S)), ev=S.ev.to_numpy(), eta=S.eta.to_numpy(), phi=S.phi_v.to_numpy(),
                          k1=S.src1.to_numpy().astype(np.int64) * 10_000_000 + S.idx1.to_numpy(),
                          k2=S.src2.to_numpy().astype(np.int64) * 10_000_000 + S.idx2.to_numpy()))
    t = trk[trk.ev.isin(np.unique(c.ev))]
    t = pd.DataFrame(dict(ev=t.ev.to_numpy(), teta=t.eta.to_numpy(), tphi=t.phi.to_numpy(), tk=t.src.to_numpy().astype(np.int64) * 10_000_000 + t.idx.to_numpy()))
    out = np.zeros(len(S), np.int32)
    for lo in range(0, len(c), 20000):
        m = c.iloc[lo:lo + 20000].merge(t, on="ev")
        dphi = np.angle(np.exp(1j * (m.phi.to_numpy() - m.tphi.to_numpy())))
        inside = (np.hypot(m.eta.to_numpy() - m.teta.to_numpy(), dphi) < cone) & (m.tk.to_numpy() != m.k1.to_numpy()) & (m.tk.to_numpy() != m.k2.to_numpy())
        out += np.bincount(m.i.to_numpy()[inside], minlength=len(S)).astype(np.int32)
    return out


def one(f):
    import gate0_closure as G     # frozen select() of the closure (imports verify the frozen configs)
    d = ROOT / f["out"]
    key = f"{f['dataset']}__{d.name}"
    is_mc = f["dataset"] == "dy_lo_mlm"
    filt = [("third", "==", 0)] if is_mc else None
    C = pd.read_parquet(KSC / f"{key}.parquet", columns=KEEP, filters=filt).assign(file=key)
    if is_mc and (C.third != 0).any():
        raise RuntimeError("non sf_denom rows")
    ev = pd.read_parquet(d / "events.parquet", columns=["ev", "event", "bs_x", "bs_y", "third", "run", "lumi"])
    if is_mc:
        ev = ev[ev.third == 0]
    ev = ev.set_index("ev")
    parts = []
    for ptmin, tag in ((1.0, "sel10"), (0.7, "sel07")):
        S = G.select(C, ptmin).copy()
        S["tag"] = tag
        parts.append(S)
    S = pd.concat(parts, ignore_index=True)
    S["event"] = ev.event.loc[S.ev].to_numpy()
    bx, by = ev.bs_x.loc[S.ev].to_numpy(), ev.bs_y.loc[S.ev].to_numpy()
    S["phi_v"] = np.arctan2(S.y.to_numpy() - by, S.x.to_numpy() - bx)
    S["theta12"], S["dr12"] = opening(S)
    trk = pd.read_parquet(d / "trk.parquet", columns=["ev", "src", "idx", "eta", "phi"])
    S["ndens"] = density(S, trk)
    S["golden"] = True if is_mc else LumiMask().mask(S.run.to_numpy(), S.lumi.to_numpy())
    S["is_mc"] = is_mc
    for c in ("src1", "src2", "npix1", "npix2"):
        S[c] = S[c].astype(np.int8)
    return S


def main(procs):
    t0 = time.time()
    files = [f for f in MAN["files"] if f["dataset"] in ("data_G", "data_H", "dy_lo_mlm") and f["job"] == "skim_v2"]
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"data": [], "mc": []}
    with ProcessPoolExecutor(procs) as ex:
        for f, S in zip(files, ex.map(one, files)):
            res["mc" if f["dataset"] == "dy_lo_mlm" else "data"].append(S)
            print(f"{time.time() - t0:6.0f}s {f['dataset']} {Path(f['out']).name}: {len(S)}", flush=True)
    meta = {}
    for k, v in res.items():
        T = pd.concat(v, ignore_index=True)
        T.to_parquet(OUT / f"ks_{k}.parquet")
        meta[k] = dict(rows=int(len(T)), files=len(v), sel10=int((T.tag == "sel10").sum()), sel07=int((T.tag == "sel07").sum()),
                       golden=int(T.golden.sum()))
    meta["created"] = time.strftime("%Y-%m-%d %H:%M:%S")
    meta["seconds"] = time.time() - t0
    (OUT / "ks_meta.json").write_text(json.dumps(meta, indent=1))
    print(meta)


if __name__ == "__main__":
    main(int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 8)
