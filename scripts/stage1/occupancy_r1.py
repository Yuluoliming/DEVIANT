"""Stage 1A single displaced-track occupancy R1 (input of rho), per spatial cell (signed eta at the PCA, phi at the PCA,
run block), following configs/stage1a_rules.json "rho":
  highPurity, pT > 1 GeV, |eta| < 2.4, 0.1 < |dxy| < 10 cm; data golden-masked; MC = LO sf_denom (event % 3 == 0, PU-weighted).
Per cell: sum of weights and the cluster-robust variance (sum over events of (weighted count in the cell)^2).
Also the integer chi2n histogram of the population (fake-fraction plateau estimate).
python scripts/stage1/occupancy_r1.py  ->  outputs/stage1/r1_counts.npz"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from deviant import calib as C   # noqa: E402
from deviant import pu as PU   # noqa: E402
from deviant.frozen import load_frozen   # noqa: E402
from deviant.lumimask import LumiMask   # noqa: E402

MAN = load_frozen(ROOT / "configs" / "manifests" / "gate0_closure.json")
RULE = load_frozen(ROOT / "configs" / "pu_reweight_rule_stage1.json")
TAB = load_frozen(ROOT / "configs" / "pu_table_stage1_lo.json")
OUT = ROOT / "outputs" / "stage1" / "r1_counts.npz"
NCELL = (len(C.SETA) - 1) * C.NPHI * 4


def one(f, LM):
    d = ROOT / f["out"]
    is_mc = f["dataset"] == "dy_lo_mlm"
    ev = pd.read_parquet(d / "events.parquet", columns=["ev", "run", "lumi", "event", "ngoodpv", "weight", "third"],
                         filters=[("third", "==", 0)] if is_mc else None)
    if is_mc:
        ev["w"] = ev.weight.to_numpy() * PU.apply(ev.ngoodpv.to_numpy(), TAB, RULE)
        ev["rb"] = 0
    else:
        ev = ev[LM.mask(ev.run.to_numpy(), ev.lumi.to_numpy())]
        ev["w"] = 1.0
        ev["rb"] = C.binof(ev.run.to_numpy(), C.RUNB)
    ev = ev.set_index("ev")
    t = pd.read_parquet(d / "trk.parquet", columns=["ev", "pt", "eta", "phi", "dxy", "hp", "chi2n"],
                        filters=[("hp", "==", 1), ("pt", ">", 1.0)])
    a = np.abs(t.dxy.to_numpy())
    t = t[(np.abs(t.eta.to_numpy()) < 2.4) & (a > 0.1) & (a < 10) & t.ev.isin(ev.index).to_numpy()]
    rb = ev.rb.loc[t.ev].to_numpy()
    cell = (C.binof(t.eta.to_numpy(), C.SETA) * C.NPHI + C.binof((t.phi.to_numpy() + np.pi) % (2 * np.pi), np.linspace(0, 2 * np.pi, C.NPHI + 1))) * 4 + rb
    w = ev.w.loc[t.ev].to_numpy()
    s = np.bincount(cell, weights=w, minlength=NCELL)
    # cluster-robust variance: per (event, cell) weighted counts squared
    key = t.ev.to_numpy().astype(np.int64) * NCELL + cell
    u, c = np.unique(key, return_counts=True)
    wev = ev.w.loc[u // NCELL].to_numpy()
    v = np.bincount(u % NCELL, weights=(wev * c) ** 2, minlength=NCELL)
    h = np.bincount(np.clip(t.chi2n.to_numpy().astype(int), 0, 40), weights=w, minlength=41)
    nev = float(ev.w.sum())
    nev_rb = np.bincount(ev.rb.to_numpy(), weights=ev.w.to_numpy(), minlength=4)
    return is_mc, s, v, h, nev, nev_rb


def main():
    t0 = time.time()
    LM = LumiMask()
    acc = {k: dict(s=np.zeros(NCELL), v=np.zeros(NCELL), h=np.zeros(41), nev=0.0, nev_rb=np.zeros(4)) for k in ("data", "mc")}
    for f in MAN["files"]:
        if f["job"] != "skim_v2" or f["dataset"] not in ("data_G", "data_H", "dy_lo_mlm"):
            continue
        is_mc, s, v, h, nev, nrb = one(f, LM)
        a = acc["mc" if is_mc else "data"]
        a["s"] += s; a["v"] += v; a["h"] += h; a["nev"] += nev; a["nev_rb"] += nrb
        print(f"{time.time() - t0:6.0f}s {f['dataset']} {Path(f['out']).name} {s.sum():.0f}", flush=True)
    np.savez(OUT, **{f"{k}_{q}": np.asarray(v) for k, a in acc.items() for q, v in a.items()})
    # fake fraction: flat plateau of the integer chi2n distribution
    res = {}
    for k, a in acc.items():
        h = a["h"]
        plateau = h[8:13].mean()
        top = int(np.max(np.flatnonzero(h > 0)))
        f = plateau * (min(top, 12) + 1) / h.sum()
        res[k] = dict(tracks=float(h.sum()), chi2n_hist=h.tolist(), plateau_per_unit=float(plateau), fake_fraction=float(f), chi2n_max=top)
    res["seconds"] = time.time() - t0
    (OUT.with_suffix(".json")).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: (v if not isinstance(v, dict) else {a: b for a, b in v.items() if a != "chi2n_hist"}) for k, v in res.items()}, indent=1))


if __name__ == "__main__":
    main()
