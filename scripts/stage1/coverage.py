"""Fig 2 numbers: (r, |d0|, pT) coverage of H -> SS -> 4b signal tracks (mS = 40 vs 15 GeV) by K_S0 legs.

Signal population and analytic bound exactly as Step 0A item 6 (scripts/gate0a.py): truth (r, |d0|, pT) of matched-table
signal tracks with pT > 2 GeV, |eta| < 2.4, |d0| < 3.5 cm, hadrons + muons, 1 < r < 25.5 cm;
  2D: |d0| <= umax(r) r / 2 GeV;  3D: u = pT |d0| / (umax(r) r) <= 1;  pT x3: u <= 3.
New here: the cells actually occupied by the real-data K_S0 of Stage 1 (golden-masked DoubleMuon, frozen cuts, legs
pT > 1 GeV): both legs of every candidate, +1 in the +-25 MeV window, -1 in the sidebands; a cell (Step 0A grid) counts
as occupied with >= 10 subtracted legs (the Step 0A 'min_legs_10' rule).  Data K_S0 exist only at 4.4 <= r < 25.5 cm
(the frozen cuts), so coverage is quoted over 1-25.5 cm (Step 0A population) and over the calibrated 4.4-25.5 cm.
python scripts/stage1/coverage.py  ->  outputs/stage1/coverage.json, outputs/stage1/coverage_grids.npz"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from deviant.physics import ks_umax   # noqa: E402

MT = ROOT / "outputs" / "gate0" / "matched"
OUT = ROOT / "outputs" / "stage1" / "coverage.json"
HAD = (211, 321, 2212)
R_ED = np.array([1, 2, 3, 4.4, 5.8, 7.3, 8.75, 10.2, 13, 16, 19, 22, 25.5])
D_ED = np.array([0, .01, .02, .035, .05, .075, .1, .15, .2, .3, .45, .65, .9, 1.25, 1.75, 2.5, 3.5])
P_ED = np.array([0.7, 1, 1.5, 2, 3, 4, 6, 8, 12, 20, 50, 1e4])
M0, HW, SB = 0.497611, 0.025, (0.035, 0.060)


def signal(mS):
    smp = json.loads((MT / "_samples.json").read_text())
    parts = [pd.read_parquet(MT / f"{s['name']}.parquet", columns=["r", "d0", "pt", "eta", "pid", "m10"]) for s in smp if s["mS"] == mS]
    d = pd.concat(parts, ignore_index=True)
    k = (d.pt > 2.0) & (d.eta.abs() < 2.4) & (d.d0.abs() < 3.5) & d.pid.abs().isin(HAD + (13,)) & (d.r > 1) & (d.r < 25.5)
    d = d[k]
    return d.r.to_numpy(), d.d0.abs().to_numpy(), d.pt.to_numpy(), (d.m10.to_numpy() >= 0)


def data_legs(tag="sel10"):
    D = pd.read_parquet(ROOT / "data" / "stage1" / "ks_data.parquet", columns=["mass", "r", "dxy1", "dxy2", "pt1", "pt2", "golden", "tag"])
    D = D[D.golden & (D.tag == tag)]
    dm = np.abs(D.mass.to_numpy() - M0)
    w = np.where(dm < HW, 1.0, np.where((dm > SB[0]) & (dm < SB[1]), -1.0, 0.0))
    r = np.r_[D.r.to_numpy(), D.r.to_numpy()]
    d0 = np.r_[np.abs(D.dxy1.to_numpy()), np.abs(D.dxy2.to_numpy())]
    pt = np.r_[D.pt1.to_numpy(), D.pt2.to_numpy()]
    return r, d0, pt, np.r_[w, w]


def cov_numbers(r, d, pt, H2, H3, thr=10.0):
    u = pt * d / r / ks_umax(r)
    i = np.clip(np.searchsorted(R_ED, r, "right") - 1, 0, len(R_ED) - 2)
    j = np.clip(np.searchsorted(D_ED, d, "right") - 1, 0, len(D_ED) - 2)
    kk = np.clip(np.searchsorted(P_ED, pt, "right") - 1, 0, len(P_ED) - 2)
    k3 = np.clip(np.searchsorted(P_ED, pt / 3, "right") - 1, 0, len(P_ED) - 2)
    occ3 = H3 >= thr
    cum = np.flip(np.cumsum(np.flip(occ3, axis=2), axis=2), axis=2) > 0
    emp = dict(cov2D=float(np.mean(H2[i, j] >= thr)), cov3D=float(np.mean(occ3[i, j, kk])), cov_pt_x3=float(np.mean(cum[i, j, k3])))
    ana = dict(cov2D=float(np.mean(d <= ks_umax(r) * r / 2.0)), cov3D=float(np.mean(u <= 1)), cov_pt_x3=float(np.mean(u <= 3)))
    return ana, emp, u


def main():
    out = dict(definition=__doc__.split("python ")[0].strip(), grid=dict(r=R_ED.tolist(), d0=D_ED.tolist(), pt=P_ED.tolist()))
    grids = {}
    for tag in ("sel10", "sel07"):
        lr, ld, lp, lw = data_legs(tag)
        H2 = np.histogram2d(lr, ld, [R_ED, D_ED], weights=lw)[0]
        H3 = np.histogramdd(np.c_[lr, ld, lp], [R_ED, D_ED, P_ED], weights=lw)[0]
        grids[f"H2_{tag}"], grids[f"H3_{tag}"] = H2, H3
        out[f"data_legs_{tag}"] = dict(subtracted_legs=float(lw.sum()), occupied_cells_3D=int((H3 >= 10).sum()), occupied_cells_2D=int((H2 >= 10).sum()))
    for mS in (40, 15):
        r, d, pt, reco = signal(mS)
        res = dict(n_signal_tracks=int(len(r)))
        for rng, sel in (("1-25.5", np.ones(len(r), bool)), ("4.4-25.5", r >= 4.4)):
            for tag in ("sel10", "sel07"):
                ana, emp, u = cov_numbers(r[sel], d[sel], pt[sel], grids[f"H2_{tag}"], grids[f"H3_{tag}"])
                res[f"{rng}_{tag}"] = dict(n=int(sel.sum()), analytic=ana, data_occupied=emp)
            ana_r, emp_r, _ = cov_numbers(r[sel & reco], d[sel & reco], pt[sel & reco], grids["H2_sel10"], grids["H3_sel10"])
            res[f"{rng}_reco_only"] = dict(analytic=ana_r, data_occupied=emp_r)
        res["by_r"] = []
        for lo, hi in ((1, 4.4), (4.4, 10.2), (10.2, 25.5)):
            s = (r >= lo) & (r < hi)
            ana, emp, _ = cov_numbers(r[s], d[s], pt[s], grids["H2_sel10"], grids["H3_sel10"])
            res["by_r"].append(dict(r=f"{lo}-{hi}", n=int(s.sum()), analytic=ana, data_occupied=emp))
        grids[f"sig_H3_mS{mS}"] = np.histogramdd(np.c_[r, d, pt], [R_ED, D_ED, P_ED])[0]
        u = pt * d / r / ks_umax(r)
        grids[f"sig_ru_mS{mS}"] = np.histogram2d(r, np.log10(np.maximum(u, 1e-3)), [np.linspace(1, 25.5, 50), np.linspace(-2, 1.5, 50)])[0]
        rng_ = np.random.default_rng(mS)
        pick = rng_.choice(len(r), size=min(4000, len(r)), replace=False)
        grids[f"sig_sample_mS{mS}"] = np.c_[r[pick], d[pick], pt[pick]]
        out[f"mS{mS}"] = res
    lr, ld, lp, lw = data_legs("sel10")
    u = lp * ld / lr / ks_umax(lr)
    grids["data_ru"] = np.histogram2d(lr, np.log10(np.maximum(u, 1e-3)), [np.linspace(1, 25.5, 50), np.linspace(-2, 1.5, 50)], weights=lw)[0]
    out["data_legs_u_above_1_fraction"] = float(lw[u > 1.0].sum() / lw.sum())
    out["step0a_reference"] = dict(mS40=dict(cov2D=0.479, cov3D=0.218, cov_pt_x3=0.535, mc_grid_3D_min10=0.198),
                                   mS15=dict(cov2D=0.772, cov3D=0.415, cov_pt_x3=0.824))
    np.savez(OUT.with_name("coverage_grids.npz"), **grids)
    OUT.write_text(json.dumps(out, indent=1))
    for mS in (40, 15):
        x = out[f"mS{mS}"]
        print(mS, {k: (v["analytic"], v["data_occupied"]) for k, v in x.items() if isinstance(v, dict) and "analytic" in v})


if __name__ == "__main__":
    main()
