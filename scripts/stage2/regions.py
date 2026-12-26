"""Stage 2A exact 5-region split of signal tracks (configs/stage2a_rules.json 'regions') and the unified 3D coverage.
Tracks: every stored track of the usable Stage 1B signal jets (mS = 40 eval split, mS = 15 all jets); region from truth
(r, |d0|, pT) of matched tracks; unmatched tracks -> R1u. Shares by track count and by jet weight w; per gap; with the
local-density fractions n >= 8 / n >= 12 per region. Stage 2B fills the shift / sensitivity columns.
python scripts/stage2/regions.py  ->  outputs/stage2/regions.json, outputs/stage2/regions_tracks.npz"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "stage1"))
from deviant import calib2 as C   # noqa: E402
import s1b_data as DS             # noqa: E402

OUT = ROOT / "outputs" / "stage2"
NAMES = {0: "R1u unmatched", 1: "R1 r<4.4", 2: "R2 |d0| covered, pT not", 3: "R3 |d0| beyond coverage", 4: "R4 r>=25.5", 5: "R5 inside 3D"}


def split(name, G):
    J, X, _ = DS.load_sample(name)
    mt = X.matched.to_numpy().astype(bool)
    r, d0, pt = X.r.to_numpy(), np.abs(X.dxy_true.to_numpy()), X.pt_true.to_numpy()
    reg = C.region_of(np.where(mt, r, np.nan), d0, pt, mt, G["H2_sel10"], G["H3_sel10"]).astype(int)
    reg[~mt] = 0
    w = J.w.to_numpy()[X.gid.to_numpy()]
    n = X.n_dens.to_numpy()
    rr = np.where(mt, r, np.nan)
    gap = np.where(~mt, 0, np.where(rr < 7.3, 1, np.where(rr < 10.2, 2, 3)))
    out = dict(jets=int(len(J)), tracks=int(len(X)), matched=int(mt.sum()), regions={})
    for k in range(6):
        s = reg == k
        out["regions"][NAMES[k]] = dict(n=int(s.sum()), share_all=float(s.mean()), share_matched=float(s[mt].mean()) if k else None,
                                        wshare_all=float(w[s].sum() / w.sum()), wshare_matched=float(w[s & mt].sum() / w[mt].sum()) if k else None,
                                        frac_n_ge8=float(np.mean(n[s] >= 8)) if s.any() else None, frac_n_ge12=float(np.mean(n[s] >= 12)) if s.any() else None,
                                        by_gap={str(g): int(np.sum(s & (gap == g))) for g in (1, 2, 3)})
    out["unified_coverage_3d"] = float(np.mean(reg[mt] == 5))
    out["unified_coverage_3d_wjet"] = float(w[mt & (reg == 5)].sum() / w[mt].sum())
    out["r_lt_4p4"] = dict(share_of_matched=float(np.mean(rr[mt] < 4.4)), share_of_gap1=float(np.mean(rr[gap == 1] < 4.4)))
    out["density"] = dict(median=float(np.median(n[mt])), frac_ge8=float(np.mean(n[mt] >= 8)), frac_ge12=float(np.mean(n[mt] >= 12)))
    np.savez_compressed(OUT / f"regions_tracks_{name}.npz", region=reg.astype(np.int8), gap=gap.astype(np.int8), w=w, n=n,
                        r=np.where(mt, r, np.nan), d0=np.where(mt, d0, np.nan), pt=np.where(mt, pt, np.nan))
    return out


def main():
    G = np.load(ROOT / "outputs" / "stage1" / "coverage_grids.npz")
    cov1 = json.loads((ROOT / "outputs" / "stage1" / "coverage.json").read_text(encoding="utf-8"))
    res = dict(definition=json.loads((ROOT / "configs" / "stage2a_rules.json").read_text(encoding="utf-8"))["regions"],
               samples={k: split(k, G) for k in ("sig40_eval", "sig15")})
    res["continuity"] = dict(step0a_population_cov3D_mS40=cov1["mS40"]["1-25.5_sel10"]["data_occupied"]["cov3D"],
                             step0a_population_cov3D_mS15=cov1["mS15"]["1-25.5_sel10"]["data_occupied"]["cov3D"],
                             note="Step 0A population (pT > 2, |d0| < 3.5, 1 < r < 25.5, hadrons + muons, all matched-table tracks): "
                                  "quoted once for continuity, superseded by unified_coverage_3d")
    (OUT / "regions.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    for k, v in res["samples"].items():
        print(k, v["tracks"], v["matched"], "cov3D", round(v["unified_coverage_3d"], 4), "r<4.4", v["r_lt_4p4"])
        for nm, x in v["regions"].items():
            print("   ", nm, x["n"], round(x["share_all"], 4), x["share_matched"] and round(x["share_matched"], 4), x["frac_n_ge12"])


if __name__ == "__main__":
    main()
