"""Stage 2A post-hoc diagnostic (NOT pre-registered; added after the MC-MC task closure failed in |eta| band 2).

The per-cell K_S0 mass fit (deviant.calib.one_yield) floats the peak-width scale k around the parent value of
(gap, probe-pT bin), which is |eta|-integrated. Forward cells have a wider true peak. This script compares, per main cell,
the fit yield of the full sample with the sum of the fits on the odd and even halves (and the same for the sideband
yields, which do not use k), by |eta| band and by full-sample yield. A ratio (odd + even) / all far from 1 means the fit
yield depends on the statistics of the subset. Runs on the nominal (unweighted for data, weighted for pseudo-data) sample.

python scripts/stage2/diag_fit_yield_k.py  ->  outputs/stage2/diag_fit_yield_k.json"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "stage2"))
import calibrate_v2 as CV   # noqa: E402
from deviant import calib as C1   # noqa: E402

BINS = ((50, 300), (300, 1000), (1000, np.inf))


def run(kind):
    CV.CTX.clear()
    X = CV.setup(kind)
    D, M = X["D"], X["M"]
    wd = C1.poisson_w(D.fcode.to_numpy(), D.ev.to_numpy(), 0, 1) * D.wdat.to_numpy()
    wm = M.wpu.to_numpy() * C1.poisson_w(M.fcode.to_numpy(), M.ev.to_numpy(), 0, 2)
    weighted = X["closure"]
    tails = C1.tails_from(M, wm)
    odd = D.parity.to_numpy() == 1
    even = ~odd
    kp = {"all": C1.parent_k(D, wd, tails, weighted), "odd": C1.parent_k(D[odd], wd[odd], tails, weighted),
          "even": C1.parent_k(D[even], wd[even], tails, weighted)}
    kc = C1.main_cell(D)
    m = D.mass.to_numpy()
    rows = []
    for key in np.unique(kc[kc >= 0]):
        g, pb, eb = int(key // 1000), int(key % 10), int((key // 10) % 10)
        sel = kc == key
        y = {}
        for lab, s in (("all", sel), ("odd", sel & odd), ("even", sel & even)):
            r = C1.one_yield(m[s], wd[s], tails[g], kp[lab].get((g, pb), kp[lab][(g, -1)]), weighted)
            y[lab] = (float(r["y"]), float(r["k"]), float(r["sb"]))
        rows.append(dict(key=int(key), gap=g, eta=eb, y_all=y["all"][0], fit_ratio=(y["odd"][0] + y["even"][0]) / y["all"][0] if y["all"][0] else np.nan,
                         sb_ratio=(y["odd"][2] + y["even"][2]) / y["all"][2] if y["all"][2] else np.nan, k_all=y["all"][1], k_odd=y["odd"][1],
                         k_even=y["even"][1]))
    table = []
    for eb in range(C1.NE):
        for lo, hi in BINS:
            s = [r for r in rows if r["eta"] == eb and lo <= r["y_all"] < hi]
            fr = np.array([r["fit_ratio"] for r in s], float)
            fr = fr[np.isfinite(fr)]
            if not s:
                continue
            table.append(dict(eta=eb, y_all=[lo, None if np.isinf(hi) else hi], n_cells=len(s), n_finite=int(len(fr)),
                              fit_ratio_median=float(np.median(fr)) if len(fr) else None,
                              fit_ratio_q16_q84=np.quantile(fr, [.16, .84]).tolist() if len(fr) else None,
                              sb_ratio_median=float(np.nanmedian([r["sb_ratio"] for r in s])),
                              k_all_median=float(np.median([r["k_all"] for r in s])), k_odd_median=float(np.median([r["k_odd"] for r in s]))))
    parents = {f"{k[0]},{k[1]}": dict(all=float(kp["all"][k]), odd=float(kp["odd"][k]), even=float(kp["even"][k])) for k in kp["all"]}
    return dict(table=table, parents=parents, cells=rows)


if __name__ == "__main__":
    out = dict(status="post-hoc diagnostic, not pre-registered", method=__doc__.split("\n\n")[1])
    for kind in ("main", "null"):
        out[kind] = run(kind)
        for t in out[kind]["table"]:
            print(kind, t["eta"], t["y_all"], t["n_cells"], t["fit_ratio_median"], t["k_all_median"], t["k_odd_median"], flush=True)
    (ROOT / "outputs" / "stage2" / "diag_fit_yield_k.json").write_text(
        json.dumps(out, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o)), encoding="utf-8")
