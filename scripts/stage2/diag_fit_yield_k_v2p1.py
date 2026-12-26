"""Stage 2A v2.1 halving test of the parent-k fix (pre-registered: configs/stage2a_v2p1_rules.json 'parent_k.check').

Per main cell: (fit yield on odd events + fit yield on even events) / fit yield on all events, with the v2.1 parents of
deviant.kpar21 fitted on each subsample (as the calibration does), nominal sample; median per (probe |eta| band, all-event
fit-yield bin [50, 300), [300, 1000), >= 1000). Also the holdout test regions (inner |d0|, pT, leave-one-gap-out, all events vs
odd + even) and the normalisation bins. Criterion: every (band, yield bin) median with >= 5 cells in [0.97, 1.03], data and
null pseudo-data. The v2 numbers (outputs/stage2/diag_fit_yield_k.json) are copied next to them for comparison.
python scripts/stage2/diag_fit_yield_k_v2p1.py  ->  outputs/stage2/diag_fit_yield_k_v2p1.json"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "stage2"))
import calibrate_v2p1 as CV   # noqa: E402
from deviant import calib as C1   # noqa: E402
from deviant import calib2 as C   # noqa: E402
from deviant import kpar21 as K21   # noqa: E402

BINS = ((50, 300), (300, 1000), (1000, np.inf))
LO, HI, MINC = 0.97, 1.03, 5


def ratio_rows(m, wd, weighted, tails, kp, groups, sel_odd, kkey):
    rows = []
    for key in np.unique(groups[groups >= 0]):
        g, pk = kkey(int(key))
        s = groups == key
        y = {}
        for lab, ss in (("all", s), ("odd", s & sel_odd), ("even", s & ~sel_odd)):
            r = C1.one_yield(m[ss], wd[ss], tails[g], K21.kget(kp[lab], pk), weighted)
            y[lab] = (float(r["y"]), float(r["k"]), float(r["sb"]))
        rows.append(dict(key=int(key), y_all=y["all"][0], k_all=y["all"][1], k_odd=y["odd"][1], k_even=y["even"][1],
                         fit_ratio=(y["odd"][0] + y["even"][0]) / y["all"][0] if y["all"][0] else np.nan,
                         sb_ratio=(y["odd"][2] + y["even"][2]) / y["all"][2] if y["all"][2] else np.nan))
    return rows


def table(rows, eta_of):
    out = []
    for eb in range(C1.NE):
        for lo, hi in BINS:
            s = [r for r in rows if eta_of(r["key"]) == eb and lo <= r["y_all"] < hi]
            if not s:
                continue
            fr = np.array([r["fit_ratio"] for r in s], float)
            fr = fr[np.isfinite(fr)]
            med = float(np.median(fr)) if len(fr) else None
            out.append(dict(eta=eb, y_all=[lo, None if np.isinf(hi) else hi], n_cells=len(s), n_finite=int(len(fr)), fit_ratio_median=med,
                            fit_ratio_q16_q84=np.quantile(fr, [.16, .84]).tolist() if len(fr) else None,
                            sb_ratio_median=float(np.nanmedian([r["sb_ratio"] for r in s])),
                            k_all_median=float(np.nanmedian([r["k_all"] for r in s])), k_odd_median=float(np.nanmedian([r["k_odd"] for r in s])),
                            counts=len(fr) >= MINC, passes=(med is not None and LO <= med <= HI) if len(fr) >= MINC else None))
    return out


def run(kind):
    CV.CTX.clear()
    X = CV.setup(kind)
    D, M = X["D"], X["M"]
    wd = C1.poisson_w(D.fcode.to_numpy(), D.ev.to_numpy(), 0, 1) * D.wdat.to_numpy()
    wm = M.wpu.to_numpy() * C1.poisson_w(M.fcode.to_numpy(), M.ev.to_numpy(), 0, 2)
    weighted = X["closure"]
    tails = C1.tails_from(M, wm)
    odd = D.parity.to_numpy() == 1
    kp = {"all": K21.parent_k21(D, wd, tails, weighted), "odd": K21.parent_k21(D[odd], wd[odd], tails, weighted),
          "even": K21.parent_k21(D[~odd], wd[~odd], tails, weighted)}
    m = D.mass.to_numpy()
    res = dict(parents={lab: CV.kp_lite(v) for lab, v in kp.items()})
    # main cells
    rows = ratio_rows(m, wd, weighted, tails, kp, C1.main_cell(D), odd, K21.kk_main)
    res["main_cells"] = dict(table=table(rows, lambda k: (k // 10) % 10), cells=rows)
    # holdout test regions (all events: the even-only test yields are compared with the odd + even split of the same region)
    out = {}
    for cls, tl, kkey in (("inner", [(g, e) for g, _, e in CV.TASKS_IN], CV.KK_IN), ("pt", [(g, e) for g, e, _ in CV.PT_TASKS], CV.KK_PT),
                          ("logo_tasks", CV.LOGO_TASKS, CV.KK_LOGO)):
        gt = np.full(len(D), -1)
        if cls == "inner":
            for t, (g, (lo, hi), e) in enumerate(CV.TASKS_IN):
                gt[((D.gap == g) & (D.eba == e) & (D.d0a >= lo) & (D.d0a < hi)).to_numpy()] = t
        elif cls == "pt":
            ga, ea, d0, pa, ref = (D[c].to_numpy() for c in ("gap", "eba", "d0a", "pta", "ref"))
            for t, (tg, te, ts) in enumerate(CV.PT_TASKS):
                mm = (ga == tg) & (ea == te) & (pa >= 4.0) & ~ref
                if ts >= 0:
                    mm &= (d0 < 1.0) if ts == 0 else (d0 >= 1.0)
                gt[mm] = t
        else:
            for t, (k, e) in enumerate(CV.LOGO_TASKS):
                gt[((D.gap == k) & (D.eba == e) & ~D.ref).to_numpy()] = t
        rr = ratio_rows(m, wd, weighted, tails, kp, gt, odd, kkey)
        for r in rr:
            r["eta"] = tl[r["key"]][1]
        out[cls] = rr
    res["task_regions"] = out
    # normalisation bins (reference region)
    kb = np.where(D.ref.to_numpy(), D.kb.to_numpy(), -1)
    rows = ratio_rows(m, wd, weighted, tails, kp, kb, odd, lambda k: (1, ("R", k % 3)))
    res["normalisation_bins"] = dict(table=table(rows, lambda k: k % 3), cells=rows)
    crit = [t for t in res["main_cells"]["table"] if t["counts"]]
    res["criterion"] = dict(rows_counted=len(crit), all_pass=all(t["passes"] for t in crit),
                            failing=[(t["eta"], t["y_all"], t["fit_ratio_median"]) for t in crit if not t["passes"]])
    return res


if __name__ == "__main__":
    V2 = json.loads((ROOT / "outputs" / "stage2" / "diag_fit_yield_k.json").read_text(encoding="utf-8"))
    out = dict(status="pre-registered check (configs/stage2a_v2p1_rules.json parent_k.check)", method=__doc__.split("\n\n")[1],
               criterion=dict(band=[LO, HI], min_cells=MINC))
    for kind in ("main", "null", "swap"):
        out[kind] = run(kind)
        out[kind]["v2_main_cells_table"] = V2[kind]["table"] if kind in V2 else None
        for t in out[kind]["main_cells"]["table"]:
            print(kind, t["eta"], t["y_all"], t["n_cells"], t["fit_ratio_median"], t["k_all_median"], t["k_odd_median"], t["passes"], flush=True)
        print(kind, "criterion", out[kind]["criterion"], flush=True)
    (ROOT / "outputs" / "stage2" / "diag_fit_yield_k_v2p1.json").write_text(
        json.dumps(out, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else (float(o) if np.isscalar(o) else str(o))),
        encoding="utf-8")
