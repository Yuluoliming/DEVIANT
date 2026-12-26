"""Paper Freeze supplement 3: why the fit and the sideband K_S0 yields give different beta_1 (the 5.0% 'yield method' budget item).
POST-HOC diagnostic (2026-12-21).  It changes no cut, no frozen file and no headline number: the frozen item (5.0%) and the frozen total
stay in the paper as the conservative bound; the numbers without the three z >= 0.9 cells are listed as a diagnostic only.

z = max(pT1, pT2) / (pT1 + pT2) of the two legs; the isotropy fit uses 3 |eta| x n pT(K_S0) x 5 z cells of the reference region.
--calib  (a) isotropy fits of the frozen yields (fit / sideband), chi2 per z bin, and the same fits without the z >= 0.9 cells
         (b) reference-region sidebands per z bin: low / high sideband counts, fraction compatible with Lambda -> p pi
         (c) the frozen b = 0 recipe re-run with the three cells removed from the isotropy fit only -> data/stage2c/method_diag/main_zlt09.pkl
--ds     mS = 40: decomposition of the frozen item, and the item / total without the three cells in two versions:
           substitution  only beta_1 is replaced; the frozen sideband main fit, which was made at beta_1 = 0.127, is kept (the reviewer's way)
           consistent    beta_1 and both main fits redone without the three cells (the --calib re-run)
python scripts/stage2c/method_diag2c.py --calib --ds  ->  outputs/stage2c/method_diag_z09.json"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import json
import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import chi2 as CH2

ROOT = Path(__file__).resolve().parents[2]
for p in ("src", "scripts/stage1", "scripts/stage2", "scripts/stage2b", "scripts/stage2c"):
    if str(ROOT / p) not in sys.path:
        sys.path.insert(0, str(ROOT / p))
DAT = ROOT / "data" / "stage2c"
PKL = DAT / "method_diag" / "main_zlt09.pkl"
OUT = ROOT / "outputs" / "stage2c" / "method_diag_z09.json"
QS = {"lgbm": "lgbm_joint_B", "part": "part_joint_B"}
MPI, MP, ML, LAM_W = 0.13957, 0.938272, 1.115683, 0.008
ZCUT = 4                      # z bin index of [0.9, 1.0]
warnings.filterwarnings("ignore")


def save(part):
    old = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    old.update(part)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(old, indent=1, default=float), encoding="utf-8")


def lambda_mass(T):
    """m(p pi) with the proton mass on the harder leg."""
    p1, p2 = T.pt1.to_numpy() * np.cosh(T.eta1.to_numpy()), T.pt2.to_numpy() * np.cosh(T.eta2.to_numpy())
    ct = np.cos(T.theta12.to_numpy())

    def mm(ma, mb):
        return np.sqrt(np.maximum(ma ** 2 + mb ** 2 + 2 * (np.hypot(p1, ma) * np.hypot(p2, mb) - p1 * p2 * ct), 0))
    return mm(MPI, MPI), np.where(p1 >= p2, mm(MP, MPI), mm(MPI, MP))


def run_calib():
    import calibrate_v2p2 as CC
    CV, C, C1, K21 = CC.CV, CC.C, CC.C1, CC.K21
    M0, HW, SBE = C1.M0, C1.HW, C1.SBE
    t0 = time.time()
    X = CC.setup("main", (4,))
    D, M = X["D"], X["M"]
    wd, wm = CC.weights(X, 0, "both")
    tails = C1.tails_from(M, wm)
    kpd, kpm = K21.parent_k21(D, wd, tails, False), K21.parent_k21(M, wm, tails, True)
    YI = CV.iso_yields(X, "all", "mc", wd, wm, tails, kpd, kpm, False)
    P4 = X["V"][4]["PI"]

    def iso(col, mask=None):
        keys, a, c = YI if mask is None else tuple(v[mask] for v in YI)
        r, e, use = CV.ratio_obs(a, c, np.ones(len(keys)), col_y=col)
        f = C.isotropy_fit(r, e, use, keys, P4, wm[P4.idx] * P4.sbw)
        zb = keys[f["used"]] % 10
        return dict(beta1=f["beta1"], beta1_err=f["beta1_err"], chi2=f["chi2"], ndf=f["ndf"], n_cells=f["n_cells"], p=float(CH2.sf(f["chi2"], f["ndf"])),
                    chi2_by_z=[float(np.sum(f["pulls"][zb == z] ** 2)) for z in range(5)], cells_by_z=[int(np.sum(zb == z)) for z in range(5)],
                    mean_pull_by_z=[float(np.mean(f["pulls"][zb == z])) if np.any(zb == z) else None for z in range(5)])
    keep = YI[0] % 10 < ZCUT
    fits = dict(fit_all=iso(0), sideband_all=iso(2), fit_zlt09=iso(0, keep), sideband_zlt09=iso(2, keep))
    R0 = pickle.loads((DAT / "replicas" / "main_000.pkl").read_bytes())
    chk = dict(fit=fits["fit_all"]["beta1"] - R0["iso"]["p4"]["beta1"], sideband=fits["sideband_all"]["beta1"] - R0["iso"]["p4_sb"]["beta1"],
               sideband_chi2_stored=[float(R0["iso"]["p4_sb"]["chi2"]), int(R0["iso"]["p4_sb"]["ndf"])])
    for k, f in fits.items():
        print(f"{k:16s} beta1 {f['beta1']:+.4f} +- {f['beta1_err']:.4f} chi2/ndf {f['chi2']:.1f}/{f['ndf']} p {f['p']:.2g} cells/z {f['cells_by_z']} chi2/z {np.round(f['chi2_by_z'], 1)}", flush=True)
    print("beta1 here - stored:", chk, flush=True)
    # reference-region sidebands per z bin
    rows = []
    for nm, T, w in (("data", D, wd), ("mc", M, wm)):
        mass, ref, zb = T.mass.to_numpy(), T.ref.to_numpy(), T.zb.to_numpy()
        mpp, mlam = lambda_mass(T)
        print(f"{nm}: max |m(pi pi) recomputed - stored| in the reference region {1e3 * np.max(np.abs(mpp - mass)[ref]):.4f} MeV")
        dm = np.abs(mass - M0)
        win, sb, lam = dm < HW, (dm > SBE[0]) & (dm < SBE[1]), np.abs(mlam - ML) < LAM_W
        for z in range(5):
            s = ref & (zb == z)
            lo, hi = s & sb & (mass < M0), s & sb & (mass >= M0)
            rows.append(dict(sample=nm, z_bin=z, z_range=[float(C.ZE[z]), float(C.ZE[z + 1])], n_window=int(np.sum(s & win)), n_low=int(lo.sum()), n_high=int(hi.sum()),
                             w_window=float(w[s & win].sum()), w_low=float(w[lo].sum()), w_high=float(w[hi].sum()),
                             lambda_fraction_window=float(w[s & win & lam].sum() / w[s & win].sum()),
                             lambda_fraction_high=float(w[hi & lam].sum() / w[hi].sum()) if w[hi].sum() > 0 else None))
            r = rows[-1]
            print(f"  {nm} z {z}: window {r['n_window']}, low SB {r['n_low']}, high SB {r['n_high']}, Lambda fraction of the high SB {r['lambda_fraction_high']}", flush=True)
    save(dict(name="fit vs sideband yields: the three z >= 0.9 cells (post-hoc, Paper Freeze supplement)", created=time.strftime("%Y-%m-%d %H:%M:%S"),
              z_definition="max(pT1, pT2) / (pT1 + pT2)", window_MeV=1e3 * HW, sidebands_MeV=[1e3 * SBE[0], 1e3 * SBE[1]], lambda_window_MeV=1e3 * LAM_W,
              isotropy_fits=fits, check_against_main_000=chk, reference_sidebands=rows))
    # the frozen b = 0 recipe with the three cells removed from the isotropy fit only
    orig = CV.iso_fit

    def masked(Y, P, w, col=0):
        k = Y[0] % 10 < ZCUT
        return orig(tuple(v[k] for v in Y), P, w, col)
    CV.iso_fit = masked
    try:
        R = CC.replica(0, "main", (4,), "both", do_tasks=False)
    finally:
        CV.iso_fit = orig
    PKL.parent.mkdir(parents=True, exist_ok=True)
    PKL.write_bytes(pickle.dumps(R))
    print(f"zlt09 replica: beta1 fit {R['iso']['p4']['beta1']:+.4f} sideband {R['iso']['p4_sb']['beta1']:+.4f}; main fit chi2 {R['fits']['p4']['chi2']:.1f}/{R['fits']['p4']['ndf']}, "
          f"sideband main fit {R['fits']['p4_sb']['chi2']:.1f}/{R['fits']['p4_sb']['ndf']}; {time.time() - t0:.0f}s", flush=True)


def run_ds():
    import ds2c
    R0, Rz = pickle.loads((DAT / "replicas" / "main_000.pkl").read_bytes()), pickle.loads(PKL.read_bytes())
    B = json.loads((ROOT / "outputs" / "stage2c" / "budget_m40_p4.json").read_text(encoding="utf-8"))
    D = ds2c.Down2C(40)
    D.base = 0.85

    def dl(R, sw="A", fit="p4", iso="p4", b1=None):
        if b1 is not None:
            R = dict(R, iso=dict(R["iso"], x=dict(beta1=float(b1))))
            iso = "x"
        d = D.delta(D.st(ds2c.params_from(R, 4, sw, fit=fit, iso=iso)), 0.0, "cell")
        return {t: float(d["all"][q]) for t, q in QS.items()} | {f"{t}_{v}": float(d[v][q]) for t, q in QS.items() for v in ("ct10", "ct100")}
    out = {}
    for sw in ("A", "B"):
        c0, cz = dl(R0, sw), dl(Rz, sw)
        full, main_only, b1_only = dl(R0, sw, "p4_sb", "p4_sb"), dl(R0, sw, "p4_sb", "p4"), dl(R0, sw, "p4", "p4_sb")
        zsb = dl(Rz, sw, "p4_sb", "p4_sb")
        sub = dl(R0, sw, "p4_sb", b1=Rz["iso"]["p4_sb"]["beta1"])
        for t, q in QS.items():
            it = {k: v["all"][q] for k, v in B["items"][f"{sw}_0.85"].items()}
            T = B["totals"][f"{sw}_0.85"]["all"][q]
            new = abs(zsb[t] - cz[t])
            rest2 = sum(v ** 2 for k, v in it.items() if k != "sideband_shift")
            q2, qs = np.sqrt(rest2 + new ** 2), np.sqrt(rest2 + (sub[t] - c0[t]) ** 2)
            out[f"{t}_{sw}"] = dict(central=c0[t], central_stored=B["central"][f"{sw}_0.85"]["all"][q], frozen_item=it["sideband_shift"], frozen_item_recomputed=full[t] - c0[t],
                                    frozen_item_sideband_main_fit_only=main_only[t] - c0[t], frozen_item_sideband_beta1_only=b1_only[t] - c0[t],
                                    central_zlt09=cz[t], item_zlt09=new, item_zlt09_signed=zsb[t] - cz[t], item_zlt09_beta1_substitution=sub[t] - c0[t],
                                    item_zlt09_signed_by_ctau={v: zsb[f"{t}_{v}"] - cz[f"{t}_{v}"] for v in ("ct10", "ct100")},
                                    total_zlt09_beta1_substitution=[float(np.hypot(T["boot_up"], qs)), float(np.hypot(T["boot_down"], qs))], frozen_items_quad=T["items_quad"], frozen_total=[T["total_up"], T["total_down"]], items_quad_zlt09=float(q2),
                                    total_zlt09=[float(np.hypot(T["boot_up"], q2)), float(np.hypot(T["boot_down"], q2))])
            r = out[f"{t}_{sw}"]
            print(f"{t} {sw}: central {100 * r['central']:+.2f} (stored {100 * r['central_stored']:+.2f}); frozen item {100 * r['frozen_item']:.2f} = main {100 * r['frozen_item_sideband_main_fit_only']:+.2f}, beta1 "
                  f"{100 * r['frozen_item_sideband_beta1_only']:+.2f}; z<0.9: central {100 * r['central_zlt09']:+.2f}, item {100 * r['item_zlt09_signed']:+.2f} (substitution {100 * r['item_zlt09_beta1_substitution']:+.2f}); "
                  f"by c tau {[round(100 * x, 2) for x in r['item_zlt09_signed_by_ctau'].values()]}; total {100 * T['total_up']:.2f}/{100 * T['total_down']:.2f} -> consistent {100 * r['total_zlt09'][0]:.2f}/{100 * r['total_zlt09'][1]:.2f}, "
                  f"substitution {100 * r['total_zlt09_beta1_substitution'][0]:.2f}/{100 * r['total_zlt09_beta1_substitution'][1]:.2f}", flush=True)
    zf = {k: dict(beta1=float(Rz["iso"][k]["beta1"]), beta1_err=float(Rz["iso"][k]["beta1_err"]), chi2=float(Rz["iso"][k]["chi2"]), ndf=int(Rz["iso"][k]["ndf"])) for k in ("p4", "p4_sb")}
    save(dict(downstream_m40=out, zlt09_replica_isotropy=zf, status="diagnostic only; the headline keeps the frozen item and total"))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", action="store_true")
    ap.add_argument("--ds", action="store_true")
    a = ap.parse_args()
    if a.calib:
        run_calib()
    if a.ds:
        run_ds()
