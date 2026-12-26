"""Stage 2B reduced v2.1 calibration replica (configs/stage2b_rules.json 'task5_toys.calibration' and 'task6_kbound').

reduced(kind): the b = 0 code path of scripts/stage2/calibrate_v2p1.py replica() with its functions imported unchanged;
kept: parent k, 27-bin normalisation, isotropy beta_1 (nominal, saturated), binned fits (nominal, saturated) with the joint
spatial maps (2 iterations), a v1-like nominal binned fit with beta_1 = 0 (in F and in the model, after the map iterations),
close-pair / density yields (drnd, drnd_sat).  Skipped: sideband refits, rho grid, red line, holdout tasks.
Toy pseudo-data: CTX D['wdat'] = wpu x pair weight (set_pair_weight) on the null-closure pseudo-data (LO third 1).
python scripts/stage2b/toy_calib.py --kbound  (task 6)  |  --toys 0-199 --procs 24  (task 5)"""
import argparse
import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts" / "stage2", ROOT / "scripts" / "stage2b"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import calibrate_v2p1 as CV          # noqa: E402  (frozen Stage 2A v2.1 code, imported unchanged)
from deviant import kpar21 as K21    # noqa: E402
from deviant import ks as KS         # noqa: E402
from deviant import s2b              # noqa: E402
import toys2b as TY                  # noqa: E402

C, C1 = CV.C, CV.C1
TOYD = s2b.DAT / "toys"


def reduced(kind):
    X = CV.setup(kind)
    t0 = time.time()
    D, M = X["D"], X["M"]
    b = 0
    wd = C1.poisson_w(D.fcode.to_numpy(), D.ev.to_numpy(), b, 1) * D.wdat.to_numpy()
    wm = M.wpu.to_numpy() * C1.poisson_w(M.fcode.to_numpy(), M.ev.to_numpy(), b, 2)
    weighted = b > 0 or X["closure"]
    G = np.ones(4)
    R = dict(replica=0, kind=kind, G=G.copy(), version="v2.1-reduced (stage 2B)")
    tails = C1.tails_from(M, wm)
    kpd, kpm = K21.parent_k21(D, wd, tails, weighted), K21.parent_k21(M, wm, tails, True)
    R["kpar"] = dict(data=CV.kp_lite(kpd), mc=CV.kp_lite(kpm))
    N = K21.normalisation21(D, M, wd, wm, tails, kpd, kpm, weighted, C.NKB)
    R.update(N=N)
    YI = CV.iso_yields(X, "all", "mc", wd, wm, tails, kpd, kpm, weighted)
    iso = dict(fit=CV.iso_fit(YI, X["PI"], wm), sat=CV.iso_fit(YI, X["PIs"], wm))
    R["iso"] = iso
    b1, b1s = iso["fit"]["beta1"], iso["sat"]["beta1"]
    P, Ps = X["P4"], X["P4s"]
    P.M2, Ps.M2 = np.ones(len(P.gap)), np.ones(len(Ps.gap))
    kd_, yDall = CV.yd(X, "G4", "all", wd, tails, kpd, weighted, K21.kk_main)
    km_, yM = CV.yd(X, "G4", "mc", wm, tails, kpm, True, K21.kk_main, sample="M")
    keys, yDa, yMa = CV.align(kd_, yDall, km_, yM)
    F, Fs = C.fref(P, wm, b1), C.fref(Ps, wm, b1s)
    nu, snu, idx, w = C.nu_of2(P, keys, wm, N, 0, F)
    nus, _, idxs, ws = C.nu_of2(Ps, keys, wm, N, 0, Fs)
    r, e, use = CV.ratio_obs(yDa, yMa, nu)
    rS, eS, useS = CV.ratio_obs(yDa, yMa, nus)

    def models():
        return dict(binned=(C.BinnedModel2(beta1=b1), P, w, idx, r, e, use),
                    binned_sat=(C.BinnedModel2(beta1=b1s), Ps, ws, idxs, rS, eS, useS))
    fits = {}
    for name, (mdl, PP, ww, ii, rr, ee, uu) in models().items():
        fits[name] = C.fit_cells2(mdl, PP, ww, ii, rr, ee, uu, G=G)
    kr, yrr = CV.yd(X, "GS", "refrun", wd, tails, kpd, weighted, K21.kk_mixed)
    share_run = np.zeros(4)
    share_run[kr.astype(int)] = yrr[:, 0] / np.nansum(yrr[:, 0])
    ksd, ysd = CV.yd(X, "GS", "data", wd, tails, kpd, weighted, K21.kk_spatial_data)
    ksm, ysm = CV.yd(X, "GS", "mc", wm, tails, kpm, True, K21.kk_spatial_mc, sample="M")
    sp = {}
    for it in range(2):
        sp["nom"] = CV.spatial_map(X, X["PS"], P, C.BinnedModel2(beta1=b1), fits["binned"]["x"], F, wm, N, G, ksd, ysd, ksm, ysm, share_run)
        sp["sat"] = CV.spatial_map(X, X["PSs"], Ps, C.BinnedModel2(beta1=b1s), fits["binned_sat"]["x"], Fs, wm, N, G, ksd, ysd, ksm, ysm,
                                   share_run)
        for name, (mdl, PP, ww, ii, rr, ee, uu) in models().items():
            fits[name] = C.fit_cells2(mdl, PP, ww, ii, rr, ee, uu, G=G, x0=fits[name]["x"])
    for v in ("nom", "sat"):
        sp[v]["share_run"] = share_run
    R["spatial"], R["spatial_sat"] = sp["nom"], sp["sat"]
    R["fits"] = {n: CV.lite(f, models()[n][0].names()) for n, f in fits.items()}
    # v1-like: beta_1 = 0 in the reference factor F and in the model (nominal map pair factor P.M2 as left by the iterations)
    F0 = C.fref(P, wm, 0.0)
    nu0, _, idx0, w0 = C.nu_of2(P, keys, wm, N, 0, F0)
    r0, e0, use0 = CV.ratio_obs(yDa, yMa, nu0)
    m0 = C.BinnedModel2(beta1=0.0)
    R["fits"]["binned_v1"] = CV.lite(C.fit_cells2(m0, P, w0, idx0, r0, e0, use0, G=G, x0=fits["binned"]["x"]), m0.names())
    Y = {}
    for setname, gs in (("dr", "GR"), ("nd", "GN")):
        kd2, yd2 = CV.yd(X, gs, "data", wd, tails, kpd, weighted, K21.kk_mixed)
        km2, ym2 = CV.yd(X, gs, "mc", wm, tails, kpm, True, K21.kk_mixed, sample="M")
        Y[setname] = CV.align(kd2, yd2, km2, ym2)
    kd3, yd3 = CV.yd(X, "GN", "dref", wd, tails, kpd, weighted, K21.kk_mixed)
    km3, ym3 = CV.yd(X, "GN", "mref", wm, tails, kpm, True, K21.kk_mixed, sample="M")
    Y["nd_ref"] = CV.align(kd3, yd3, km3, ym3)
    R["drnd"] = CV.drnd(X, Y, C.BinnedModel2(beta1=b1), fits["binned"]["x"], F, wm, N, G, sat=False)
    R["drnd_sat"] = CV.drnd(X, Y, C.BinnedModel2(beta1=b1s), fits["binned_sat"]["x"], Fs, wm, N, G, sat=True)
    R["seconds"] = time.time() - t0
    return R


# ------------------------------------------------------------------------------------------------ pseudo-data weights
_BASEW = {}


def set_pair_weight(fac):
    X = CV.setup("null")
    D = X["D"]
    if "w" not in _BASEW:
        _BASEW["w"] = D["wdat"].to_numpy().copy()
    D["wdat"] = _BASEW["w"] * np.asarray(fac, float)


def ks_legs():
    D = CV.setup("null")["D"]
    out = []
    for i in (1, 2):
        out.append(dict(r=D.r.to_numpy(), d0=np.abs(D[f"dxy{i}"].to_numpy()), pt=D[f"pt{i}"].to_numpy(), eta=D[f"eta{i}"].to_numpy(),
                        phi=D.phi_v.to_numpy()))
    return out


def run_toy(i):
    out = TOYD / f"toy_{i:03d}.pkl"
    if out.exists():
        return i, "exists"
    t0 = time.time()
    CV.setup("null")
    if i < 0:
        spec = dict(family="null_ref", toy=i)
        fac = np.ones(len(CV.CTX["D"]))
    else:
        spec = TY.toy_spec(i)
        a, b = ks_legs()
        Sa, Sb = TY.S_true(spec, **a), TY.S_true(spec, **b)
        rho = spec.get("rho_true", 0.0)
        fac = rho * np.minimum(Sa, Sb) + (1 - rho) * Sa * Sb
        spec["ks_pair_weight_mean"] = float(np.mean(fac))
    set_pair_weight(fac)
    R = reduced("null")
    R["toy"] = spec
    out.write_bytes(pickle.dumps(R))
    return i, f"{time.time() - t0:.0f}s"


def run_kbound():
    """task 6: real data, parent-k upper bound 2.0 (reference rerun) vs 3.0."""
    res = {}
    for kb in (2.0, 3.0):
        K21.fit_mass_scaled = partial(KS.fit_mass_scaled, k_bounds=(0.5, kb))
        CV.CTX.clear()
        R = reduced("main")
        (s2b.DAT / f"diag_kbound{kb:.0f}.pkl").write_bytes(pickle.dumps(R))
        res[kb] = R
        print(f"kbound {kb}: {R['seconds']:.0f}s beta1 {R['iso']['fit']['beta1']:.4f}", flush=True)
    K21.fit_mass_scaled = KS.fit_mass_scaled
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kbound", action="store_true")
    ap.add_argument("--toys", default=None)
    ap.add_argument("--procs", type=int, default=24)
    a = ap.parse_args()
    s2b.rules()
    s2b.DAT.mkdir(parents=True, exist_ok=True)
    if a.kbound:
        run_kbound()
        return
    TOYD.mkdir(parents=True, exist_ok=True)
    lo, hi = (int(x) for x in a.toys.split("-"))
    idx = [-1] + list(range(lo, hi + 1))
    t0 = time.time()
    with ProcessPoolExecutor(a.procs) as ex:
        fut = [ex.submit(run_toy, i) for i in idx]
        for f in as_completed(fut):
            i, msg = f.result()
            print(f"{time.time() - t0:6.0f}s toy {i}: {msg}", flush=True)


if __name__ == "__main__":
    main()
