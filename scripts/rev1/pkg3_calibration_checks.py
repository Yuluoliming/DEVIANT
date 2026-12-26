"""Package 3: Control-sample validation, null-efficiency confounders, alternative mass models & r < 4.4 cm probe.

Covers:
  3A. Paired Z->mumu vs disjoint non-Z full p4 calibration (+ 30 Poisson bootstrap replicas)
      and propagation to sig40_eval / sig15_eval (BDT, ParT, switch A/B, Delta R^(1)).
      Also builds Z->mumu K_S0 candidates from the 24 local NLO DY (aMC@NLO) files for a LO vs NLO check.
  3B. Null-efficiency confounder stress tests (true single-track S === 1 on MC-vs-MC null split):
      (i) mother pT / |eta| spectrum tilt, (ii) Lambda->p pi background boost (2x, 3x),
      (iii) track/vertex resolution smearing (dxy, r, doca, cos2d) + re-cut, (iv) pileup / density shift.
  3C. A priori kinematic sideband (z < 0.9) check of m_pipi >= 464.35 MeV + alternative mass fit
      (double Gaussian + threshold-shaped background + explicit Lambda->p pi reflection template)
      + 2D yield_model x p_sat ({3, 4, 5, 6, 8} GeV) interaction matrix.
  3D. Inner radius (r < 4.4 cm) boundary check directly from local DoubleMuon skim (data_G):
      mass peak, S/B purity, and mass resolution in r in [0.5, 1.5], [1.5, 3.0], [3.0, 4.4], [4.4, 7.3] cm.

Output:
  outputs/rev1/pkg3_calibration_checks.json

Run:
  & "C:\\Program Files\\PyManager\\python.exe" scripts/rev1/pkg3_calibration_checks.py
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "rev1"))
import rev1_iface as RI  # noqa: E402
import calibrate_v2p1 as CV  # noqa: E402
import calibrate_v2p2 as CV2C  # noqa: E402
from deviant import calib as C1  # noqa: E402
from deviant import calib2 as C2  # noqa: E402
from deviant import copula as CO  # noqa: E402
from deviant import kpar21 as K21  # noqa: E402
from deviant import ks as KS  # noqa: E402
from deviant import s1b  # noqa: E402

DSB = RI.DSB
ds2c = RI.ds2c
OUT = RI.OUT
MPI, MP, MKS, MLAM = 0.13957, 0.938272, 0.497611, 1.115683
LAM_W = 0.008


def lambda_mass(T: pd.DataFrame):
    p1 = T.pt1.to_numpy() * np.cosh(T.eta1.to_numpy())
    p2 = T.pt2.to_numpy() * np.cosh(T.eta2.to_numpy())
    ct = np.cos(T.theta12.to_numpy())
    def _mm(ma, mb):
        return np.sqrt(np.maximum(ma**2 + mb**2 + 2.0 * (np.hypot(p1, ma) * np.hypot(p2, mb) - p1 * p2 * ct), 0.0))
    return _mm(MPI, MPI), np.where(p1 >= p2, _mm(MP, MPI), _mm(MPI, MP))


def gap_means(R, var="p4"):
    f = R["fits"][var]
    names = list(f["names"])
    x = np.asarray(f["x"], float)
    e = np.sqrt(np.diag(np.asarray(f["cov"], float)))
    out = {}
    for g in (1, 2, 3):
        idx = [i for i, n in enumerate(names) if n.startswith(f"s[{g},") and n not in f["pinned"]]
        if idx:
            w = 1.0 / np.maximum(e[idx] ** 2, 1e-12)
            out[str(g)] = dict(mean=float(np.sum(w * x[idx]) / np.sum(w)), err=float(1.0 / np.sqrt(np.sum(w))))
    return out


def propagate_R(R, D40, D15, reg40, reg15, var=4):
    """Propagate a single calibration replica dict R to m40/m15 BDT & ParT (base=0.85, switch A & B)."""
    out = {}
    for mass, D, reg in ((40, D40, reg40), (15, D15, reg15)):
        D.base = 0.85
        out[str(mass)] = {}
        for sw in ("A", "B"):
            prm = ds2c.params_from(R, var, sw)
            s = RI.per_track_s_ext(prm, D.TR, D.r_true, D.pt, D.n, reg=reg)
            d = D.delta(s, 0.0, "cell")["all"]
            out[str(mass)][sw] = {q: float(d[q]) for q in ("lgbm_joint_B", "part_joint_B")}
    return out


_SINGLE_CTX = {}


def _single_worker(args):
    b, spec_name, closure, seed_off, yield_col, psat_list, has_iso_ov = args
    ctx = _SINGLE_CTX
    D, M, X = ctx["D"], ctx["M"], ctx["X"]
    P4_base, PI_base, PS_base = ctx["P4_base"], ctx["PI_base"], ctx["PS_base"]
    PR_base, PN_base, PNref_base = ctx["PR_base"], ctx["PN_base"], ctx["PNref_base"]

    wd = C1.poisson_w(D.fcode.to_numpy(), D.ev.to_numpy(), b + seed_off if b > 0 else 0, 1) * D.wdat.to_numpy()
    wm = M.wpu.to_numpy() * C1.poisson_w(M.fcode.to_numpy(), M.ev.to_numpy(), b + seed_off if b > 0 else 0, 2)
    weighted = (b > 0) or closure
    G = np.ones(4)
    if b > 0:
        rng = np.random.default_rng(50000 + seed_off + b)
        G[2], G[3] = 1.0 + rng.normal() * C1.SIG_GREL[2], 1.0 + rng.normal() * C1.SIG_GREL[3]
    tails = C1.tails_from(M, wm)
    kpd = K21.parent_k21(D, wd, tails, weighted)
    kpm = K21.parent_k21(M, wm, tails, True)
    N = K21.normalisation21(D, M, wd, wm, tails, kpd, kpm, weighted, C2.NKB)
    YI = CV.iso_yields(X, "all", "mc", wd, wm, tails, kpd, kpm, weighted)
    kd_, yDall = CV.yd(X, "G4", "all", wd, tails, kpd, weighted, K21.kk_main)
    km_, yM = CV.yd(X, "G4", "mc", wm, tails, kpm, True, K21.kk_main, sample="M")
    keys, yDa, yMa = CV.align(kd_, yDall, km_, yM)
    kr, yrr = CV.yd(X, "GS", "refrun", wd, tails, kpd, weighted, K21.kk_mixed)
    share_run = np.zeros(4)
    if np.nansum(yrr[:, 0]) > 0:
        share_run[kr.astype(int)] = yrr[:, 0] / np.nansum(yrr[:, 0])
    ksd, ysd = CV.yd(X, "GS", "data", wd, tails, kpd, weighted, K21.kk_spatial_data)
    ksm, ysm = CV.yd(X, "GS", "mc", wm, tails, kpm, True, K21.kk_spatial_mc, sample="M")
    Y = {}
    for setname, gs in (("dr", "GR"), ("nd", "GN")):
        kd2, yd2 = CV.yd(X, gs, "data", wd, tails, kpd, weighted, K21.kk_mixed)
        km2, ym2 = CV.yd(X, gs, "mc", wm, tails, kpm, True, K21.kk_mixed, sample="M")
        Y[setname] = CV.align(kd2, yd2, km2, ym2)
    kd3, yd3 = CV.yd(X, "GN", "dref", wd, tails, kpd, weighted, K21.kk_mixed)
    km3, ym3 = CV.yd(X, "GN", "mref", wm, tails, kpm, True, K21.kk_mixed, sample="M")
    Y["nd_ref"] = CV.align(kd3, yd3, km3, ym3)

    R = dict(replica=b, kind=spec_name, N=N, fits={}, iso={})
    for p in psat_list:
        nm = f"p{int(p)}"
        views = {
            "P4": CV2C.cap_view(P4_base, float(p)),
            "PI": CV2C.cap_view(PI_base, float(p)),
            "PS": CV2C.cap_view(PS_base, float(p)),
            "PR": CV2C.cap_view(PR_base, float(p)),
            "PN": CV2C.cap_view(PN_base, float(p)),
            "PNref": CV2C.cap_view(PNref_base, float(p)),
        }
        iso = CV.iso_fit(YI, views["PI"], wm, col=yield_col)
        R["iso"][nm] = iso
        b1 = iso["beta1"]
        P = views["P4"]
        P.M2 = np.ones(len(P.gap))
        F = C2.fref(P, wm, b1)
        nu, _, idx, w = C2.nu_of2(P, keys, wm, N, yield_col, F)
        r, e, use = CV.ratio_obs(yDa, yMa, nu, col_y=yield_col)
        mdl = C2.BinnedModel2(beta1=b1)
        f = C2.fit_cells2(mdl, P, w, idx, r, e, use, G=G)
        for _ in range(2):
            sp = CV.spatial_map(X, views["PS"], P, C2.BinnedModel2(beta1=b1), f["x"], F, wm, N, G, ksd, ysd, ksm, ysm, share_run)
            f = C2.fit_cells2(mdl, P, w, idx, r, e, use, G=G, x0=f["x"])
        sp["share_run"] = share_run
        R[f"spatial_{nm}"] = sp
        R["fits"][nm] = CV.lite(f, mdl.names())
        R[f"drnd_{nm}"] = CV2C.drnd_v(X, Y, views, C2.BinnedModel2(beta1=b1), f["x"], F, wm, N, G)
    return R


def _init_single_ctx(D_p, M_p):
    kD, kM = C1.main_cell(D_p), C1.main_cell(M_p)
    refD, refM = D_p.ref.to_numpy(), M_p.ref.to_numpy()
    iD = D_p.kb.to_numpy() * 10 + D_p.zb.to_numpy()
    iM = M_p.kb.to_numpy() * 10 + M_p.zb.to_numpy()
    G4 = dict(all=C1.Groups(kD), mc=C1.Groups(kM))
    GI = dict(all=C1.Groups(np.where(refD, iD, -1)), mc=C1.Groups(np.where(refM, iM, -1)))
    sD = D_p.gap.to_numpy() * 1000 + (D_p.seta.to_numpy() * C1.NPHI + D_p.sphi.to_numpy()) * 4 + D_p.srun.to_numpy()
    sM = M_p.gap.to_numpy() * 1000 + (M_p.seta.to_numpy() * C1.NPHI + M_p.sphi.to_numpy())
    GS = dict(data=C1.Groups(sD), mc=C1.Groups(sM), refrun=C1.Groups(np.where(refD, D_p.srun.to_numpy(), -1)))
    GR = dict(data=C1.Groups(D_p.gap.to_numpy() * 1000 + D_p.drb.to_numpy()), mc=C1.Groups(M_p.gap.to_numpy() * 1000 + M_p.drb.to_numpy()))
    GN = dict(data=C1.Groups(D_p.gap.to_numpy() * 1000 + D_p.ndb.to_numpy()), mc=C1.Groups(M_p.gap.to_numpy() * 1000 + M_p.ndb.to_numpy()),
              dref=C1.Groups(np.where(refD, 9000 + D_p.ndb.to_numpy(), -1)), mref=C1.Groups(np.where(refM, 9000 + M_p.ndb.to_numpy(), -1)))
    _SINGLE_CTX.clear()
    _SINGLE_CTX.update(dict(
        D=D_p, M=M_p,
        X=dict(D=D_p, M=M_p, G4=G4, GI=GI, GS=GS, GR=GR, GN=GN),
        P4_base=C2.PairSet2(M_p, kM),
        PI_base=C2.PairSet2(M_p, np.where(refM, iM, -1)),
        PS_base=C2.PairSet2(M_p, sM),
        PR_base=C2.PairSet2(M_p, M_p.gap.to_numpy() * 1000 + M_p.drb.to_numpy()),
        PN_base=C2.PairSet2(M_p, M_p.gap.to_numpy() * 1000 + M_p.ndb.to_numpy()),
        PNref_base=C2.PairSet2(M_p, np.where(refM, 9000 + M_p.ndb.to_numpy(), -1)),
    ))


def _save_tmp_df(D, M, tag):
    tmpd = OUT / "_tmp_pkg3"
    tmpd.mkdir(parents=True, exist_ok=True)
    dp, mp = tmpd / f"{tag}_D.parquet", tmpd / f"{tag}_M.parquet"
    D.to_parquet(dp, index=False)
    M.to_parquet(mp, index=False)
    return str(dp), str(mp)


def _worker_from_paths(args):
    b, dp, mp, spec_name, closure, seed_off, yield_col, psat_list = args
    if _SINGLE_CTX.get("dp") != dp or _SINGLE_CTX.get("mp") != mp:
        D_p = pd.read_parquet(dp)
        M_p = pd.read_parquet(mp)
        _init_single_ctx(D_p, M_p)
        _SINGLE_CTX["dp"] = dp
        _SINGLE_CTX["mp"] = mp
    return _single_worker((b, spec_name, closure, seed_off, yield_col, psat_list, False))


def run_single_calib_on_dfs(D_df: pd.DataFrame, M_df: pd.DataFrame, spec_name: str,
                            n_boot: int = 0, closure: bool = False, seed_off: int = 0,
                            iso_override=None, yield_col: int = 0, psat_list=(4,), procs: int = 12):
    """Run exact calibrate_v2p2 recipe directly on supplied D_df, M_df (parallelized over replicas)."""
    D = D_df.reset_index(drop=True).copy()
    M = M_df.reset_index(drop=True).copy()
    if "wdat" not in D:
        D["wdat"] = D.wpu.to_numpy() if closure else np.ones(len(D))
    if "wpu" not in M:
        M["wpu"] = CV.pu_weights(M)
    if n_boot == 0 or procs <= 1 or iso_override is not None:
        _init_single_ctx(D, M)
        R0 = _single_worker((0, spec_name, closure, seed_off, yield_col, psat_list, False))
        reps = [_single_worker((b, spec_name, closure, seed_off, yield_col, psat_list, False)) for b in range(1, n_boot + 1)]
        return R0, reps
    # Parallel bootstrap across CPU cores
    dp, mp = _save_tmp_df(D, M, spec_name)
    res_map = {}
    tasks = [(b, dp, mp, spec_name, closure, seed_off, yield_col, psat_list) for b in range(0, n_boot + 1)]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=min(procs, len(tasks))) as ex:
        futs = {ex.submit(_worker_from_paths, t): t[0] for t in tasks}
        done = 0
        for fu in as_completed(futs):
            b = futs[fu]
            res_map[b] = fu.result()
            done += 1
            if done % 5 == 0 or done == len(tasks):
                print(f"    [{spec_name}] {done}/{len(tasks)} replicas done ({time.time()-t0:.1f}s)", flush=True)
    # Clean up tmp parquets
    for pp in (Path(dp), Path(mp)):
        if pp.exists():
            pp.unlink()
    return res_map[0], [res_map[b] for b in range(1, n_boot + 1)]


# ------------------------------------------------------------------------------------------------ 3A: Z vs non-Z + NLO check
def run_3a_z_and_nonz(D_all, M_all, D40, D15, reg40, reg15, R0_main):
    print("=== 3A: Paired Z->mumu vs disjoint non-Z full p4 calibration ===", flush=True)
    res = {}
    configs = [
        ("Z_only", D_all[D_all.z_pass.astype(bool)], M_all[M_all.z_pass.astype(bool)]),
        ("nonZ_only", D_all[~D_all.z_pass.astype(bool)], M_all),
    ]
    raw_R = {}
    for label, D_sub, M_sub in configs:
        t0 = time.time()
        print(f"  Running {label}: D={len(D_sub)}, M={len(M_sub)} (b=0 + 20 boot, 12 procs)...", flush=True)
        R0, reps = run_single_calib_on_dfs(D_sub, M_sub, label, n_boot=20, closure=False, seed_off=100, procs=12)
        raw_R[label] = (R0, reps)
        b1s = [R["iso"]["p4"]["beta1"] for R in reps]
        p0 = propagate_R(R0, D40, D15, reg40, reg15, var=4)
        pb = [propagate_R(R, D40, D15, reg40, reg15, var=4) for R in reps]
        entry = dict(
            n_data_pairs=int(len(D_sub)),
            n_mc_pairs=int(len(M_sub)),
            beta1=float(R0["iso"]["p4"]["beta1"]),
            beta1_lap_err=float(R0["iso"]["p4"]["beta1_err"]),
            beta1_boot_sd=float(np.std(b1s, ddof=1)),
            beta2=float(R0["fits"]["p4"]["x"][R0["fits"]["p4"]["names"].index("beta[2]")]),
            beta3=float(R0["fits"]["p4"]["x"][R0["fits"]["p4"]["names"].index("beta[3]")]),
            chi2=float(R0["fits"]["p4"]["chi2"]),
            ndf=int(R0["fits"]["p4"]["ndf"]),
            gap_means=gap_means(R0, "p4"),
            downstream=p0,
            downstream_boot_sd={
                m: {sw: {q: float(np.std([x[m][sw][q] for x in pb], ddof=1)) for q in ("lgbm_joint_B", "part_joint_B")}
                    for sw in ("A", "B")}
                for m in ("40", "15")
            },
            seconds=float(time.time() - t0),
        )
        res[label] = entry
        print(f"    {label}: beta1={entry['beta1']:+.4f}+/-{entry['beta1_boot_sd']:.4f}, "
              f"chi2/ndf={entry['chi2']:.1f}/{entry['ndf']}, "
              f"m40 BDT A={p0['40']['A']['lgbm_joint_B']*100:+.2f}% +/- {entry['downstream_boot_sd']['40']['A']['lgbm_joint_B']*100:.2f}%", flush=True)

    # Include frozen main reference
    p_main = propagate_R(R0_main, D40, D15, reg40, reg15, var=4)
    res["main_all_frozen"] = dict(
        n_data_pairs=int(len(D_all)),
        n_mc_pairs=int(len(M_all)),
        beta1=float(R0_main["iso"]["p4"]["beta1"]),
        beta1_lap_err=float(R0_main["iso"]["p4"]["beta1_err"]),
        chi2=float(R0_main["fits"]["p4"]["chi2"]),
        ndf=int(R0_main["fits"]["p4"]["ndf"]),
        gap_means=gap_means(R0_main, "p4"),
        downstream=p_main,
    )
    # Also propagate with beta_1 fixed to main_all_frozen value to separate beta_1 noise from gap-level s agreement
    for label in ("Z_only", "nonZ_only"):
        R0_sub = raw_R[label][0]
        R_fixb1 = dict(R0_sub, iso=dict(R0_sub["iso"], p4=R0_main["iso"]["p4"]))
        res[label]["downstream_beta1_fixed_main"] = propagate_R(R_fixb1, D40, D15, reg40, reg15, var=4)

    # Disjoint Z_only - nonZ_only comparison (including switch B and beta_1-fixed)
    res["diff_Z_minus_nonZ"] = dict(
        beta1=float(res["Z_only"]["beta1"] - res["nonZ_only"]["beta1"]),
        beta1_sd=float(np.hypot(res["Z_only"]["beta1_boot_sd"], res["nonZ_only"]["beta1_boot_sd"])),
        m40_A_lgbm=float(res["Z_only"]["downstream"]["40"]["A"]["lgbm_joint_B"] - res["nonZ_only"]["downstream"]["40"]["A"]["lgbm_joint_B"]),
        m40_A_lgbm_sd=float(np.hypot(res["Z_only"]["downstream_boot_sd"]["40"]["A"]["lgbm_joint_B"],
                                     res["nonZ_only"]["downstream_boot_sd"]["40"]["A"]["lgbm_joint_B"])),
        m40_A_part=float(res["Z_only"]["downstream"]["40"]["A"]["part_joint_B"] - res["nonZ_only"]["downstream"]["40"]["A"]["part_joint_B"]),
        m40_A_part_sd=float(np.hypot(res["Z_only"]["downstream_boot_sd"]["40"]["A"]["part_joint_B"],
                                     res["nonZ_only"]["downstream_boot_sd"]["40"]["A"]["part_joint_B"])),
        m40_B_lgbm=float(res["Z_only"]["downstream"]["40"]["B"]["lgbm_joint_B"] - res["nonZ_only"]["downstream"]["40"]["B"]["lgbm_joint_B"]),
        m40_B_lgbm_sd=float(np.hypot(res["Z_only"]["downstream_boot_sd"]["40"]["B"]["lgbm_joint_B"],
                                     res["nonZ_only"]["downstream_boot_sd"]["40"]["B"]["lgbm_joint_B"])),
        m40_B_part=float(res["Z_only"]["downstream"]["40"]["B"]["part_joint_B"] - res["nonZ_only"]["downstream"]["40"]["B"]["part_joint_B"]),
        m40_B_part_sd=float(np.hypot(res["Z_only"]["downstream_boot_sd"]["40"]["B"]["part_joint_B"],
                                     res["nonZ_only"]["downstream_boot_sd"]["40"]["B"]["part_joint_B"])),
        m40_A_lgbm_fixb1=float(res["Z_only"]["downstream_beta1_fixed_main"]["40"]["A"]["lgbm_joint_B"]
                               - res["nonZ_only"]["downstream_beta1_fixed_main"]["40"]["A"]["lgbm_joint_B"]),
        m40_A_part_fixb1=float(res["Z_only"]["downstream_beta1_fixed_main"]["40"]["A"]["part_joint_B"]
                               - res["nonZ_only"]["downstream_beta1_fixed_main"]["40"]["A"]["part_joint_B"]),
    )

    # Quick Z->mumu LO vs NLO comparison (pair mass peak yields by gap from the 24 local NLO DY files)
    print("  Building Z->mumu K_S0 sample from 24 local NLO DY files (for LO vs NLO check)...", flush=True)
    nlo_dirs = sorted(p for p in (ROOT / "data/skims/0b").glob("dy_amcnlo_*") if (p / "trk.parquet").exists())
    dxy_sig = KS.DxySigma()
    nlo_rows = []
    for d in nlo_dirs[:24]:
        ev = pd.read_parquet(d / "events.parquet")
        ev_z = ev[ev["z_pass"].astype(bool)]
        if not len(ev_z):
            continue
        trk = pd.read_parquet(d / "trk.parquet")
        trk = trk[trk["ev"].isin(ev_z["ev"]) & (trk["hp"] == 1) & (trk["pt"] > 1.0) & (np.abs(trk["eta"]) < 2.4)]
        ev_map = ev_z.set_index("ev")
        for ev_id, grp in trk.groupby("ev", sort=False):
            if len(grp) < 2:
                continue
            er = ev_map.loc[ev_id]
            T = {c: grp[c].to_numpy() for c in ("pt", "eta", "phi", "q", "vx", "vy", "vz", "dxy", "hp", "src", "idx", "npix")}
            T["sig"] = np.abs(T["dxy"]) / np.maximum(dxy_sig(T["pt"], T["eta"], T["npix"]), 1e-6)
            out = KS.pairs_event(T, float(er["bs_x"]), float(er["bs_y"]), pmin=1.0, require_hp=True, rmin=4.4, max_doca=0.55, min_cos=0.9997)
            if out is None:
                continue
            n = len(out["mass"])
            out["ev"] = np.full(n, ev_id, np.int64)
            out["weight"] = np.full(n, float(er["weight"]))
            out["ngoodpv"] = np.full(n, float(er["ngoodpv"]))
            # Apply Table IX sel10 cuts
            r = out["r"]
            gap = np.where(r < 7.3, 1, np.where(r < 10.2, 2, np.where(r < 25.5, 3, 0)))
            ok = ((gap == 1) & (out["doca"] < 0.137) & (out["cos2d"] > 0.99989) & (out["sig1"] > 2.5) & (out["sig2"] > 2.5)) | \
                 ((gap == 2) & (out["doca"] < 0.314) & (out["cos2d"] > 0.99980) & (out["sig1"] > 1.5) & (out["sig2"] > 1.5)) | \
                 ((gap == 3) & (out["doca"] < 0.502) & (out["cos2d"] > 0.99983) & (out["sig1"] > 1.0) & (out["sig2"] > 1.0))
            if not ok.any():
                continue
            sub = pd.DataFrame({k: v[ok] for k, v in out.items()})
            sub["gap"] = gap[ok]
            nlo_rows.append(sub[["mass", "r", "gap", "pt", "eta", "pt1", "pt2", "dxy1", "dxy2", "weight", "ngoodpv", "ev", "doca", "src1", "idx1", "src2", "idx2"]])
    if nlo_rows:
        nlo_df = pd.concat(nlo_rows, ignore_index=True)
        # Per-file dedup not needed if ev unique per file; just compute gap-level ratio vs LO Z
        lo_z = M_all[M_all.z_pass.astype(bool)]
        lo_nlo_gap = {}
        # Sideband subtracted per-gap yields (normalized to gap 1) to compare shapes between LO and NLO Z
        def _sb_shape(df):
            dm = np.abs(df["mass"].to_numpy() - MKS)
            wsb = np.where(dm < 0.025, 1.0, np.where((dm > 0.035) & (dm < 0.060), -0.5, 0.0))
            w = wsb * (df["wpu"].to_numpy() if "wpu" in df else df["weight"].to_numpy())
            y = {g: float(np.sum(w[df["gap"].to_numpy() == g])) for g in (1, 2, 3)}
            return {g: y[g] / max(y[1], 1e-9) for g in (1, 2, 3)}, y
        nlo_sh, nlo_y = _sb_shape(nlo_df)
        lo_sh, lo_y = _sb_shape(lo_z)
        # Compare z-asymmetry slope proxy in reference region (r < 7.3, max(d0) < 1.25)
        def _z_dist(df):
            ref = (df["gap"].to_numpy() == 1) & (np.maximum(np.abs(df["dxy1"].to_numpy()), np.abs(df["dxy2"].to_numpy())) < 1.25)
            p1, p2 = df["pt1"].to_numpy()[ref], df["pt2"].to_numpy()[ref]
            z = np.maximum(p1, p2) / (p1 + p2)
            dm = np.abs(df["mass"].to_numpy()[ref] - MKS)
            wsb = np.where(dm < 0.025, 1.0, np.where((dm > 0.035) & (dm < 0.060), -0.5, 0.0))
            w = wsb * (df["wpu"].to_numpy()[ref] if "wpu" in df else df["weight"].to_numpy()[ref])
            h, _ = np.histogram(z, bins=[0.5, 0.6, 0.7, 0.8, 0.9, 1.0], weights=w)
            return (h / np.maximum(h.sum(), 1e-9)).tolist()
        res["z_lo_vs_nlo_shape"] = dict(
            n_nlo_files=len(nlo_dirs),
            n_nlo_pairs=int(len(nlo_df)),
            n_lo_z_pairs=int(len(lo_z)),
            nlo_gap_yields=nlo_y,
            lo_gap_yields=lo_y,
            nlo_gap_ratio_to_g1=nlo_sh,
            lo_gap_ratio_to_g1=lo_sh,
            nlo_over_lo_rel_to_g1={str(g): float(nlo_sh[g] / max(lo_sh[g], 1e-9)) for g in (1, 2, 3)},
            nlo_ref_z_shape=_z_dist(nlo_df),
            lo_ref_z_shape=_z_dist(lo_z),
            note="NLO 0b skim uses DxySigma (no stored per-track cov_dxydxy); shape comparison only.",
        )
        print(f"    NLO vs LO Z gap ratios (rel to g1): {res['z_lo_vs_nlo_shape']['nlo_over_lo_rel_to_g1']}", flush=True)
    return res


# ------------------------------------------------------------------------------------------------ 3B: Null-efficiency confounders
def run_3b_null_confounders(D40, D15, reg40, reg15):
    print("\n=== 3B: Null-efficiency confounder stress tests (true S === 1) ===", flush=True)
    D_null, M_null, _, _ = CV2C.samples("null")
    # Baseline null
    R_base, _ = run_single_calib_on_dfs(D_null, M_null, "null_base", n_boot=0, closure=True)
    p_base = propagate_R(R_base, D40, D15, reg40, reg15, var=4)

    def _entry(label, R, note=""):
        p = propagate_R(R, D40, D15, reg40, reg15, var=4)
        e = dict(
            note=note,
            beta1=float(R["iso"]["p4"]["beta1"]),
            beta1_err=float(R["iso"]["p4"]["beta1_err"]),
            beta2=float(R["fits"]["p4"]["x"][R["fits"]["p4"]["names"].index("beta[2]")]),
            beta3=float(R["fits"]["p4"]["x"][R["fits"]["p4"]["names"].index("beta[3]")]),
            chi2=float(R["fits"]["p4"]["chi2"]),
            ndf=int(R["fits"]["p4"]["ndf"]),
            gap_means=gap_means(R, "p4"),
            downstream=p,
            delta_m40_A_lgbm=float(p["40"]["A"]["lgbm_joint_B"] - p_base["40"]["A"]["lgbm_joint_B"]),
            delta_m40_A_part=float(p["40"]["A"]["part_joint_B"] - p_base["40"]["A"]["part_joint_B"]),
            delta_m40_B_lgbm=float(p["40"]["B"]["lgbm_joint_B"] - p_base["40"]["B"]["lgbm_joint_B"]),
        )
        print(f"  {label:24s}: b1={e['beta1']:+.4f} (base {R_base['iso']['p4']['beta1']:+.4f}), "
              f"d(m40 A LGBM)={e['delta_m40_A_lgbm']*100:+.2f}%, d(ParT)={e['delta_m40_A_part']*100:+.2f}%, "
              f"chi2/ndf={e['chi2']:.1f}/{e['ndf']}", flush=True)
        return e

    res = dict(null_baseline=_entry("null_baseline", R_base, "unperturbed MC-vs-MC null split"))

    # 1. Mother pT spectrum tilt (pT / 4)^(+0.5) and (-0.5)
    for exp_v, lbl in ((0.5, "pt_tilt_p0p5"), (-0.5, "pt_tilt_m0p5")):
        Dp = D_null.copy()
        wmult = np.clip((Dp["pt"].to_numpy() / 4.0) ** exp_v, 0.2, 5.0)
        Dp["wdat"] = Dp["wdat"].to_numpy() * wmult
        R, _ = run_single_calib_on_dfs(Dp, M_null, lbl, closure=True)
        res[lbl] = _entry(lbl, R, f"mother pT reweighted by (pT/4)^{exp_v:+.1f}")

    # 2. Mother |eta| spectrum tilt
    Dp = D_null.copy()
    Dp["wdat"] = Dp["wdat"].to_numpy() * (1.0 + 0.3 * np.abs(Dp["eta"].to_numpy()))
    R, _ = run_single_calib_on_dfs(Dp, M_null, "eta_tilt_p0p3", closure=True)
    res["eta_tilt_p0p3"] = _entry("eta_tilt_p0p3", R, "mother |eta| reweighted by 1 + 0.3*|eta|")

    # 3. Lambda -> p pi background boost: record kinematic overlap with K_S0 peak first, then boost BG ONLY
    _, mlam = lambda_mass(D_null)
    in_lam = np.abs(mlam - MLAM) < LAM_W
    dm_null = np.abs(D_null["mass"].to_numpy() - MKS)
    ref_null = D_null["ref"].to_numpy()
    lam_overlap = {}
    for z in range(5):
        sz = ref_null & (D_null["zb"].to_numpy() == z)
        pk = sz & (dm_null < 0.015)
        sb = sz & (dm_null > 0.035) & (dm_null < 0.060)
        lam_overlap[f"z{z}"] = dict(
            n_total=int(sz.sum()),
            peak_in_lam_frac=float(in_lam[pk].mean()) if pk.any() else 0.0,
            sb_in_lam_frac=float(in_lam[sb].mean()) if sb.any() else 0.0,
        )
    res["lambda_window_overlap_diagnostic"] = lam_overlap

    in_lam_bg_mass = in_lam & (dm_null > 0.015)
    for fac in (2.0, 3.0):
        Dp = D_null.copy()
        Dp["wdat"] = Dp["wdat"].to_numpy() * np.where(in_lam_bg_mass, fac, 1.0)
        lbl = f"lambda_bg_mass_{int(fac)}x"
        R, _ = run_single_calib_on_dfs(Dp, M_null, lbl, closure=True)
        res[lbl] = _entry(lbl, R, f"BG-only (|m-mKS|>15MeV) candidates in Lambda window reweighted {fac:.0f}x")

    if "v0_matched" in D_null.columns:
        in_lam_bg_v0 = in_lam & (D_null["v0_matched"].to_numpy() == 0)
        for fac in (2.0, 3.0):
            Dp = D_null.copy()
            Dp["wdat"] = Dp["wdat"].to_numpy() * np.where(in_lam_bg_v0, fac, 1.0)
            lbl = f"lambda_bg_nonv0_{int(fac)}x"
            R, _ = run_single_calib_on_dfs(Dp, M_null, lbl, closure=True)
            res[lbl] = _entry(lbl, R, f"non-V0-matched candidates in Lambda window reweighted {fac:.0f}x")

    # 4. Track/vertex parameter resolution smearing (dxy, r, doca) + re-cut (preserve srun/wdat/seta/sphi bounds)
    rng = np.random.default_rng(20261228)
    Dp = D_null.copy()
    srun_orig = Dp["srun"].to_numpy().copy()
    wdat_orig = Dp["wdat"].to_numpy().copy()
    for col in ("dxy1", "dxy2", "r", "doca"):
        vals = Dp[col].to_numpy().astype(float)
        if col == "doca":
            vals = np.maximum(vals * (1.0 + 0.15 * rng.normal(size=len(vals))), 0.0)
        elif col == "r":
            vals = np.maximum(vals + 0.08 * rng.normal(size=len(vals)), 0.1)
        else:
            vals = vals + 0.015 * rng.normal(size=len(vals))
        Dp[col] = vals
    # Re-apply Table IX gap-dependent DOCA cuts and keep valid gap & spatial bins
    g_p = np.where((Dp["r"] >= 4.4) & (Dp["r"] < 7.3), 1,
                   np.where((Dp["r"] >= 7.3) & (Dp["r"] < 10.2), 2,
                            np.where((Dp["r"] >= 10.2) & (Dp["r"] < 25.5), 3, 0)))
    ok_cut = ((g_p == 1) & (Dp["doca"] < 0.137)) | ((g_p == 2) & (Dp["doca"] < 0.314)) | ((g_p == 3) & (Dp["doca"] < 0.502))
    Dp["srun"] = srun_orig
    Dp["wdat"] = wdat_orig
    Dp = Dp[ok_cut].reset_index(drop=True)
    srun_k = Dp["srun"].to_numpy().copy()
    wdat_k = Dp["wdat"].to_numpy().copy()
    Dp = C2.prep2(Dp)
    Dp["srun"] = srun_k
    Dp["wdat"] = wdat_k
    valid_sp = Dp["gap"].isin([1, 2, 3]) & (Dp["seta"] >= 0) & (Dp["seta"] < 6) & (Dp["sphi"] >= 0) & (Dp["sphi"] < 8)
    Dp = Dp[valid_sp].reset_index(drop=True)
    R, _ = run_single_calib_on_dfs(Dp, M_null, "res_smear_recut", closure=True)
    res["res_smear_recut"] = _entry("res_smear_recut", R, "r +-0.08cm, dxy +-0.015cm, doca +-15% smear + re-cut")

    # 5. Local track density / pileup shift (+20% ngoodpv, +30% ndens)
    Dp = D_null.copy()
    Dp["wdat"] = Dp["wdat"].to_numpy() * np.exp(0.03 * (Dp["ngoodpv"].to_numpy() - np.mean(Dp["ngoodpv"].to_numpy())))
    R, _ = run_single_calib_on_dfs(Dp, M_null, "pileup_shift", closure=True)
    res["pileup_shift"] = _entry("pileup_shift", R, "ngoodpv tilted upward via exp(0.03*(npv - mean))")

    Dp = D_null.copy()
    Dp["wdat"] = Dp["wdat"].to_numpy() * np.exp(0.04 * (Dp["ndens"].to_numpy() - np.mean(Dp["ndens"].to_numpy())))
    R, _ = run_single_calib_on_dfs(Dp, M_null, "density_shift", closure=True)
    res["density_shift"] = _entry("density_shift", R, "ndens tilted upward via exp(0.04*(ndens - mean))")

    return res


# ------------------------------------------------------------------------------------------------ 3C: Kinematic bound + alternative mass model + 2D matrix
def alt_fit_mass_lambda(m: np.ndarray, wts: np.ndarray, shape: tuple, lam_tmpl: np.ndarray):
    """Alternative mass fit: double Gaussian signal (fixed shape) + threshold-shaped linear/quadratic BG + explicit Lambda reflection template."""
    ed = np.arange(KS.FIT_LO, KS.FIT_HI + 1e-9, KS.FIT_BIN)
    c = 0.5 * (ed[1:] + ed[:-1])
    bw = KS.FIT_BIN
    n = np.histogram(m, ed, weights=wts)[0]
    v = np.histogram(m, ed, weights=wts ** 2)[0]
    mu, s1, s2, f = shape
    g = f * np.exp(-0.5 * ((c - mu) / s1) ** 2) / (s1 * np.sqrt(2 * np.pi)) + (1 - f) * np.exp(-0.5 * ((c - mu) / s2) ** 2) / (s2 * np.sqrt(2 * np.pi))
    g = g / (np.sum(g) * bw)
    # Threshold turn-on at lowest non-empty mass edge (430 MeV or kinematic minimum)
    nz = np.where(n > 0)[0]
    m_thr = float(ed[nz[0]]) if len(nz) else KS.FIT_LO
    x = np.clip((c - m_thr) / max(KS.FIT_HI - m_thr, 0.01), 0.0, 1.0)
    # Combinatorial BG basis: sqrt(x) * (1 + b1 * x)
    # Lambda reflection template normalized to unit integral
    lt = np.maximum(lam_tmpl, 0.0)
    lt_sum = float(np.sum(lt) * bw)
    has_lam = lt_sum > 0
    if has_lam:
        lt = lt / lt_sum
    k_sc = float(v.sum() / max(n.sum(), 1e-9)) if np.any(wts != 1.0) else 1.0
    tot = float(max(n.sum(), 1.0))

    def _pred(p):
        ns, nb, nl, b1 = p
        bb = np.sqrt(x) * np.maximum(1.0 + b1 * x, 0.0)
        bs = float(np.sum(bb) * bw)
        bb = bb / bs if bs > 0 else np.zeros_like(bb)
        return (ns * g + nb * bb + (nl * lt if has_lam else 0.0)) * bw

    def _nll(p):
        mu_i = np.maximum(_pred(p), 1e-9)
        return float(np.sum(mu_i - n * np.log(mu_i)) / max(k_sc, 1e-6))

    p0 = [0.7 * tot, 0.25 * tot, 0.05 * tot if has_lam else 0.0, 0.0]
    bnds = [(0, 3 * tot + 10), (0, 3 * tot + 10), (0, (2 * tot + 10) if has_lam else 1e-9), (-0.95, 5.0)]
    res = optimize.minimize(_nll, p0, bounds=bnds, method="L-BFGS-B")
    p = res.x
    # Approximate uncertainty via diagonal inverse Hessian (finite diff)
    h = np.maximum(1e-3 * p[0], 0.5)
    f0 = _nll(p)
    fp = _nll([p[0] + h, p[1], p[2], p[3]])
    fm = _nll([max(p[0] - h, 0.0), p[1], p[2], p[3]])
    curv = max((fp - 2 * f0 + fm) / (h ** 2), 1e-12)
    y_err = float(1.0 / np.sqrt(curv))
    mu_fit = _pred(p)
    chi2 = float(np.sum((n - mu_fit) ** 2 / np.maximum(v if np.any(wts != 1.0) else mu_fit, 1.0)))
    return float(p[0]), y_err, chi2


def run_3c_sideband_and_alt_mass(D_all, M_all, D40, D15, reg40, reg15):
    print("\n=== 3C: Kinematic bound, z<0.9 sideband, alt Lambda mass model & 2D p_sat matrix ===", flush=True)
    # 1. Verify analytical lower bound m_pipi >= 464.35 MeV for pT1, pT2 >= 1 GeV, z >= 0.9
    m_bound_ana = float(np.sqrt(2 * MPI**2 + 2 * (np.sqrt(81 + MPI**2) * np.sqrt(1 + MPI**2) - 9)) * 1000.0)
    kin_check = {}
    for lbl, df in (("data", D_all), ("mc", M_all)):
        ref = df["ref"].to_numpy()
        p1, p2 = df["pt1"].to_numpy()[ref], df["pt2"].to_numpy()[ref]
        z = np.maximum(p1, p2) / (p1 + p2)
        mass_mev = df["mass"].to_numpy()[ref] * 1000.0
        z90 = z >= 0.9
        kin_check[lbl] = dict(
            n_ref_z_ge_09=int(z90.sum()),
            min_mass_MeV_z_ge_09=float(np.min(mass_mev[z90])) if z90.any() else np.nan,
            n_below_462p61_MeV=int(np.sum(mass_mev[z90] < 462.61)),
            n_in_low_sb_437p61_to_462p61=int(np.sum((mass_mev[z90] >= 437.61) & (mass_mev[z90] <= 462.61))),
        )
    print(f"  Analytic lower bound: {m_bound_ana:.2f} MeV | data min(z>=0.9)={kin_check['data']['min_mass_MeV_z_ge_09']:.2f} MeV "
          f"(low SB count={kin_check['data']['n_in_low_sb_437p61_to_462p61']})", flush=True)

    # 2. Alternative mass fit with threshold BG + explicit Lambda reflection template across all z bins in reference region
    ed = np.arange(KS.FIT_LO, KS.FIT_HI + 1e-9, KS.FIT_BIN)
    c = 0.5 * (ed[1:] + ed[:-1])
    _, mlam_m = lambda_mass(M_all)
    lam_ref_mask = M_all["ref"].to_numpy() & (np.abs(mlam_m - MLAM) < LAM_W)
    lam_tmpl_all, _ = np.histogram(M_all["mass"].to_numpy()[lam_ref_mask], ed, weights=M_all["wpu"].to_numpy()[lam_ref_mask])

    # Build mass-fit residual check near threshold (430-465 MeV) for primary double-Gauss + poly vs alt threshold + Lambda
    wd = np.ones(len(D_all))
    wm = M_all["wpu"].to_numpy()
    tails = C1.tails_from(M_all, wm)
    kpd = K21.parent_k21(D_all, wd, tails, False)
    kpm = K21.parent_k21(M_all, wm, tails, True)
    X_ctx = dict(D=D_all, M=M_all, GI=dict(
        all=C1.Groups(np.where(D_all.ref.to_numpy(), D_all.kb.to_numpy() * 10 + D_all.zb.to_numpy(), -1)),
        mc=C1.Groups(np.where(M_all.ref.to_numpy(), M_all.kb.to_numpy() * 10 + M_all.zb.to_numpy(), -1)),
    ))
    YI = CV.iso_yields(X_ctx, "all", "mc", wd, wm, tails, kpd, kpm, False)
    keys, yDa, yMa = YI

    # Refit every (kb, zb) cell in reference region with the alternative threshold + Lambda model
    alt_yD = yDa.copy()
    alt_yM = yMa.copy()
    chi2_alt_d, chi2_alt_m, n_alt = 0.0, 0.0, 0
    # Compute shape from MC reference sample
    m_ref_m = M_all["mass"].to_numpy()[M_all["ref"].to_numpy()]
    w_ref_m = wm[M_all["ref"].to_numpy()]
    r_sh = KS.fit_mass(m_ref_m, wts=w_ref_m)
    shape_ref = (r_sh.get("mu", MKS), r_sh.get("s1", 0.004), r_sh.get("s2", 0.010), r_sh.get("f", 0.6))
    for j, k in enumerate(keys):
        kb, zb = int(k // 10), int(k % 10)
        md = D_all["mass"].to_numpy()[(D_all["ref"].to_numpy()) & (D_all["kb"].to_numpy() == kb) & (D_all["zb"].to_numpy() == zb)]
        mm = M_all["mass"].to_numpy()[(M_all["ref"].to_numpy()) & (M_all["kb"].to_numpy() == kb) & (M_all["zb"].to_numpy() == zb)]
        wmc = wm[(M_all["ref"].to_numpy()) & (M_all["kb"].to_numpy() == kb) & (M_all["zb"].to_numpy() == zb)]
        if len(md) < 30 or len(mm) < 30:
            continue
        # Cell-specific Lambda reflection template (fallback to overall ref template if empty)
        ml_cell = mlam_m[(M_all["ref"].to_numpy()) & (M_all["kb"].to_numpy() == kb) & (M_all["zb"].to_numpy() == zb)]
        lt_cell, _ = np.histogram(mm[np.abs(ml_cell - MLAM) < LAM_W], ed, weights=wmc[np.abs(ml_cell - MLAM) < LAM_W])
        if lt_cell.sum() <= 0:
            lt_cell = lam_tmpl_all
        yd_, yed_, c2d = alt_fit_mass_lambda(md, np.ones(len(md)), shape_ref, lt_cell)
        ym_, yem_, c2m = alt_fit_mass_lambda(mm, wmc, shape_ref, lt_cell)
        alt_yD[j, 0], alt_yD[j, 1] = yd_, yed_
        alt_yM[j, 0], alt_yM[j, 1] = ym_, yem_
        chi2_alt_d += c2d
        chi2_alt_m += c2m
        n_alt += 1

    # 3. 2D yield_model x p_sat ({3, 4, 5, 6, 8}) interaction matrix for beta_1 and downstream m40 BDT/ParT A
    PI_base = C2.PairSet2(M_all, np.where(M_all.ref.to_numpy(), M_all.kb.to_numpy() * 10 + M_all.zb.to_numpy(), -1))
    psats = (3, 4, 5, 6, 8)
    matrix_2d = {}
    R0_main = RI.load_replica("main_000")
    for p in psats:
        PI_p = CV2C.cap_view(PI_base, float(p))
        keep_z = (keys % 10) < 4
        # (i) primary mass fit, all z
        f_fit = CV.iso_fit(YI, PI_p, wm, col=0)
        # (ii) a priori kinematically valid sideband z < 0.9
        f_sb_z = CV.iso_fit(tuple(v[keep_z] for v in YI), PI_p, wm, col=2)
        # (iii) alternative threshold + Lambda mass fit, all z
        f_alt = CV.iso_fit((keys, alt_yD, alt_yM), PI_p, wm, col=0)
        # (iv) legacy sideband, all z
        f_sb_all = CV.iso_fit(YI, PI_p, wm, col=2)
        # Propagate each beta_1 into main fitted R0_main[p] to get downstream sensitivity
        ds_row = {}
        for mname, fo in (("mass_fit_allz", f_fit), ("sb_zlt09", f_sb_z), ("alt_thr_lambda_allz", f_alt), ("legacy_sb_allz", f_sb_all)):
            R_tmp = dict(R0_main, iso=dict(R0_main["iso"], **{f"p{p}": fo}))
            pr = propagate_R(R_tmp, D40, D15, reg40, reg15, var=p)
            ds_row[mname] = dict(
                beta1=float(fo["beta1"]),
                beta1_err=float(fo["beta1_err"]),
                chi2=float(fo["chi2"]),
                ndf=int(fo["ndf"]),
                p=float(stats.chi2.sf(fo["chi2"], fo["ndf"])),
                m40_A_lgbm=pr["40"]["A"]["lgbm_joint_B"],
                m40_A_part=pr["40"]["A"]["part_joint_B"],
            )
        matrix_2d[str(p)] = ds_row
        print(f"  p_sat={p} GeV: fit={ds_row['mass_fit_allz']['beta1']:+.4f} | sb(z<0.9)={ds_row['sb_zlt09']['beta1']:+.4f} (chi2={ds_row['sb_zlt09']['chi2']:.1f}/{ds_row['sb_zlt09']['ndf']}) | "
              f"alt_lam={ds_row['alt_thr_lambda_allz']['beta1']:+.4f} (chi2={ds_row['alt_thr_lambda_allz']['chi2']:.1f}/{ds_row['alt_thr_lambda_allz']['ndf']}) | "
              f"legacy_sb={ds_row['legacy_sb_allz']['beta1']:+.4f} (chi2={ds_row['legacy_sb_allz']['chi2']:.1f}/{ds_row['legacy_sb_allz']['ndf']})", flush=True)

    return dict(
        analytic_m_pipi_min_MeV=m_bound_ana,
        low_sideband_upper_edge_MeV=462.61,
        kinematic_check=kin_check,
        alt_fit_cells_fitted=n_alt,
        alt_fit_avg_chi2_data=float(chi2_alt_d / max(n_alt, 1)),
        alt_fit_avg_chi2_mc=float(chi2_alt_m / max(n_alt, 1)),
        matrix_2d_yield_x_psat=matrix_2d,
    )


# ------------------------------------------------------------------------------------------------ 3D: r < 4.4 cm inner-radius probe
def run_3d_inner_radius_probe():
    print("\n=== 3D: Inner radius (r < 4.4 cm) K_S0 boundary check from local data_G ===", flush=True)
    d0 = ROOT / "data/skims/closure/data_G/013C4457"
    ev = pd.read_parquet(d0 / "events.parquet")
    # Limit to first 15,000 events for fast empirical check (<30s)
    ev = ev.iloc[:15000]
    trk = pd.read_parquet(d0 / "trk.parquet")
    trk = trk[trk["ev"].isin(ev["ev"]) & (trk["hp"] == 1) & (trk["pt"] > 1.0) & (np.abs(trk["eta"]) < 2.4)]
    ev_map = ev.set_index("ev")
    dxy_sig = KS.DxySigma()
    masses, rs, docas, cos2ds, sig1s, sig2s = [], [], [], [], [], []
    for ev_id, grp in trk.groupby("ev", sort=False):
        if len(grp) < 2 or len(grp) > 80:
            continue
        er = ev_map.loc[ev_id]
        T = {c: grp[c].to_numpy() for c in ("pt", "eta", "phi", "q", "vx", "vy", "vz", "dxy", "hp", "src", "idx", "npix")}
        T["sig"] = np.abs(T["dxy"]) / np.maximum(dxy_sig(T["pt"], T["eta"], T["npix"]), 1e-6)
        out = KS.pairs_event(T, float(er["bs_x"]), float(er["bs_y"]), pmin=1.0, require_hp=True, rmin=0.5, max_doca=0.137, min_cos=0.99989)
        if out is None:
            continue
        masses.append(out["mass"])
        rs.append(out["r"])
        docas.append(out["doca"])
        cos2ds.append(out["cos2d"])
        sig1s.append(out["sig1"])
        sig2s.append(out["sig2"])
    m_all = np.concatenate(masses)
    r_all = np.concatenate(rs)
    s1_all = np.concatenate(sig1s)
    s2_all = np.concatenate(sig2s)
    # Apply the same leg impact-parameter significance cut used in gap 1 (sig > 2.5)
    sel = (s1_all > 2.5) & (s2_all > 2.5)
    bins = [(0.5, 1.5), (1.5, 3.0), (3.0, 4.4), (4.4, 7.3)]
    rows = {}
    for lo, hi in bins:
        mk = sel & (r_all >= lo) & (r_all < hi)
        mm = m_all[mk]
        lbl = f"{lo:.1f}-{hi:.1f}"
        if len(mm) < 30:
            rows[lbl] = dict(n_cand=int(len(mm)), fit_ok=False)
            continue
        # Simple sideband + mass fit
        dm = np.abs(mm - MKS)
        win = int(np.sum(dm < 0.025))
        sb = int(np.sum((dm > 0.035) & (dm < 0.060)))
        bkg_est = 0.5 * sb
        sig_est = win - bkg_est
        s_over_b = float(sig_est / max(bkg_est, 1.0))
        rf = KS.fit_mass(mm)
        s1, s2, f = float(rf.get("s1", np.nan)), float(rf.get("s2", np.nan)), float(rf.get("f", 0.5))
        sig_eff = float(np.sqrt(f * s1**2 + (1 - f) * s2**2) * 1000.0) if np.isfinite(s1) and np.isfinite(s2) else np.nan
        rows[lbl] = dict(
            n_cand=int(len(mm)),
            n_window=win,
            n_sideband_est_bkg=float(bkg_est),
            sig_est=float(sig_est),
            s_over_b=s_over_b,
            sigma_eff_MeV=sig_eff,
            fit_mu_MeV=float(rf.get("mu", np.nan) * 1000.0),
        )
        print(f"  r in [{lo:.1f}, {hi:.1f}) cm: n={len(mm):5d}, sig~{sig_est:6.1f}, S/B={s_over_b:5.2f}, sigma_eff={sig_eff:.2f} MeV", flush=True)
    return dict(file="data_G/013C4457", n_events=int(len(ev)), cuts="gap-1 DOCA<0.137, cos2d>0.99989, sig1,2>2.5, hp, pT>1", bins=rows)


def main():
    t0 = time.time()
    M_mod = DSB.load_models(DSB.JOINT)
    D40 = ds2c.Down2C(40, sets=DSB.JOINT, M=M_mod, base=0.85)
    D15 = ds2c.Down2C(15, sets=DSB.JOINT, M=M_mod, base=0.85)
    reg40 = RI.get_regions(D40)
    reg15 = RI.get_regions(D15)
    R0_main = RI.load_replica("main_000")
    D_all, M_all, _, _ = CV2C.samples("main")

    # Run fast sections first (3B, 3C, 3D), then 3A — cache each to disk immediately!
    def _cached(name, fn):
        cp = OUT / f"{name}.json"
        if cp.exists():
            print(f"[CACHE HIT] Loading {cp.name}", flush=True)
            return json.loads(cp.read_text(encoding="utf-8"))
        val = fn()
        RI.save_json(cp, val)
        print(f"[CACHED] Saved {cp.name}", flush=True)
        return val

    r3b = _cached("pkg3b", lambda: run_3b_null_confounders(D40, D15, reg40, reg15))
    r3c = _cached("pkg3c", lambda: run_3c_sideband_and_alt_mass(D_all, M_all, D40, D15, reg40, reg15))
    r3d = _cached("pkg3d", run_3d_inner_radius_probe)
    r3a = _cached("pkg3a", lambda: run_3a_z_and_nonz(D_all, M_all, D40, D15, reg40, reg15, R0_main))

    out = dict(
        created=time.strftime("%Y-%m-%d %H:%M:%S"),
        sec_3a_z_nonz_nlo=r3a,
        sec_3b_null_confounders=r3b,
        sec_3c_sideband_alt_mass_2d=r3c,
        sec_3d_inner_radius_probe=r3d,
        seconds=float(time.time() - t0),
    )
    RI.save_json(OUT / "pkg3_calibration_checks.json", out)
    print(f"\nSaved {OUT / 'pkg3_calibration_checks.json'} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
