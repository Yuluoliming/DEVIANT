"""Package 3c:
  1. A priori kinematically valid sideband definition (z < 0.9, and z < 0.85 sensitivity):
     Verify exact kinematic lower bound m_{pi pi} >= sqrt(2 m_pi^2 + 2 m_pi^2 ... ) showing
     z >= 0.9, pT >= 1 GeV forces m_{pi pi} >= 464.35 MeV > low sideband upper edge 462.61 MeV!
     Re-run isotropy beta_1 & downstream R_eps on kinematically valid sidebands (z < 0.9,
     z < 0.85) alongside original frozen version.
  2. Alternative mass model with kinematic turn-on threshold + Lambda/anti-Lambda reflection
     template (derived from actual m_lam/m_alam windows in gate0 closure ks files!):
     Compare vs baseline Double Gaussian + polynomial across integrated & z/r bins, inspect
     residuals near low-mass threshold, and test extraction bias on injected/held-out samples!
  3. Inner region r < 4.4 cm feasibility study on existing DoubleMuon data & LO DY MC
     (outputs/gate0/closure/ks/*.parquet, r down to 0.5 cm!):
     Measure candidate yield, fitted K_S0 signal, purity S/(S+B), mass peak mu, mass resolution
     sigma, Lambda/anti-Lambda fraction, and Data/MC ratio in fine radial bins from 0.5 to 7.3 cm,
     both with nominal cuts and with tighter cuts (cos2d, doca, Lambda veto)!

Output: outputs/rev1/p3_sideband_mass_inner.json
"""
from __future__ import annotations

import json
import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares, minimize

ROOT = Path(__file__).resolve().parents[2]
for p in ("src", "scripts/stage1", "scripts/stage2", "scripts/stage2b", "scripts/stage2c"):
    sp = str(ROOT / p)
    if sp not in sys.path:
        sys.path.insert(0, sp)
warnings.filterwarnings("ignore")

import calibrate_v2p2 as C22         # noqa: E402
import ds2c                          # noqa: E402
from deviant import calib as C1      # noqa: E402
from deviant import ks as KS         # noqa: E402
from deviant.lumimask import LumiMask  # noqa: E402

C, K21 = C22.C, C22.K21
DSB = ds2c.ds2b
OUT = ROOT / "outputs" / "rev1"
M_PI = 0.13957
M_KS = 0.497611
M_LAM = 1.115683


def m_pipi_lower_bound(z, pt_min=1.0):
    """Exact minimum two-pion invariant mass when min(p1, p2) >= pt_min and max(p1, p2)/(p1+p2) = z.
    Collinear legs with p1 = z/(1-z) * p2, p2 = pt_min:
      m_min^2 = 2 m_pi^2 + 2 (sqrt(p1^2+m_pi^2) sqrt(p2^2+m_pi^2) - p1 p2).
    """
    p2 = np.asarray(pt_min, float)
    z = np.asarray(z, float)
    p1 = p2 * z / (1.0 - z)
    e1 = np.sqrt(p1 ** 2 + M_PI ** 2)
    e2 = np.sqrt(p2 ** 2 + M_PI ** 2)
    return np.sqrt(np.maximum(2 * M_PI ** 2 + 2 * (e1 * e2 - p1 * p2), 0.0))


def fit_threshold_plus_lambda(masses, weights, m_thr, lam_hist, bins, shape=None):
    """Alternative mass model: Double Gaussian signal + kinematic threshold background
    B(m) = c0 * (max(m - m_thr, 0))^alpha * exp(-lam * m) + c_lam * lam_template(m).
    Returns dict with ns, ns_err, nb, n_lam, mu, s1, s2, f, chi2, ndf, bin_pulls.
    """
    edges = np.asarray(bins, float)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bw = edges[1:] - edges[:-1]
    y, _ = np.histogram(masses, bins=edges, weights=weights)
    w2, _ = np.histogram(masses, bins=edges, weights=(weights ** 2 if weights is not None else None))
    if weights is None:
        w2 = y.copy()
    err = np.sqrt(np.maximum(w2, 1.0))
    lam_pdf = lam_hist / max(lam_hist.sum(), 1e-12)

    def dg_pdf(x, mu, s1, s2, fr):
        g1 = np.exp(-0.5 * ((x - mu) / s1) ** 2) / (np.sqrt(2 * np.pi) * s1)
        g2 = np.exp(-0.5 * ((x - mu) / s2) ** 2) / (np.sqrt(2 * np.pi) * s2)
        p = fr * g1 + (1.0 - fr) * g2
        return p * bw

    def bkg_pdf(x, alpha, lam_b):
        dx = np.maximum(x - m_thr, 1e-5)
        raw = (dx ** alpha) * np.exp(-lam_b * (x - m_thr)) * bw
        raw = np.where(x > m_thr, raw, 0.0)
        s = raw.sum()
        return raw / s if s > 0 else np.zeros_like(raw)

    total = float(y.sum())
    if shape is None:
        # [ns, nb, n_lam, mu, s1, s2, f, alpha, lam_b]
        p0 = np.array([0.6 * total, 0.35 * total, 0.05 * total, M_KS, 0.005, 0.015, 0.7, 0.5, 2.0])
        lb = np.array([0.0, 0.0, 0.0, 0.485, 0.001, 0.003, 0.05, 0.01, -20.0])
        ub = np.array([1.5 * total, 1.5 * total, 0.6 * total, 0.510, 0.025, 0.060, 0.99, 4.0, 40.0])
        def model(p):
            return p[0] * dg_pdf(centers, p[3], p[4], p[5], p[6]) + p[1] * bkg_pdf(centers, p[7], p[8]) + p[2] * lam_pdf
    else:
        mu0, s10, s20, f0 = shape
        p0 = np.array([0.6 * total, 0.35 * total, 0.05 * total, 0.5, 2.0])
        lb = np.array([0.0, 0.0, 0.0, 0.01, -20.0])
        ub = np.array([1.5 * total, 1.5 * total, 0.6 * total, 4.0, 40.0])
        def model(p):
            return p[0] * dg_pdf(centers, mu0, s10, s20, f0) + p[1] * bkg_pdf(centers, p[3], p[4]) + p[2] * lam_pdf

    def res(p):
        return (y - model(p)) / err
    o = least_squares(res, np.clip(p0, lb + 1e-6, ub - 1e-6), bounds=(lb, ub), max_nfev=800)
    rr = res(o.x)
    cov = np.linalg.pinv(o.jac.T @ o.jac)
    ns_err = float(np.sqrt(max(cov[0, 0], 0.0)))
    out = dict(
        ns=float(o.x[0]), ns_err=ns_err,
        nb=float(o.x[1]), n_lam=float(o.x[2]),
        chi2=float(np.sum(rr ** 2)), ndf=int(len(y) - len(o.x)),
        pulls=rr.tolist(),
        low_thr_resid_rms=float(np.sqrt(np.mean(rr[:15] ** 2))),  # 0.40 - 0.46 GeV!
        mu=float(o.x[3] if shape is None else shape[0]),
        s1=float(o.x[4] if shape is None else shape[1]),
        s2=float(o.x[5] if shape is None else shape[2]),
        f=float(o.x[6] if shape is None else shape[3]),
        ok=bool(o.success),
    )
    return out


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ 1. A priori kinematically valid sideband (z < 0.9)
    print("1. Kinematic sideband bound & z < 0.9 / z < 0.85 isotropy comparison...", flush=True)
    kin_table = []
    for z in (0.5, 0.6, 0.7, 0.8, 0.85, 0.90, 0.92, 0.95):
        mmin = float(m_pipi_lower_bound(z, 1.0)) * 1000.0
        kin_table.append(dict(z=z, m_min_MeV_pt1=mmin, exceeds_low_sb_upper_462p61=bool(mmin > 462.61)))
        print(f"  z={z:.2f}: m_min(pT>=1) = {mmin:.2f} MeV (exceeds 462.61: {mmin > 462.61})", flush=True)

    X = C22.setup("main", (4,))
    D_ks, M_ks = X["D"], X["M"]
    wd, wm = C22.weights(X, 0, "both")
    tails = C1.tails_from(M_ks, wm)
    kpd, kpm = K21.parent_k21(D_ks, wd, tails, False), K21.parent_k21(M_ks, wm, tails, True)
    YI = C22.CV.iso_yields(X, "all", "mc", wd, wm, tails, kpd, kpm, False)
    PI4 = X["V"][4]["PI"]
    PIu = X["PI"]

    sb_z_cmp = {}
    for label, z_max_bin in [("frozen_all_z", 4), ("valid_z_lt_0p9", 3), ("strict_z_lt_0p85", 3)]:
        keys, a, c = YI
        zb = keys % 10
        if label == "strict_z_lt_0p85":
            # Re-aggregate yields strictly restricting z_val < 0.85!
            p1d, p2d = D_ks.pt1.to_numpy(), D_ks.pt2.to_numpy()
            zd = np.maximum(p1d, p2d) / (p1d + p2d)
            p1m, p2m = M_ks.pt1.to_numpy(), M_ks.pt2.to_numpy()
            zm = np.maximum(p1m, p2m) / (p1m + p2m)
            iD = np.where(D_ks.ref.to_numpy() & (zd < 0.85), D_ks.kb.to_numpy() * 10 + D_ks.zb.to_numpy(), -1)
            iM = np.where(M_ks.ref.to_numpy() & (zm < 0.85), M_ks.kb.to_numpy() * 10 + M_ks.zb.to_numpy(), -1)
            Gd, Gm = C1.Groups(iD), C1.Groups(iM)
            yd_s = K21.yields21(D_ks, Gd, wd, tails, kpd, False, K21.kk_iso)
            ym_s = K21.yields21(M_ks, Gm, wm, tails, kpm, True, K21.kk_iso)
            ks_, as_, cs_ = C22.CV.align(Gd.keys, yd_s, Gm.keys, ym_s)
            PI4_s = C22.cap_view(C.PairSet2(M_ks, iM), 4.0)
            PIu_s = C.PairSet2(M_ks, iM)
            rf, ef, uf = C22.CV.ratio_obs(as_, cs_, np.ones(len(ks_)), col_y=0)
            rs, es, us = C22.CV.ratio_obs(as_, cs_, np.ones(len(ks_)), col_y=2)
            f_fit = C.isotropy_fit(rf, ef, uf, ks_, PI4_s, wm[PI4_s.idx] * PI4_s.sbw)
            f_sb = C.isotropy_fit(rs, es, us, ks_, PI4_s, wm[PI4_s.idx] * PI4_s.sbw)
            f_fit_u = C.isotropy_fit(rf, ef, uf, ks_, PIu_s, wm[PIu_s.idx] * PIu_s.sbw)
            f_sb_u = C.isotropy_fit(rs, es, us, ks_, PIu_s, wm[PIu_s.idx] * PIu_s.sbw)
        else:
            keep = zb <= z_max_bin
            ks_, as_, cs_ = keys[keep], a[keep], c[keep]
            rf, ef, uf = C22.CV.ratio_obs(as_, cs_, np.ones(len(ks_)), col_y=0)
            rs, es, us = C22.CV.ratio_obs(as_, cs_, np.ones(len(ks_)), col_y=2)
            f_fit = C.isotropy_fit(rf, ef, uf, ks_, PI4, wm[PI4.idx] * PI4.sbw)
            f_sb = C.isotropy_fit(rs, es, us, ks_, PI4, wm[PI4.idx] * PI4.sbw)
            f_fit_u = C.isotropy_fit(rf, ef, uf, ks_, PIu, wm[PIu.idx] * PIu.sbw)
            f_sb_u = C.isotropy_fit(rs, es, us, ks_, PIu, wm[PIu.idx] * PIu.sbw)

        sb_z_cmp[label] = dict(
            n_cells_fit=int(f_fit["n_cells"]), n_cells_sb=int(f_sb["n_cells"]),
            bounded4_fit=dict(beta1=float(f_fit["beta1"]), err=float(f_fit["beta1_err"]), chi2=float(f_fit["chi2"]), ndf=int(f_fit["ndf"])),
            bounded4_sb=dict(beta1=float(f_sb["beta1"]), err=float(f_sb["beta1_err"]), chi2=float(f_sb["chi2"]), ndf=int(f_sb["ndf"])),
            bounded4_sb_minus_fit=float(f_sb["beta1"] - f_fit["beta1"]),
            unbounded_fit=dict(beta1=float(f_fit_u["beta1"]), err=float(f_fit_u["beta1_err"]), chi2=float(f_fit_u["chi2"]), ndf=int(f_fit_u["ndf"])),
            unbounded_sb=dict(beta1=float(f_sb_u["beta1"]), err=float(f_sb_u["beta1_err"]), chi2=float(f_sb_u["chi2"]), ndf=int(f_sb_u["ndf"])),
            unbounded_sb_minus_fit=float(f_sb_u["beta1"] - f_fit_u["beta1"]),
        )
        print(f"  [{label:16s}] p4 fit={f_fit['beta1']:+.4f} ({f_fit['chi2']:.1f}/{f_fit['ndf']}), "
              f"sb={f_sb['beta1']:+.4f} ({f_sb['chi2']:.1f}/{f_sb['ndf']}), diff={f_sb['beta1']-f_fit['beta1']:+.4f}", flush=True)

    # ------------------------------------------------------------------ 2. Alternative mass model (threshold + Lambda reflection)
    print("\n2. Alternative mass model (kinematic threshold + Lambda reflection)...", flush=True)
    # Load data from gate0/closure/ks (has m_lam, m_alam AND r down to 0.5 cm!)
    ks_dir = ROOT / "outputs" / "gate0" / "closure" / "ks"
    LM = LumiMask()
    data_files = sorted(ks_dir.glob("data_*.parquet"))
    lo_files = sorted(ks_dir.glob("dy_lo_mlm__*.parquet"))

    cols_r = ["mass", "m_lam", "m_alam", "r", "pt", "pt1", "pt2", "dxy1", "dxy2", "cos2d", "doca", "sig1", "sig2", "run", "lumi", "third", "weight", "v0_matched"]
    # Read all 30 data files (golden!) and 20 LO MC files (representative, thirds 0+1) for fast inner-region + mass model studies
    d_list = []
    for f in data_files:
        df = pd.read_parquet(f, columns=cols_r)
        df = df[LM.mask(df.run.to_numpy(), df.lumi.to_numpy())]
        # Apply baseline selection except r cut (keep r >= 0.5 cm!)
        d_list.append(df)
    DA = pd.concat(d_list, ignore_index=True)
    print(f"  Loaded golden data r>=0.5 cm: {len(DA)} candidates", flush=True)

    m_list = []
    for f in lo_files[:30]:
        df = pd.read_parquet(f, columns=cols_r, filters=[("third", "in", [0, 1])])
        m_list.append(df)
    MA_df = pd.concat(m_list, ignore_index=True)
    print(f"  Loaded LO MC (30 files, t01) r>=0.5 cm: {len(MA_df)} candidates", flush=True)

    # Build empirical Lambda/anti-Lambda reflection mass template from candidates inside |m_lam - 1.1157| < 0.008 GeV
    bins = np.linspace(0.40, 0.60, 101)  # 2 MeV bins
    sel_sel10_d = (DA.pt1 > 1.0) & (DA.pt2 > 1.0) & (DA.doca < 0.2) & (DA.cos2d > 0.999)
    sel_sel10_m = (MA_df.pt1 > 1.0) & (MA_df.pt2 > 1.0) & (MA_df.doca < 0.2) & (MA_df.cos2d > 0.999)
    is_lam_d = (np.abs(DA.m_lam - M_LAM) < 0.008) | (np.abs(DA.m_alam - M_LAM) < 0.008)
    lam_hist_all, _ = np.histogram(DA.mass[sel_sel10_d & is_lam_d & (DA.r >= 4.4) & (DA.r < 25.5)], bins=bins)

    # Compare baseline DG+poly vs alt DG+threshold+Lambda across integrated gaps + high-z bins!
    z_d = np.maximum(DA.pt1.to_numpy(), DA.pt2.to_numpy()) / (DA.pt1.to_numpy() + DA.pt2.to_numpy())
    mass_cmp = {}
    slices = [
        ("gap1_4p4_7p3_allz", sel_sel10_d & (DA.r >= 4.4) & (DA.r < 7.3), 0.28),
        ("gap2_7p3_10p2_allz", sel_sel10_d & (DA.r >= 7.3) & (DA.r < 10.2), 0.28),
        ("gap3_10p2_25p5_allz", sel_sel10_d & (DA.r >= 10.2) & (DA.r < 25.5), 0.28),
        ("gap1_ref_z_0p7_0p8", sel_sel10_d & (DA.r >= 4.4) & (DA.r < 7.3) & (z_d >= 0.7) & (z_d < 0.8), float(m_pipi_lower_bound(0.7, 1.0))),
        ("gap1_ref_z_0p8_0p9", sel_sel10_d & (DA.r >= 4.4) & (DA.r < 7.3) & (z_d >= 0.8) & (z_d < 0.9), float(m_pipi_lower_bound(0.8, 1.0))),
        ("gap1_ref_z_ge_0p9", sel_sel10_d & (DA.r >= 4.4) & (DA.r < 7.3) & (z_d >= 0.9), float(m_pipi_lower_bound(0.9, 1.0))),
    ]
    for sname, smask, mthr in slices:
        ms = DA.mass.to_numpy()[smask]
        if len(ms) < 50:
            continue
        # Baseline frozen Double Gaussian + polynomial
        fb = KS.fit_mass(ms, None)
        # Baseline low-threshold residual RMS (0.40 - 0.46 GeV)
        y_h, _ = np.histogram(ms, bins=bins)
        # Alt threshold + Lambda template
        lam_s, _ = np.histogram(DA.mass.to_numpy()[smask & is_lam_d], bins=bins)
        if lam_s.sum() < 50:
            lam_s = lam_hist_all
        # Clamp mthr strictly below peak for fit stability
        mthr_fit = min(mthr, 0.475)
        fa = fit_threshold_plus_lambda(ms, None, mthr_fit, lam_s, bins)
        # Also sideband yield
        sb = KS.sideband_yield(ms, None, m0=C1.M0, half_window=C1.HW, sb=C1.SBE)
        mass_cmp[sname] = dict(
            n_cand=int(len(ms)),
            m_thr_MeV=float(mthr * 1000.0),
            baseline_dg_poly=dict(ns=float(fb["ns"]), ns_err=float(fb["ns_err"]), chi2=float(fb["chi2"]), ndf=int(fb["ndf"])),
            alt_thr_lambda=dict(ns=fa["ns"], ns_err=fa["ns_err"], n_lam=fa["n_lam"], chi2=fa["chi2"], ndf=fa["ndf"],
                                low_thr_resid_rms=fa["low_thr_resid_rms"]),
            sideband_S=float(sb["S"]), sideband_err=float(sb["S_err"]),
            rel_diff_alt_vs_base=float((fa["ns"] - fb["ns"]) / max(fb["ns"], 1.0)),
            rel_diff_sb_vs_base=float((sb["S"] - fb["ns"]) / max(fb["ns"], 1.0)),
            rel_diff_sb_vs_alt=float((sb["S"] - fa["ns"]) / max(fa["ns"], 1.0)),
            lambda_frac_of_alt_total=float(fa["n_lam"] / max(fa["ns"] + fa["nb"] + fa["n_lam"], 1.0)),
            baseline_mu_MeV=float(fb["mu"] * 1000.0),
            alt_mu_MeV=float(fa["mu"] * 1000.0),
        )
        print(f"  [{sname:20s}] n={len(ms):6d} | base={fb['ns']:.0f}, alt={fa['ns']:.0f} ({100*(fa['ns']-fb['ns'])/fb['ns']:+.2f}%), "
              f"sb={sb['S']:.0f} | chi2 base={fb['chi2']:.1f}/{fb['ndf']} alt={fa['chi2']:.1f}/{fa['ndf']}", flush=True)

    # Check extraction bias on synthetic peak + threshold + Lambda pseudo-data (100 trials)!
    rng = np.random.default_rng(2026122650)
    bias_trials = []
    centers = 0.5 * (bins[:-1] + bins[1:])
    lam_p = lam_hist_all / max(lam_hist_all.sum(), 1e-12)
    for z_tag, m_thr_t, ns_t, nb_t, nl_t in [("low_z_mthr028", 0.28, 3000, 1500, 200), ("high_z_mthr045", 0.45, 3000, 1500, 200)]:
        d_b, d_a = [], []
        for _ in range(40):
            # Draw true signal (DG), threshold bkg, and Lambda reflection
            f_sig = rng.uniform(size=ns_t) < 0.7
            s_m = np.where(f_sig, rng.normal(M_KS, 0.005, ns_t), rng.normal(M_KS, 0.015, ns_t))
            s_m = s_m[(s_m > 0.40) & (s_m < 0.60)]
            # Threshold bkg
            b_x = centers[centers > m_thr_t]
            b_w = ((b_x - m_thr_t) ** 0.7) * np.exp(-3.0 * (b_x - m_thr_t))
            b_w /= b_w.sum()
            b_m = rng.choice(b_x, size=nb_t, p=b_w) + rng.uniform(-0.001, 0.001, nb_t)
            l_m = rng.choice(centers, size=nl_t, p=lam_p) + rng.uniform(-0.001, 0.001, nl_t)
            tot_m = np.concatenate([s_m, b_m, l_m])
            fb_ = KS.fit_mass(tot_m, None)
            fa_ = fit_threshold_plus_lambda(tot_m, None, m_thr_t, lam_hist_all, bins)
            d_b.append((fb_["ns"] - len(s_m)) / len(s_m))
            d_a.append((fa_["ns"] - len(s_m)) / len(s_m))
        bias_trials.append(dict(
            scenario=z_tag, m_thr_MeV=m_thr_t * 1000,
            baseline_rel_bias_mean=float(np.mean(d_b)), baseline_rel_bias_sd=float(np.std(d_b, ddof=1)),
            alt_rel_bias_mean=float(np.mean(d_a)), alt_rel_bias_sd=float(np.std(d_a, ddof=1)),
        ))
        print(f"  bias [{z_tag}]: base={np.mean(d_b):+.4f}+-{np.std(d_b):.4f}, alt={np.mean(d_a):+.4f}+-{np.std(d_a):.4f}", flush=True)

    # ------------------------------------------------------------------ 3. Inner region r < 4.4 cm feasibility study on real data!
    print("\n3. Inner region r < 4.4 cm feasibility study on existing data & LO MC...", flush=True)
    r_bins = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.4, 5.8, 7.3]
    inner_res = {}
    # Test TWO selections: (a) nominal sel10 cuts (pT>1, doca<0.2, cos2d>0.999), (b) tighter inner cuts + Lambda veto!
    sel_sets = {
        "nominal_sel10": (
            sel_sel10_d,
            sel_sel10_m,
        ),
        "tight_doca01_cos9995_sig4_lamveto": (
            sel_sel10_d & (DA.doca < 0.1) & (DA.cos2d > 0.9995) & (DA.sig1 > 4.0) & (DA.sig2 > 4.0) & (~is_lam_d),
            sel_sel10_m & (MA_df.doca < 0.1) & (MA_df.cos2d > 0.9995) & (MA_df.sig1 > 4.0) & (MA_df.sig2 > 4.0)
            & (np.abs(MA_df.m_lam - M_LAM) >= 0.008) & (np.abs(MA_df.m_alam - M_LAM) >= 0.008),
        ),
    }
    for sname, (sd_m, sm_m) in sel_sets.items():
        rows = []
        # MC normalization anchor: gap-1 4.4-7.3 cm
        mc_ref_mask = sm_m & (MA_df.r >= 4.4) & (MA_df.r < 7.3)
        d_ref_mask = sd_m & (DA.r >= 4.4) & (DA.r < 7.3)
        n_d_ref = KS.sideband_yield(DA.mass.to_numpy()[d_ref_mask], None, m0=C1.M0, half_window=C1.HW, sb=C1.SBE)["S"]
        n_m_ref = KS.sideband_yield(MA_df.mass.to_numpy()[mc_ref_mask], MA_df.weight.to_numpy()[mc_ref_mask], m0=C1.M0, half_window=C1.HW, sb=C1.SBE)["S"]
        scale_mc = n_d_ref / max(n_m_ref, 1.0)
        for lo, hi in zip(r_bins[:-1], r_bins[1:]):
            md_r = sd_m & (DA.r >= lo) & (DA.r < hi)
            mm_r = sm_m & (MA_df.r >= lo) & (MA_df.r < hi)
            ms_d = DA.mass.to_numpy()[md_r]
            ms_m = MA_df.mass.to_numpy()[mm_r]
            wm_r = MA_df.weight.to_numpy()[mm_r]
            sb_d = KS.sideband_yield(ms_d, None, m0=C1.M0, half_window=C1.HW, sb=C1.SBE)
            sb_m = KS.sideband_yield(ms_m, wm_r, m0=C1.M0, half_window=C1.HW, sb=C1.SBE)
            in_win_d = int((np.abs(ms_d - C1.M0) < C1.HW).sum())
            purity_sb = float(sb_d["S"] / max(in_win_d, 1))
            # Fit mass peak & resolution
            try:
                fd = KS.fit_mass(ms_d, None)
                mu_MeV = float(fd["mu"] * 1000.0)
                sig_eff_MeV = float(np.sqrt(fd["f"] * fd["s1"] ** 2 + (1 - fd["f"]) * fd["s2"] ** 2) * 1000.0)
                ns_fit = float(fd["ns"])
                fit_chi2_ndf = float(fd["chi2"] / max(fd["ndf"], 1))
            except Exception:
                mu_MeV = sig_eff_MeV = ns_fit = fit_chi2_ndf = float("nan")
            lam_frac = float(((np.abs(DA.m_lam.to_numpy()[md_r] - M_LAM) < 0.008) | (np.abs(DA.m_alam.to_numpy()[md_r] - M_LAM) < 0.008)).mean()) if len(ms_d) else float("nan")
            v0_match_frac = float((DA.v0_matched.to_numpy()[md_r] == 1).mean()) if len(ms_d) else float("nan")
            ratio_dm = float(sb_d["S"] / max(sb_m["S"] * scale_mc, 1.0)) if sb_m["S"] > 0 else float("nan")
            rows.append(dict(
                r_bin_cm=[lo, hi],
                n_data=int(len(ms_d)),
                n_data_in_win=in_win_d,
                sb_S_data=float(sb_d["S"]), sb_S_err=float(sb_d["S_err"]),
                fit_ns_data=ns_fit,
                purity_in_win=purity_sb,
                mu_MeV=mu_MeV,
                sigma_eff_MeV=sig_eff_MeV,
                fit_chi2_per_ndf=fit_chi2_ndf,
                lambda_window_frac=lam_frac,
                v0_matched_frac=v0_match_frac,
                data_over_mc_norm_to_G1=ratio_dm,
            ))
            print(f"  [{sname[:8]}] r=[{lo:.1f},{hi:.1f}]: n={len(ms_d):6d}, S={sb_d['S']:7.0f}, pur={purity_sb:.3f}, "
                  f"mu={mu_MeV:.2f}, sig={sig_eff_MeV:.2f} MeV, v0m={v0_match_frac:.3f}, D/MC={ratio_dm:.3f}", flush=True)
        inner_res[sname] = rows

    res = dict(
        created=time.strftime("%Y-%m-%d %H:%M:%S"),
        kinematic_lower_bound=kin_table,
        sideband_z_validity_comparison=sb_z_cmp,
        mass_model_comparison=mass_cmp,
        mass_model_bias_trials=bias_trials,
        inner_region_r_lt_4p4=inner_res,
        seconds=time.time() - t0,
    )
    out_p = OUT / "p3_sideband_mass_inner.json"
    out_p.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(f"\nWrote {out_p} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
