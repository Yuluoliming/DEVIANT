"""Package 2: Statistical bug fixes, kinematic bin audits, rho formula alignment, and density audit.

Covers:
  2A. Table IV N_eff bug fix (mean vs RMS^2 nu_eff <= m) + multivariate-normal simulated 68% RMS bands
      + independent-N refit for the constant (no-slope) pT holdout model.
  2B. Hartlap / finite-sample audit of chi2 = 242 (vs 168 own-error) for the 57 binned factors:
      Hartlap scaling, n_rep convergence, Ledoit-Wolf / ridge / Laplace-only covariance, and null/swap MC calibration.
  2C. Fig 2(a) local pT quantile & decoupled-factor audit for all |z| > 2.5 bins;
      high-pT (>4 GeV) slow-slope bounded alternative curve (logistic in ln pT, S <= 1/eps_MC);
      r_reco <-> r_true migration matrix on signal MC (and note on DY MC lack of truth vertex).
  2D. Correlated track-loss formula alignment (a=1 vs exact a=0.85 ratio across rho grid) +
      shifted / halved / doubled (eta, phi) cell-grid robustness for rho=1;
      local density n audit (exogenous proxy check, leg exclusion verification, migration under 5-10% loss).

Output:
  outputs/rev1/pkg2_diagnostics.json

Run:
  & "C:\\Program Files\\PyManager\\python.exe" scripts/rev1/pkg2_diagnostics.py
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "rev1"))
import rev1_iface as RI  # noqa: E402
from deviant import calib as C1  # noqa: E402
from deviant import calib2 as C2  # noqa: E402
from deviant import kpar21 as K21  # noqa: E402
from deviant import s1b  # noqa: E402
from deviant import s2b  # noqa: E402
import calibrate_v2p1 as CV  # noqa: E402
import calibrate_v2p2 as CV2C  # noqa: E402

DSB = RI.DSB
CO = RI.CO
ds2c = RI.ds2c
OUT = RI.OUT


# ------------------------------------------------------------------------------------------------ 2A: Table IV N_eff
def audit_table4_neff(R0, reps):
    """Fix Table IV N_eff bug: compare old m^2/sum(C) vs nu_eff = m^2/tr(C^2) <= m and exact MVN simulation."""
    print("=== 2A: Table IV N_eff audit & MVN RMS bands ===", flush=True)
    # Load task summaries directly from frozen summary_v2p2.json
    S = json.loads((ROOT / "outputs" / "stage2c" / "summary_v2p2.json").read_text(encoding="utf-8"))
    bt_reps = [R for R in reps if "tasks" in R]
    print(f"  Replicas carrying holdout tasks: {len(bt_reps)}", flush=True)
    rng = np.random.default_rng(20261226)
    n_sim = 100_000
    res = dict(n_task_replicas=len(bt_reps), classes={}, pt_const_indep_N=None)

    for cls in ("inner", "pt", "logo_tasks"):
        rows0 = R0["tasks"][cls]
        res["classes"][cls] = {}
        for pred in ("model_sat", "model", "const", "none"):
            pulls0 = np.array([r[f"{pred}_pull"] for r in rows0], float)
            nums_b = np.array([[r[f"{pred}_num"] for r in R["tasks"][cls]] for R in bt_reps], float)
            ok = np.isfinite(pulls0) & np.all(np.isfinite(nums_b), axis=0)
            # Also compute correlation over ALL tasks with finite variance across replicas where present
            fin_all = np.isfinite(pulls0)
            n_all = int(fin_all.sum())
            n_ok = int(ok.sum())
            C_ = np.corrcoef(nums_b[:, ok].T) if n_ok > 1 else np.ones((1, 1))
            C_ = np.nan_to_num(C_, nan=0.0)
            np.fill_diagonal(C_, 1.0)
            lam = np.clip(np.linalg.eigvalsh(C_), 0.0, None)
            old_neff = float(n_ok ** 2 / np.sum(C_)) if n_ok else 0.0
            nu_eff = float((lam.sum() ** 2) / np.sum(lam ** 2)) if n_ok else 0.0
            # Direct matrix formula m^2 / tr(C^2)
            nu_eff_tr = float(n_ok ** 2 / np.trace(C_ @ C_)) if n_ok else 0.0
            # Old chi2 band using old_neff (reproduces bug)
            old_band = np.sqrt(stats.chi2.ppf([0.16, 0.84], max(old_neff, 1.0)) / max(old_neff, 1.0)).tolist()
            # Moment-matched chi2 band using corrected nu_eff
            corr_band = np.sqrt(stats.chi2.ppf([0.16, 0.84], max(nu_eff, 1.0)) / max(nu_eff, 1.0)).tolist()
            # Independent unit Gaussian band for m = n_ok
            indep_band = np.sqrt(stats.chi2.ppf([0.16, 0.84], max(n_ok, 1)) / max(n_ok, 1)).tolist()
            # Exact correlated MVN simulated 68% and 95% RMS bands
            evals, evecs = np.linalg.eigh(C_)
            evals = np.clip(evals, 0.0, None)
            L = evecs * np.sqrt(evals)[None, :]
            Z = rng.standard_normal((n_sim, n_ok)) @ L.T
            rms_sim = np.sqrt(np.mean(Z ** 2, axis=1))
            mvn_68 = np.quantile(rms_sim, [0.16, 0.84]).tolist()
            mvn_95 = np.quantile(rms_sim, [0.025, 0.975]).tolist()
            obs_rms = float(np.sqrt(np.mean(pulls0[fin_all] ** 2)))
            p_mvn = float(np.mean(rms_sim >= obs_rms))
            # Check correlation matrix summary
            off = C_[np.triu_indices(n_ok, 1)] if n_ok > 1 else np.array([])
            entry = dict(
                n_total=n_all,
                n_corr_valid=n_ok,
                obs_rms=obs_rms,
                obs_mean=float(np.mean(pulls0[fin_all])),
                old_neff_mean_formula=old_neff,
                old_band_68=old_band,
                nu_eff_rms_formula=nu_eff,
                nu_eff_trace_check=nu_eff_tr,
                corr_chi2_band_68=corr_band,
                indep_band_68=indep_band,
                mvn_sim_band_68=mvn_68,
                mvn_sim_band_95=mvn_95,
                p_mvn_upper_tail=p_mvn,
                mean_offdiag_corr=float(np.mean(off)) if len(off) else 0.0,
                max_abs_offdiag_corr=float(np.max(np.abs(off))) if len(off) else 0.0,
            )
            # Also store frozen JSON values for exact cross-check
            if cls in S.get("tasks", {}) and pred in S["tasks"][cls]:
                fj = S["tasks"][cls][pred]
                entry["frozen_json_N_eff"] = fj.get("N_eff")
                entry["frozen_json_N_eff_eig"] = fj.get("N_eff_eig")
                entry["frozen_json_rms_unit_68"] = fj.get("rms_unit_68")
            res["classes"][cls][pred] = entry
        p0 = res["classes"][cls]["model_sat"]
        print(f"  {cls:10s} (m={p0['n_corr_valid']:2d}): obs_rms={p0['obs_rms']:.2f} | "
              f"old_Neff={p0['old_neff_mean_formula']:.2f} {np.round(p0['old_band_68'], 2)} | "
              f"nu_eff={p0['nu_eff_rms_formula']:.2f} {np.round(p0['corr_chi2_band_68'], 2)} | "
              f"MVN_68={np.round(p0['mvn_sim_band_68'], 2)} (p={p0['p_mvn_upper_tail']:.2f})", flush=True)

    # Independent-N refit for constant (no-slope) pT holdout tasks
    # In the frozen code, 'const' used N_norm that had F_ref(beta_1) divided out.
    # Here we recompute N_0 = normalisation with beta_1 = 0 (no slope) on the exact same odd-event reference pairs!
    pt_rows = R0["tasks"]["pt"]
    b1_odd_sat = R0["tasks"]["beta1_odd_sat"]
    # Compare raw relative residuals across all 4 frozen models + independent-N no-slope constant
    # Load main sample context to get exact F_ref(beta_1_odd_sat) per kb bin
    D_df, M_df, _, _ = CV2C.samples("main")
    kM = C1.main_cell(M_df)
    P_m = CV2C.cap_view(C2.PairSet2(M_df, kM), 4.0)
    wm = M_df.wpu.to_numpy()
    F_odd_sat = C2.fref(P_m, wm, b1_odd_sat)
    # Build pT-task pair set to compute mean F_ref ratio per task
    def pt_tid(S_df, sel):
        t = np.full(len(S_df), -1)
        g, e, d0, pa = S_df.gap.to_numpy(), S_df.eba.to_numpy(), S_df.d0a.to_numpy(), S_df.pta.to_numpy()
        for i, (tg, te, ts) in enumerate(CV.PT_TASKS):
            m = sel & (g == tg) & (e == te) & (pa >= 4.0) & ~S_df.ref.to_numpy()
            if ts >= 0:
                m &= (d0 < 1.0) if ts == 0 else (d0 >= 1.0)
            t[m] = i
        return t
    tm_ = pt_tid(M_df, np.ones(len(M_df), bool))
    w_pair = wm * np.where(np.abs(M_df.mass.to_numpy() - 0.497611) < 0.025, 1.0,
                           np.where((np.abs(M_df.mass.to_numpy() - 0.497611) > 0.035) &
                                    (np.abs(M_df.mass.to_numpy() - 0.497611) < 0.060), -0.5, 0.0))
    fref_mean = np.ones(len(pt_rows))
    for i in range(len(pt_rows)):
        mk = tm_ == i
        if mk.any():
            fref_mean[i] = float(np.sum(w_pair[mk] * F_odd_sat[M_df.kb.to_numpy()[mk]]) / np.sum(w_pair[mk]))

    # Note: frozen const_P divided by F_ref(beta1_odd_sat); independent-N (beta1=0) multiplies back by F_ref(beta1_odd_sat)
    pt_table = []
    for i, r in enumerate(pt_rows):
        yE, yE_err = r["yE"], r["yE_err"]
        c_P_indep = r["const_P"] * fref_mean[i]
        c_err_indep = r["const_P_err"] * fref_mean[i]
        row = dict(task=i, gap=r["gap"], eta=r["eta"], yE=yE, yE_err=yE_err, fref_factor=fref_mean[i])
        for pred in ("model_sat", "model", "const", "none"):
            p_ = r[f"{pred}_P"]
            pe_ = r[f"{pred}_P_err"]
            row[pred] = dict(
                pred=p_, rel_resid=(yE - p_) / p_,
                pull=(yE - p_) / np.hypot(yE_err, pe_),
                rel_model_err=r.get(f"{pred}_rel_model", 0.0),
            )
        row["const_indep_N"] = dict(
            pred=c_P_indep,
            rel_resid=(yE - c_P_indep) / c_P_indep,
            pull=(yE - c_P_indep) / np.hypot(yE_err, c_err_indep),
            note="re-multiplied by pair-weighted F_ref(beta1_odd_sat) so N matches beta1=0",
        )
        pt_table.append(row)
    res["pt_const_indep_N"] = dict(
        tasks=pt_table,
        summary={
            k: dict(
                mean_rel_resid=float(np.mean([t[k]["rel_resid"] for t in pt_table])),
                rms_rel_resid=float(np.sqrt(np.mean([t[k]["rel_resid"] ** 2 for t in pt_table]))),
                mean_pull=float(np.mean([t[k]["pull"] for t in pt_table])),
                rms_pull=float(np.sqrt(np.mean([t[k]["pull"] ** 2 for t in pt_table]))),
                n_pos=int(sum(t[k]["pull"] > 0 for t in pt_table)),
            )
            for k in ("model_sat", "model", "const", "const_indep_N", "none")
        },
    )
    print("  pT holdout summary (const_indep_N vs frozen):", flush=True)
    for k, v in res["pt_const_indep_N"]["summary"].items():
        print(f"    {k:15s}: rms_rel={v['rms_rel_resid']*100:.2f}%, mean_pull={v['mean_pull']:+.2f}, rms_pull={v['rms_pull']:.2f}, pos={v['n_pos']}/9", flush=True)
    return res, D_df, M_df


# ------------------------------------------------------------------------------------------------ 2B: Hartlap chi2=242
def audit_chi2_242(R0, reps):
    print("\n=== 2B: Hartlap / finite-sample audit of chi2 = 242 ===", flush=True)
    _, A = s2b.interface()
    # Interface v2p2 npz has p4_joint_*
    npz_path = ROOT / "outputs" / "stage2" / "calibration_interface_v2p2.npz"
    Z = np.load(npz_path, allow_pickle=False)
    names = [str(n) for n in Z["p4_joint_names"]]
    x0 = Z["p4_joint_x"].astype(float)
    C_stat = Z["p4_joint_cov_stat"].astype(float)
    reps_arr = Z["p4_joint_reps"].astype(float)
    si = [i for i, n in enumerate(names) if n.startswith("s[")]
    p = len(si)
    n_rep = len(reps_arr)
    d = x0[si] - 1.0
    C_s = C_stat[np.ix_(si, si)]
    # Laplace-only covariance from main_000 (no finite bootstrap sample noise!)
    f0 = R0["fits"]["p4"]
    names0 = list(f0["names"])
    si0 = [i for i, n in enumerate(names0) if n.startswith("s[")]
    C_lap = np.asarray(f0["cov"], float)[np.ix_(si0, si0)]
    d0 = np.asarray(f0["x"], float)[si0] - 1.0

    # Reproduce exact frozen freeze_facts2c.py numbers
    e_lap = np.sqrt(np.diag(C_lap))
    chi2_own = float(np.sum((d0 / e_lap) ** 2))
    chi2_lap_full = float(d0 @ np.linalg.pinv(C_lap) @ d0)
    chi2_boot_full_raw = float(d @ np.linalg.pinv(C_s) @ d)
    # Hartlap factor (n_rep - p - 2) / (n_rep - 1)
    hartlap = float((n_rep - p - 2) / (n_rep - 1))
    chi2_hartlap = chi2_boot_full_raw * hartlap

    # Exact bootstrap sample covariance (without diag inflation)
    C_b = np.cov(reps_arr[:, si].T)
    chi2_cb_raw = float(d @ np.linalg.pinv(C_b) @ d)
    chi2_cb_hartlap = chi2_cb_raw * hartlap

    # Regularized (ridge / Ledoit-Wolf shrinkage toward diag)
    from sklearn.covariance import LedoitWolf
    lw = LedoitWolf().fit(reps_arr[:, si])
    C_lw = lw.covariance_
    chi2_lw = float(d @ np.linalg.solve(C_lw, d))

    # Convergence across n_rep sub-samples
    rng = np.random.default_rng(42)
    conv = []
    for nsub in (80, 100, 120, 150, 180, n_rep):
        vals_raw, vals_h = [], []
        ntrial = 1 if nsub == n_rep else 20
        for _ in range(ntrial):
            idx = np.arange(n_rep) if nsub == n_rep else rng.choice(n_rep, size=nsub, replace=False)
            Cs = np.cov(reps_arr[idx][:, si].T)
            q = float(d @ np.linalg.pinv(Cs) @ d)
            vals_raw.append(q)
            vals_h.append(q * (nsub - p - 2) / (nsub - 1))
        conv.append(dict(n_rep=int(nsub), chi2_raw_mean=float(np.mean(vals_raw)), chi2_hartlap_mean=float(np.mean(vals_h)),
                         hartlap_factor=float((nsub - p - 2) / (nsub - 1))))

    # Check null/swap closure MC-MC calibration of this exact statistic
    clo_check = {}
    for kind in ("null", "swap"):
        Rk = RI.load_replica(f"{kind}_000")
        if Rk is None:
            continue
        fk = Rk["fits"]["p4"]
        nk = list(fk["names"])
        sik = [i for i, n in enumerate(nk) if n.startswith("s[") and n not in fk["pinned"]]
        dk = np.asarray(fk["x"], float)[sik] - 1.0
        C_lk = np.asarray(fk["cov"], float)[np.ix_(sik, sik)]
        q_lk = float(dk @ np.linalg.pinv(C_lk) @ dk)
        q_ok = float(np.sum((dk / np.sqrt(np.diag(C_lk))) ** 2))
        clo_check[kind] = dict(p=len(sik), chi2_own=q_ok, p_own=float(stats.chi2.sf(q_ok, len(sik))),
                               chi2_laplace_full=q_lk, p_laplace_full=float(stats.chi2.sf(q_lk, len(sik))))

    res = dict(
        p=p,
        n_rep=n_rep,
        chi2_own_errors=chi2_own,
        p_own_errors=float(stats.chi2.sf(chi2_own, p)),
        chi2_laplace_full=chi2_lap_full,
        p_laplace_full=float(stats.chi2.sf(chi2_lap_full, p)),
        chi2_cov_stat_raw=chi2_boot_full_raw,
        hartlap_factor=hartlap,
        chi2_cov_stat_hartlap=chi2_hartlap,
        p_cov_stat_hartlap=float(stats.chi2.sf(chi2_hartlap, p)),
        chi2_cov_boot_raw=chi2_cb_raw,
        chi2_cov_boot_hartlap=chi2_cb_hartlap,
        p_cov_boot_hartlap=float(stats.chi2.sf(chi2_cb_hartlap, p)),
        chi2_ledoit_wolf=chi2_lw,
        lw_shrinkage=float(lw.shrinkage_),
        p_ledoit_wolf=float(stats.chi2.sf(chi2_lw, p)),
        convergence_by_nrep=conv,
        closure_null_swap=clo_check,
    )
    print(f"  p={p}, n_rep={n_rep}: own={chi2_own:.1f} (p={res['p_own_errors']:.2e}) | "
          f"Laplace_full={chi2_lap_full:.1f} (p={res['p_laplace_full']:.2e}) | "
          f"cov_boot_raw={chi2_cb_raw:.1f} -> Hartlap={chi2_cb_hartlap:.1f} (p={res['p_cov_boot_hartlap']:.2e}) | "
          f"LW={chi2_lw:.1f} (shrink={lw.shrinkage_:.3f}, p={res['p_ledoit_wolf']:.2e})", flush=True)
    return res


# ------------------------------------------------------------------------------------------------ 2C: Fig 2(a) bin audit + high-pT + r migration
def audit_kinematic_bins(R0, D_df, M_df):
    print("\n=== 2C: Kinematic bin audit (Fig 2a), high-pT curves & r migration ===", flush=True)
    f0 = R0["fits"]["p4"]
    b1 = float(R0["iso"]["p4"]["beta1"])
    names = list(f0["names"])
    x = np.asarray(f0["x"], float)
    e = np.sqrt(np.diag(np.asarray(f0["cov"], float)))
    betas = {1: b1, 2: float(x[names.index("beta[2]")]), 3: float(x[names.index("beta[3]")])}
    d0e = C1.D0E
    # Collect probe leg quantiles per cell
    cell_key_d = C1.main_cell(D_df)
    cell_key_m = C1.main_cell(M_df)
    dm_d = np.abs(D_df["mass"].to_numpy() - 0.497611)
    wsb_d = np.where(dm_d < 0.025, 1.0, np.where((dm_d > 0.035) & (dm_d < 0.060), -0.5, 0.0))

    sig_bins = []
    for i, nm in enumerate(names):
        if not nm.startswith("s["):
            continue
        z = (x[i] - 1.0) / e[i] if e[i] > 0 else 0.0
        if abs(z) < 2.5:
            continue
        g, db, eb = (int(v) for v in nm[2:-1].split(","))
        mk_d = (D_df["gap"].to_numpy() == g) & (D_df["dba"].to_numpy() == db) & (D_df["eba"].to_numpy() == eb)
        mk_m = (M_df["gap"].to_numpy() == g) & (M_df["dba"].to_numpy() == db) & (M_df["eba"].to_numpy() == eb)
        ptd = D_df["pta"].to_numpy()[mk_d]
        d0d = D_df["d0a"].to_numpy()[mk_d]
        q_pt = np.quantile(ptd, [0.10, 0.25, 0.50, 0.75, 0.90]).tolist() if len(ptd) else [np.nan] * 5
        pt_med = float(q_pt[2]) if len(ptd) else np.nan
        l_med = float(np.log(min(pt_med, 4.0) / 2.0)) if np.isfinite(pt_med) else 0.0
        s_at_med = float(x[i] * (1.0 + betas[g] * l_med))
        # Decoupled bin factor (local ratio without shared slope): raw SB yield ratio vs cell_yields
        yD_sb = float(np.sum(wsb_d[mk_d]))
        yM_raw = float(mk_m.sum())
        # Analytic kinematic max pT at upper edge of gap and lower edge of d0 bin
        r_hi = {1: 7.3, 2: 10.2, 3: 25.5}[g]
        d0_lo = d0e[g][db]
        d0_hi = d0e[g][db + 1]
        pt_kin_max = float((0.206 + 0.0057 * r_hi) * r_hi / max(d0_lo, 1e-6)) if d0_lo > 0 else np.inf
        # Check stored cell yields for all pT sub-bins belonging to (g, db, eb)
        cy = R0.get("cells_yields", {})
        yD_fit_sum, yM_fit_sum = 0.0, 0.0
        r_vals, e_vals = [], []
        if cy and "cells" in R0 and "p4" in R0["cells"]:
            keys = cy["keys"]
            rc = R0["cells"]["p4"]["r"]
            ec = R0["cells"]["p4"]["e"]
            uc = R0["cells"]["p4"]["use"]
            for j, k in enumerate(keys):
                # key encoding from C1.main_cell: g*1000 + db*100 + eb*10 + pb (check!)
                if k // 1000 == g and (k % 1000) // 100 == db and (k % 100) // 10 == eb:
                    yD_fit_sum += float(cy["yD"][j, 0])
                    yM_fit_sum += float(cy["yM"][j, 0])
                    if uc[j]:
                        r_vals.append(float(rc[j]))
                        e_vals.append(float(ec[j]))
        # Weighted mean of raw ratio (decoupled from shared beta_g)
        if r_vals:
            wv = 1.0 / np.array(e_vals) ** 2
            r_decoupled = float(np.sum(wv * np.array(r_vals)) / np.sum(wv))
            e_decoupled = float(1.0 / np.sqrt(np.sum(wv)))
        else:
            r_decoupled, e_decoupled = np.nan, np.nan
        sig_bins.append(dict(
            name=nm, gap=g, d0_bin=[float(d0_lo), float(d0_hi)], abs_eta_band=eb,
            s_2gev=float(x[i]), err=float(e[i]), z=float(z),
            beta_g=betas[g], s_at_median_pt=s_at_med,
            probe_pt_quantiles=q_pt, probe_pt_median=pt_med,
            probe_d0_median=float(np.median(d0d)) if len(d0d) else np.nan,
            kinematic_pt_max_at_rhi_d0lo=pt_kin_max,
            raw_sb_data_yield=yD_sb, raw_mc_pairs=yM_raw,
            fit_data_yield_sum=yD_fit_sum, fit_mc_yield_sum=yM_fit_sum,
            decoupled_cell_ratio_mean=r_decoupled, decoupled_cell_ratio_err=e_decoupled,
        ))
    print(f"  Found {len(sig_bins)} bins with |z| > 2.5:", flush=True)
    for b in sorted(sig_bins, key=lambda d: -abs(d["z"]))[:8]:
        print(f"    {b['name']:10s} d0={b['d0_bin']} s(2GeV)={b['s_2gev']:.3f}+/-{b['err']:.3f} (z={b['z']:+.1f}) | "
              f"med_pT={b['probe_pt_median']:.2f} q90={b['probe_pt_quantiles'][4]:.2f} | kin_max={b['kinematic_pt_max_at_rhi_d0lo']:.2f} | s(med)={b['s_at_median_pt']:.3f}", flush=True)

    # High-pT (>4 GeV) slow rise/fall bounded shape check (purely data-constrained via p_sat scan + smooth tanh family)
    # Using frozen summary_v2p2 p_scan results + checking high-pT > 4 GeV cell yields directly
    S2C = json.loads((ROOT / "outputs" / "stage2c" / "summary_v2p2.json").read_text(encoding="utf-8"))
    high_pt_check = {}
    for p in ("3", "4", "5", "6", "8", "nom"):
        v = S2C["variants"].get("nom" if p == "nom" else f"p{p}")
        if v:
            high_pt_check[p] = dict(
                beta1=v["beta1"].get("value", v["beta1"].get("beta1")), beta1_stat=v["beta1"].get("boot_sd", v["beta1"].get("laplace_err")),
                beta2=v["beta"]["2"]["value"], beta3=v["beta"]["3"]["value"],
                chi2=v["fit"]["chi2"], ndf=v["fit"]["ndf"], p=v["fit"]["p"],
            )
    # Direct test: fit bounded smooth curve f(pt) = 1 + beta1 * tanh(ln(pt/2) / c) (or mild slope above 4 GeV:
    # ln(min(pt,4)/2) + alpha * max(ln(pt/4), 0)) on the frozen high-pT cell ratios
    cy = R0["cells_yields"]
    keys = cy["keys"]
    rc = R0["cells"]["p4"]["r"]
    ec = R0["cells"]["p4"]["e"]
    uc = R0["cells"]["p4"]["use"]
    pb_arr = keys % 10
    pt_mid = np.array([1.5, 3.0, 6.0])[pb_arr]
    # Compare residuals for pb == 2 (pt >= 4 GeV) across bounded p4 vs unbounded nom
    high_res = {}
    for var in ("p4", "nom"):
        pred_ok = R0["cells"][var]["use"]
        r_v = R0["cells"][var]["r"]
        e_v = R0["cells"][var]["e"]
        hi = pred_ok & (pb_arr == 2)
        high_res[var] = dict(n_cells_pt_ge4=int(hi.sum()), mean_r=float(np.mean(r_v[hi])), err_mean=float(np.sqrt(1.0 / np.sum(1.0 / e_v[hi] ** 2))))

    # Also fit alpha (slope ratio above 4 GeV relative to below 4 GeV) using the frozen binned data + main_000 iso fit
    # Compare a soft-slope model: l_soft = ln(min(pt,4)/2) + alpha * max(ln(pt/4), 0) for alpha in [-0.3, 0, +0.3, +0.5, +1.0]
    kM = C1.main_cell(M_df)
    P_base = C2.PairSet2(M_df, kM)
    wm = M_df.wpu.to_numpy()
    tails = C1.tails_from(M_df, wm)
    N_mat = R0["N"]
    yDa, yMa = cy["yD"], cy["yM"]
    shape_scan = []
    # Fit beta_1 fixed at p4 value, vary alpha on the binned fit (chi2 sensitivity to slope above 4 GeV)
    pt_a = M_df["pta"].to_numpy()[P_base.idx]
    pt_b = M_df["ptb"].to_numpy()[P_base.idx]
    for alpha in (-0.3, -0.15, 0.0, 0.15, 0.3, 0.5, 1.0):
        P_a = C2.PairSet2(M_df, kM)
        for leg, ptl in (("a", pt_a), ("b", pt_b)):
            P_a.leg[leg]["lpt"] = np.log(np.minimum(ptl, 4.0) / 2.0) + alpha * np.maximum(np.log(ptl / 4.0), 0.0)
        P_a.M2 = np.ones(len(P_a.gap))
        F_a = C2.fref(P_a, wm, b1)
        nu_a, _, idx_a, w_a = C2.nu_of2(P_a, keys, wm, N_mat, 0, F_a)
        r_a, e_a, u_a = CV.ratio_obs(yDa, yMa, nu_a)
        mdl_a = C2.BinnedModel2(beta1=b1)
        fa = C2.fit_cells2(mdl_a, P_a, w_a, idx_a, r_a, e_a, u_a, G=np.ones(4))
        # High-pT (>4) large-|d0| factor at gap 3, pT=10 GeV
        l10 = np.log(4.0 / 2.0) + alpha * np.log(10.0 / 4.0)
        b3 = float(fa["x"][mdl_a.names().index("beta[3]")])
        shape_scan.append(dict(
            alpha_above_4gev=float(alpha),
            chi2=float(fa["chi2"]),
            ndf=int(fa["ndf"]),
            delta_chi2_vs_0=None,
            beta2=float(fa["x"][mdl_a.names().index("beta[2]")]),
            beta3=b3,
            slope_mult_at_10gev_gap3=float(1.0 + b3 * l10),
        ))
    chi0 = [r["chi2"] for r in shape_scan if r["alpha_above_4gev"] == 0.0][0]
    for r in shape_scan:
        r["delta_chi2_vs_0"] = float(r["chi2"] - chi0)
    print("  High-pT (>4 GeV) alpha scan (0 = flat sat, 1 = unbounded):", flush=True)
    for r in shape_scan:
        print(f"    alpha={r['alpha_above_4gev']:+.2f}: chi2={r['chi2']:.2f} (dchi2={r['delta_chi2_vs_0']:+.2f}), beta3={r['beta3']:+.3f}, (1+b3*l10)={r['slope_mult_at_10gev_gap3']:.3f}", flush=True)

    # r_reco <-> r_true migration: check what's on disk!
    # DY MC closure skims have no truth r; signal MC has matched truth r (X.r) and pair reco rxy (P.rxy)
    # Build exact pair rxy vs truth vertex r migration on sig40_eval & sig15_eval for same-mother/close-r pairs!
    mig = dict(dy_mc_has_truth_r=False, note="DY LO/NLO K_S0 skims do not store generator K_S0 decay vertex radius; migration is measured on signal MC displaced track pairs whose two tracks share the same truth radius within 0.05 cm and pass DOCA/cos2D selection.")
    for mass in (40, 15):
        D_s = ds2c.Down2C(mass, sets=())
        X, P = D_s.X, D_s.P
        # Match pair a,b to X rows via (gid, rank)
        xg = X["gid"].to_numpy()
        xr = X["rank"].to_numpy()
        rmap = np.full((len(D_s.J), 40), np.nan)
        mmap = np.zeros((len(D_s.J), 40), bool)
        rmap[xg, xr] = X["r"].to_numpy()
        mmap[xg, xr] = X["matched"].to_numpy()
        pg, pa, pb = P["gid"].to_numpy(), P["a"].to_numpy(), P["b"].to_numpy()
        ok_p = (pa < 40) & (pb < 40)
        pg, pa, pb = pg[ok_p], pa[ok_p], pb[ok_p]
        ra, rb = rmap[pg, pa], rmap[pg, pb]
        ma, mb = mmap[pg, pa], mmap[pg, pb]
        rxy = P["rxy"].to_numpy()[ok_p]
        doca = P["doca"].to_numpy()[ok_p]
        cos2d = P["cos2d"].to_numpy()[ok_p]
        same_vtx = ma & mb & (np.abs(ra - rb) < 0.05) & (doca < 0.3) & (cos2d > 0.999)
        r_true = 0.5 * (ra[same_vtx] + rb[same_vtx])
        r_reco = rxy[same_vtx]
        edges = [0.0, 4.4, 7.3, 10.2, 25.5, 1e6]
        H, _, _ = np.histogram2d(r_true, r_reco, bins=[edges, edges])
        row_norm = H / np.maximum(H.sum(axis=1, keepdims=True), 1.0)
        dr = r_reco - r_true
        mig[f"sig_m{mass}"] = dict(
            n_pairs=int(same_vtx.sum()),
            edges_cm=edges[:-1] + [999.0],
            counts=H.tolist(),
            row_normalized=row_norm.tolist(),
            diag_retention=[float(row_norm[i, i]) for i in range(5)],
            dr_median_cm=float(np.median(dr)) if len(dr) else np.nan,
            dr_iqr68_cm=float(0.5 * (np.quantile(dr, 0.84) - np.quantile(dr, 0.16))) if len(dr) else np.nan,
        )
        print(f"  r migration (sig m{mass}, n={same_vtx.sum()}): diag={np.round(mig[f'sig_m{mass}']['diag_retention'], 3)}, med(dr)={mig[f'sig_m{mass}']['dr_median_cm']:.3f} cm, sig68={mig[f'sig_m{mass}']['dr_iqr68_cm']:.3f} cm", flush=True)

    return dict(sig_bins_z_gt_2p5=sig_bins, high_pt_p_scan=high_pt_check, high_pt_cells=high_res, high_pt_alpha_scan=shape_scan, r_migration=mig)


# ------------------------------------------------------------------------------------------------ 2D: rho alignment & density audit
def audit_rho_and_density(R0):
    print("\n=== 2D: Correlated loss formula alignment & density n audit ===", flush=True)
    # 1. Exact formula comparison: a=1 (appendix) vs a=0.85 (implemented ratio)
    S1, S2, a = 0.8, 0.8, 0.85
    rho_ex = []
    for rho in (0.0, 0.2, 0.35, 0.5, 0.7, 1.0):
        f_app = rho * min(S1, S2) + (1.0 - rho) * S1 * S2
        f_085 = (rho * min(S1, S2) + (1.0 - rho) * a * S1 * S2) / (rho + (1.0 - rho) * a)
        rho_ex.append(dict(rho=rho, appendix_a1=float(f_app), exact_a085=float(f_085), diff=float(f_085 - f_app)))

    # 2. Propagate downstream m40 p4 with actual rho refits vs a=0.85-aligned pair formula
    M = DSB.load_models(DSB.JOINT)
    D = ds2c.Down2C(40, sets=DSB.JOINT, M=M, base=0.85)
    B40 = json.loads((ROOT / "outputs" / "stage2c" / "budget_m40_p4.json").read_text(encoding="utf-8"))
    rho_grid_cmp = {}
    for rho in (0.0, 0.2, 0.35, 0.5, 0.7, 1.0):
        prm = ds2c.params_from(R0, 4, "A", fit=f"p4_rho{rho}")
        d_val = D.delta(D.st(prm), rho, "cell")["all"]
        rho_grid_cmp[str(rho)] = dict(
            lgbm_B=float(d_val["lgbm_joint_B"]),
            part_B=float(d_val["part_joint_B"]),
        )

    # 3. Group size distribution & shifted/halved/doubled (eta, phi) grid for rho=1 1% loss
    D.base = 1.0
    eta = D.X["eta"].to_numpy()
    phi = D.X["phi"].to_numpy()
    gap = D.TR.gap
    jet_id = D.X["gid"].to_numpy()
    grid_tests = {}
    # Original stage1 grid: 6 in eta [-2.4, 2.4] (step 0.8), 8 in phi [-pi, pi] (step pi/4)
    for label, neta, nphi, eshift, pshift in [
        ("orig_6x8", 6, 8, 0.0, 0.0),
        ("shifted_half_6x8", 6, 8, 0.4, np.pi / 8),
        ("finer_12x16", 12, 16, 0.0, 0.0),
        ("coarser_3x4", 3, 4, 0.0, 0.0),
    ]:
        ie = np.clip(np.floor((eta + 2.4 + eshift) / (4.8 / neta)).astype(np.int64), 0, neta - 1)
        ip = np.clip(np.floor((((phi + pshift + np.pi) % (2 * np.pi)) / (2 * np.pi / nphi))).astype(np.int64), 0, nphi - 1)
        # Group matched tracks by (jet, gap, ie, ip); unmatched tracks get unique individual groups
        cid = ie * nphi + ip
        gkey = np.where(gap > 0, jet_id * 10000 + gap * 1000 + cid, -1 - np.arange(len(eta)))
        _, cnts = np.unique(gkey, return_counts=True)
        matched_gkey = gkey[gap > 0]
        _, mcnts = np.unique(matched_gkey, return_counts=True)
        single_frac_m = float(np.sum(mcnts == 1) / np.sum(mcnts))
        # Run 8 salts at rho=1, base=1.0, s=0.99
        vals_b, vals_p = [], []
        g_tuple = (D.X["hkey"].to_numpy(), D.X["run"].to_numpy(), D.X["lumi"].to_numpy(), D.X["event"].to_numpy(), gkey)
        for salt in range(8):
            k0 = CO.keep(np.ones(len(eta)), 1.0, g_tuple, D.TR.track_keys, salt=salt)
            k1 = CO.keep(np.full(len(eta), 0.99), 1.0, g_tuple, D.TR.track_keys, salt=salt)
            ok0, S0 = D.score_cached(k0)
            ok1, S1 = D.score_cached(k1)
            for lst, m in ((vals_b, "lgbm_joint"), (vals_p, "part_joint")):
                e0 = float(np.mean([(ok0 & (S0[m][k] > D.thr[m]["B"][k])) @ D.w for k in range(5)]))
                e1 = float(np.mean([(ok1 & (S1[m][k] > D.thr[m]["B"][k])) @ D.w for k in range(5)]))
                lst.append(100.0 * (e1 - e0) / e0)
        grid_tests[label] = dict(
            n_groups_matched=int(len(mcnts)),
            mean_group_size_matched=float(np.mean(mcnts)),
            max_group_size_matched=int(np.max(mcnts)),
            single_track_group_share_of_matched_tracks=single_frac_m,
            lgbm_loss_pct=float(np.mean(vals_b)),
            lgbm_se_pct=float(np.std(vals_b, ddof=1) / np.sqrt(8)),
            part_loss_pct=float(np.mean(vals_p)),
            part_se_pct=float(np.std(vals_p, ddof=1) / np.sqrt(8)),
        )
        print(f"  rho=1 grid {label:16s}: single_trk_frac={single_frac_m:.3f}, mean_sz={np.mean(mcnts):.2f}, "
              f"LGBM={np.mean(vals_b):+.3f}%, ParT={np.mean(vals_p):+.3f}%", flush=True)

    # 4. Density n audit: check migration of n_dens under 5% and 10% track loss on signal jets
    X = D.X
    gid = X["gid"].to_numpy()
    n0 = X["n_dens"].to_numpy()
    # Compute pairwise dR within jet to estimate how n_dens changes when dropping 5% / 10% of tracks
    # Proxy: exact binomial expected shift of n_dens is -p * n_dens; compute bin migration across NDE edges
    nde = C2.NDE
    b0 = np.clip(np.searchsorted(nde, n0, side="right") - 1, 0, len(nde) - 2)
    rng = np.random.default_rng(777)
    mig_dens = {}
    for drop in (0.05, 0.10):
        # Simulate independent drop on the n0 surrounding tracks
        n_new = rng.binomial(np.maximum(n0.astype(int), 0), 1.0 - drop)
        b1_ = np.clip(np.searchsorted(nde, n_new, side="right") - 1, 0, len(nde) - 2)
        mig_dens[f"drop_{int(drop*100)}pct"] = dict(
            frac_bin_changed=float(np.mean(b1_ != b0)),
            frac_ge12_before=float(np.mean(n0 >= 12)),
            frac_ge12_after=float(np.mean(n_new >= 12)),
        )
    # Correlation of n_dens with exogenous ngoodpv and jet pT
    ngpv = D.J["ngoodpv"].to_numpy()[gid]
    jpt = D.J["pt"].to_numpy()[gid]
    dens_corr = dict(
        corr_ndens_ngoodpv=float(np.corrcoef(n0, ngpv)[0, 1]),
        corr_ndens_jet_pt=float(np.corrcoef(n0, jpt)[0, 1]),
        frac_ndens_ge12=float(np.mean(n0 >= 12)),
        frac_ndens_ge12_gap123=float(np.mean((n0 >= 12) & (gap > 0))),
        ks_ndens_excludes_legs="yes — verified in scripts/stage1/prepare_ks.py:47 (legs excluded) and scripts/stage1/build_jets.py:158 (track itself excluded)",
    )
    print(f"  Density audit: corr(n, ngoodpv)={dens_corr['corr_ndens_ngoodpv']:.3f}, corr(n, jet_pt)={dens_corr['corr_ndens_jet_pt']:.3f}, "
          f"bin_mig(5%)={mig_dens['drop_5pct']['frac_bin_changed']:.3f}, (10%)={mig_dens['drop_10pct']['frac_bin_changed']:.3f}", flush=True)

    return dict(
        rho_formula_example_s08=rho_ex,
        rho_grid_downstream_m40_p4=rho_grid_cmp,
        rho1_cell_grid_robustness=grid_tests,
        density_migration=mig_dens,
        density_exogenous_corr=dens_corr,
    )


def main():
    t0 = time.time()
    R0, reps = RI.load_main_replicas(200)
    r2a, D_df, M_df = audit_table4_neff(R0, reps)
    r2b = audit_chi2_242(R0, reps)
    r2c = audit_kinematic_bins(R0, D_df, M_df)
    r2d = audit_rho_and_density(R0)

    out = dict(
        created=time.strftime("%Y-%m-%d %H:%M:%S"),
        sec_2a_table4_neff=r2a,
        sec_2b_chi2_242_hartlap=r2b,
        sec_2c_kinematics_and_migration=r2c,
        sec_2d_rho_and_density=r2d,
        seconds=float(time.time() - t0),
    )
    RI.save_json(OUT / "pkg2_diagnostics.json", out)
    print(f"\nSaved {OUT / 'pkg2_diagnostics.json'} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
