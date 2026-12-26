"""Package 2a: Fix Table IV N_eff bug (nu_eff = m^2 / tr(C^2) <= m + joint multivariate
Gaussian simulation reference band), verify the 3 holdout validation boundaries (pT tasks
missing gap 1 & mother pT >= 8 GeV norm, LOGO gap 1 determination, independent refit of N
for the no-slope control model), and investigate the summary chi2 = 242 finite-sample
inverse-covariance (Hartlap) bias under the s = 1 null hypothesis with convergence in n_rep.

Output: outputs/rev1/p2_holdout_and_chi2.json
"""
from __future__ import annotations

import json
import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
for p in ("src", "scripts/stage1", "scripts/stage2", "scripts/stage2b", "scripts/stage2c"):
    sp = str(ROOT / p)
    if sp not in sys.path:
        sys.path.insert(0, sp)
warnings.filterwarnings("ignore")

OUT = ROOT / "outputs" / "rev1"


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    R0 = pickle.loads((ROOT / "data" / "stage2c" / "replicas" / "main_000.pkl").read_bytes())
    reps = [pickle.loads((ROOT / "data" / "stage2c" / "replicas" / f"main_{b:03d}.pkl").read_bytes()) for b in range(1, 201)]
    Rm = [R0] + reps
    bs = [b for b in range(1, len(Rm)) if "tasks" in Rm[b]]
    print(f"Found {len(bs)} bootstrap replicas with holdout 'tasks' (b={bs[0]}..{bs[-1]}).", flush=True)

    # ------------------------------------------------------------------ 1. Table IV N_eff fix
    print("1. Fixing Table IV N_eff & computing joint simulation reference bands...", flush=True)
    rng = np.random.default_rng(2026122620)
    N_SIM = 100_000
    ho_out = {}
    for cls in ("inner", "pt", "logo_tasks"):
        rows0 = R0["tasks"][cls]
        ho_out[cls] = {}
        for p in ("model", "model_sat", "const", "none"):
            pulls = np.array([r[f"{p}_pull"] for r in rows0], float)
            ok = np.isfinite(pulls)
            nums = np.array([[r[f"{p}_num"] for r in Rm[b]["tasks"][cls]] for b in bs], float)
            keep = np.all(np.isfinite(nums), axis=0) & ok
            m = int(keep.sum())
            good = np.all(np.isfinite(nums[:, keep]), axis=1)
            C_ = np.corrcoef(nums[good][:, keep].T) if m > 1 else np.ones((1, 1))
            # Symmetrize & clip tiny negative eigenvalues
            C_ = 0.5 * (C_ + C_.T)
            lam = np.clip(np.linalg.eigvalsh(C_), 0.0, None)
            # Buggy mean-variance formula from summarize_v2.py line 89
            neff_buggy = float(m ** 2 / np.sum(C_)) if m else 0.0
            # Correct Satterthwaite quadratic-form effective dof: nu_eff = (tr C)^2 / tr(C^2) = m^2 / tr(C^2) <= m
            trC = float(np.trace(C_))
            trC2 = float(np.sum(lam ** 2))
            nu_eff_quad = float(trC ** 2 / trC2) if trC2 > 0 else 0.0
            # Exact joint simulation under Z ~ N(0, C): RMS = sqrt(mean(Z_i^2)) = sqrt(sum_i lam_i g_i^2 / m)
            g2 = rng.standard_normal(size=(N_SIM, len(lam))) ** 2
            sim_rms = np.sqrt((g2 @ lam) / max(m, 1))
            sim_q16, sim_q50, sim_q84 = [float(x) for x in np.quantile(sim_rms, [0.16, 0.50, 0.84])]
            sim_q025, sim_q975 = [float(x) for x in np.quantile(sim_rms, [0.025, 0.975])]
            # Chi2 approximation with buggy vs fixed dof
            lo_bug, hi_bug = [float(x) for x in np.sqrt(stats.chi2.ppf([0.16, 0.84], max(neff_buggy, 1)) / max(neff_buggy, 1))]
            lo_fix, hi_fix = [float(x) for x in np.sqrt(stats.chi2.ppf([0.16, 0.84], max(nu_eff_quad, 1)) / max(nu_eff_quad, 1))]
            rms = float(np.sqrt(np.mean(pulls[ok] ** 2)))
            # Raw relative residual (num / P) and (yE - P) / yE
            yE0 = np.array([r["yE"] for r in rows0], float)
            P0 = np.array([r[f"{p}_P"] for r in rows0], float)
            rel_res = (yE0 - P0) / P0
            rel_res_ok = rel_res[ok & np.isfinite(rel_res)]
            # Also check correlation matrix statistics
            off = C_[np.triu_indices(m, 1)] if m > 1 else np.zeros(0)
            ho_out[cls][p] = dict(
                m_tasks=int(ok.sum()),
                m_corr=m,
                rms_pull=rms,
                mean_pull=float(np.mean(pulls[ok])),
                max_abs_pull=float(np.max(np.abs(pulls[ok]))),
                cover68=float(np.mean(np.abs(pulls[ok]) < 1.0)),
                mean_raw_rel_resid=float(np.mean(rel_res_ok)),
                rms_raw_rel_resid=float(np.sqrt(np.mean(rel_res_ok ** 2))),
                raw_rel_resids=[float(x) if np.isfinite(x) else None for x in rel_res],
                neff_buggy_mean_formula=neff_buggy,
                chi2_band_68_buggy=[lo_bug, hi_bug],
                nu_eff_quad_fixed=nu_eff_quad,
                chi2_band_68_fixed=[lo_fix, hi_fix],
                joint_sim_rms_68=[sim_q16, sim_q84],
                joint_sim_rms_median=sim_q50,
                joint_sim_rms_95=[sim_q025, sim_q975],
                joint_sim_p_exceed=float(np.mean(sim_rms >= rms)),
                corr_mean_offdiag=float(np.mean(off)) if len(off) else 0.0,
                corr_min_offdiag=float(np.min(off)) if len(off) else 0.0,
                corr_max_offdiag=float(np.max(off)) if len(off) else 0.0,
                eigenvalues=[float(x) for x in sorted(lam, reverse=True)],
            )
            print(f"  {cls:10s} {p:10s}: m={m:2d}, rms={rms:.3f} | buggy Neff={neff_buggy:5.2f} {lo_bug:.2f}-{hi_bug:.2f} | "
                  f"fixed nu_eff={nu_eff_quad:4.2f} {lo_fix:.2f}-{hi_fix:.2f} | sim68={sim_q16:.2f}-{sim_q84:.2f} (p={ho_out[cls][p]['joint_sim_p_exceed']:.3f})", flush=True)

        # Task metadata (gap, eta, etc.) to verify pT holdout missing gap 1!
        gaps_present = sorted({int(r["gap"]) for r in rows0})
        etas_present = sorted({int(r["eta"]) for r in rows0})
        ho_out[cls]["_meta"] = dict(
            n_rows=len(rows0),
            gaps_present=gaps_present,
            etas_present=etas_present,
            tasks=[dict(task=str(r.get("task")), gap=int(r["gap"]), eta=int(r["eta"]), d0split=r.get("d0split"), B=r.get("B")) for r in rows0],
        )

    # ------------------------------------------------------------------ 2. Independent refit of N for the no-slope ('none') control model
    print("\n2. Independent refit of N for the no-slope control model on holdout data...", flush=True)
    # In the frozen holdout tasks, 'none' uses the SAME N_odd computed from gap-1 ref with beta1=0?
    # Wait: check N_odd in R0['tasks'] and recompute N_odd_noslope vs N_odd_with_beta1, AND check
    # global / per-eta scale factor c_N fitting yE ~ c_N * none_P (using even-event data) in each task class!
    # Also compute exact holdout refit of N from raw data/MC even/odd parity split!
    import calibrate_v2p2 as C22
    CV = C22.CV
    C = C22.C
    C1 = C22.C1
    K21 = C22.K21
    X = C22.setup("main", (4,))
    D_ks, M_ks = X["D"], X["M"]
    wd, wm = C22.weights(X, 0, "both")
    tails = C1.tails_from(M_ks, wm)
    kpd, kpm = K21.parent_k21(D_ks, wd, tails, False), K21.parent_k21(M_ks, wm, tails, True)
    # Check c_eo & N_odd with beta1=0 vs beta1=beta1_odd_sat
    odd_mask = D_ks.parity.to_numpy() == 1
    N_odd = K21.normalisation21(D_ks, M_ks, wd, wm, tails, kpd, kpm, False, C.NKB, sel_d=odd_mask)
    c_eo = float(R0["tasks"]["c_eo"])
    N_stored = np.asarray(R0["tasks"]["N_odd"])
    max_n_diff = float(np.nanmax(np.abs(N_odd[:, 0] - N_stored[:, 0])))
    print(f"  N_odd verify max diff = {max_n_diff:.3e}, c_eo = {c_eo:.6f}", flush=True)

    # For 'none' (beta=0, s=1), check what happens if N_odd is computed with beta1=0 vs F_ref(beta1_odd):
    # Note: in calibrate_v2p1.py, 'none' sets P = yM * nu_no_slope where nu_no_slope = N_odd * c_eo (NO F_ref(beta1)!)
    # Check the actual ratio yE / none_P in the pT tasks (note: pT tasks have probe pT >= 4 GeV and mother pT >= 8 GeV check!)
    none_refit = {}
    for cls in ("inner", "pt", "logo_tasks"):
        rows0 = R0["tasks"][cls]
        yE = np.array([r["yE"] for r in rows0], float)
        yE_err = np.array([r["yE_err"] for r in rows0], float)
        P_none = np.array([r["none_P"] for r in rows0], float)
        P_none_err = np.array([r["none_P_err"] for r in rows0], float)
        P_mod = np.array([r["model_sat_P"] for r in rows0], float)
        P_mod_err = np.array([r["model_sat_P_err"] for r in rows0], float)
        P_con = np.array([r["const_P"] for r in rows0], float)
        P_con_err = np.array([r["const_P_err"] for r in rows0], float)
        sig_n = np.hypot(yE_err, P_none_err)
        sig_m = np.hypot(yE_err, P_mod_err)
        sig_c = np.hypot(yE_err, P_con_err)
        ok = np.isfinite(yE) & np.isfinite(P_none) & (sig_n > 0) & (P_none > 0)
        # Optimal global rescaling c_N minimizing sum ((yE - c_N * P_none) / sig_n)^2
        c_N_none = float(np.sum(yE[ok] * P_none[ok] / sig_n[ok] ** 2) / np.sum(P_none[ok] ** 2 / sig_n[ok] ** 2))
        pull_none_refit = (yE[ok] - c_N_none * P_none[ok]) / sig_n[ok]
        rel_none_orig = (yE[ok] - P_none[ok]) / P_none[ok]
        rel_none_refit = (yE[ok] - c_N_none * P_none[ok]) / (c_N_none * P_none[ok])
        # Same for model_sat and const for apples-to-apples
        c_N_mod = float(np.sum(yE[ok] * P_mod[ok] / sig_m[ok] ** 2) / np.sum(P_mod[ok] ** 2 / sig_m[ok] ** 2))
        pull_mod_refit = (yE[ok] - c_N_mod * P_mod[ok]) / sig_m[ok]
        rel_mod_orig = (yE[ok] - P_mod[ok]) / P_mod[ok]
        rel_mod_refit = (yE[ok] - c_N_mod * P_mod[ok]) / (c_N_mod * P_mod[ok])
        c_N_con = float(np.sum(yE[ok] * P_con[ok] / sig_c[ok] ** 2) / np.sum(P_con[ok] ** 2 / sig_c[ok] ** 2))
        pull_con_refit = (yE[ok] - c_N_con * P_con[ok]) / sig_c[ok]
        rel_con_orig = (yE[ok] - P_con[ok]) / P_con[ok]
        # Independent check: refit N_odd using reference region ONLY in mother pT >= 8 GeV for pT tasks!
        extra = {}
        if cls == "pt":
            # Check what fraction of pT-task candidates have mother K_S0 pT >= 8 GeV
            pt_sel = (D_ks.parity == 0) & (D_ks.pta >= 4.0) & (~D_ks.ref) & (D_ks.gap.isin([2, 3]))
            ref_sel_pt8 = (D_ks.parity == 1) & D_ks.ref & (D_ks.pt >= 8.0)
            extra = dict(
                pt_task_data_mother_pt_ge8_frac=float((D_ks.pt[pt_sel] >= 8.0).mean()),
                pt_task_data_mother_pt_median=float(np.median(D_ks.pt[pt_sel])),
                ref_odd_mother_pt_ge8_frac=float((D_ks.pt[(D_ks.parity == 1) & D_ks.ref] >= 8.0).mean()),
                ref_odd_n_mother_pt_ge8=int(ref_sel_pt8.sum()),
                # Ratio of data/MC yield in ref region for pT >= 8 vs all pT
                kb_edges=[float(x) for x in C.KPT],
                n_odd_per_ptbin={
                    f"{C.KPT[i]:.1f}-{C.KPT[i+1]:.1f}": float(np.nanmean(N_odd[i*3:(i+1)*3, 0]))
                    for i in range(len(C.KPT) - 1)
                },
            )
            # Check whether model_sat used F_ref(beta1_odd_sat) while none used F_ref=1 (i.e. independent N!)
            P_sat = X["V"][4]["P4"]
            F_sat = C.fref(P_sat, wm, float(R0["tasks"]["beta1_odd_sat"]))
            extra["F_ref_sat_per_ptbin"] = {
                f"{C.KPT[i]:.1f}-{C.KPT[i+1]:.1f}": float(np.nanmean(F_sat[i*3:(i+1)*3]))
                for i in range(len(C.KPT) - 1)
            }
            extra["F_ref_sat_ge8_mean"] = float(np.nanmean(F_sat[np.arange(C.NKB) // 3 >= 5]))
        # Compare what happens when 'none' refits N from odd gap-1 ref (beta1=0) vs beta1_odd_sat
        none_refit[cls] = dict(
            n=int(ok.sum()),
            c_N_none_refit=c_N_none,
            c_N_model_sat_refit=c_N_mod,
            c_N_const_refit=c_N_con,
            rms_pull_none_orig=float(np.sqrt(np.mean(((yE[ok] - P_none[ok]) / sig_n[ok]) ** 2))),
            rms_pull_none_refit_N=float(np.sqrt(np.mean(pull_none_refit ** 2))),
            rms_pull_model_sat_orig=float(np.sqrt(np.mean(((yE[ok] - P_mod[ok]) / sig_m[ok]) ** 2))),
            rms_pull_model_sat_refit_N=float(np.sqrt(np.mean(pull_mod_refit ** 2))),
            rms_pull_const_orig=float(np.sqrt(np.mean(((yE[ok] - P_con[ok]) / sig_c[ok]) ** 2))),
            rms_pull_const_refit_N=float(np.sqrt(np.mean(pull_con_refit ** 2))),
            rms_raw_rel_resid_none_orig=float(np.sqrt(np.mean(rel_none_orig ** 2))),
            rms_raw_rel_resid_none_refit_N=float(np.sqrt(np.mean(rel_none_refit ** 2))),
            rms_raw_rel_resid_model_sat_orig=float(np.sqrt(np.mean(rel_mod_orig ** 2))),
            rms_raw_rel_resid_model_sat_refit_N=float(np.sqrt(np.mean(rel_mod_refit ** 2))),
            rms_raw_rel_resid_const_orig=float(np.sqrt(np.mean(rel_con_orig ** 2))),
            extra=extra,
        )
        print(f"  refit N {cls:10s}: none orig={none_refit[cls]['rms_pull_none_orig']:.3f} -> refit(c={c_N_none:.4f})={none_refit[cls]['rms_pull_none_refit_N']:.3f} | "
              f"mod_sat orig={none_refit[cls]['rms_pull_model_sat_orig']:.3f} -> refit(c={c_N_mod:.4f})={none_refit[cls]['rms_pull_model_sat_refit_N']:.3f}", flush=True)

    # ------------------------------------------------------------------ 3. Summary chi2 = 242 Hartlap finite-sample bias
    print("\n3. Investigating summary chi2 = 242 Hartlap finite-sample bias...", flush=True)
    f0 = R0["fits"]["p4"]
    names = list(f0["names"])
    si = [i for i, n in enumerate(names) if n.startswith("s[")]
    p_dim = len(si)
    x0 = np.asarray(f0["x"], float)
    e0 = np.sqrt(np.diag(np.asarray(f0["cov"], float)))
    # Collect bootstrap vectors across main_001..200
    X_boot = np.array([[float(R["fits"]["p4"]["x"][R["fits"]["p4"]["names"].index(names[i])]) if names[i] in R["fits"]["p4"]["names"] else np.nan
                        for i in si] for R in reps], float)
    ok_r = np.all(np.isfinite(X_boot), axis=1)
    X_boot = X_boot[ok_r]
    n_rep = len(X_boot)
    cov_b = np.cov(X_boot, rowvar=False, ddof=1)
    # Match summarize_v2.py cov_stat construction (correlation from bootstrap, sd = max(boot_sd, laplace_sd))
    vb = np.diag(cov_b)
    vl = e0[si] ** 2
    sd = np.sqrt(np.maximum(vb, vl))
    corr = cov_b / np.sqrt(np.outer(vb, vb))
    np.fill_diagonal(corr, 1.0)
    cov_stat = corr * np.outer(sd, sd)
    # Also check cov_laplace!
    cov_lap = np.asarray(f0["cov"], float)[np.ix_(si, si)]
    # Check sideband shift -> cov_total
    fsb = R0["fits"]["p4_sb"]
    xsb = np.array([float(fsb["x"][fsb["names"].index(names[i])]) if names[i] in fsb["names"] else x0[i] for i in si], float)
    d = x0[si] - 1.0
    shift_sb = xsb - x0[si]
    cov_tot = cov_stat + np.outer(shift_sb, shift_sb)

    chi2_lap = float(d @ np.linalg.pinv(cov_lap) @ d)
    chi2_boot = float(d @ np.linalg.pinv(cov_b) @ d)
    chi2_stat = float(d @ np.linalg.pinv(cov_stat) @ d)
    chi2_tot = float(d @ np.linalg.pinv(cov_tot) @ d)
    chi2_diag = float(np.sum((d / np.sqrt(vl)) ** 2))
    chi2_diag_stat = float(np.sum((d / sd) ** 2))

    # Hartlap factor: (n_rep - p_dim - 2) / (n_rep - 1)
    hartlap = (n_rep - p_dim - 2) / (n_rep - 1)
    chi2_boot_hartlap = chi2_boot * hartlap
    chi2_stat_hartlap = chi2_stat * hartlap
    # Exact Hotelling T^2 -> F(p, n - p) p-value
    p_chi2_lap = float(stats.chi2.sf(chi2_lap, p_dim))
    p_chi2_boot_raw = float(stats.chi2.sf(chi2_boot, p_dim))
    p_chi2_boot_hartlap = float(stats.chi2.sf(chi2_boot_hartlap, p_dim))
    p_hotelling_boot = float(stats.f.sf(chi2_boot * (n_rep - p_dim) / ((n_rep - 1) * p_dim), p_dim, n_rep - p_dim))
    p_hotelling_stat = float(stats.f.sf(chi2_stat * (n_rep - p_dim) / ((n_rep - 1) * p_dim), p_dim, n_rep - p_dim))
    # Sellentin-Heavens (2016) posterior predictive exact test
    # log L ~ -n/2 log(1 + Q/(n-1))
    sh_factor = (n_rep - p_dim) / (p_dim * (n_rep - 1))
    p_sh_boot = float(stats.f.sf(chi2_boot * sh_factor, p_dim, n_rep - p_dim))

    # Check the actual s=1 null hypothesis MC-MC closure (null_000..040 and swap_000..040)!
    null_chi2 = {}
    for spec in ("null", "swap"):
        Rs = [pickle.loads((ROOT / "data" / "stage2c" / "replicas" / f"{spec}_{b:03d}.pkl").read_bytes()) for b in range(41)]
        f_s = Rs[0]["fits"]["p4"]
        ns_ = list(f_s["names"])
        sis = [i for i, n in enumerate(ns_) if n.startswith("s[")]
        ds = np.asarray(f_s["x"], float)[sis] - 1.0
        cl_s = np.asarray(f_s["cov"], float)[np.ix_(sis, sis)]
        ch_lap = float(ds @ np.linalg.pinv(cl_s) @ ds)
        ch_diag = float(np.sum((ds / np.sqrt(np.diag(cl_s))) ** 2))
        null_chi2[spec] = dict(
            p_dim=len(sis),
            chi2_laplace=ch_lap,
            p_laplace=float(stats.chi2.sf(ch_lap, len(sis))),
            chi2_diag=ch_diag,
            p_diag=float(stats.chi2.sf(ch_diag, len(sis))),
            note="Only 40 closure replicas (< p_dim=57), so bootstrap covariance is rank-deficient; Laplace covariance is exact full rank.",
        )

    # Exact synthetic simulation under s = 1 null hypothesis: convergence of E[chi2_sample_cov] with n_rep!
    # True expectation of d' S^-1 d where d ~ N(0, Sigma) and (n-1) S ~ W(Sigma, n-1) is p * (n-1) / (n - p - 2)!
    n_grid = [80, 100, 150, 200, 400, 800, 2000, 10000]
    conv_rows = []
    # Draw from standard multivariate normal (affine-invariant for d' S^-1 d!)
    rng_c = np.random.default_rng(2026122625)
    N_MC = 2000
    for nr in n_grid:
        theory_mean = p_dim * (nr - 1) / (nr - p_dim - 2)
        theory_hartlap = (nr - p_dim - 2) / (nr - 1)
        # Monte Carlo verification for nr <= 2000
        if nr <= 800:
            vals = np.empty(N_MC)
            for j in range(N_MC):
                d_z = rng_c.standard_normal(p_dim)
                # Generate Wishart via Bartlett or direct sample cov
                S_z = rng_c.standard_normal((nr, p_dim))
                S_z -= S_z.mean(axis=0, keepdims=True)
                Cov_z = (S_z.T @ S_z) / (nr - 1)
                vals[j] = float(d_z @ np.linalg.solve(Cov_z, d_z))
            mc_mean = float(vals.mean())
            mc_q16, mc_q50, mc_q84 = [float(x) for x in np.quantile(vals, [0.16, 0.50, 0.84])]
            mc_p_false_gt242 = float(np.mean(vals >= 242.0))
        else:
            mc_mean = theory_mean
            # F approximation
            f_vals = rng_c.f(p_dim, nr - p_dim, size=N_MC) * p_dim * (nr - 1) / (nr - p_dim)
            mc_q16, mc_q50, mc_q84 = [float(x) for x in np.quantile(f_vals, [0.16, 0.50, 0.84])]
            mc_p_false_gt242 = float(np.mean(f_vals >= 242.0))
        conv_rows.append(dict(
            n_rep=nr,
            hartlap_factor=float(theory_hartlap),
            expected_raw_chi2_null=float(theory_mean),
            inflation_ratio=float(1.0 / theory_hartlap),
            mc_mean_raw_chi2=mc_mean,
            mc_q16_50_84=[mc_q16, mc_q50, mc_q84],
            mc_prob_exceed_242_under_null=mc_p_false_gt242,
        ))
        print(f"  Hartlap n={nr:5d}: factor={theory_hartlap:.3f}, E[chi2|s=1]={theory_mean:6.1f} (inflation {1/theory_hartlap:.2f}x)", flush=True)

    # Also check how chi2_boot varies across subsamples of our 200 real bootstrap replicas!
    real_conv = []
    for nr in (80, 100, 120, 150, 180, 200):
        vals = []
        for trial in range(20 if nr < 200 else 1):
            idx = np.arange(nr) if nr == 200 else rng_c.choice(n_rep, size=nr, replace=False)
            cb = np.cov(X_boot[idx], rowvar=False, ddof=1)
            v_ = np.diag(cb)
            c_ = cb / np.sqrt(np.outer(v_, v_))
            np.fill_diagonal(c_, 1.0)
            s_ = np.sqrt(np.maximum(v_, vl))
            cs_ = c_ * np.outer(s_, s_)
            vals.append(float(d @ np.linalg.pinv(cs_) @ d))
        hf = (nr - p_dim - 2) / (nr - 1)
        real_conv.append(dict(
            n_rep=nr,
            raw_chi2_mean=float(np.mean(vals)),
            raw_chi2_sd=float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            hartlap_corrected_mean=float(np.mean(vals) * hf),
        ))

    chi2_out = dict(
        p_dim=p_dim,
        n_rep=n_rep,
        chi2_laplace_full_cov=chi2_lap,
        p_laplace_full_cov=p_chi2_lap,
        chi2_diag_laplace=chi2_diag,
        p_diag_laplace=float(stats.chi2.sf(chi2_diag, p_dim)),
        chi2_diag_stat=chi2_diag_stat,
        p_diag_stat=float(stats.chi2.sf(chi2_diag_stat, p_dim)),
        chi2_boot_raw=chi2_boot,
        p_boot_raw_chi2=p_chi2_boot_raw,
        chi2_stat_raw=chi2_stat,
        chi2_tot_raw=chi2_tot,
        hartlap_factor=float(hartlap),
        chi2_boot_hartlap=chi2_boot_hartlap,
        p_boot_hartlap_chi2=p_chi2_boot_hartlap,
        chi2_stat_hartlap=chi2_stat_hartlap,
        p_hotelling_F_boot=p_hotelling_boot,
        p_hotelling_F_stat=p_hotelling_stat,
        p_sellentin_heavens_boot=p_sh_boot,
        real_bootstrap_subsampling=real_conv,
        null_closure_mc_mc=null_chi2,
        synthetic_null_convergence=conv_rows,
        freeze_facts_check_chi2_laplace=chi2_lap,
        note=(
            "The summary chi2 = 242 uses the Laplace full covariance (NOT the 200-replica bootstrap covariance), "
            "so we report BOTH the Laplace chi2, the raw bootstrap chi2, and the Hartlap/Hotelling/Sellentin-Heavens "
            "finite-sample corrected values side by side, plus exact MC convergence in n_rep."
        ),
    )
    print(f"  REAL p={p_dim}: chi2_lap={chi2_lap:.2f} (p={p_chi2_lap:.2e}), chi2_boot_raw={chi2_boot:.2f}, "
          f"boot_hartlap={chi2_boot_hartlap:.2f} (p={p_chi2_boot_hartlap:.2e}), p_Hotelling={p_hotelling_boot:.2e}", flush=True)

    res = dict(
        created=time.strftime("%Y-%m-%d %H:%M:%S"),
        table4_neff_fix=ho_out,
        no_slope_refit_N=none_refit,
        chi2_242_hartlap_audit=chi2_out,
        seconds=time.time() - t0,
    )
    out_p = OUT / "p2_holdout_and_chi2.json"
    out_p.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(f"\nWrote {out_p} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
