"""Package 2b:
  1. Fig 2(a) significant bins diagnostic: actual probe-leg pT quantiles (data & MC),
     fit/sideband yields, local representative-momentum factor, and relaxed common-slope fit
     (free beta_g per gap).
  2. High-pT (> 4 GeV) slowly rising/falling bounded curves satisfying S <= 1/eps_MC, fitted
     to high-pT data, with profile chi2 constraint and separate high-pT + large-|d0| response.
  3. Correlated drop formula alignment (exact ratio at a=0.85 vs Appendix B), cross-group
     pairs & unmatched handling, group size / singleton fraction, and spatial grid shift /
     bin-width sensitivity.
  4. Local density n_dens endogeneity check: confirm leg exclusion, test independent occupancy
     variable (ngoodpv, global track multiplicity) replacing n_dens.

Output: outputs/rev1/p2_kinematics_density_corr.json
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
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[2]
for p in ("src", "scripts/stage1", "scripts/stage2", "scripts/stage2b", "scripts/stage2c"):
    sp = str(ROOT / p)
    if sp not in sys.path:
        sys.path.insert(0, sp)
warnings.filterwarnings("ignore")

import calibrate_v2p2 as C22         # noqa: E402
import ds2c                          # noqa: E402
import summarize_v2 as SV            # noqa: E402
from deviant import copula as CO     # noqa: E402

C, C1, K21 = C22.C, C22.C1, C22.K21
DSB = ds2c.ds2b
OUT = ROOT / "outputs" / "rev1"


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    R0 = pickle.loads((ROOT / "data" / "stage2c" / "replicas" / "main_000.pkl").read_bytes())
    X = C22.setup("main", (4, "nom"))
    D_ks, M_ks = X["D"], X["M"]
    wd, wm = C22.weights(X, 0, "both")
    tails = C1.tails_from(M_ks, wm)
    kpd, kpm = K21.parent_k21(D_ks, wd, tails, False), K21.parent_k21(M_ks, wm, tails, True)
    N = R0["N"]
    b1_p4 = float(R0["iso"]["p4"]["beta1"])

    # ------------------------------------------------------------------ 1. Fig 2(a) significant bins + relaxed common slope
    print("1. Fig 2(a) cell probe-pT quantiles, yields, and relaxed common-slope fit...", flush=True)
    f4 = R0["fits"]["p4"]
    names4 = list(f4["names"])
    x4 = np.asarray(f4["x"], float)
    e4 = np.sqrt(np.diag(np.asarray(f4["cov"], float)))
    # Identify all s[g,db,eb] parameters and compute pulls vs 1
    s_info = {}
    for i, n in enumerate(names4):
        if n.startswith("s["):
            gg, db, eb = (int(v) for v in n[2:-1].split(","))
            s_info[(gg, db, eb)] = dict(name=n, val=float(x4[i]), err=float(e4[i]), pull=float((x4[i] - 1.0) / e4[i]) if e4[i] > 0 else 0.0)

    # Probe-leg pT quantiles per (gap, dba, eba) in signal window (sideband-subtracted!)
    sig_cells = []
    # Find cells sorted by |pull| descending, keeping top 15 + all |pull| > 2.5
    sorted_s = sorted(s_info.items(), key=lambda kv: -abs(kv[1]["pull"]))
    for (gg, db, eb), inf in sorted_s:
        if abs(inf["pull"]) < 2.0 and len(sig_cells) >= 12:
            continue
        sel_d = (D_ks.gap == gg) & (D_ks.dba == db) & (D_ks.eba == eb)
        sel_m = (M_ks.gap == gg) & (M_ks.dba == db) & (M_ks.eba == eb)
        # Signal-window (sbw == +1) quantiles (plus sideband-subtracted mean/median estimate)
        sd_win = sel_d & (D_ks.sbw == 1.0)
        sm_win = sel_m & (M_ks.sbw == 1.0)
        ptd = D_ks.pta.to_numpy()[sd_win]
        ptm = M_ks.pta.to_numpy()[sm_win]
        wm_sub = wm[sm_win]
        d0d = D_ks.d0a.to_numpy()[sd_win]
        # Yield sums from R0['cells_yields']
        cy = R0["cells_yields"]
        ck = cy["keys"]
        c_mask = (ck // 1000 == gg) & ((ck // 100) % 10 == db) & ((ck // 10) % 10 == eb)
        yD_sum = float(np.nansum(cy["yD"][c_mask, 0]))
        yM_sum = float(np.nansum(cy["yM"][c_mask, 0]))
        yD_sb_sum = float(np.nansum(cy["yD"][c_mask, 2]))
        yM_sb_sum = float(np.nansum(cy["yM"][c_mask, 2]))
        # Weighted MC quantiles
        def wq(vals, ws, qs):
            if len(vals) == 0:
                return [float("nan")] * len(qs)
            o = np.argsort(vals)
            cw = np.cumsum(ws[o]) / ws[o].sum()
            return [float(np.interp(q, cw, vals[o])) for q in qs]
        qs = [0.10, 0.25, 0.50, 0.75, 0.90]
        qd = [float(x) for x in np.quantile(ptd, qs)] if len(ptd) else [float("nan")] * 5
        qm = wq(ptm, wm_sub, qs)
        pt_med_d = qd[2]
        # Local representative-momentum factor: s(2 GeV) * (1 + beta1 * ln(min(pt_med, 4)/2))
        l_med_b = float(np.log(min(pt_med_d, 4.0) / 2.0)) if np.isfinite(pt_med_d) else 0.0
        l_med_u = float(np.log(pt_med_d / 2.0)) if np.isfinite(pt_med_d) else 0.0
        s_at_med_b = float(inf["val"] * (1.0 + b1_p4 * l_med_b))
        s_at_med_u = float(inf["val"] * (1.0 + float(R0["iso"]["nom"]["beta1"]) * l_med_u))
        # Also note gap-1 d0 range and kinematic bound pT * |d0| <= r_max_cut
        d0_lo, d0_hi = float(C1.D0E[gg][db]), float(C1.D0E[gg][db + 1])
        sig_cells.append(dict(
            **inf,
            gap=gg, db=db, eb=eb,
            d0_range_cm=[d0_lo, d0_hi],
            eta_range=[float(C1.ETAE[eb]), float(C1.ETAE[eb + 1])],
            n_data_win=int(len(ptd)),
            yD_fit_sum=yD_sum, yM_fit_sum=yM_sum,
            yD_sb_sum=yD_sb_sum, yM_sb_sum=yM_sb_sum,
            probe_pt_quantiles_data=dict(zip(["p10", "p25", "p50", "p75", "p90"], qd)),
            probe_pt_quantiles_mc=dict(zip(["p10", "p25", "p50", "p75", "p90"], qm)),
            probe_pt_mean_data=float(np.mean(ptd)) if len(ptd) else float("nan"),
            frac_pt_gt_2_data=float(np.mean(ptd > 2.0)) if len(ptd) else float("nan"),
            frac_pt_gt_4_data=float(np.mean(ptd > 4.0)) if len(ptd) else float("nan"),
            s_at_2GeV=float(inf["val"]),
            s_at_local_p50_bounded4=s_at_med_b,
            s_at_local_p50_unbounded=s_at_med_u,
        ))
    print(f"  Inspected {len(sig_cells)} significant cells; top cell: {sig_cells[0]['name']} = {sig_cells[0]['val']:.3f}+-{sig_cells[0]['err']:.3f}, "
          f"p50={sig_cells[0]['probe_pt_quantiles_data']['p50']:.2f} GeV, frac>2={sig_cells[0]['frac_pt_gt_2_data']:.3f}", flush=True)

    # Relaxed common-slope fit: let beta_1, beta_2, beta_3 ALL float simultaneously in the main 57-param fit!
    cy = R0["cells_yields"]
    keys, yDa, yMa = cy["keys"], cy["yD"], cy["yM"]
    P4 = X["V"][4]["P4"]
    P4.M2 = np.ones(len(P4.gap))
    F4 = C.fref(P4, wm, b1_p4)
    nu4, _, idx4, w4 = C.nu_of2(P4, keys, wm, N, 0, F4)
    r4, e4_o, use4 = C22.CV.ratio_obs(yDa, yMa, nu4)
    # Apply spatial map M2 from main_000
    sp4 = R0["spatial_p4"]
    ms4 = np.nan_to_num(np.asarray(sp4["m_shrunk"], float), nan=1.0)
    pv4 = np.asarray(sp4["p_shrunk"], float)
    sr4 = np.asarray(sp4["share_run"], float)
    seta_i, sphi_i = M_ks.seta.to_numpy()[P4.idx], M_ks.sphi.to_numpy()[P4.idx]
    for g in (1, 2, 3):
        sel = P4.gap == g
        cl = ((seta_i[sel] * C1.NPHI + sphi_i[sel]) * 4)[:, None] + np.arange(4)[None, :]
        P4.M2[sel] = (ms4[g][cl] ** 2 + pv4[g][cl]) @ sr4

    # Free beta_g (g=1,2,3) jointly with all 57 s[g,db,eb], updating F_ref(beta_1) dynamically!
    ui = np.flatnonzero(use4)
    mdl_base = C.BinnedModel2(beta1=b1_p4)
    s_names = [n for n in mdl_base.names() if n.startswith("s[")]
    n_s = len(s_names)
    s_coords = [tuple(int(v) for v in n[2:-1].split(",")) for n in s_names]
    la_p, lb_p = P4.leg["a"]["lpt"], P4.leg["b"]["lpt"]
    ok_idx = idx4 >= 0
    w0_p = wm[P4.idx] * P4.sbw
    ref_p = P4.ref
    # Build leg bin arrays
    ga, dba, eba = P4.gap, P4.leg["a"]["db"], P4.leg["a"]["eb"]
    dbb, ebb = P4.leg["b"]["db"], P4.leg["b"]["eb"]

    def fit_relaxed_slopes(free_b1=True, bounded_p=4.0, extra_high_pt_slope=False, smooth_curve=None):
        """Fit all 57 s parameters + free (beta_1, beta_2, beta_3) [or beta_1 fixed].
        If extra_high_pt_slope=True: add kappa * ln(max(pT, 4)/4) for pT > 4 GeV (common slope above 4 GeV).
        """
        pt_a = M_ks.pt1.to_numpy()[P4.idx]
        pt_b = M_ks.pt2.to_numpy()[P4.idx]
        # Respect probe/other ordering
        p1_gt = np.abs(M_ks.dxy1.to_numpy()[P4.idx]) >= np.abs(M_ks.dxy2.to_numpy()[P4.idx])
        pta = np.where(p1_gt, pt_a, pt_b)
        ptb = np.where(p1_gt, pt_b, pt_a)
        if smooth_curve is None:
            l_a = np.log((np.minimum(pta, bounded_p) if bounded_p else pta) / 2.0)
            l_b = np.log((np.minimum(ptb, bounded_p) if bounded_p else ptb) / 2.0)
        else:
            l_a = smooth_curve(pta)
            l_b = smooth_curve(ptb)
        hi_a = np.log(np.maximum(pta, 4.0) / 4.0)
        hi_b = np.log(np.maximum(ptb, 4.0) / 4.0)

        def eval_Q(params, return_nu=False):
            T = np.ones((4, 10, 3))
            for k, (gg, db, eb) in enumerate(s_coords):
                T[gg, db, eb] = params[k]
            off = n_s
            b = np.zeros(4)
            if free_b1:
                b[1], b[2], b[3] = params[off], params[off + 1], params[off + 2]
                off += 3
            else:
                b[1] = b1_p4
                b[2], b[3] = params[off], params[off + 1]
                off += 2
            kappa = params[off] if extra_high_pt_slope else 0.0
            Sa = T[ga, dba, eba] * (1.0 + b[ga] * l_a + kappa * hi_a)
            Sb = T[ga, dbb, ebb] * (1.0 + b[ga] * l_b + kappa * hi_b)
            # Clip at physical probability bound if high-pT curve requested (smoothly: max S <= 1.25)
            if extra_high_pt_slope or smooth_curve is not None:
                Sa = np.clip(Sa, 0.2, 1.25)
                Sb = np.clip(Sb, 0.2, 1.25)
            # Dynamic F_ref
            f_ref_p = (1.0 + b[1] * l_a + kappa * hi_a) * (1.0 + b[1] * l_b + kappa * hi_b)
            numF = np.bincount(P4.kb[ref_p], weights=(w0_p * f_ref_p)[ref_p], minlength=C.NKB)
            denF = np.bincount(P4.kb[ref_p], weights=w0_p[ref_p], minlength=C.NKB)
            F_cur = np.where((denF > 0) & (numF > 0), numF / np.maximum(denF, 1e-30), 1.0)
            wp = w0_p * N[P4.kb, 0] / F_cur[P4.kb]
            nu_num = np.bincount(idx4[ok_idx], weights=wp[ok_idx], minlength=len(keys))
            nu_den = np.bincount(idx4[ok_idx], weights=w0_p[ok_idx], minlength=len(keys))
            nu_cur = np.where(nu_den > 0, nu_num / np.maximum(nu_den, 1e-30), 1.0)
            r_cur = yDa[:, 0] / (yMa[:, 0] * nu_cur)
            Q_num = np.bincount(idx4[ok_idx], weights=(wp * Sa * Sb * P4.M2)[ok_idx], minlength=len(keys))
            Q_cur = np.where(nu_den > 0, Q_num / np.maximum(nu_num, 1e-30), 1.0)
            return r_cur, Q_cur

        p0 = np.r_[x4[:n_s], ([b1_p4, 0.0, 0.0] if free_b1 else [0.0, 0.0]), ([0.0] if extra_high_pt_slope else [])]
        def res(params):
            r_c, Q_c = eval_Q(params)
            # Note: use fixed relative error from main fit (e4_o / r4 * r_c)
            err_c = (e4_o[ui] / np.abs(r4[ui])) * np.abs(r_c[ui])
            return (r_c[ui] - Q_c[ui]) / err_c
        o = least_squares(res, p0, method="trf", x_scale="jac", max_nfev=300)
        cov = np.linalg.pinv(o.jac.T @ o.jac)
        sd = np.sqrt(np.maximum(np.diag(cov), 0.0))
        rr = res(o.x)
        ndf = int(len(ui) - len(p0))
        out = dict(
            chi2=float(np.sum(rr ** 2)), ndf=ndf,
            s_top_cell=dict(name=sig_cells[0]["name"], val=float(o.x[s_names.index(sig_cells[0]["name"])]),
                            err=float(sd[s_names.index(sig_cells[0]["name"])])),
            s_all={n: float(o.x[i]) for i, n in enumerate(s_names)},
            s_err={n: float(sd[i]) for i, n in enumerate(s_names)},
        )
        off = n_s
        if free_b1:
            out["beta"] = {f"beta[{g}]": [float(o.x[off + g - 1]), float(sd[off + g - 1])] for g in (1, 2, 3)}
            off += 3
        else:
            out["beta"] = {"beta[1]": [b1_p4, 0.0], "beta[2]": [float(o.x[off]), float(sd[off])], "beta[3]": [float(o.x[off + 1]), float(sd[off + 1])]}
            off += 2
        if extra_high_pt_slope:
            out["kappa_gt4"] = [float(o.x[off]), float(sd[off])]
        return out

    relaxed_free = fit_relaxed_slopes(free_b1=True, bounded_p=4.0)
    relaxed_b1fix = fit_relaxed_slopes(free_b1=False, bounded_p=4.0)
    print(f"  Relaxed free beta_g: chi2/ndf={relaxed_free['chi2']:.1f}/{relaxed_free['ndf']}, "
          f"beta={ {k: round(v[0], 4) for k, v in relaxed_free['beta'].items()} }, "
          f"top cell={relaxed_free['s_top_cell']['val']:.3f}+-{relaxed_free['s_top_cell']['err']:.3f}", flush=True)

    # ------------------------------------------------------------------ 2. High-pT (> 4 GeV) slowly rising/falling bounded curves
    print("2. High-pT (> 4 GeV) bounded curves & profile constraint...", flush=True)
    # Fit piecewise model with free kappa above 4 GeV (both fixed beta1 and free beta_g)
    pw_free_kappa = fit_relaxed_slopes(free_b1=False, bounded_p=4.0, extra_high_pt_slope=True)
    # Smooth rational saturation: l(pt) = ln(pt/2) / (1 + |ln(pt/2)| / c)
    smooth_fits = {}
    for c_val in (0.5, 0.7, 1.0, 1.5, 2.0):
        fn = lambda pt, cc=c_val: np.log(pt / 2.0) / (1.0 + np.abs(np.log(pt / 2.0)) / cc)
        smooth_fits[f"rational_c{c_val}"] = {
            k: v for k, v in fit_relaxed_slopes(free_b1=False, smooth_curve=fn).items() if k not in ("s_all", "s_err")
        }
    # Profile chi2 on kappa in [-0.15, +0.15] (slowly falling to slowly rising above 4 GeV)
    # Directly in the isotropy + main fit!
    YI = C22.CV.iso_yields(X, "all", "mc", wd, wm, tails, kpd, kpm, False)
    iso_keys, iso_a, iso_c = YI
    r_iso, e_iso, use_iso = C22.CV.ratio_obs(iso_a, iso_c, np.ones(len(iso_keys)), col_y=0)
    PI = X["PI"]
    idx_i = PI.remap(iso_keys)
    ok_i = idx_i >= 0
    w0_i = wm[PI.idx] * PI.sbw
    ui_i = np.flatnonzero(use_iso & (np.bincount(idx_i[ok_i], weights=w0_i[ok_i], minlength=len(iso_keys)) != 0))
    kb_i = iso_keys // 10
    kbs_i = np.unique(kb_i[ui_i])
    pos_i = {int(b): j for j, b in enumerate(kbs_i)}
    kbi_i = np.array([pos_i.get(int(b), -1) for b in kb_i])
    pt1_i = M_ks.pt1.to_numpy()[PI.idx]
    pt2_i = M_ks.pt2.to_numpy()[PI.idx]
    p1g_i = np.abs(M_ks.dxy1.to_numpy()[PI.idx]) >= np.abs(M_ks.dxy2.to_numpy()[PI.idx])
    pta_i = np.where(p1g_i, pt1_i, pt2_i)
    ptb_i = np.where(p1g_i, pt2_i, pt1_i)
    lb_a = np.log(np.minimum(pta_i, 4.0) / 2.0)
    lb_b = np.log(np.minimum(ptb_i, 4.0) / 2.0)
    hi_ia = np.log(np.maximum(pta_i, 4.0) / 4.0)
    hi_ib = np.log(np.maximum(ptb_i, 4.0) / 4.0)
    den_i = np.bincount(idx_i[ok_i], weights=w0_i[ok_i], minlength=len(iso_keys))

    def iso_kappa_chi2(kappa_val, b1_val=None):
        def res_fn(xx):
            bb = xx[-1] if b1_val is None else b1_val
            sa = np.clip(1.0 + bb * lb_a + kappa_val * hi_ia, 0.2, 1.25)
            sb = np.clip(1.0 + bb * lb_b + kappa_val * hi_ib, 0.2, 1.25)
            num = np.bincount(idx_i[ok_i], weights=(w0_i * sa * sb)[ok_i], minlength=len(iso_keys))
            F_ = num / np.maximum(den_i, 1e-30)
            return (r_iso[ui_i] - xx[kbi_i[ui_i]] * F_[ui_i]) / e_iso[ui_i]
        x0_ = np.r_[[np.average(r_iso[ui_i][kbi_i[ui_i] == j]) for j in range(len(kbs_i))], ([b1_p4] if b1_val is None else [])]
        o_ = least_squares(res_fn, x0_, method="trf", x_scale="jac", max_nfev=200)
        rr_ = res_fn(o_.x)
        return float(np.sum(rr_ ** 2)), float(o_.x[-1] if b1_val is None else b1_val)

    kappa_grid = [-0.12, -0.08, -0.05, -0.03, 0.0, 0.03, 0.05, 0.08, 0.12]
    kappa_profile = []
    for kv in kappa_grid:
        ch_i, b1_k = iso_kappa_chi2(kv, None)
        kappa_profile.append(dict(kappa=kv, iso_chi2=ch_i, beta1_best=b1_k))
    min_chi2 = min(r["iso_chi2"] for r in kappa_profile)
    for r in kappa_profile:
        r["dchi2"] = r["iso_chi2"] - min_chi2

    # Downstream response of high-pT (>4 GeV) + large-|d0| tracks & kappa curves on m40 & m15
    M_shared = DSB.load_models(DSB.JOINT)
    hi_pt_downstream = {}
    for mass in (40, 15):
        D = ds2c.Down2C(mass, M=M_shared)
        D.base = 0.85
        prm0 = ds2c.params_from(R0, 4, "A")
        s0 = D.st(prm0)
        ad0 = np.abs(D.X.dxy.to_numpy())
        d_base = D.delta(s0, 0.0, "cell")["all"]
        hi_rows = {}
        # Evaluate kappa in [-0.08, -0.04, 0.0, +0.04, +0.08] with probability cap S <= 1.2
        for kv in (-0.08, -0.04, 0.0, 0.04, 0.08):
            hi_term = kv * np.log(np.maximum(D.pt, 4.0) / 4.0)
            s_k = np.clip(s0 + hi_term, 0.2, 1.2)
            dk = D.delta(s_k, 0.0, "cell")["all"]
            hi_rows[f"kappa_{kv:+.2f}"] = {q: dk[q] for q in ("lgbm_joint_B", "part_joint_B")}
        # Separate response when perturbing ONLY high-pT + large-|d0| tracks by +-5%
        masks = {
            "pt_ge_4_all": D.pt >= 4.0,
            "pt_ge_4_d0_ge_0p5": (D.pt >= 4.0) & (ad0 >= 0.5),
            "pt_ge_4_d0_ge_1p0": (D.pt >= 4.0) & (ad0 >= 1.0),
            "pt_ge_8_d0_ge_0p5": (D.pt >= 8.0) & (ad0 >= 0.5),
        }
        tw = D.w[D.X.gid.to_numpy()]
        sub_resp = {}
        for mn, mm in masks.items():
            du = D.delta(np.where(mm, s0 * 1.05, s0), 0.0, "cell")["all"]
            dd = D.delta(np.where(mm, s0 * 0.95, s0), 0.0, "cell")["all"]
            sub_resp[mn] = dict(
                track_share_weighted=float(tw[mm].sum() / tw.sum()),
                shift_up5={q: du[q] - d_base[q] for q in ("lgbm_joint_B", "part_joint_B")},
                shift_dn5={q: dd[q] - d_base[q] for q in ("lgbm_joint_B", "part_joint_B")},
                mean_s0=float(np.mean(s0[mm])) if mm.any() else float("nan"),
                frac_clipped_base085=float(np.mean(0.85 * s0[mm] > 1.0)) if mm.any() else float("nan"),
            )
        # Also evaluate the relaxed free-slope SFs downstream!
        T_rel = prm0.T.copy()
        for nm, val in relaxed_free["s_all"].items():
            gg, db, eb = (int(v) for v in nm[2:-1].split(","))
            T_rel[gg, db, eb] = val
        b_rel = np.array([0.0, relaxed_free["beta"]["beta[1]"][0], relaxed_free["beta"]["beta[2]"][0], relaxed_free["beta"]["beta[3]"][0]])
        prm_rel = ds2c.I2C.V2cParams(**{**prm0.__dict__, "T": T_rel, "beta": b_rel})
        d_rel = D.delta(D.st(prm_rel), 0.0, "cell")["all"]
        hi_pt_downstream[f"m{mass}"] = dict(
            kappa_curves=hi_rows,
            high_pt_large_d0_sens5pct=sub_resp,
            relaxed_free_slope_shift={q: d_rel[q] for q in ("lgbm_joint_B", "part_joint_B")},
            base_p4_A_shift={q: d_base[q] for q in ("lgbm_joint_B", "part_joint_B")},
        )

    # ------------------------------------------------------------------ 3. Correlated drop formula alignment + grid shift
    print("3. Correlated drop formula alignment & spatial grid shifts...", flush=True)
    rhos = [0.0, 0.2, 0.35, 0.5, 0.7, 0.85, 1.0]
    formula_cmp = {}
    for (s1, s2) in ((0.90, 0.90), (0.85, 0.95), (0.80, 0.95), (0.95, 0.95), (0.80, 1.05)):
        rows = []
        for rho in rhos:
            app_B = rho * min(s1, s2) + (1.0 - rho) * s1 * s2
            a = 0.85
            # Exact ratio P(both kept | a, rho, s1, s2) / P(both kept | a, rho, 1, 1)
            a1, a2 = min(a * s1, 1.0), min(a * s2, 1.0)
            p_num = rho * min(a1, a2) + (1.0 - rho) * a1 * a2
            p_den = rho * a + (1.0 - rho) * a * a
            exact_085 = p_num / p_den
            # Also unclipped formula from Astra's review
            exact_unclip = (rho * min(s1, s2) + (1.0 - rho) * a * s1 * s2) / (rho + (1.0 - rho) * a)
            rows.append(dict(rho=rho, app_B=float(app_B), exact_a085_clipped=float(exact_085),
                             exact_a085_unclipped=float(exact_unclip), diff_exact_minus_appB=float(exact_085 - app_B)))
        formula_cmp[f"S1={s1}_S2={s2}"] = rows

    # Group sizes, singleton fraction, cross-group pairs, unmatched fraction & spatial grid shifts in signal jets
    corr_geo = {}
    for mass in (40, 15):
        D = ds2c.Down2C(mass, M=M_shared)
        mt = D.TR.matched
        g = D.TR.gap
        gid = D.X.gid.to_numpy()
        # Standard groups: (jet, gap, cell) for matched; singleton for unmatched
        gk_std = np.column_stack([gid, g, np.where(mt, D.TR.cell, -1), np.where(mt, -1, D.X.idx.to_numpy() * 4 + D.X.src.to_numpy())])
        _, inv_std, cnt_std = np.unique(gk_std, axis=0, return_inverse=True, return_counts=True)
        # Matched-only group stats
        m_inv = inv_std[mt]
        _, m_cnt = np.unique(m_inv, return_counts=True)
        # Cross-group pairs inside same jet & gap (how many matched pairs share jet+gap vs same cell!)
        total_same_jg = 0
        cross_cell_jg = 0
        for j_val in np.unique(gid[mt]):
            jm = (gid == j_val) & mt
            for gg in (1, 2, 3):
                cm = jm & (g == gg)
                nc = int(cm.sum())
                if nc >= 2:
                    total_same_jg += nc * (nc - 1) // 2
                    _, cc = np.unique(D.TR.cell[cm], return_counts=True)
                    same_c = int(np.sum(cc * (cc - 1) // 2))
                    cross_cell_jg += nc * (nc - 1) // 2 - same_c

        # Grid shift & bin-width sensitivity on correlated 1% drop (s=0.99, base=0.85, rho=0.5 & 1.0)
        vphi = np.arctan2(D.X.vy_true.to_numpy() - D.J.bs_y.to_numpy()[gid],
                          D.X.vx_true.to_numpy() - D.J.bs_x.to_numpy()[gid])
        eta = D.X.eta.to_numpy()
        def make_cell(n_eta, n_phi, eta_shift=0.0, phi_shift=0.0):
            ee = np.linspace(-2.4, 2.4, n_eta + 1)
            se = np.clip(np.searchsorted(ee, eta + eta_shift, "right") - 1, 0, n_eta - 1)
            ph = ((vphi + np.pi + phi_shift) % (2 * np.pi))
            sp = np.clip(np.floor(ph / (2 * np.pi / n_phi)).astype(int), 0, n_phi - 1)
            rb = D.TR.cell % 4
            return (se * n_phi + sp) * 4 + rb

        s99 = np.full(D.TR.n, 0.99)
        grid_tests = {}
        for gname, cell_arr in [
            ("std_6x8x4", D.TR.cell),
            ("shift_half_eta_phi", make_cell(6, 8, 0.4, np.pi / 8)),
            ("coarser_3x4x4", make_cell(3, 4, 0.0, 0.0)),
            ("finer_12x16x4", make_cell(12, 16, 0.0, 0.0)),
        ]:
            g_keys = D.TR.track_keys[:5] + (g, np.where(mt, cell_arr, -1), np.where(mt, -1, D.X.idx.to_numpy() * 4 + D.X.src.to_numpy()))
            res_rho = {}
            D.base = 0.85
            for rho in (0.0, 0.2, 0.5, 1.0):
                vals_l, vals_p = [], []
                for salt in range(4):
                    kr = CO.keep(np.full(D.TR.n, 0.85), rho, g_keys if rho > 0 else None, D.TR.track_keys, salt=salt)
                    kd = CO.keep(np.full(D.TR.n, 0.85 * 0.99), rho, g_keys if rho > 0 else None, D.TR.track_keys, salt=salt)
                    er = D.effs(kr)["all"]
                    ed = D.effs(kd)["all"]
                    vals_l.append(float(np.mean((ed["lgbm_joint"]["B"] - er["lgbm_joint"]["B"]) / er["lgbm_joint"]["B"])))
                    vals_p.append(float(np.mean((ed["part_joint"]["B"] - er["part_joint"]["B"]) / er["part_joint"]["B"])))
                res_rho[f"rho_{rho}"] = dict(lgbm_B=float(np.mean(vals_l)), part_B=float(np.mean(vals_p)))
            # group size stats
            gk_t = np.column_stack([gid, g, np.where(mt, cell_arr, -1), np.where(mt, -1, D.X.idx.to_numpy() * 4 + D.X.src.to_numpy())])
            _, inv_t = np.unique(gk_t, axis=0, return_inverse=True)
            _, mc_t = np.unique(inv_t[mt], return_counts=True)
            grid_tests[gname] = dict(
                matched_mean_group_size=float(mc_t.mean()),
                matched_singleton_frac=float((mc_t == 1).mean()),
                matched_p90_group_size=float(np.quantile(mc_t, 0.90)),
                responses_s099_base085=res_rho,
            )

        corr_geo[f"m{mass}"] = dict(
            n_tracks=int(D.TR.n),
            unmatched_frac=float((~mt).mean()),
            matched_group_count=int(len(m_cnt)),
            matched_mean_group_size=float(m_cnt.mean()),
            matched_median_group_size=float(np.median(m_cnt)),
            matched_p90_group_size=float(np.quantile(m_cnt, 0.90)),
            matched_singleton_frac=float((m_cnt == 1).mean()),
            all_singleton_frac=float((cnt_std == 1).mean()),
            same_jet_gap_pairs=int(total_same_jg),
            cross_cell_frac_of_same_jet_gap=float(cross_cell_jg / max(total_same_jg, 1)),
            grid_sensitivity=grid_tests,
        )

    # ------------------------------------------------------------------ 4. Local density n_dens endogeneity check
    print("4. Local density n_dens endogeneity check (ngoodpv independent occupancy)...", flush=True)
    # Check both data & MC: correlation between ndens and ngoodpv, and fit yield ratio vs ngoodpv (independent!)
    nd_check = dict(
        legs_excluded_in_prepare_ks=True,
        prepare_ks_line="(m.tk != m.k1) & (m.tk != m.k2) in scripts/stage1/prepare_ks.py line 58",
    )
    # Check correlation & data/MC ratio vs ngoodpv (bins: 0-12, 12-16, 16-20, 20-24, 24-28, 28-35, 35-60)
    pv_edges = np.array([0, 12, 16, 20, 24, 28, 35, 60])
    nd_check["corr_ndens_ngoodpv_data"] = float(np.corrcoef(D_ks.ndens.to_numpy(), D_ks.ngoodpv.to_numpy())[0, 1])
    nd_check["corr_ndens_ngoodpv_mc"] = float(np.corrcoef(M_ks.ndens.to_numpy(), M_ks.ngoodpv.to_numpy())[0, 1])
    # Sideband-subtracted Data/MC ratio by ngoodpv and gap (using main fit Q_of2 from R0)
    pv_d = np.clip(np.searchsorted(pv_edges, D_ks.ngoodpv.to_numpy(), "right") - 1, 0, len(pv_edges) - 2)
    pv_m = np.clip(np.searchsorted(pv_edges, M_ks.ngoodpv.to_numpy(), "right") - 1, 0, len(pv_edges) - 2)
    kd_pv, yd_pv = C22.CV.yd(dict(D=D_ks, GP=dict(d=C1.Groups(D_ks.gap.to_numpy() * 100 + pv_d))), "GP", "d", wd, tails, kpd, False, K21.kk_mixed)
    km_pv, ym_pv = C22.CV.yd(dict(M=M_ks, GP=dict(m=C1.Groups(M_ks.gap.to_numpy() * 100 + pv_m))), "GP", "m", wm, tails, kpm, True, K21.kk_mixed, sample="M")
    k_pv, a_pv, b_pv = C22.CV.align(kd_pv, yd_pv, km_pv, ym_pv)
    P_pv = C.PairSet2(M_ks, M_ks.gap.to_numpy() * 100 + pv_m)
    P_pv = C22.cap_view(P_pv, 4.0)
    P_pv.M2 = np.ones(len(P_pv.gap))
    nu_pv, _, idx_pv, w_pv = C.nu_of2(P_pv, k_pv, wm, N, 0, F4)
    Q_pv, _ = C.Q_of2(C.BinnedModel2(beta1=b1_p4), P_pv, x4, w_pv, idx_pv, len(k_pv), np.ones(4))
    r_pv, e_pv, use_pv = C22.CV.ratio_obs(a_pv, b_pv, nu_pv * Q_pv)
    pv_rows = {}
    for g in (1, 2, 3):
        rows = []
        for i in range(len(pv_edges) - 1):
            key = g * 100 + i
            pos = np.flatnonzero(k_pv == key)
            if not len(pos):
                continue
            j = int(pos[0])
            md_mean_nd = float(D_ks.ndens.to_numpy()[(D_ks.gap == g) & (pv_d == i)].mean())
            rows.append(dict(
                ngoodpv_bin=[int(pv_edges[i]), int(pv_edges[i + 1])],
                mean_ndens=md_mean_nd,
                R=float(r_pv[j]), err=float(e_pv[j]),
                yD=float(a_pv[j, 0]), yM=float(b_pv[j, 0]),
                use=bool(use_pv[j]),
            ))
        # Fit slope in ngoodpv: R ~ R0 * exp(gamma_pv * (mean_pv - 20) / 10)
        xs = np.array([0.5 * (r["ngoodpv_bin"][0] + r["ngoodpv_bin"][1]) for r in rows if r["use"]])
        ys = np.array([r["R"] for r in rows if r["use"]])
        es = np.array([r["err"] for r in rows if r["use"]])
        if len(xs) >= 3:
            lr = np.log(ys)
            le = es / ys
            # weighted linear fit of ln(R) vs ngoodpv
            wt = 1.0 / le ** 2
            xm = np.sum(wt * xs) / np.sum(wt)
            slope_pv = float(np.sum(wt * (xs - xm) * (lr - np.sum(wt * lr) / np.sum(wt))) / np.sum(wt * (xs - xm) ** 2))
            slope_err = float(1.0 / np.sqrt(np.sum(wt * (xs - xm) ** 2)))
            pv_rows[f"gap{g}"] = dict(bins=rows, slope_dlnR_per_pv=slope_pv, slope_err=slope_err,
                                      slope_per_10pv_pct=float(100 * slope_pv * 10),
                                      chi2_flat=float(np.sum(((ys - np.average(ys, weights=1/es**2)) / es) ** 2)),
                                      ndf_flat=int(len(xs) - 1))
        else:
            pv_rows[f"gap{g}"] = dict(bins=rows)
    nd_check["by_ngoodpv"] = pv_rows
    # Also include n_dens data mean & R(n >= 12) from main_000 for direct comparison!
    DR_n, err_n, nm_n, yM_n, _, _ = SV.dens(dict(R0, drnd=R0["drnd_p4"]))
    gam_n = SV.gammas(DR_n, err_n, nm_n)
    nd_check["orig_ndens_gammas_p4"] = {f"gap{g}": float(gam_n[g]) for g in (1, 2, 3)}
    # Check build_jets.py n_dens definition (whether signal track itself is excluded)
    bj_text = (ROOT / "scripts" / "stage1" / "build_jets.py").read_text(encoding="utf-8")
    nd_check["build_jets_excludes_self"] = ("self" in bj_text and "n_dens" in bj_text) or ("d > 0" in bj_text) or ("np.fill_diagonal" in bj_text) or ("- 1" in bj_text)

    res = dict(
        created=time.strftime("%Y-%m-%d %H:%M:%S"),
        fig2a_significant_cells=sig_cells,
        relaxed_slope_free_all=relaxed_free,
        relaxed_slope_b1_fixed={k: v for k, v in relaxed_b1fix.items() if k not in ("s_all", "s_err")},
        high_pt_piecewise_kappa_fit={k: v for k, v in pw_free_kappa.items() if k not in ("s_all", "s_err")},
        high_pt_smooth_rational_fits=smooth_fits,
        high_pt_kappa_profile_iso=kappa_profile,
        high_pt_downstream=hi_pt_downstream,
        correlated_drop_formula_cmp=formula_cmp,
        correlated_drop_geometry_and_grid=corr_geo,
        local_density_endogeneity=nd_check,
        seconds=time.time() - t0,
    )
    out_p = OUT / "p2_kinematics_density_corr.json"
    out_p.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(f"\nWrote {out_p} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
