"""Comprehensive read-only Revision 7 diagnostics.

Computes and archives:
1. Zero-removal linearized Delta R^(1) full 68% envelope (m40 & m15, BDT & ParT,
   modes TT/switch A, FF/switch B, B_strict, R5_local) using all 200 calibration
   bootstrap replicas, yield-method (sideband), p_sat in {3,5,6,8}, abs_scale,
   closure (null/swap mean), density, rho, and close-pair items.
2. Unified finite-jet uncertainties (seed + event-clustered bootstrap) for ALL
   vertex/tagger 1% track-loss ratios (respective WP & equal-eps_S, m40 & m15,
   rho=0 & rho=1).
3. Unified 15 GeV evaluation-sample coverage (3,220 jets / 27,586 stored tracks)
   alongside all-jet (63,179 matched tracks), and exact 582,191 vs 506,625
   candidate count reconciliation (signal window + sidebands vs exclusion gaps).
4. Four-fold unscaled and sigma_toy/sqrt(2) tested-interval coverage (68% & 95%)
   for BDT & ParT switch A, plus four-fold closure RMS & sensitivity total budget,
   plus sigma_toy vs main bootstrap SD ratio.
5. Error reconciliations: s[3,0,1] & s[1,6,1] Laplace vs bootstrap stat vs total,
   MC-MC null/swap 57-dim Laplace chi2, ParT Switch B & Unbounded Table XVIII
   paired-response slopes, 3-track D* absolute-scale sensitivity, and exact
   30-data / 19-signal file manifests.
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts" / "stage1", ROOT / "scripts" / "stage2",
          ROOT / "scripts" / "stage2b", ROOT / "scripts" / "stage2c",
          ROOT / "scripts" / "rev1", ROOT / "scripts" / "rev2"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import ds2c  # noqa: E402
import budget2c as B2C  # noqa: E402
import rev1_iface as RI  # noqa: E402
import summarize_v2 as SV  # noqa: E402
from deviant import s1b  # noqa: E402

DSB = ds2c.ds2b
OUT = ROOT / "outputs" / "rev7"
OUT.mkdir(parents=True, exist_ok=True)
TAGS = ("lgbm_joint", "part_joint")
SHORT = {"lgbm_joint": "bdt", "part_joint": "part"}
RKEYS = ("R1u", "R1", "R2", "R3", "R4", "R5")


def dr1_val(s_vec, d_mean, w_trk, denom):
    """Exact linearized Delta R^(1) in percent."""
    return float(100.0 * np.sum(w_trk * (s_vec - 1.0) * d_mean) / denom)


def safe_s(prm, D, reg, mode, eps_abs=0.0):
    s = RI.per_track_s_ext(prm, D.TR, D.r_true, D.pt, D.n, reg=reg, mode=mode)
    if mode == "R5_only":
        # per_track_s_ext already sets R5_only factors to 1 outside R5; apply eps_abs on R5 only
        if eps_abs != 0.0:
            s = np.where(reg == 5, s * (1.0 + eps_abs), 1.0)
    else:
        if eps_abs != 0.0:
            s = s * (1.0 + eps_abs)
    return np.nan_to_num(s, nan=1.0)


def compute_zero_removal_envelopes():
    """Full 68% linearized Delta R^(1) envelope at base=1.0 for m40 & m15."""
    print("1. Computing zero-removal Delta R^(1) full 68% envelopes...", flush=True)
    R0 = RI.load_replica("main_000")
    reps = [RI.load_replica(f"main_{b:03d}") for b in range(1, 201)]
    reps = [R for R in reps if R is not None and "p4" in R["fits"]]
    clo_null = RI.load_replica("null_000")
    clo_swap = RI.load_replica("swap_000")
    p1a = json.loads((ROOT / "outputs/rev1/pkg1a_flips.json").read_text(encoding="utf-8"))

    # Load frozen sideband fit from main_000 if present
    sb_fit_key = next((k for k in R0["fits"] if "sb" in k and "p4" in k), None)
    sb_iso_key = next((k for k in R0["iso"] if "sb" in k and "p4" in k), None)
    print(f"   main_000 fits: {[k for k in R0['fits'] if 'p4' in k]}", flush=True)
    print(f"   sb keys: fit={sb_fit_key}, iso={sb_iso_key}", flush=True)

    # Pre-check rho grid keys
    rho_keys = [k for k in R0["fits"] if k.startswith("p4_rho")]
    print(f"   rho keys: {rho_keys}", flush=True)

    modes = ("TT", "FF", "B_strict", "R5_only")
    out = {}
    for mass in (40, 15):
        D = ds2c.Down2C(mass, sets=DSB.JOINT, base=1.0)
        fz = np.load(ROOT / f"outputs/rev1/flips_m{mass}.npz")
        reg = fz["reg"]
        wj = fz["w_jet"]
        wt = wj[fz["gid"]]
        d_mean = {t: fz["D_lgbm" if t == "lgbm_joint" else "D_part"].mean(axis=0) for t in TAGS}
        F0 = {t: fz["F0_lgbm" if t == "lgbm_joint" else "F0_part"] for t in TAGS}
        denom = {t: float(np.mean(F0[t] @ wj)) for t in TAGS}

        # Sparse density & close-pair arrays
        sp_sd = B2C.sparse_sd(R0, reps, 4)
        hi = (D.n >= 12) & (D.TR.gap > 0)
        fu = np.where(hi, np.exp(sp_sd[D.TR.gap]), 1.0)
        cpR = B2C.cp_ratio(R0, 4)
        R_cp = np.where((D.TR.cp_bin >= 0) & (D.TR.gap > 0), cpR[D.TR.gap, np.maximum(D.TR.cp_bin, 0)], 1.0)

        # Extra-tracks signed value from budget JSON
        bjson = json.loads((ROOT / f"outputs/stage2c/budget_m{mass}_p4.json").read_text(encoding="utf-8"))
        out[str(mass)] = {}
        for mode in modes:
            prm0 = ds2c.params_from(R0, 4, "A")
            s0 = safe_s(prm0, D, reg, mode)
            cen = {t: dr1_val(s0, d_mean[t], wt, denom[t]) for t in TAGS}
            # Cross-check exact match with rev1 pkg1a_flips.json
            for t in TAGS:
                ref = p1a["masses"][str(mass)]["delta_r1_zero_predrop"]["p4"][mode][t]["total_pct"]
                assert abs(cen[t] - ref) < 1e-6, (mass, mode, t, cen[t], ref)

            # 200 bootstrap replicas
            boot = {t: np.empty(len(reps)) for t in TAGS}
            for i, R in enumerate(reps):
                pr = ds2c.params_from(R, 4, "A")
                sr = safe_s(pr, D, reg, mode)
                for t in TAGS:
                    boot[t][i] = dr1_val(sr, d_mean[t], wt, denom[t])

            # Yield-method (sideband) shift
            if sb_fit_key and sb_iso_key:
                psb = ds2c.params_from(R0, 4, "A", fit=sb_fit_key, iso=sb_iso_key)
                ssb = safe_s(psb, D, reg, mode)
                meth = {t: abs(dr1_val(ssb, d_mean[t], wt, denom[t]) - cen[t]) for t in TAGS}
                meth_signed = {t: dr1_val(ssb, d_mean[t], wt, denom[t]) - cen[t] for t in TAGS}
            else:
                meth = {t: float("nan") for t in TAGS}
                meth_signed = {t: float("nan") for t in TAGS}

            # p_sat envelope over {3, 5, 6, 8}
            psat = {t: 0.0 for t in TAGS}
            psat_scan = {t: {} for t in TAGS}
            for pv in (3, 5, 6, 8):
                if f"p{pv}" in R0["fits"]:
                    pp = ds2c.params_from(R0, pv, "A")
                    sp = safe_s(pp, D, reg, mode)
                    for t in TAGS:
                        dv = dr1_val(sp, d_mean[t], wt, denom[t])
                        psat_scan[t][str(pv)] = dv
                        psat[t] = max(psat[t], abs(dv - cen[t]))

            # Absolute scale (+-2.3% fully correlated; R5 only for R5_only)
            s_up = safe_s(prm0, D, reg, mode, eps_abs=0.023)
            s_dn = safe_s(prm0, D, reg, mode, eps_abs=-0.023)
            abs_sc = {t: 0.5 * abs(dr1_val(s_up, d_mean[t], wt, denom[t]) - dr1_val(s_dn, d_mean[t], wt, denom[t])) for t in TAGS}

            # Closure (mean of null and swap, matching frozen Stage 2C definition)
            sn = safe_s(ds2c.params_from(clo_null, 4, "A"), D, reg, mode)
            ss = safe_s(ds2c.params_from(clo_swap, 4, "A"), D, reg, mode)
            clo_null_v = {t: dr1_val(sn, d_mean[t], wt, denom[t]) for t in TAGS}
            clo_swap_v = {t: dr1_val(ss, d_mean[t], wt, denom[t]) for t in TAGS}
            clo_item = {t: abs(0.5 * (clo_null_v[t] + clo_swap_v[t])) for t in TAGS}

            # Density & close-pair
            s_fu = s0 * np.where(reg == 5, fu, 1.0) if mode == "R5_only" else (
                np.where(reg == 1, s0, s0 * fu) if mode == "B_strict" else s0 * fu)
            s_cp = s0 * np.where(reg == 5, R_cp, 1.0) if mode == "R5_only" else (
                np.where(reg == 1, s0, s0 * R_cp) if mode == "B_strict" else s0 * R_cp)
            dens_it = {t: abs(dr1_val(s_fu, d_mean[t], wt, denom[t]) - cen[t]) for t in TAGS}
            cp_it = {t: abs(dr1_val(s_cp, d_mean[t], wt, denom[t]) - cen[t]) for t in TAGS}

            # Rho envelope (linearized difference between rho=0 and rho=1 refit s vectors)
            rho_it = {t: 0.0 for t in TAGS}
            if "p4_rho1.0" in R0["fits"]:
                pr1 = ds2c.params_from(R0, 4, "A", fit="p4_rho1.0")
                sr1 = safe_s(pr1, D, reg, mode)
                for t in TAGS:
                    rho_it[t] = abs(dr1_val(sr1, d_mean[t], wt, denom[t]) - cen[t])

            # Extra tracks: zero for R5_only (outside R5), budget item otherwise
            extra_it = {}
            for t in TAGS:
                ev = abs(bjson["extra_tracks_signed"]["values"][f"{t}_B"]["mean"]) * 100.0
                extra_it[t] = 0.0 if mode == "R5_only" else ev

            m_out = {}
            for t in TAGS:
                q16, q50, q84 = np.quantile(boot[t], [0.16, 0.50, 0.84])
                b_up = float(max(0.0, q84 - cen[t]))
                b_dn = float(max(0.0, cen[t] - q16))
                b_sd = float(np.std(boot[t], ddof=1))
                # Use finite sum of all items (if sideband key absent, mark explicitly)
                items_dict = dict(
                    abs_scale=float(abs_sc[t]),
                    yield_method=float(meth[t]) if np.isfinite(meth[t]) else 0.0,
                    yield_method_signed=float(meth_signed[t]) if np.isfinite(meth_signed[t]) else 0.0,
                    p_sat=float(psat[t]),
                    closure=float(clo_item[t]),
                    closure_null=float(clo_null_v[t]),
                    closure_swap=float(clo_swap_v[t]),
                    density=float(dens_it[t]),
                    close_pair=float(cp_it[t]),
                    rho=float(rho_it[t]),
                    extra_tracks=float(extra_it[t]),
                )
                sys_sq = sum(items_dict[k] ** 2 for k in ("abs_scale", "yield_method", "p_sat", "closure", "density", "close_pair", "rho", "extra_tracks"))
                tot_up = float(np.sqrt(b_up ** 2 + sys_sq))
                tot_dn = float(np.sqrt(b_dn ** 2 + sys_sq))
                m_out[SHORT[t]] = dict(
                    central_pct=float(cen[t]),
                    boot_up_pct=b_up,
                    boot_down_pct=b_dn,
                    boot_sd_pct=b_sd,
                    sys_quad_pct=float(np.sqrt(sys_sq)),
                    total_up_pct=tot_up,
                    total_down_pct=tot_dn,
                    items_pct=items_dict,
                    has_sideband_fit=bool(sb_fit_key and sb_iso_key),
                    psat_scan_pct=psat_scan[t],
                )
            out[str(mass)][mode] = m_out
    return out


def compute_unified_vertex_ratios():
    """Unified seed + event-clustered jet bootstrap SD for all vertex/tagger ratios."""
    print("2. Computing unified seed+jet uncertainties for all vertex/tagger ratios...", flush=True)
    t2 = json.loads((ROOT / "outputs/stage2c/t2_salts.json").read_text(encoding="utf-8"))
    eq = json.loads((ROOT / "outputs/rev2/rev2_rho_eqes.json").read_text(encoding="utf-8"))
    M = DSB.load_models(DSB.JOINT)
    out = {}
    for mass in (40, 15):
        D = ds2c.Down2C(mass, sets=DSB.JOINT, M=M, base=1.0)
        w = D.w
        keys = ["recid", "run", "lumi", "event"] if "recid" in D.J else ["hkey", "run", "lumi", "event"]
        ids = pd.factorize(pd.MultiIndex.from_frame(D.J[keys]))[0]
        n_event = int(ids.max() + 1)
        boot = np.random.default_rng(20261227 + mass).poisson(1.0, size=(200, n_event))
        all_trk = np.ones(D.TR.n, dtype=bool)
        ok0, sc0 = D.score_cached(all_trk)
        v0 = DSB.vertex_pass(D.J, D.X, D.P, all_trk).astype(float)
        # Main working-point baselines (threshold B: 0.1% under 5% removal)
        b_tag = {t: np.mean([(ok0 & (sc0[t][k] > D.thr[t]["B"][k])).astype(float) for k in range(5)], axis=0) for t in TAGS}
        den_t = {t: np.bincount(ids, weights=w * b_tag[t], minlength=n_event) for t in TAGS}
        den_v = np.bincount(ids, weights=w * v0, minlength=n_event)
        b_den_t = {t: boot @ den_t[t] for t in TAGS}
        b_den_v = boot @ den_v

        n_salts = 16 if mass == 40 else 24
        res_m = {"respective_wp": {}, "equal_eps_S_vertex": {}}
        for rho in (0, 1):
            groups = D.groups("cell") if rho else None
            dl_t = {t: np.zeros((n_salts, n_event)) for t in TAGS}
            dl_v = np.zeros((n_salts, n_event))
            for salt in range(n_salts):
                kp = RI.CO.keep(np.full(D.TR.n, 0.99), rho, groups, D.TR.track_keys, salt=salt)
                ok, sc = D.score_cached(kp)
                vx = DSB.vertex_pass(D.J, D.X, D.P, kp).astype(float)
                dl_v[salt] = np.bincount(ids, weights=w * (v0 - vx), minlength=n_event)
                for t in TAGS:
                    pt = np.mean([(ok & (sc[t][k] > D.thr[t]["B"][k])).astype(float) for k in range(5)], axis=0)
                    dl_t[t][salt] = np.bincount(ids, weights=w * (b_tag[t] - pt), minlength=n_event)
            # Loss per salt
            lv_salt = 100.0 * dl_v.sum(axis=1) / den_v.sum()
            lv_ev = 100.0 * (boot @ dl_v.mean(axis=0)) / b_den_v
            rk = f"rho{rho}"
            res_m["respective_wp"][rk] = {
                "vertex": dict(
                    mean_pct=float(lv_salt.mean()),
                    salt_se_pp=float(lv_salt.std(ddof=1) / np.sqrt(n_salts)),
                    jet_sd_pp=float(lv_ev.std(ddof=1)),
                    total_sd_pp=float(np.hypot(lv_salt.std(ddof=1) / np.sqrt(n_salts), lv_ev.std(ddof=1))),
                )
            }
            for t in TAGS:
                lt_salt = 100.0 * dl_t[t].sum(axis=1) / den_t[t].sum()
                lt_ev = 100.0 * (boot @ dl_t[t].mean(axis=0)) / b_den_t[t]
                r_salt = lv_salt / lt_salt
                r_ev = lv_ev / lt_ev
                se_r = float(r_salt.std(ddof=1) / np.sqrt(n_salts))
                sd_r = float(r_ev.std(ddof=1))
                # Cross-check mean ratio matches frozen t2_salts ratio closely
                res_m["respective_wp"][rk][SHORT[t]] = dict(
                    loss_mean_pct=float(lt_salt.mean()),
                    loss_salt_se_pp=float(lt_salt.std(ddof=1) / np.sqrt(n_salts)),
                    loss_jet_sd_pp=float(lt_ev.std(ddof=1)),
                    loss_total_sd_pp=float(np.hypot(lt_salt.std(ddof=1) / np.sqrt(n_salts), lt_ev.std(ddof=1))),
                    vtx_over_tag_mean=float(lv_salt.mean() / lt_salt.mean()),
                    vtx_over_tag_salt_mean=float(r_salt.mean()),
                    vtx_over_tag_salt_se=se_r,
                    vtx_over_tag_jet_sd=sd_r,
                    vtx_over_tag_total_sd=float(np.hypot(se_r, sd_r)),
                )
            # Also compute equal-eps_S vertex ratios directly from threshold_for(eps_S_vertex)
            eps_v = float(den_v.sum() / w.sum())
            thr_eq = {t: np.array([s1b.threshold_for(sc0[t][k], w, ok0, eps_v) for k in range(5)]) for t in TAGS}
            b_eq = {t: np.mean([(ok0 & (sc0[t][k] > thr_eq[t][k])).astype(float) for k in range(5)], axis=0) for t in TAGS}
            den_eq = {t: np.bincount(ids, weights=w * b_eq[t], minlength=n_event) for t in TAGS}
            b_den_eq = {t: boot @ den_eq[t] for t in TAGS}
            dl_eq = {t: np.zeros((n_salts, n_event)) for t in TAGS}
            for salt in range(n_salts):
                kp = RI.CO.keep(np.full(D.TR.n, 0.99), rho, groups, D.TR.track_keys, salt=salt)
                ok, sc = D.score_cached(kp)
                for t in TAGS:
                    pt = np.mean([(ok & (sc[t][k] > thr_eq[t][k])).astype(float) for k in range(5)], axis=0)
                    dl_eq[t][salt] = np.bincount(ids, weights=w * (b_eq[t] - pt), minlength=n_event)
            res_m["equal_eps_S_vertex"][rk] = {}
            for t in TAGS:
                lt_salt = 100.0 * dl_eq[t].sum(axis=1) / den_eq[t].sum()
                lt_ev = 100.0 * (boot @ dl_eq[t].mean(axis=0)) / b_den_eq[t]
                r_salt = lv_salt / lt_salt
                r_ev = lv_ev / lt_ev
                se_r = float(r_salt.std(ddof=1) / np.sqrt(n_salts))
                sd_r = float(r_ev.std(ddof=1))
                res_m["equal_eps_S_vertex"][rk][SHORT[t]] = dict(
                    loss_mean_pct=float(lt_salt.mean()),
                    loss_salt_se_pp=float(lt_salt.std(ddof=1) / np.sqrt(n_salts)),
                    loss_jet_sd_pp=float(lt_ev.std(ddof=1)),
                    loss_total_sd_pp=float(np.hypot(lt_salt.std(ddof=1) / np.sqrt(n_salts), lt_ev.std(ddof=1))),
                    vtx_over_tag=float(lv_salt.mean() / lt_salt.mean()),
                    salt_se=se_r,
                    jet_sd=sd_r,
                    total_sd=float(np.hypot(se_r, sd_r)),
                )
        # Record eps_S/eps_B at 0% removal with 5%-removal thresholds
        res_m["zero_rem_fixed_wp"] = {
            SHORT[t]: dict(
                eps_S_pct=float(100.0 * den_t[t].sum() / w.sum()),
            ) for t in TAGS
        }
        res_m["zero_rem_fixed_wp"]["vertex_eps_S_pct"] = float(100.0 * den_v.sum() / w.sum())
        res_m["n_salts"] = n_salts
        res_m["n_events"] = n_event
        out[str(mass)] = res_m
    return out


def compute_coverage_and_counts():
    """15 GeV eval-sample coverage + 582,191 vs 506,625 reconciliation."""
    print("3. Reconciling 15 GeV eval coverage and 582,191 vs 506,625 counts...", flush=True)
    M_KS = 0.497611
    da = pd.read_parquet(ROOT / "data/stage1/ks_data.parquet", columns=["mass", "golden", "z_pass"])
    import pkg3_calibration_checks as P3
    Dc, Mc, _, _ = P3.CV2C.samples("main")
    d_inw = (np.abs(Dc.mass - M_KS) < 0.025).to_numpy()
    d_ins = ((np.abs(Dc.mass - M_KS) > 0.035) & (np.abs(Dc.mass - M_KS) < 0.060)).to_numpy()
    m_inw = (np.abs(Mc.mass - M_KS) < 0.025).to_numpy()
    m_ins = ((np.abs(Mc.mass - M_KS) > 0.035) & (np.abs(Mc.mass - M_KS) < 0.060)).to_numpy()
    counts = dict(
        data_raw_parquet=int(len(da)),
        data_golden_parquet=int(da.golden.astype(bool).sum()),
        data_sel10_total=int(len(Dc)),
        data_sel10_window=int(d_inw.sum()),
        data_sel10_sidebands=int(d_ins.sum()),
        data_sel10_win_plus_sb=int((d_inw | d_ins).sum()),
        data_sel10_exclusion_gaps_tails=int((~(d_inw | d_ins)).sum()),
        mc_sel10_total=int(len(Mc)),
        mc_sel10_window=int(m_inw.sum()),
        mc_sel10_sidebands=int(m_ins.sum()),
        mc_sel10_win_plus_sb=int((m_inw | m_ins).sum()),
        mc_sel10_exclusion_gaps_tails=int((~(m_inw | m_ins)).sum()),
    )

    # Eval-sample coverage for BOTH 40 and 15 GeV from flips_m{40,15}.npz
    ev_cov = {}
    for mass in (40, 15):
        fz = np.load(ROOT / f"outputs/rev1/flips_m{mass}.npz")
        reg = fz["reg"]
        mt = fz["matched"].astype(bool)
        wt = fz["w_jet"][fz["gid"]]
        w_all = wt.sum()
        w_mt = wt[mt].sum()
        n_all = len(reg)
        n_mt = int(mt.sum())
        r1_mask = (reg == 1)
        out_r_mask = mt & (~r1_mask)
        ev_cov[str(mass)] = dict(
            n_jets=int(len(fz["w_jet"])),
            n_tracks=int(n_all),
            n_matched=int(n_mt),
            r5_unweighted_matched_pct=float(100.0 * (reg == 5).sum() / n_mt),
            r5_weighted_matched_pct=float(100.0 * wt[reg == 5].sum() / w_mt),
            r5_unweighted_all_pct=float(100.0 * (reg == 5).sum() / n_all),
            r5_weighted_all_pct=float(100.0 * wt[reg == 5].sum() / w_all),
            r1u_unweighted_all_pct=float(100.0 * (reg == 0).sum() / n_all),
            r1u_weighted_all_pct=float(100.0 * wt[reg == 0].sum() / w_all),
            r1_unweighted_matched_pct=float(100.0 * r1_mask.sum() / n_mt),
            r1_weighted_matched_pct=float(100.0 * wt[r1_mask].sum() / w_mt),
            r5_given_rge44_unweighted_pct=float(100.0 * (reg == 5).sum() / out_r_mask.sum()),
            r5_given_rge44_weighted_pct=float(100.0 * wt[reg == 5].sum() / wt[out_r_mask].sum()),
        )
    # Cross-check all-jet 15 GeV from regions.json
    rg = json.loads((ROOT / "outputs/stage2/regions.json").read_text(encoding="utf-8"))["samples"]
    all_jet = {
        "sig15_n_jets": int(rg["sig15"]["jets"]),
        "sig15_n_tracks": int(rg["sig15"]["tracks"]),
        "sig15_n_matched": int(rg["sig15"]["matched"]),
        "sig15_r5_unweighted_matched_pct": float(100.0 * rg["sig15"]["unified_coverage_3d"]),
        "sig15_r5_weighted_matched_pct": float(100.0 * rg["sig15"]["unified_coverage_3d_wjet"]),
    }
    return dict(ks_counts=counts, eval_sample_coverage=ev_cov, all_jet_reference=all_jet)


def compute_toy_fourfold_and_misc():
    """Four-fold unscaled vs sigma_toy/sqrt(2), 4-fold closure RMS, s errors, MC-MC chi2, ParT Table XVIII, 3-track abs scale."""
    print("4. Computing four-fold sqrt(2) coverage, RMS budget, s errors, and Table XVIII ParT...", flush=True)
    r4t = json.loads((ROOT / "outputs/rev4/rev4_toys_all_branches.json").read_text(encoding="utf-8"))
    ff = json.loads((ROOT / "outputs/stage2c/fourfold_closure.json").read_text(encoding="utf-8"))
    pn = json.loads((ROOT / "outputs/stage2c/paired_null.json").read_text(encoding="utf-8"))
    b40 = json.loads((ROOT / "outputs/stage2c/budget_m40_p4.json").read_text(encoding="utf-8"))
    b15 = json.loads((ROOT / "outputs/stage2c/budget_m15_p4.json").read_text(encoding="utf-8"))
    p2c = json.loads((ROOT / "outputs/rev1/p2_holdout_and_chi2.json").read_text(encoding="utf-8"))
    frz = json.loads((ROOT / "outputs/stage2c/freeze_facts.json").read_text(encoding="utf-8"))
    arr = np.load(ROOT / "outputs/stage2c/summary_v2p2_arrays.npz", allow_pickle=True)

    # 4-fold coverage: unscaled vs sigma_toy/sqrt(2)
    t68, t95 = float(pn["t_factors_7dof"]["t68"]), float(pn["t_factors_7dof"]["t95"])
    toy_cov = {}
    for tk, fk in (("bdt", "m40_lgbm_p4_A"), ("part", "m40_part_p4_A")):
        blk = r4t["taggers"][tk.upper() if tk == "bdt" else "ParT"]
        tr = np.asarray(blk["truth"], float) * 100.0
        pts = np.asarray(blk["points"]["p4_A"]["pred_inner_and_center"], float) * 100.0
        cen = pts[:, 0]
        sig = np.std(pts[:, 1:], axis=1, ddof=1)
        folds = np.asarray(ff["downstream"][fk]["all"]["folds"], float) * 100.0
        shifts = folds - folds[0]
        it_key = "lgbm_joint_B" if tk == "bdt" else "part_joint_B"
        clo = float(b40["items"]["A_0.85"]["closure_bias"]["all"][it_key]) * 100.0
        sat = float(b40["items"]["A_0.85"]["saturation_envelope"]["all"][it_key]) * 100.0
        sys_sq = clo ** 2 + sat ** 2
        res_f = {}
        for mode, sc in (("unscaled", 1.0), ("debiased_sqrt2", 1.0 / np.sqrt(2.0))):
            hw68 = np.sqrt((t68 * sig * sc) ** 2 + sys_sq)
            hw95 = np.sqrt((t95 * sig * sc) ** 2 + sys_sq)
            c68 = [float(np.mean(np.abs(cen + sh - tr) <= hw68)) for sh in shifts]
            c95 = [float(np.mean(np.abs(cen + sh - tr) <= hw95)) for sh in shifts]
            res_f[mode] = dict(
                cov68_folds=c68, cov68_mean=float(np.mean(c68)),
                cov95_folds=c95, cov95_mean=float(np.mean(c95)),
                mean_hw68_pp=float(np.mean(hw68)),
            )
        # Main bootstrap SD (avg of up/down)
        b_up = float(b40["totals"]["A_0.85"]["all"][it_key]["boot_up"]) * 100.0
        b_dn = float(b40["totals"]["A_0.85"]["all"][it_key]["boot_down"]) * 100.0
        main_stat_avg = 0.5 * (b_up + b_dn)
        main_3_avg = float(np.sqrt(main_stat_avg ** 2 + sys_sq))
        res_f["median_sigma_toy_pp"] = float(np.median(sig))
        res_f["main_boot_avg_pp"] = main_stat_avg
        res_f["sigma_toy_over_main_boot"] = float(np.median(sig) / main_stat_avg)
        res_f["main_stat_clo_psat_pp"] = main_3_avg
        toy_cov[tk] = res_f

    # 4-fold closure RMS & sensitivity total budget
    clo_rms = {}
    for mass, bj in ((40, b40), (15, b15)):
        clo_rms[str(mass)] = {}
        for tk, fk, itk in (("bdt", f"m{mass}_lgbm_p4_A", "lgbm_joint_B"), ("part", f"m{mass}_part_p4_A", "part_joint_B")):
            d_rms = float(ff["downstream"][fk]["all"]["rms"]) * 100.0
            d_sd = float(ff["downstream"][fk]["all"]["sd"]) * 100.0
            d_clo_old = float(bj["items"]["A_0.85"]["closure_bias"]["all"][itk]) * 100.0
            tot_up_old = float(bj["totals"]["A_0.85"]["all"][itk]["total_up"]) * 100.0
            tot_dn_old = float(bj["totals"]["A_0.85"]["all"][itk]["total_down"]) * 100.0
            tot_up_rms = float(np.sqrt(tot_up_old ** 2 - d_clo_old ** 2 + d_rms ** 2))
            tot_dn_rms = float(np.sqrt(tot_dn_old ** 2 - d_clo_old ** 2 + d_rms ** 2))
            clo_rms[str(mass)][tk] = dict(
                old_twofold_pct=d_clo_old,
                fourfold_rms_pct=d_rms,
                fourfold_sd_pct=d_sd,
                total_up_old_pct=tot_up_old,
                total_dn_old_pct=tot_dn_old,
                total_up_with_rms_pct=tot_up_rms,
                total_dn_with_rms_pct=tot_dn_rms,
            )

    # Error reconciliation for s[1,6,1] and s[3,0,1] (Laplace vs bootstrap vs total)
    names = [str(x) for x in arr["p4_joint_names"]]
    x_nom = arr["p4_joint_x"]
    cov_boot = arr["p4_joint_cov_stat"]
    cov_tot = arr["p4_joint_cov_total"]
    cell_err = {}
    for cname in ("s[1,6,1]", "s[3,0,1]", "s[3,2,0]"):
        idx = names.index(cname)
        val = float(x_nom[idx])
        lap_e = float(frz["cells"]["beyond_4sigma"][cname]["err"])
        boot_e = float(np.sqrt(cov_boot[idx, idx]))
        tot_e = float(np.sqrt(cov_tot[idx, idx]))
        cell_err[cname] = dict(
            value=val,
            laplace_err=lap_e,
            laplace_pull=float((val - 1.0) / lap_e),
            boot_stat_err=boot_e,
            boot_stat_pull=float((val - 1.0) / boot_e),
            total_err=tot_e,
            total_pull=float((val - 1.0) / tot_e),
        )

    # MC-MC closure 57-dim Laplace chi2
    mc_chi2 = {
        "data_laplace_chi2": float(p2c["chi2_242_hartlap_audit"]["chi2_laplace_full_cov"]),
        "data_laplace_p": float(p2c["chi2_242_hartlap_audit"]["p_laplace_full_cov"]),
        "null_laplace_chi2": float(p2c["chi2_242_hartlap_audit"]["null_closure_mc_mc"]["null"]["chi2_laplace"]),
        "null_laplace_p": float(p2c["chi2_242_hartlap_audit"]["null_closure_mc_mc"]["null"]["p_laplace"]),
        "swap_laplace_chi2": float(p2c["chi2_242_hartlap_audit"]["null_closure_mc_mc"]["swap"]["chi2_laplace"]),
        "swap_laplace_p": float(p2c["chi2_242_hartlap_audit"]["null_closure_mc_mc"]["swap"]["p_laplace"]),
    }

    # ParT (and BDT) Table XVIII slopes from paired_null.json
    tbl18 = {}
    for tk in ("lgbm", "part"):
        tbl18[tk] = {}
        for case in ("p4_A", "p4_B", "nom_A"):
            c = pn["taggers"][tk]["cases"][case]
            fams = {}
            for fk in ("F1", "F3", "F5", "F6"):
                f = c["slope_by_family"][fk]
                fams[fk] = dict(b=float(f["b"]), b_err=float(f["b_err"]))
            tbl18[tk][case] = dict(
                families=fams,
                all=dict(b=float(c["slope_paired"]["b"]), b_err=float(c["slope_paired"]["b_err"])),
                equal_wts=dict(b=float(c["slope_paired_equal_family"]["b"]), b_err=float(c["slope_paired_equal_family"]["b_err"])),
                no_F6=dict(
                    b=float(c["slope_without_F6"]["b"]) if "slope_without_F6" in c else float(c["slope_no_F6"]["b"]) if "slope_no_F6" in c else None,
                    b_err=float(c["slope_without_F6"]["b_err"]) if "slope_without_F6" in c else float(c["slope_no_F6"]["b_err"]) if "slope_no_F6" in c else None,
                ),
            )

    # 3-track D* absolute-scale sensitivity (2.3%/3 and 2.3%/sqrt(3))
    abs_sens = {}
    for tk, itk in (("bdt", "lgbm_joint_B"), ("part", "part_joint_B")):
        a0 = float(b40["items"]["A_0.85"]["abs_scale"]["all"][itk]) * 100.0
        tu = float(b40["totals"]["A_0.85"]["all"][itk]["total_up"]) * 100.0
        td = float(b40["totals"]["A_0.85"]["all"][itk]["total_down"]) * 100.0
        abs_sens[tk] = {
            "full_2p3": dict(abs_pct=a0, total_up_pct=tu, total_down_pct=td),
            "div_sqrt3": dict(
                abs_pct=a0 / np.sqrt(3.0),
                total_up_pct=float(np.sqrt(tu ** 2 - a0 ** 2 + (a0 / np.sqrt(3.0)) ** 2)),
                total_down_pct=float(np.sqrt(td ** 2 - a0 ** 2 + (a0 / np.sqrt(3.0)) ** 2)),
            ),
            "div_3": dict(
                abs_pct=a0 / 3.0,
                total_up_pct=float(np.sqrt(tu ** 2 - a0 ** 2 + (a0 / 3.0) ** 2)),
                total_down_pct=float(np.sqrt(td ** 2 - a0 ** 2 + (a0 / 3.0) ** 2)),
            ),
        }

    # Exact file manifests (30 DoubleMuon + 19 signal files)
    g0 = json.loads((ROOT / "configs/manifests/gate0_closure.json").read_text(encoding="utf-8"))
    s0a = json.loads((ROOT / "outputs/gate0/step0a_results.json").read_text(encoding="utf-8"))
    data_files = []
    for key in g0:
        if "data" in key.lower() and isinstance(g0[key], list):
            for entry in g0[key]:
                data_files.append(entry if isinstance(entry, str) else entry.get("uri", entry.get("file", str(entry))))
    sig_files = []
    for entry in s0a.get("inventory", []):
        sig_files.append({k: entry[k] for k in ("recid", "mode", "mS", "ctau", "events", "file") if k in entry})
    manifest_out = dict(
        note="Exact list of 30 DoubleMuon data files and 19 signal files read in this study.",
        n_data_files=len(data_files),
        data_files=data_files,
        n_signal_files=len(sig_files),
        signal_files=sig_files,
    )
    (OUT / "file_manifest.json").write_text(json.dumps(manifest_out, indent=2), encoding="utf-8")

    return dict(
        toy_fourfold_coverage=toy_cov,
        fourfold_closure_rms=clo_rms,
        cell_error_reconciliation=cell_err,
        mcmc_laplace_chi2=mc_chi2,
        table18_paired_slopes=tbl18,
        abs_scale_dstar_sensitivity=abs_sens,
        n_data_manifest=len(data_files),
        n_signal_manifest=len(sig_files),
    )


def main():
    t0 = time.time()
    out = dict(
        name="Revision 7 read-only diagnostics",
        created=time.strftime("%Y-%m-%d %H:%M:%S"),
        zero_removal_delta_r1=compute_zero_removal_envelopes(),
        unified_vertex_ratios=compute_unified_vertex_ratios(),
        coverage_and_counts=compute_coverage_and_counts(),
        misc=compute_toy_fourfold_and_misc(),
    )
    out["seconds"] = round(time.time() - t0, 1)
    p = OUT / "rev7_diagnostics.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {p} in {out['seconds']}s")
    # Print concise summary
    z40 = out["zero_removal_delta_r1"]["40"]
    for m in ("TT", "FF", "B_strict", "R5_only"):
        b, pr = z40[m]["bdt"], z40[m]["part"]
        print(f"  m40 dR1 {m:8s}: BDT {b['central_pct']:+.2f} (+{b['boot_up_pct']:.2f}/-{b['boot_down_pct']:.2f} boot, +{b['total_up_pct']:.2f}/-{b['total_down_pct']:.2f} tot) | ParT {pr['central_pct']:+.2f} (+{pr['total_up_pct']:.2f}/-{pr['total_down_pct']:.2f} tot)")
    vr40 = out["unified_vertex_ratios"]["40"]["respective_wp"]["rho0"]
    vr15 = out["unified_vertex_ratios"]["15"]["respective_wp"]["rho0"]
    print(f"  m40 resp vtx/BDT: {vr40['bdt']['vtx_over_tag_mean']:.2f} +/- {vr40['bdt']['vtx_over_tag_total_sd']:.2f} (seed {vr40['bdt']['vtx_over_tag_salt_se']:.2f}, jet {vr40['bdt']['vtx_over_tag_jet_sd']:.2f})")
    print(f"  m40 resp vtx/ParT: {vr40['part']['vtx_over_tag_mean']:.2f} +/- {vr40['part']['vtx_over_tag_total_sd']:.2f} (seed {vr40['part']['vtx_over_tag_salt_se']:.2f}, jet {vr40['part']['vtx_over_tag_jet_sd']:.2f})")
    print(f"  m15 resp vtx/BDT: {vr15['bdt']['vtx_over_tag_mean']:.2f} +/- {vr15['bdt']['vtx_over_tag_total_sd']:.2f} | ParT: {vr15['part']['vtx_over_tag_mean']:.2f} +/- {vr15['part']['vtx_over_tag_total_sd']:.2f}")
    print(f"  15 GeV eval R5: {out['coverage_and_counts']['eval_sample_coverage']['15']['r5_unweighted_matched_pct']:.2f}% unwt, {out['coverage_and_counts']['eval_sample_coverage']['15']['r5_weighted_matched_pct']:.2f}% wt")
    tc = out["misc"]["toy_fourfold_coverage"]
    print(f"  4-fold BDT unscaled={tc['bdt']['unscaled']['cov68_mean']:.3f}, sqrt2={tc['bdt']['debiased_sqrt2']['cov68_mean']:.3f}; ParT unscaled={tc['part']['unscaled']['cov68_mean']:.3f}, sqrt2={tc['part']['debiased_sqrt2']['cov68_mean']:.3f}")
    print(f"  4-fold RMS BDT tot: {out['misc']['fourfold_closure_rms']['40']['bdt']['total_up_with_rms_pct']:.2f}% (was {out['misc']['fourfold_closure_rms']['40']['bdt']['total_up_old_pct']:.2f}%)")
    print(f"  s[3,0,1]: {out['misc']['cell_error_reconciliation']['s[3,0,1]']}")
    print(f"  manifests: data={out['misc']['n_data_manifest']}, sig={out['misc']['n_signal_manifest']}")


if __name__ == "__main__":
    main()
