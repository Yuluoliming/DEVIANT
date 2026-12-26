"""Package 1b: R1/R1u 4-combination switches + R5-only diagnostic (with paired bootstrap
uncertainties), fixed primary threshold 0/5/10/15% pre-drop full scan (bkg eff, signal denom
eff, drop response, full 5/10/15% budgets, all/matched/flip-weighted truncation shares, 0%
one-sided & derivative), 2D yield-model x saturation-momentum matrix + interaction term, and
absolute-scale response coefficient d ln(eps_S) / d(eps_abs).

Reuses outputs/rev1/p1_loo_arrays_m{40,15}.npz for flip-weighted truncation shares and
Delta R^(1) at base 1.0 (0% pre-drop).

Output: outputs/rev1/p1_switches_predrop.json
"""
from __future__ import annotations

import json
import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in ("src", "scripts/stage1", "scripts/stage2", "scripts/stage2b", "scripts/stage2c"):
    sp = str(ROOT / p)
    if sp not in sys.path:
        sys.path.insert(0, sp)
warnings.filterwarnings("ignore")

import budget2c as BC                # noqa: E402
import ds2c                          # noqa: E402
from deviant import calib2 as C2     # noqa: E402
from deviant import iface2c as I2C   # noqa: E402
from deviant import s2b              # noqa: E402

DSB = ds2c.ds2b
OUT = ROOT / "outputs" / "rev1"
QK = ["lgbm_joint_B", "part_joint_B", "lgbm_joint_S", "part_joint_S"]
VIEWS = ("all", "ct10", "ct100")


def custom_s(D, prm, mode):
    """Per-track scale factor for switch combinations & R5-only diagnostic:
      A_TT:            frozen switch A (R1 slope ON, R1u slope ON)
      TF_R1on_R1uoff:  R1 slope ON (all R1 factors ON), R1u set to 1
      FT_R1off_R1uon:  R1 slope OFF (keep R1 binned/map/dens), R1u slope ON
      FF_B_frozen:     frozen switch B (R1 slope OFF, keep R1 binned/map/dens, R1u set to 1)
      R1_all_off_R1u_on:  all R1 factors set to 1, R1u slope ON
      R1_all_off_R1u_off: all R1 and R1u set to 1 (only r >= 4.4 matched corrected)
      R5_only:         only tracks in R5 (3D supported) get s; all others set to 1
      R5_only_slopeA:  only tracks in R5 get full s; all others get 1 (same as R5_only)
    Note: eps_abs is applied ONLY to corrected tracks in the diagnostic modes unless specified!
    Wait: for clean switch comparison matching frozen A/B, eps_abs=0 in R0 unless computing items.
    """
    g = D.TR.gap
    l = I2C.lnpt(D.pt, prm.p)
    inner = D.TR.matched & (np.nan_to_num(D.r_true, nan=0.0) < 4.4)
    unmatched = ~D.TR.matched

    # Base matched factor (with or without slope on inner R1)
    s_m = prm.T[g, D.TR.db, D.TR.eb].copy()
    slope = 1.0 + prm.beta[g] * l
    if mode in ("FT_R1off_R1uon", "FF_B_frozen"):
        slope = np.where(inner, 1.0, slope)
    s_m = s_m * slope
    if prm.m is not None:
        s_m = s_m * prm.m[g, D.TR.cell % 192]
    if prm.dens is not None:
        Dd = prm.dens
        i = np.clip(np.searchsorted(I2C.NDE, D.n, side="right") - 1, 0, len(I2C.NDE) - 2)
        lo = Dd["f"][g, np.minimum(i, I2C.I_1012)]
        hi = Dd["f"][g, I2C.I_1012] * np.exp(Dd["gamma"][g] * (D.n - Dd["n_anchor"][g]) / 2)
        if prm.sparse is not None:
            hi = hi * prm.sparse[g]
        s_m = s_m * np.where(D.n >= I2C.N_SPARSE, hi, lo)

    unm_slope = 1.0 + prm.beta[1] * l
    if mode in ("A_TT", "FT_R1off_R1uon", "R1_all_off_R1u_on"):
        s = np.where(unmatched, unm_slope, s_m)
    else:
        s = np.where(unmatched, 1.0, s_m)

    if mode in ("R1_all_off_R1u_on", "R1_all_off_R1u_off"):
        s = np.where(inner, 1.0, s)
    elif mode == "R5_only":
        s = np.where(D._reg == 5, s, 1.0)
    elif mode == "R5_only_with_r44_unm_epsabs":
        # same as R5_only, eps_abs applied on every track below
        s = np.where(D._reg == 5, s, 1.0)
    return s * (1.0 + prm.eps_abs)


SWITCH_MODES = [
    "A_TT",
    "TF_R1on_R1uoff",
    "FT_R1off_R1uon",
    "FF_B_frozen",
    "R1_all_off_R1u_on",
    "R1_all_off_R1u_off",
    "R5_only",
]


def q3(arr):
    a = np.asarray(arr, float)
    a = a[np.isfinite(a)]
    return [float(x) for x in np.quantile(a, [0.16, 0.5, 0.84])] if len(a) else [np.nan] * 3


def compute_trunc_shares(base, s, D, loo_npz):
    """Report fraction of all tracks, matched tracks, AND flip-weighted share triggering base*s > 1."""
    clip = (base * s) > 1.0
    w_t = D.w[D.X.gid.to_numpy()]
    mt = D.TR.matched
    out = dict(
        all_tracks_unweighted=float(np.mean(clip)),
        all_tracks_weighted=float(w_t[clip].sum() / w_t.sum()),
        matched_tracks_weighted=float(w_t[clip & mt].sum() / w_t[mt].sum()),
        disp_tracks_weighted=float(w_t[clip & mt & (np.nan_to_num(D.r_true, nan=0.0) >= 4.4)].sum() /
                                   w_t[mt & (np.nan_to_num(D.r_true, nan=0.0) >= 4.4)].sum()),
    )
    if loo_npz is not None:
        for mk, key in (("lgbm_joint", "D_lgbm"), ("part_joint", "D_part")):
            abs_d = np.mean(np.abs(loo_npz[key].astype(np.float64)), axis=0)
            out[f"flip_weighted_{mk}"] = float((w_t[clip] * abs_d[clip]).sum() / (w_t * abs_d).sum())
            # Also signed net fraction
            net_d = np.mean(loo_npz[key].astype(np.float64), axis=0)
            den_n = float((w_t * net_d).sum())
            out[f"net_flip_weighted_{mk}"] = float((w_t[clip] * net_d[clip]).sum() / den_n) if abs(den_n) > 1e-12 else np.nan
            # Delta s clipped fraction
            excess = np.maximum(base * s - 1.0, 0.0)
            ds_abs = np.abs(s - 1.0)
            out[f"flip_weighted_ds_excess_{mk}"] = float((w_t * excess * abs_d).sum() / max((w_t * ds_abs * abs_d).sum(), 1e-12))
    return out


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    R0 = pickle.loads((ROOT / "data" / "stage2c" / "replicas" / "main_000.pkl").read_bytes())
    reps = [pickle.loads((ROOT / "data" / "stage2c" / "replicas" / f"main_{b:03d}.pkl").read_bytes()) for b in range(1, 201)]
    clo = {k: pickle.loads((ROOT / "data" / "stage2c" / "replicas" / f"{k}_000.pkl").read_bytes()) for k in ("null", "swap")}
    E4 = json.loads((ROOT / "outputs" / "stage2b" / "extra_tracks.json").read_text(encoding="utf-8"))
    Jf, _ = s2b.interface()
    G_std = np.load(ROOT / Jf["validity_region"]["file"])
    H2_std, H3_std = G_std["H2_sel10"], G_std["H3_sel10"]

    M_shared = DSB.load_models(DSB.JOINT)
    # Load LO eval background ONCE for fixed-threshold background efficiency scan
    print("Loading LO eval background...", flush=True)
    Dbkg = ds2c.Down2C(40, M=M_shared, sample="lo_eval")

    result = dict(
        created=time.strftime("%Y-%m-%d %H:%M:%S"),
        masses={},
        bkg_eff_predrop={},
    )

    # Pre-drop background efficiency at fixed primary thresholds (eps_B = 1e-3 defined at base = 0.95! Wait: check Stage 2B threshold!)
    # Let's check actual background efficiency at base = 1.00, 0.95, 0.90, 0.85 for m40 & m15 thresholds (they share eps_B=1e-3)
    for base in (1.00, 0.95, 0.90, 0.85):
        Dbkg.base = base
        keep_b = Dbkg.keepmask(np.ones(Dbkg.TR.n))
        ok_b, S_b = DSB.score(Dbkg.M, Dbkg.J, Dbkg.X, Dbkg.P, keep_b)
        wb = Dbkg.w
        eb = {}
        for m in DSB.JOINT:
            e_vals = [float(np.sum(wb * (ok_b & (S_b[m][k] > Dbkg.thr[m]["B"][k]))) / wb.sum()) for k in range(5)]
            eb[m] = dict(mean=float(np.mean(e_vals)), seed_sd=float(np.std(e_vals, ddof=1)))
        result["bkg_eff_predrop"][f"base_{base:.2f}"] = dict(
            usable_frac=float(np.sum(wb * ok_b) / wb.sum()),
            eps_B=eb,
        )
        print(f"  bkg base {base:.2f}: usable={result['bkg_eff_predrop'][f'base_{base:.2f}']['usable_frac']:.5f}, "
              f"lgbm={eb['lgbm_joint']['mean']:.3e}, part={eb['part_joint']['mean']:.3e}", flush=True)
    del Dbkg

    for mass in (40, 15):
        tm = time.time()
        print(f"\n=== Mass {mass} GeV ===", flush=True)
        D = ds2c.Down2C(mass, M=M_shared)
        mt = D.TR.matched
        reg = C2.region_of(
            np.where(mt, D.X.r.to_numpy(), np.nan),
            np.abs(D.X.dxy_true.to_numpy()),
            D.X.pt_true.to_numpy(),
            mt, H2_std, H3_std,
        ).astype(int)
        reg[~mt] = 0
        D._reg = reg

        loo_path = OUT / f"p1_loo_arrays_m{mass}.npz"
        loo_npz = np.load(loo_path) if loo_path.exists() else None
        prm0_A = ds2c.params_from(R0, 4, "A")
        prm0_B = ds2c.params_from(R0, 4, "B")
        sp_sd = BC.sparse_sd(R0, reps, 4)
        cpR = BC.cp_ratio(R0, 4)
        R_cp = np.where(D.TR.cp_bin >= 0, cpR[D.TR.gap, np.maximum(D.TR.cp_bin, 0)], 1.0)
        R_cp = np.where(D.TR.gap > 0, R_cp, 1.0)
        hi_d = (D.n >= 12) & (D.TR.gap > 0)
        fu = np.where(hi_d, np.exp(sp_sd[D.TR.gap]), 1.0)
        t4 = E4["samples"][f"sig{mass}_eval"]["summary"]["primary"]

        # ---------------- 1. R1 / R1u 4-combination switch + R5-only (base = 0.85, 200 paired replicas)
        print("  1. Switches (7 modes x 200 paired bootstrap replicas)...", flush=True)
        D.base = 0.85
        sw_cen = {}
        sw_boot = {md: {vw: {q: [] for q in QK} for vw in VIEWS} for md in SWITCH_MODES}
        sw_items = {}
        for md in SWITCH_MODES:
            s_c = custom_s(D, prm0_A, md)
            d_c = D.delta(s_c, 0.0, "cell")
            sw_cen[md] = {vw: {q: d_c[vw][q] for q in QK} for vw in VIEWS}
            # Also compute non-bootstrap items for each switch mode (full envelope!)
            # Note: abs_scale applies +-0.023 on every track (same physical nuisance) for A/B,
            # AND we also record R5_only with eps_abs ONLY on R5 for pure diagnostic!
            pr_up = ds2c.I2C.V2cParams(**{**prm0_A.__dict__, "eps_abs": BC.EPS_ABS})
            pr_dn = ds2c.I2C.V2cParams(**{**prm0_A.__dict__, "eps_abs": -BC.EPS_ABS})
            d_up = D.delta(custom_s(D, pr_up, md), 0.0, "cell")
            d_dn = D.delta(custom_s(D, pr_dn, md), 0.0, "cell")
            it = dict(
                abs_scale={vw: {q: 0.5 * abs(d_up[vw][q] - d_dn[vw][q]) for q in QK} for vw in VIEWS},
                extra_tracks={vw: {q: abs(t4[q]["mean"]) for q in QK} for vw in VIEWS},
            )
            # sideband shift
            if "p4_sb" in R0["fits"]:
                pr_sb = ds2c.params_from(R0, 4, "A", fit="p4_sb", iso="p4_sb")
                d_sb = D.delta(custom_s(D, pr_sb, md), 0.0, "cell")
                it["sideband_shift"] = {vw: {q: abs(d_sb[vw][q] - d_c[vw][q]) for q in QK} for vw in VIEWS}
            # saturation envelope
            d_ps = [D.delta(custom_s(D, ds2c.params_from(R0, p, "A"), md), 0.0, "cell") for p in BC.P_OTHER if f"p{p}" in R0["fits"]]
            if d_ps:
                it["saturation_envelope"] = {vw: {q: float(max(abs(dp[vw][q] - d_c[vw][q]) for dp in d_ps)) for q in QK} for vw in VIEWS}
            # closure bias
            if clo["null"] is not None and clo["swap"] is not None:
                cn = D.delta(custom_s(D, ds2c.params_from(clo["null"], 4, "A"), md), 0.0, "cell")
                cs = D.delta(custom_s(D, ds2c.params_from(clo["swap"], 4, "A"), md), 0.0, "cell")
                it["closure_bias"] = {vw: {q: abs(0.5 * (cn[vw][q] + cs[vw][q])) for q in QK} for vw in VIEWS}
            # rho envelope
            rr = {str(r): D.delta(custom_s(D, ds2c.params_from(R0, 4, "A", fit=f"p4_rho{r}"), md), r, "cell") for r in BC.RHO_GRID}
            it["rho_envelope"] = {vw: {q: float(max(abs(rr[str(r)][vw][q] - rr["0.0"][vw][q]) for r in BC.RHO_GRID[1:])) for q in QK} for vw in VIEWS}
            # close pair & sparse
            d_cpA = D.delta(s_c * np.where(D.TR.cp_soft, R_cp, 1.0), 0.0, "cell")
            d_cpB = D.delta(s_c * np.sqrt(R_cp), 0.0, "cell")
            it["close_pair"] = {vw: {q: float(max(abs(d_cpA[vw][q] - d_c[vw][q]), abs(d_cpB[vw][q] - d_c[vw][q]))) for q in QK} for vw in VIEWS}
            du = D.delta(s_c * fu, 0.0, "cell")
            dd = D.delta(s_c / fu, 0.0, "cell")
            it["sparse_density"] = {vw: {q: 0.5 * abs(du[vw][q] - dd[vw][q]) for q in QK} for vw in VIEWS}
            sw_items[md] = it

        for i, R in enumerate(reps):
            pr = ds2c.params_from(R, 4, "A")
            for md in SWITCH_MODES:
                dd = D.delta(custom_s(D, pr, md), 0.0, "cell")
                for vw in VIEWS:
                    for q in QK:
                        sw_boot[md][vw][q].append(dd[vw][q])
            if (i + 1) % 50 == 0:
                print(f"    switches replica {i+1}/200 ({time.time()-tm:.0f}s)", flush=True)

        sw_summary = {}
        for md in SWITCH_MODES:
            sw_summary[md] = {}
            for vw in VIEWS:
                sw_summary[md][vw] = {}
                for q in QK:
                    c = sw_cen[md][vw][q]
                    lo, med, hi = q3(sw_boot[md][vw][q])
                    up_b, dn_b = max(hi - c, 0.0), max(c - lo, 0.0)
                    sq = float(np.sqrt(sum(sw_items[md][k][vw][q] ** 2 for k in sw_items[md])))
                    sw_summary[md][vw][q] = dict(
                        central=c, boot_q16_50_84=[lo, med, hi],
                        boot_up=up_b, boot_down=dn_b,
                        boot_sd=float(np.std(sw_boot[md][vw][q], ddof=1)),
                        items={k: sw_items[md][k][vw][q] for k in sw_items[md]},
                        items_quad=sq,
                        total_up=float(np.hypot(up_b, sq)),
                        total_down=float(np.hypot(dn_b, sq)),
                    )
        # Pairwise paired differences (central, boot_sd, q16/50/84)
        pairs = [
            ("TF_R1on_R1uoff", "A_TT"),
            ("FT_R1off_R1uon", "A_TT"),
            ("FF_B_frozen", "A_TT"),
            ("FF_B_frozen", "TF_R1on_R1uoff"),
            ("FF_B_frozen", "FT_R1off_R1uon"),
            ("FT_R1off_R1uon", "TF_R1on_R1uoff"),
            ("R1_all_off_R1u_on", "A_TT"),
            ("R1_all_off_R1u_off", "A_TT"),
            ("R1_all_off_R1u_off", "FF_B_frozen"),
            ("R5_only", "A_TT"),
            ("R5_only", "FF_B_frozen"),
        ]
        sw_paired = {}
        for m1, m2 in pairs:
            key = f"{m1}_minus_{m2}"
            sw_paired[key] = {}
            for vw in VIEWS:
                sw_paired[key][vw] = {}
                for q in QK:
                    arr_d = np.asarray(sw_boot[m1][vw][q]) - np.asarray(sw_boot[m2][vw][q])
                    sw_paired[key][vw][q] = dict(
                        central=sw_cen[m1][vw][q] - sw_cen[m2][vw][q],
                        boot_sd=float(np.std(arr_d, ddof=1)),
                        q16_50_84=q3(arr_d),
                    )

        # ---------------- 2. Pre-drop scan 0 / 5 / 10 / 15% (base = 1.00, 0.95, 0.90, 0.85)
        print("  2. Pre-drop scan (1.00, 0.95, 0.90, 0.85) + full budgets...", flush=True)
        predrop = {}
        s_cA = D.st(prm0_A)
        s_cB = D.st(prm0_B)
        for base in (1.00, 0.95, 0.90, 0.85):
            D.base = base
            # Signal denominator efficiency (n1hp >= 3) and baseline eff at s=1
            keep_ref = D.keepmask(np.ones(D.TR.n))
            ok_r, S_r = DSB.score(D.M, D.J, D.X, D.P, keep_ref)
            w = D.w
            sig_denom_eff = float(np.sum(w * ok_r) / w.sum())
            eps_s_base = {m: float(np.mean([np.sum(w * (ok_r & (S_r[m][k] > D.thr[m]["B"][k]))) / w.sum() for k in range(5)])) for m in DSB.JOINT}
            # Uniform 1% drop response (averaged over 8 salts for precision)
            drop_1pct = {m: [] for m in DSB.JOINT}
            for salt in range(8):
                kr = DSB.CO.keep(np.full(D.TR.n, base), 0.0, None, D.TR.track_keys, salt=salt)
                kd = DSB.CO.keep(np.full(D.TR.n, base * 0.99), 0.0, None, D.TR.track_keys, salt=salt)
                okr, Sr = DSB.score(D.M, D.J, D.X, D.P, kr)
                okd, Sd = DSB.score(D.M, D.J, D.X, D.P, kd)
                for m in DSB.JOINT:
                    er = np.array([np.sum(w * (okr & (Sr[m][k] > D.thr[m]["B"][k]))) / w.sum() for k in range(5)])
                    ed = np.array([np.sum(w * (okd & (Sd[m][k] > D.thr[m]["B"][k]))) / w.sum() for k in range(5)])
                    drop_1pct[m].append(float(np.mean((ed - er) / er)))
            # Truncation shares (all/matched/disp/flip-weighted) for A & B
            trunc_A = compute_trunc_shares(base, s_cA, D, loo_npz)
            trunc_B = compute_trunc_shares(base, s_cB, D, loo_npz)
            entry = dict(
                base=base,
                predrop_pct=round((1.0 - base) * 100),
                sig_denom_eff=sig_denom_eff,
                eps_S_ref=eps_s_base,
                drop_1pct_response={m: dict(mean=float(np.mean(v)), se=float(np.std(v, ddof=1) / np.sqrt(len(v)))) for m, v in drop_1pct.items()},
                truncation_A=trunc_A,
                truncation_B=trunc_B,
            )
            if base == 1.00:
                # One-sided achievable perturbation (min(1, s)) and local derivative already in p1_loo_flip
                d_os_A = D.delta(np.minimum(s_cA, 1.0), 0.0, "cell")
                d_os_B = D.delta(np.minimum(s_cB, 1.0), 0.0, "cell")
                entry["onesided_A"] = {vw: {q: d_os_A[vw][q] for q in QK} for vw in VIEWS}
                entry["onesided_B"] = {vw: {q: d_os_B[vw][q] for q in QK} for vw in VIEWS}
                # Also full budget for one-sided base=1.00 isn't symmetric; compute bootstrap quantiles for one-sided A
                os_boot = {q: [] for q in QK}
                for R in reps:
                    sr = D.st(ds2c.params_from(R, 4, "A"))
                    dr = D.delta(np.minimum(sr, 1.0), 0.0, "cell")["all"]
                    for q in QK:
                        os_boot[q].append(dr[q])
                entry["onesided_A_boot_all"] = {q: dict(q16_50_84=q3(v), sd=float(np.std(v, ddof=1))) for q, v in os_boot.items()}
            else:
                # Full budget at base = 0.95, 0.90, 0.85 (switch A)
                cen = D.delta(s_cA, 0.0, "cell")
                b_vals = {vw: {q: [] for q in QK} for vw in VIEWS}
                for R in reps:
                    dr = D.delta(D.st(ds2c.params_from(R, 4, "A")), 0.0, "cell")
                    for vw in VIEWS:
                        for q in QK:
                            b_vals[vw][q].append(dr[vw][q])
                up = D.delta(D.st(ds2c.I2C.V2cParams(**{**prm0_A.__dict__, "eps_abs": BC.EPS_ABS})), 0.0, "cell")
                dn = D.delta(D.st(ds2c.I2C.V2cParams(**{**prm0_A.__dict__, "eps_abs": -BC.EPS_ABS})), 0.0, "cell")
                it = dict(
                    abs_scale={vw: {q: 0.5 * abs(up[vw][q] - dn[vw][q]) for q in QK} for vw in VIEWS},
                    extra_tracks={vw: {q: abs(t4[q]["mean"]) for q in QK} for vw in VIEWS},
                )
                rr = {str(r): D.delta(D.st(ds2c.params_from(R0, 4, "A", fit=f"p4_rho{r}")), r, "cell") for r in BC.RHO_GRID}
                it["rho_envelope"] = {vw: {q: float(max(abs(rr[str(r)][vw][q] - rr["0.0"][vw][q]) for r in BC.RHO_GRID[1:])) for q in QK} for vw in VIEWS}
                d_cpA = D.delta(s_cA * np.where(D.TR.cp_soft, R_cp, 1.0), 0.0, "cell")
                d_cpB = D.delta(s_cA * np.sqrt(R_cp), 0.0, "cell")
                it["close_pair"] = {vw: {q: float(max(abs(d_cpA[vw][q] - cen[vw][q]), abs(d_cpB[vw][q] - cen[vw][q]))) for q in QK} for vw in VIEWS}
                du, dd = D.delta(s_cA * fu, 0.0, "cell"), D.delta(s_cA / fu, 0.0, "cell")
                it["sparse_density"] = {vw: {q: 0.5 * abs(du[vw][q] - dd[vw][q]) for q in QK} for vw in VIEWS}
                dsb = D.delta(D.st(ds2c.params_from(R0, 4, "A", fit="p4_sb", iso="p4_sb")), 0.0, "cell")
                it["sideband_shift"] = {vw: {q: abs(dsb[vw][q] - cen[vw][q]) for q in QK} for vw in VIEWS}
                cn = D.delta(D.st(ds2c.params_from(clo["null"], 4, "A")), 0.0, "cell")
                cs = D.delta(D.st(ds2c.params_from(clo["swap"], 4, "A")), 0.0, "cell")
                it["closure_bias"] = {vw: {q: abs(0.5 * (cn[vw][q] + cs[vw][q])) for q in QK} for vw in VIEWS}
                dps = [D.delta(D.st(ds2c.params_from(R0, p, "A")), 0.0, "cell") for p in BC.P_OTHER if f"p{p}" in R0["fits"]]
                it["saturation_envelope"] = {vw: {q: float(max(abs(dp[vw][q] - cen[vw][q]) for dp in dps)) for q in QK} for vw in VIEWS}
                budget = {}
                for vw in VIEWS:
                    budget[vw] = {}
                    for q in QK:
                        c = cen[vw][q]
                        lo, med, hi = q3(b_vals[vw][q])
                        ub, db_ = max(hi - c, 0.0), max(c - lo, 0.0)
                        sq = float(np.sqrt(sum(it[k][vw][q] ** 2 for k in it)))
                        budget[vw][q] = dict(
                            central=c, boot_q16_50_84=[lo, med, hi], boot_up=ub, boot_down=db_,
                            items={k: it[k][vw][q] for k in it}, items_quad=sq,
                            total_up=float(np.hypot(ub, sq)), total_down=float(np.hypot(db_, sq)),
                        )
                entry["full_budget_A"] = budget
            predrop[f"base_{base:.2f}"] = entry
            print(f"    base {base:.2f} done: trunc_all={trunc_A['all_tracks_weighted']:.3f}, "
                  f"trunc_flip_lgbm={trunc_A.get('flip_weighted_lgbm_joint', float('nan')):.3f}", flush=True)

        # ---------------- 3. 2D Yield Model x Saturation Momentum matrix + interaction
        print("  3. 2D yield model x saturation momentum matrix...", flush=True)
        D.base = 0.85
        p_list = [3, 4, 5, 6, 8, "nom"]
        grid_2d = {}
        for p in p_list:
            nm = "nom" if p == "nom" else f"p{p}"
            d_fit = D.delta(D.st(ds2c.params_from(R0, p, "A")), 0.0, "cell")
            d_sb = D.delta(D.st(ds2c.params_from(R0, p, "A", fit=f"{nm}_sb", iso=f"{nm}_sb")), 0.0, "cell")
            grid_2d[nm] = dict(
                fit={q: d_fit["all"][q] for q in QK},
                sb={q: d_sb["all"][q] for q in QK},
                sb_minus_fit={q: d_sb["all"][q] - d_fit["all"][q] for q in QK},
                beta1_fit=float(R0["iso"][nm]["beta1"]),
                beta1_sb=float(R0["iso"][f"{nm}_sb"]["beta1"]),
            )
        ref_diff = grid_2d["p4"]["sb_minus_fit"]
        for nm in grid_2d:
            grid_2d[nm]["interaction_vs_p4"] = {q: grid_2d[nm]["sb_minus_fit"][q] - ref_diff[q] for q in QK}

        # ---------------- 4. Absolute scale response coefficient d ln(eps_S) / d(eps_abs)
        print("  4. Absolute scale response coefficient...", flush=True)
        eps_resp = {}
        for base in (1.00, 0.95, 0.90, 0.85):
            D.base = base
            d0 = D.delta(s_cA, 0.0, "cell")["all"]
            row = {}
            for de in (0.01, 0.023, 0.05):
                du = D.delta(s_cA * (1.0 + de), 0.0, "cell")["all"]
                dd = D.delta(s_cA * (1.0 - de), 0.0, "cell")["all"]
                row[f"de_{de}"] = {
                    q: dict(
                        dln_up=float(np.log((1.0 + du[q]) / (1.0 + d0[q])) / de),
                        dln_dn=float(np.log((1.0 + d0[q]) / (1.0 + dd[q])) / de),
                        dln_sym=float(np.log((1.0 + du[q]) / (1.0 + dd[q])) / (2.0 * de)),
                        delta_up=float(du[q] - d0[q]),
                        delta_dn=float(dd[q] - d0[q]),
                    )
                    for q in QK
                }
            eps_resp[f"base_{base:.2f}"] = row

        result["masses"][f"m{mass}"] = dict(
            switches_base085=sw_summary,
            switches_paired_diff=sw_paired,
            predrop_scan=predrop,
            yield_x_saturation_2d=grid_2d,
            abs_scale_response=eps_resp,
        )
        print(f"  m{mass} complete in {time.time()-tm:.1f}s", flush=True)

    result["seconds"] = time.time() - t0
    out_p = OUT / "p1_switches_predrop.json"
    out_p.write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")
    print(f"\nWrote {out_p} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
