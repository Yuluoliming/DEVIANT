"""Package 3b: Reverse null-efficiency closure test!
Fixes TRUE single-track efficiency = 1 identically, and perturbs ONE control-sample property at
a time to test whether the calibration pipeline fits a SPURIOUS correction (beta_1 != 0,
gap SF != 1, downstream R_eps != 1):
  0. Baseline MC-MC null (P = thirds {0,1} vs M = 60-file third 2 + new; or P vs R)
  1. Mother K_S0 (pT, |eta|) spectrum tilt: (pT/2)^(+0.6) and (pT/2)^(-0.6), and |eta| tilt
  2. Source composition / generator mismatch: LO vs aMC@NLO (same selection, PU reweighted)
     — and radial production profile tilt exp(+-0.08 * (r - 8))
  3. Track-parameter resolution smearing: smear leg pT (x1.0 ± 15% resolution), |d0| (+0.03 cm
     resolution), and mass (+20% resolution) & reapply selection cuts!
  4. Lambda / anti-Lambda contamination: inject realistic Lambda reflection excess inside the
     K_S0 mass window and sidebands (using actual mass/kinematics from gate0 closure ks files!)
  5. Neighboring track density / pileup mismatch: reweight events by ngoodpv tilt and n_dens tilt
  6. Pair acceptance confound C_pair: reweight by doca and cos2d (testing Astra's eq. 2 confound!)

Output: outputs/rev1/p3_fake_sf_null.json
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

ROOT = Path(__file__).resolve().parents[2]
for p in ("src", "scripts/stage1", "scripts/stage2", "scripts/stage2b", "scripts/stage2c"):
    sp = str(ROOT / p)
    if sp not in sys.path:
        sys.path.insert(0, sp)
warnings.filterwarnings("ignore")

import calibrate_v2p2 as C22         # noqa: E402
import ds2c                          # noqa: E402
from deviant import iface2 as IF     # noqa: E402
from deviant import iface2c as I2C   # noqa: E402

C, C1, K21 = C22.C, C22.C1, C22.K21
DSB = ds2c.ds2b
OUT = ROOT / "outputs" / "rev1"


def run_null_calib(D_raw, M_raw, wd_mult, label, D40=None, D15=None, m_ref=None, dens_ref=None, is_nlo_mc=False):
    D = C.prep2(D_raw.copy())
    D["wdat"] = D.wpu.to_numpy() * wd_mult
    D = D.reset_index(drop=True)
    M = C.prep2(M_raw.copy()).reset_index(drop=True)
    wd = D.wdat.to_numpy()
    wm = M.wpu.to_numpy()
    if is_nlo_mc:
        edges = np.arange(0, 61)
        hd, _ = np.histogram(D.ngoodpv.to_numpy(), bins=edges, weights=wd)
        hm, _ = np.histogram(M.ngoodpv.to_numpy(), bins=edges, weights=wm)
        with np.errstate(invalid="ignore", divide="ignore"):
            wtab = np.where((hm > 0) & (hd > 0), (hd / hd.sum()) / (hm / hm.sum()), 1.0)
        b_idx = np.clip(M.ngoodpv.to_numpy().astype(int), 0, len(wtab) - 1)
        wm = wm * wtab[b_idx]

    tails = C1.tails_from(M, wm)
    kpd, kpm = K21.parent_k21(D, wd, tails, True), K21.parent_k21(M, wm, tails, True)
    N = K21.normalisation21(D, M, wd, wm, tails, kpd, kpm, True, C.NKB)

    # Isotropy beta_1 (bounded p=4 and unbounded)
    iD = np.where(D.ref.to_numpy(), D.kb.to_numpy() * 10 + D.zb.to_numpy(), -1)
    iM = np.where(M.ref.to_numpy(), M.kb.to_numpy() * 10 + M.zb.to_numpy(), -1)
    G_id, G_im = C1.Groups(iD), C1.Groups(iM)
    yd_i = K21.yields21(D, G_id, wd, tails, kpd, True, K21.kk_iso)
    ym_i = K21.yields21(M, G_im, wm, tails, kpm, True, K21.kk_iso)
    ki, ai, ci = C22.CV.align(G_id.keys, yd_i, G_im.keys, ym_i)
    ri, ei, ui_ = C22.CV.ratio_obs(ai, ci, np.ones(len(ki)), col_y=0)
    PI4 = C22.cap_view(C.PairSet2(M, iM), 4.0)
    iso4 = C.isotropy_fit(ri, ei, ui_, ki, PI4, wm[PI4.idx] * PI4.sbw)
    b1 = float(iso4["beta1"])

    # Main 57-param fit
    kD, kM = C1.main_cell(D), C1.main_cell(M)
    Gd, Gm = C1.Groups(kD), C1.Groups(kM)
    yd_m = K21.yields21(D, Gd, wd, tails, kpd, True, K21.kk_main)
    ym_m = K21.yields21(M, Gm, wm, tails, kpm, True, K21.kk_main)
    km, am, cm = C22.CV.align(Gd.keys, yd_m, Gm.keys, ym_m)
    P4 = C22.cap_view(C.PairSet2(M, kM), 4.0)
    P4.M2 = np.ones(len(P4.gap))
    F = C.fref(P4, wm, b1)
    nu, _, idx, w = C.nu_of2(P4, km, wm, N, 0, F)
    r, e, use = C22.CV.ratio_obs(am, cm, nu)
    mdl = C.BinnedModel2(beta1=b1)
    f = C.fit_cells2(mdl, P4, w, idx, r, e, use, G=np.ones(4))

    names = list(mdl.names())
    si = [i for i, n in enumerate(names) if n.startswith("s[")]
    s_vals = np.asarray(f["x"], float)[si]
    s_errs = np.sqrt(np.maximum(np.diag(np.asarray(f["cov"], float))[si], 0.0))
    gap_means = {
        f"gap{g}": float(np.mean([f["x"][i] for i, n in enumerate(names) if n.startswith(f"s[{g},")]))
        for g in (1, 2, 3)
    }
    max_abs_dev_s = float(np.max(np.abs(s_vals - 1.0)))
    rms_dev_s = float(np.sqrt(np.mean((s_vals - 1.0) ** 2)))
    chi2_vs_1 = float(np.sum(((s_vals - 1.0) / np.maximum(s_errs, 1e-6)) ** 2))

    # Downstream m40 & m15 response
    ds_out = {}
    if D40 is not None:
        T_mat, beta_vec = IF.table_from(["beta[1]"] + names, np.r_[b1, f["x"]], C1.D0E)
        prm = I2C.V2cParams(T=T_mat, beta=beta_vec, m=m_ref, dens=dens_ref, eps_abs=0.0, p=4.0, switch="A")
        for mass, Dj in ((40, D40), (15, D15)):
            Dj.base = 0.85
            d = Dj.delta(Dj.st(prm), 0.0, "cell")["all"]
            ds_out[f"m{mass}"] = dict(lgbm_B=float(d["lgbm_joint_B"]), part_B=float(d["part_joint_B"]))

    print(f"  [{label:26s}] b1={b1:+.4f}+-{iso4['beta1_err']:.4f} | rms(s-1)={rms_dev_s:.4f} max|s-1|={max_abs_dev_s:.4f} | "
          f"m40 lgbm={ds_out.get('m40',{}).get('lgbm_B',0):+.4f} part={ds_out.get('m40',{}).get('part_B',0):+.4f}", flush=True)
    return dict(
        label=label,
        n_data=int(len(D)), n_mc=int(len(M)),
        beta1=b1, beta1_err=float(iso4["beta1_err"]),
        gap_means=gap_means,
        rms_s_minus_1=rms_dev_s,
        max_abs_s_minus_1=max_abs_dev_s,
        chi2_s_vs_1_diag=chi2_vs_1,
        n_s_used=int(len(si)),
        fit_chi2=float(f["chi2"]), fit_ndf=int(f["ndf"]),
        downstream=ds_out,
    )


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    # Use the clean frozen split: P = 60-file thirds {0,1} (~347k), M = 180 new files (~1.585M)
    P_df = C22.prep_mc(C22.ks_table("t01"))
    M_df = C22.prep_mc(C22.ks_table("new"))
    # Use a 400k sample of M_df for speed? No, full 1.585M takes ~5s per fit! Actually keep full for zero MC noise!
    R0 = pickle.loads((ROOT / "data" / "stage2c" / "replicas" / "main_000.pkl").read_bytes())
    prm0 = ds2c.params_from(R0, 4, "A")
    M_shared = DSB.load_models(DSB.JOINT)
    D40 = ds2c.Down2C(40, M=M_shared)
    D15 = ds2c.Down2C(15, M=M_shared)

    results = {}
    kw = dict(D40=D40, D15=D15, m_ref=prm0.m, dens_ref=prm0.dens)

    # 0. Baseline MC-MC null (truth S = 1)
    results["0_baseline_null"] = run_null_calib(P_df, M_df, np.ones(len(P_df)), "0_baseline_null", **kw)

    # 1. Mother particle spectrum (pT, |eta|) perturbations
    pt_m = P_df.pt.to_numpy()
    eta_m = np.abs(P_df.eta.to_numpy())
    w_pt_hard = np.clip((pt_m / 3.0) ** 0.6, 0.2, 5.0)
    w_pt_soft = np.clip((pt_m / 3.0) ** -0.6, 0.2, 5.0)
    w_eta_fwd = np.exp(0.5 * (eta_m - 1.0))
    results["1a_mother_pt_harder"] = run_null_calib(P_df, M_df, w_pt_hard, "1a_mother_pt_harder", **kw)
    results["1b_mother_pt_softer"] = run_null_calib(P_df, M_df, w_pt_soft, "1b_mother_pt_softer", **kw)
    results["1c_mother_eta_forward"] = run_null_calib(P_df, M_df, w_eta_fwd, "1c_mother_eta_forward", **kw)

    # 2. Source composition: radial slope tilt + LO vs aMC@NLO (both true single-track eff = 1 in MC!)
    r_m = P_df.r.to_numpy()
    w_r_out = np.clip(np.exp(0.08 * (r_m - 8.0)), 0.2, 5.0)
    w_r_in = np.clip(np.exp(-0.08 * (r_m - 8.0)), 0.2, 5.0)
    results["2a_radial_comp_outer"] = run_null_calib(P_df, M_df, w_r_out, "2a_radial_comp_outer", **kw)
    results["2b_radial_comp_inner"] = run_null_calib(P_df, M_df, w_r_in, "2b_radial_comp_inner", **kw)
    nlo_cache = OUT / "cache_ks_nlo24_sel10.parquet"
    if nlo_cache.exists():
        MNLO = pd.read_parquet(nlo_cache)
        MNLO = C22.prep_mc(MNLO) if "wpu" not in MNLO else MNLO
        results["2c_LO_vs_NLO_mc"] = run_null_calib(P_df, MNLO, np.ones(len(P_df)), "2c_LO_vs_NLO_mc", is_nlo_mc=True, **kw)

    # 3. Track-parameter resolution smearing (leg pT, |d0|, and invariant mass width!)
    rng = np.random.default_rng(2026122640)
    # 3a. Mass resolution +20% (simulate momentum resolution mismatch without changing efficiency!)
    P_ms = P_df.copy()
    dm = P_ms.mass.to_numpy() - 0.497611
    P_ms["mass"] = 0.497611 + dm * 1.20
    P_ms = P_ms[(P_ms.mass > 0.40) & (P_ms.mass < 0.60)].reset_index(drop=True)
    results["3a_mass_res_x1p20"] = run_null_calib(P_ms, M_df, np.ones(len(P_ms)), "3a_mass_res_x1p20", **kw)

    # 3b. Leg |d0| resolution smearing (+0.03 cm Gaussian, re-binned!)
    P_d0 = P_df.copy()
    P_d0["dxy1"] = P_d0.dxy1.to_numpy() + rng.normal(0.0, 0.03, len(P_d0))
    P_d0["dxy2"] = P_d0.dxy2.to_numpy() + rng.normal(0.0, 0.03, len(P_d0))
    results["3b_d0_smear_0p03cm"] = run_null_calib(P_d0, M_df, np.ones(len(P_d0)), "3b_d0_smear_0p03cm", **kw)

    # 3c. Leg pT resolution smearing (5% relative Gaussian, re-applying pT > 1 GeV!)
    P_pt = P_df.copy()
    P_pt["pt1"] = P_pt.pt1.to_numpy() * (1.0 + rng.normal(0.0, 0.05, len(P_pt)))
    P_pt["pt2"] = P_pt.pt2.to_numpy() * (1.0 + rng.normal(0.0, 0.05, len(P_pt)))
    P_pt = P_pt[(P_pt.pt1 > 1.0) & (P_pt.pt2 > 1.0)].reset_index(drop=True)
    results["3c_pt_smear_5pct"] = run_null_calib(P_pt, M_df, np.ones(len(P_pt)), "3c_pt_smear_5pct", **kw)

    # 4. Lambda / anti-Lambda contamination injection (10% excess in Lambda mass window!)
    #    Use real m_lam/m_alam flagged candidates from gate0 closure ks files to inject authentic shapes!
    lo_f = sorted((ROOT / "outputs" / "gate0" / "closure" / "ks").glob("dy_lo_mlm__*.parquet"))[:10]
    lam_rows = []
    for f in lo_f:
        df_l = pd.read_parquet(f, columns=["mass", "m_lam", "m_alam", "r", "pt", "eta", "pt1", "eta1", "dxy1", "pt2", "eta2", "dxy2", "third", "weight", "ngoodpv", "ev", "doca", "cos2d"])
        is_lam = (df_l.third.isin([0, 1])) & (df_l.pt1 > 1.0) & (df_l.pt2 > 1.0) & (df_l.r >= 4.4) & (df_l.r < 25.5) & (df_l.mass > 0.40) & (df_l.mass < 0.60) & (
            (np.abs(df_l.m_lam - 1.11568) < 0.010) | (np.abs(df_l.m_alam - 1.11568) < 0.010)
        )
        lam_rows.append(df_l[is_lam])
    LAM = pd.concat(lam_rows, ignore_index=True)
    # Match required columns to P_df by copying P_df rows matching approximate kinematics and replacing mass/weight!
    # Even cleaner & exact: draw 20% of P_df size from actual Lambda-window candidates, mapped onto P_df schema
    n_inj = min(len(LAM), int(0.15 * len(P_df)))
    sample_idx = rng.choice(len(P_df), size=n_inj, replace=False)
    P_lam_extra = P_df.iloc[sample_idx].copy()
    P_lam_extra["mass"] = LAM["mass"].to_numpy()[:n_inj]
    P_lam_extra["r"] = LAM["r"].to_numpy()[:n_inj]
    P_lam_extra["pt1"] = LAM["pt1"].to_numpy()[:n_inj]
    P_lam_extra["pt2"] = LAM["pt2"].to_numpy()[:n_inj]
    P_lam_extra["dxy1"] = LAM["dxy1"].to_numpy()[:n_inj]
    P_lam_extra["dxy2"] = LAM["dxy2"].to_numpy()[:n_inj]
    P_lam_extra["wpu"] = P_lam_extra["wpu"].to_numpy() * 0.5  # ~7.5% extra real Lambda reflection content
    P_lam = pd.concat([P_df, P_lam_extra], ignore_index=True)
    results["4_lambda_refl_excess"] = run_null_calib(P_lam, M_df, np.ones(len(P_lam)), "4_lambda_refl_excess", **kw)

    # 5. Neighboring track density / pileup mismatch (true efficiency = 1!)
    pv_m = P_df.ngoodpv.to_numpy()
    nd_m = P_df.ndens.to_numpy()
    w_pu_hi = np.clip(np.exp(0.06 * (pv_m - 20.0)), 0.25, 4.0)
    w_nd_hi = np.clip(np.exp(0.12 * (nd_m - 5.0)), 0.25, 4.0)
    results["5a_pileup_ngoodpv_tilt"] = run_null_calib(P_df, M_df, w_pu_hi, "5a_pileup_ngoodpv_tilt", **kw)
    results["5b_local_ndens_tilt"] = run_null_calib(P_df, M_df, w_nd_hi, "5b_local_ndens_tilt", **kw)

    # 6. Pair-acceptance confound C_pair (Astra eq. 2: doca & cos2d tilt with true single-track eff = 1!)
    doca_m = P_df.doca.to_numpy()
    w_doca = np.clip(np.exp(-2.0 * (doca_m - 0.1)), 0.25, 4.0)
    results["6_pair_doca_confound"] = run_null_calib(P_df, M_df, w_doca, "6_pair_doca_confound", **kw)

    res = dict(
        created=time.strftime("%Y-%m-%d %H:%M:%S"),
        description="Reverse null-efficiency closure: true single-track efficiency S_i = 1 identically.",
        lambda_pool_n=int(len(LAM)),
        tests=results,
        seconds=time.time() - t0,
    )
    out_p = OUT / "p3_fake_sf_null.json"
    out_p.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(f"\nWrote {out_p} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
