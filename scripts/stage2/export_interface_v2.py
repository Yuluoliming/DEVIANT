"""Stage 2A calibration interface v2 (configs/stage2a_rules.json, frozen 2026-12-16 20:57:05 before any v2 fit).
Reads outputs/stage2/summary_v2.json + summary_v2_arrays.npz, closure_v2.json, closure_inject.json, regions.json and writes
  outputs/stage2/calibration_interface_v2.npz    arrays
  outputs/stage2/calibration_interface_v2.json   definitions, scalars, prescriptions, provenance, sha256 of the NPZ
then freezes both. The v1 interface (outputs/stage1/calibration_interface.*) is not touched. Refuses to overwrite.
python scripts/stage2/export_interface_v2.py"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from deviant import calib as C1   # noqa: E402
from deviant import calib2 as C   # noqa: E402
from deviant.frozen import entry, freeze, guard_write, sha256   # noqa: E402

OUT = ROOT / "outputs" / "stage2"
JS, NZ = OUT / "calibration_interface_v2.json", OUT / "calibration_interface_v2.npz"
PROV = ["configs/stage2a_rules.json", "configs/stage1a_rules.json", "configs/ks_cuts_0b.json", "configs/pu_reweight_rule_stage1.json",
        "configs/pu_table_stage1_lo.json", "data/aux/golden_json/Cert_271036-284044_13TeV_Legacy2016_Collisions16_JSON.txt",
        "outputs/stage1/calibration_interface.json", "outputs/stage1/calibration_interface.npz"]


def jdump(o):
    return json.dumps(o, indent=1, ensure_ascii=False,
                      default=lambda v: v.item() if hasattr(v, "item") and np.ndim(v) == 0 else (v.tolist() if hasattr(v, "tolist") else str(v)))


def main():
    for p in (JS, NZ):
        guard_write(p)
    R = json.loads((ROOT / "configs" / "stage2a_rules.json").read_text(encoding="utf-8"))
    S = json.loads((OUT / "summary_v2.json").read_text(encoding="utf-8"))
    A = np.load(OUT / "summary_v2_arrays.npz", allow_pickle=False)
    CL = json.loads((OUT / "closure_v2.json").read_text(encoding="utf-8"))
    CI = json.loads((OUT / "closure_inject.json").read_text(encoding="utf-8"))
    RG = json.loads((OUT / "regions.json").read_text(encoding="utf-8"))
    DY = json.loads((OUT / "diag_fit_yield_k.json").read_text(encoding="utf-8"))
    EX = json.loads((OUT / "closure_inject_extra.json").read_text(encoding="utf-8"))
    sw = np.array([r["lgbm_S"] for r in EX.get("swap_replicas", [])])

    def lean_posthoc(T):
        return {c: {p: {k: v for k, v in d.items() if k not in ("rel_resid", "z_boot")} for p, d in T[c].items()} for c in T} if T else None
    arr = {}
    for n in ("binned", "binned_sat", "ramp"):
        arr[f"{n}_names"] = A[f"{n}_names"]
        arr[f"{n}_x"] = A[f"{n}_x"]
        arr[f"{n}_cov_stat"] = A[f"{n}_cov_stat"]          # bootstrap correlations x max(var_boot, var_Laplace); NO chi2 scale
        arr[f"{n}_cov_total"] = A[f"{n}_cov_total"]        # + method shift shift^T
        arr[f"{n}_cov_boot"] = A[f"{n}_cov_boot"]
        arr[f"{n}_cov_laplace"] = A[f"{n}_cov_laplace"]
        arr[f"{n}_method_shift"] = A[f"{n}_shift"]
    for rho in (0.0, 0.2, 0.35, 0.5, 0.7, 1.0):
        arr[f"binned_rho{rho}_x"] = A[f"binned_rho{rho}_x"]
        arr[f"binned_rho{rho}_laplace_sd"] = A[f"binned_rho{rho}_laplace_sd"]
    N = S["normalisation"]
    arr["norm_N_fit"], arr["norm_N_fit_err"] = np.asarray(N["N_fit"]), np.asarray(N["N_fit_err"])
    arr["norm_N_sb"], arr["norm_N_sb_err"] = np.asarray(N["N_sb"]), np.asarray(N["N_sb_err"])
    arr["beta1_fit_replicas"], arr["beta1_sat_replicas"] = A["beta1_fit_reps"], A["beta1_sat_reps"]
    arr["m_shrunk_nominal"], arr["p_shrunk_nominal"] = A["m_shrunk_nominal"], A["p_shrunk_nominal"]
    arr["m_raw_nominal"], arr["m_statvar_nominal"] = A["m_raw_nominal"], A["m_statvar_nominal"]
    arr["m_samples_shrunk"] = A["m_samples_shrunk"].astype(np.float32)
    arr["tau2_replicas"] = A["tau2_reps"]
    arr["close_pair_R"], arr["close_pair_sd"] = A["dr_nominal"], A["dr_boot_sd"]
    for k in ("DR", "DR_err", "DR_boot", "nmean", "yM", "gamma", "gamma_reps", "f", "drbar", "n_anchor", "sparse_sd", "single_ref", "single_ref_err",
              "single_ref_boot_sd"):
        arr[f"density_{k}"] = A[f"density_{k}"]
    np.savez_compressed(NZ, **arr)
    hz = sha256(NZ)
    b1 = S["beta1"]
    ld = S["local_density"]
    J = dict(
        name="DEVIANT Stage 2A K_S0 tracking calibration interface", version=2, created=time.strftime("%Y-%m-%d %H:%M:%S"),
        status="read-only for Stage 2B / 3; produced under configs/stage2a_rules.json (frozen 2026-12-16 20:57:05, before any v2 fit). "
               "Supersedes v1 for new work; v1 (outputs/stage1/calibration_interface.*), its literal RED record and validity_region are unchanged.",
        disclosure=R["disclosure"],
        documentation_fixes=R["documentation_fixes"],
        npz=dict(file=str(NZ.relative_to(ROOT)).replace("\\", "/"), sha256=hz, arrays={k: list(v.shape) for k, v in arr.items()}),
        provenance={p: (entry(ROOT / p) or {}).get("sha256") for p in PROV},
        samples=dict(data="30 DoubleMuon 2016 G/H files, golden JSON mask, all events (as v1)",
                     mc="LO DY 35670 thirds sf_denom (0) and train (1), event % 3 in {0, 1}; generator weight x Stage 1 PU weight. "
                        "Third 2 (eval) is not read by any v2 calibration code (tests/test_stage2a.py guard).",
                     ks="frozen K_S0 cuts (configs/ks_cuts_0b.json), legs pT > 1 GeV", bootstrap_replicas=S["n_replicas"]),
        cells=dict(gaps_cm=[[4.4, 7.3], [7.3, 10.2], [10.2, 25.5]], d0_edges_cm={str(g): C1.D0E[g].tolist() for g in (1, 2, 3)},
                   abs_eta_edges=C1.ETAE.tolist(), probe="leg with the larger |d0| (|dxy| at the beam spot)",
                   reference="gap 1, probe |d0| < 1.25 cm: S = 1 by definition (per K_S0 pT x |eta| normalisation)"),
        normalisation=dict(definition=R["normalisation"], ks_pt_edges=C.KPT.tolist(), abs_eta_edges=C.KETA.tolist(), n_bins=C.NKB,
                           chi2_criterion=S["chi2_criterion"], fallback_bins=N["fallback_bins"]),
        pre_drop_baseline=C.PRE_DROP,
        pre_drop=R["pre_drop"],
        sf_model=dict(
            per_track="matched tracks, gap from truth r (r < 7.3 -> 1, 7.3-10.2 -> 2, >= 10.2 -> 3): S = s[gap, |d0| bin, |eta| band] x "
                      "(1 + beta_gap l) x m*_gap(cell) x f_gap(n) [x (1 + eps_abs) if r < 4.4 cm]; unmatched: (1 + beta_1 l) x (1 + eps_abs); "
                      "l = ln(pT / 2 GeV) (nominal) or ln(min(pT, 4) / 2) (saturated variant: binned_sat_* with beta1 'sat')",
            models=dict(binned="nominal (binned_*)", binned_sat="slope saturating at 4 GeV (beta_1 from the saturated isotropy fit; method shift of the binned model)",
                        ramp="RampModel2 alternative (ramp_*)"),
            beta_meaning="beta_2, beta_3 are absolute ln pT slopes: beta_1 is fixed in the main fit through the normalisation coupling N[kb] / F_ref[kb](beta_1)",
            covariance="cov_stat = bootstrap correlation x max(var_boot, var_Laplace) per parameter; NO chi2 / PDG scale (v2 criterion: "
                       "chi2 p > 0.01 for fit and sideband yields). cov_total = cov_stat + shift shift^T (shift = sideband refit minus fit-yield fit).",
            pinned_rule=R["sf_models"]["pinned_rule"],
            fits=S["fits"], beta=S["beta"]),
        beta_1=dict(label="added after the Stage 1 review; NOT pre-registered; the data had been seen (the review quoted the result)",
                    method=R["beta_1_isotropy"], fit=b1["fit"], saturated=b1["sat"], sideband=b1["sb"], saturated_sideband=b1["sat_sb"],
                    nominal=b1["fit"]["beta1"], sd_total=b1["fit"]["sd_total"], sd_total_saturated=b1["sat"]["sd_total"],
                    sd_note="sd_total = hypot(max(bootstrap sd, Laplace error), sideband method shift)"),
        r_lt_4p4=dict(R["r_lt_4p4"], sigma=C.SIG_ABS, source=R["disclosure"].get("r_lt_4p4_source")),
        regions=dict(definition=RG["definition"], shares={k: {nm: dict(n=v["n"], share_all=v["share_all"], share_matched=v["share_matched"])
                                                                for nm, v in s["regions"].items()} for k, s in RG["samples"].items()},
                     unified_coverage_3d={k: s["unified_coverage_3d"] for k, s in RG["samples"].items()},
                     continuity=RG["continuity"], code="deviant.calib2.region_of (truth r, |dxy_true|, pT_true; coverage_grids.npz H2_sel10 / H3_sel10)",
                     stage2b="three columns per region: share of tracks (here) / of the central shift / of sensitivity (Stage 2B)"),
        spatial_map=dict(R["spatial_map"], summary={k: v for k, v in S["spatial"].items() if k in ("1", "2", "3")},
                         run_block_shares=S["spatial"]["share_run"],
                         index="per gap: (seta * 8 + sphi) * 4 + run_block, signed K_S0 eta edges [-2.4,-1.6,-0.9,0,0.9,1.6,2.4], 8 vertex-phi bins",
                         arrays="m_shrunk_nominal / p_shrunk_nominal (4, 192), m_samples_shrunk (B, 4, 192); raw m and its variance for reference only"),
        double_loss=dict(R["double_loss"], rho=S["rho"]["rho"], rho_total_sd=S["rho"]["total_sd"], rho_truncated_01=S["rho"]["truncated_01"],
                         rho_detail=S["rho"], rho_grid=S["rho_grid"],
                         pair_survival="P(both) / P_MC = rho min(S_a, S_b) + (1 - rho) S_a S_b (deviant.calib2.pair_factor)"),
        close_pair=dict(edges_dR=C1.DRE.tolist(), prescription="as v1: per-track factor envelope [min(R, sqrt R), max(R, sqrt R)]",
                        arrays="close_pair_R, close_pair_sd (4, n dR bins)"),
        local_density=dict(R["local_density"], per_gap=ld["per_gap"], single_ratio_ref=ld["single_ratio_ref"],
                           high_density_ks="n >= 8 measured directly up to the 10-12 bin; n >= 12 extrapolated with gamma + sparse nuisance",
                           preview=CI.get("density_v2"), preview_v1=CI.get("density_v1")),
        low_power_ln_pt_diagnostic=dict(R["red_line_diagnostic"], data=S["red_line_diagnostic"],
                                        false_red_rate_null_closure=(CL.get("null") or {}).get("red_line_false_alarm")),
        holdout=dict(definition=R["holdout_tasks"], summary={k: {p: {q: v[p][q] for q in ("n", "rms", "mean", "cover68", "N_eff", "N_eff_eig", "rms_unit_68", "max_abs")}
                                                                  for p in ("model", "const", "none")} for k, v in S["tasks"].items()
                                                              if k in ("inner", "pt", "logo_tasks")},
                     posthoc_bootstrap_pulls=lean_posthoc(S.get("tasks_posthoc")),
                     note="inner tasks cover ~11% of the tagger sensitivity (Stage 1 review). Pre-registered pulls use the Laplace model "
                          "error with beta_1 fixed (beta_1 uncertainty not in sigma_P); posthoc_bootstrap_pulls (NOT pre-registered) use the "
                          "bootstrap sd of each numerator and a Hotelling T2 over the tasks. |eta| band 2 tasks are affected by known_issues[0]."),
        mc_mc_closure=dict(definition=R["mc_mc_closure"], null=CL.get("null"), injection=CL.get("inj"),
                           swap_not_preregistered=CL.get("swap"),
                           downstream=CI.get("scenarios"), downstream_null_replicas=CI.get("null_replicas"),
                           downstream_posthoc=dict(status=EX["status"], scenarios=EX["scenarios"], beta=EX["beta"],
                                                   swap_replicas_lgbm_S=dict(n=int(len(sw)), mean=float(sw.mean()) if len(sw) else None,
                                                                             sd=float(sw.std(ddof=1)) if len(sw) > 1 else None),
                                                   reading="the downstream residual comes from the ln pT slopes (beta = 0: |residual| < 1%); null and "
                                                           "swap residuals have opposite sign (third-1 vs third-0 fluctuation of beta, not an "
                                                           "estimator bias); the saturated slopes cut the residual by ~2.5x"),
                           fit_yield_k_diagnostic=dict(status=DY["status"], method=DY["method"], main=DY["main"]["table"], null=DY["null"]["table"])),
        known_issues=[
            dict(id="fit_yield_k_forward",
                 what="the per-cell K_S0 mass fit floats the peak-width scale k around the |eta|-integrated parent value of (gap, probe-pT "
                      "bin); |eta| band 2 cells have a wider true peak. With full statistics the fit moves to k ~ 1.7-1.9, with half the "
                      "statistics (odd / even task samples) it stays near the parent value and the fit yield drops by ~20-35% in cells "
                      "with 300-1000 candidates (see mc_mc_closure.fit_yield_k_diagnostic). Sideband yields do not use k and are unaffected.",
                 found_by="MC-MC null closure of the holdout tasks (forward-band tasks off by +37 to +48% with truth S = 1)",
                 effect_interface="the interface fit uses the full samples; the sideband-minus-fit method shift of the band-2 s is a median "
                                  "0.3 sigma (max 1.4 sigma) and is inside cov_total. Not corrected.",
                 effect_tasks="|eta| band 2 holdout pulls (data and closure) are not interpretable; the task conclusions use bands 0-1 "
                              "(posthoc rms_boot_eta01) alongside the full set.",
                 proposed_fix="parent k per (gap, |eta| band, probe-pT bin); needs a rules amendment and a rerun (Stage 2B decision). Not applied: "
                              "configs/stage2a_rules.json is frozen."),
            dict(id="closure_s_chi2_rank",
                 what="the pre-registered s-closure chi2 uses the bootstrap cov_stat; with 50 (null) / 20 (injection) replicas its rank is "
                      "49 / 19 < 57 s, so the literal pseudo-inverse chi2 is not chi2(57). Literal: null FAIL, injection pass. Full-rank "
                      "alternatives (s_closure.posthoc) are reported, not pre-registered."),
            dict(id="slope_extrapolation_dominates_downstream",
                 what="the per-track ln pT slopes are measured on K_S0 legs (mostly 1-4 GeV) and extrapolated to signal tracks; a slope "
                      "fluctuation of one closure sigma (~0.15) moves eps_S by ~11% (null +11.3%, swap -12.7%, LightGBM, eps_S = 50%). "
                      "Nominal (unsaturated) slopes are therefore the largest single downstream term; the saturated variant reduces it "
                      "to ~4.5%. Which variant is central is a Stage 2B decision."),
            dict(id="task_sigma_P_without_beta1",
                 what="pre-registered holdout pulls take sigma_P from the calibration fit with beta_1 fixed, so the beta_1 isotropy "
                      "uncertainty is not in sigma_P; posthoc bootstrap pulls include it."),
        ],
        validity_region=dict(file="outputs/stage1/coverage_grids.npz", sha256=sha256(ROOT / "outputs" / "stage1" / "coverage_grids.npz"),
                             definition="unchanged from v1 (data-occupied (r, |d0|, pT) cells); v2 adds the 5-region split and "
                                        "the r < 4.4 cm absolute nuisance instead of restricting conclusions"),
        not_preregistered=[
            "beta_1 from the isotropy fit (added after the Stage 1 review, data seen)",
            "6 mS = 40 (35 mS = 15) tracks whose 3D cell is occupied while the 2D cell sum (signed sideband subtraction) is < 10: classified R3",
            "local density sparse term for a gap without a measured n >= 12 bin (gap 2): largest sparse term of the other gaps",
            "full-rank alternatives to the s-closure chi2 (s_closure.posthoc)",
            "bootstrap-sd holdout pulls and Hotelling T2 (holdout.posthoc_bootstrap_pulls, closure tasks_posthoc)",
            "swap closure (pseudo-data third 0, templates third 1): 20 replicas + nominal",
            "fit-yield k diagnostic (scripts/stage2/diag_fit_yield_k.py)",
            "downstream decomposition: beta = 0, slopes only, saturated variant, swap replicas (scripts/stage2/closure_inject_extra.py)",
        ],
    )
    JS.write_text(jdump(J), encoding="utf-8")
    for p in (NZ, JS):
        freeze(p, "Stage 2A calibration interface v2 (read-only for Stage 2B/3)")
    print("npz", hz)
    print("json", sha256(JS))


if __name__ == "__main__":
    main()
