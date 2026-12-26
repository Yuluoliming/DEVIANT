"""Stage 2A calibration interface v2.1 (configs/stage2a_rules.json amended by configs/stage2a_v2p1_rules.json, frozen
2026-12-17 07:12:59 before any v2.1 fit). Reads summary_v2p1.json + summary_v2p1_arrays.npz, closure_v2p1.json,
closure_inject_v2p1.json, diag_fit_yield_k_v2p1.json, regions.json and the frozen v2 interface (for the v2 -> v2.1 table), writes
  outputs/stage2/calibration_interface_v2p1.npz / .json
then freezes both. The v1 and v2 interfaces are not touched. Refuses to overwrite.
python scripts/stage2/export_interface_v2p1.py"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from deviant import calib as C1   # noqa: E402
from deviant import calib2 as C   # noqa: E402
from deviant.frozen import entry, freeze, guard_write, load_frozen, sha256, verify   # noqa: E402

OUT = ROOT / "outputs" / "stage2"
JS, NZ = OUT / "calibration_interface_v2p1.json", OUT / "calibration_interface_v2p1.npz"
PROV = ["configs/stage2a_v2p1_rules.json", "configs/stage2a_rules.json", "configs/stage1a_rules.json", "configs/ks_cuts_0b.json",
        "configs/pu_reweight_rule_stage1.json", "configs/pu_table_stage1_lo.json",
        "data/aux/golden_json/Cert_271036-284044_13TeV_Legacy2016_Collisions16_JSON.txt",
        "outputs/stage1/calibration_interface.json", "outputs/stage1/calibration_interface.npz",
        "outputs/stage2/calibration_interface_v2.json", "outputs/stage2/calibration_interface_v2.npz"]
QK = ("lgbm_B", "lgbm_S", "part_B", "part_S")


def jdump(o):
    return json.dumps(o, indent=1, ensure_ascii=False,
                      default=lambda v: v.item() if hasattr(v, "item") and np.ndim(v) == 0 else (v.tolist() if hasattr(v, "tolist") else str(v)))


def lean_tasks(T):
    return {c: {p: {k: v for k, v in d.items() if k not in ("rel_resid", "z_boot")} for p, d in T[c].items()} for c in T}


def main():
    for p in (JS, NZ):
        guard_write(p)
    for p in ("configs/stage2a_rules.json", "outputs/stage2/calibration_interface_v2.json", "outputs/stage2/calibration_interface_v2.npz",
              "outputs/stage1/calibration_interface.json", "outputs/stage1/calibration_interface.npz"):
        verify(ROOT / p)
    R21 = load_frozen(ROOT / "configs" / "stage2a_v2p1_rules.json")
    R = load_frozen(ROOT / "configs" / "stage2a_rules.json")
    S = json.loads((OUT / "summary_v2p1.json").read_text(encoding="utf-8"))
    A = np.load(OUT / "summary_v2p1_arrays.npz", allow_pickle=False)
    CL = json.loads((OUT / "closure_v2p1.json").read_text(encoding="utf-8"))
    CI = json.loads((OUT / "closure_inject_v2p1.json").read_text(encoding="utf-8"))
    DG = json.loads((OUT / "diag_fit_yield_k_v2p1.json").read_text(encoding="utf-8"))
    RG = json.loads((OUT / "regions.json").read_text(encoding="utf-8"))
    V2 = json.loads((OUT / "calibration_interface_v2.json").read_text(encoding="utf-8"))
    arr = {}
    for n in ("binned", "binned_sat", "ramp"):
        for k, kk in (("names", "names"), ("x", "x"), ("cov_stat", "cov_stat"), ("cov_total", "cov_total"), ("cov_boot", "cov_boot"),
                      ("cov_laplace", "cov_laplace"), ("method_shift", "shift")):
            arr[f"{n}_{k}"] = A[f"{n}_{kk}"]
    for tag in ("joint", "joint_sat"):
        for k in ("names", "x", "cov_stat", "cov_total", "shift"):
            arr[f"{tag}_{k}"] = A[f"{tag}_{k}"]
    for rho in (0.0, 0.2, 0.35, 0.5, 0.7, 1.0):
        arr[f"binned_rho{rho}_x"] = A[f"binned_rho{rho}_x"]
        arr[f"binned_rho{rho}_laplace_sd"] = A[f"binned_rho{rho}_laplace_sd"]
    N = S["normalisation"]
    arr["norm_N_fit"], arr["norm_N_fit_err"] = np.asarray(N["N_fit"]), np.asarray(N["N_fit_err"])
    arr["norm_N_sb"], arr["norm_N_sb_err"] = np.asarray(N["N_sb"]), np.asarray(N["N_sb_err"])
    arr["beta1_fit_replicas"], arr["beta1_sat_replicas"] = A["beta1_fit_reps"], A["beta1_sat_reps"]
    for pre in ("", "sat_"):
        arr[f"{pre}m_shrunk_nominal"], arr[f"{pre}p_shrunk_nominal"] = A[f"{pre}m_shrunk_nominal"], A[f"{pre}p_shrunk_nominal"]
        arr[f"{pre}m_raw_nominal"], arr[f"{pre}m_statvar_nominal"] = A[f"{pre}m_raw_nominal"], A[f"{pre}m_statvar_nominal"]
        arr[f"{pre}m_samples_shrunk"] = A[f"{pre}m_samples_shrunk"].astype(np.float32)
        arr[f"{pre}tau2_replicas"] = A[f"{pre}tau2_reps"]
        arr[f"{pre}close_pair_R"], arr[f"{pre}close_pair_sd"] = A[f"{pre}dr_nominal"], A[f"{pre}dr_boot_sd"]
        for k in ("DR", "DR_err", "DR_boot", "nmean", "yM", "gamma", "gamma_reps", "f", "drbar", "n_anchor", "sparse_sd", "single_ref",
                  "single_ref_err", "single_ref_boot_sd"):
            arr[f"{pre}density_{k}"] = A[f"{pre}density_{k}"]
    np.savez_compressed(NZ, **arr)
    hz = sha256(NZ)
    b1 = S["beta1"]
    # v2 -> v2.1 headline changes
    v2f = V2["sf_model"]["fits"]
    ch = dict(
        chi2_fit=dict(v2=f"{v2f['binned']['chi2']:.1f}/{v2f['binned']['ndf']}", v2p1=S["chi2_criterion"]["fit"]),
        chi2_sb=dict(v2=f"{v2f['binned']['chi2_sb']:.1f}/{v2f['binned']['ndf_sb']}", v2p1=S["chi2_criterion"]["sb"]),
        beta1=dict(v2=[V2["beta_1"]["nominal"], V2["beta_1"]["sd_total"]], v2p1=[b1["fit"]["beta1"], b1["fit"]["sd_total"]]),
        beta1_sat=dict(v2=[V2["beta_1"]["saturated"]["beta1"], V2["beta_1"]["sd_total_saturated"]], v2p1=[b1["sat"]["beta1"], b1["sat"]["sd_total"]]),
        beta={g: dict(v2=[V2["sf_model"]["beta"][g]["nominal"], V2["sf_model"]["beta"][g]["total_sd"]],
                      v2p1=[S["beta"][g]["nominal"], S["beta"][g]["total_sd"]]) for g in ("2", "3")},
        rho=dict(v2=[V2["double_loss"]["rho"], V2["double_loss"]["rho_total_sd"]], v2p1=[S["rho"]["rho"], S["rho"]["total_sd"]]),
        tau=dict(v2=[V2["spatial_map"]["summary"][g]["tau"] for g in ("1", "2", "3")], v2p1=[S["spatial"][g]["tau"] for g in ("1", "2", "3")]),
        task_rms={c: dict(v2={p: V2["holdout"]["summary"][c][p]["rms"] for p in ("model", "const", "none")},
                          v2p1={p: S["tasks"][c][p]["rms"] for p in ("model", "model_sat", "const", "none")}) for c in ("inner", "pt", "logo_tasks")},
    )
    sym = CI.get("symmetric", {})
    J = dict(
        name="DEVIANT Stage 2A K_S0 tracking calibration interface", version="2.1", created=time.strftime("%Y-%m-%d %H:%M:%S"),
        status="read-only for Stage 2B / 3; produced under configs/stage2a_rules.json amended by configs/stage2a_v2p1_rules.json (frozen "
               "2026-12-17 07:12:59, before any v2.1 fit). Supersedes v2 for new work; v1 and v2 (outputs/stage1/calibration_interface.*, "
               "outputs/stage2/calibration_interface_v2.*) are unchanged.",
        disclosure=dict(v2=R["disclosure"], v2p1=R21["disclosure"]),
        user_decisions_2026_12_17=R21["user_decisions_2026_12_17"],
        documentation_fixes=R["documentation_fixes"],
        npz=dict(file=str(NZ.relative_to(ROOT)).replace("\\", "/"), sha256=hz, arrays={k: list(v.shape) for k, v in arr.items()}),
        provenance={p: (entry(ROOT / p) or {}).get("sha256") for p in PROV},
        samples=dict(data="30 DoubleMuon 2016 G/H files, golden JSON mask, all events (as v1, v2)",
                     mc="LO DY 35670 thirds sf_denom (0) and train (1), event % 3 in {0, 1}; generator weight x Stage 1 PU weight. "
                        "Third 2 (eval) is not read (tests/test_stage2a.py, tests/test_stage2a_v2p1.py guards).",
                     ks="frozen K_S0 cuts (configs/ks_cuts_0b.json), legs pT > 1 GeV", bootstrap_replicas=S["n_replicas"]),
        cells=V2["cells"],
        parent_k=dict(definition=R21["parent_k"], parents_nominal=S["parents_k"],
                      halving_test={k: dict(criterion=DG[k]["criterion"], main_cells=DG[k]["main_cells"]["table"],
                                            normalisation_bins=DG[k]["normalisation_bins"]["table"], v2_main_cells=DG[k].get("v2_main_cells_table"))
                                    for k in ("main", "null", "swap") if k in DG},
                      code="deviant.kpar21 (parent_k21, kget, yields21, normalisation21)"),
        normalisation=dict(definition=R["normalisation"], ks_pt_edges=C.KPT.tolist(), abs_eta_edges=C.KETA.tolist(), n_bins=C.NKB,
                           parent_k="R(K_S0 |eta| band) and R(all) (v2.1)", chi2_criterion=S["chi2_criterion"],
                           chi2_criterion_saturated=S["chi2_criterion_sat"], fallback_bins=N["fallback_bins"]),
        pre_drop_baseline=C.PRE_DROP,
        pre_drop=R["pre_drop"],
        sf_model=dict(
            central="nominal (D2: fixed before the v2.1 fit; not replaced by the saturated variant whatever its error)",
            per_track="matched tracks, gap from truth r (r < 7.3 -> 1, 7.3-10.2 -> 2, >= 10.2 -> 3): S = s[gap, |d0| bin, |eta| band] x "
                      "(1 + beta_gap l) x m*_gap(cell) x f_gap(n) [x (1 + eps_abs) if r < 4.4 cm]; unmatched: (1 + beta_1 l) x (1 + eps_abs)",
            variants=dict(
                nominal=dict(l="ln(pT / 2 GeV)", beta_1="beta_1.fit", binned="binned_*", joint="joint_* (beta[1] first)", map="m_* (no prefix)",
                             density="density_*", close_pair="close_pair_*"),
                saturated=dict(l="ln(min(pT, 4 GeV) / 2 GeV)", beta_1="beta_1.saturated", binned="binned_sat_* (own sideband refit and method shift)",
                               joint="joint_sat_*", map="sat_m_*", density="sat_density_*", close_pair="sat_close_pair_*",
                               per_track="deviant.iface2.V2Params(..., sat=True)")),
            ramp="RampModel2 alternative (ramp_*), nominal only",
            beta_meaning="beta_2, beta_3 are absolute ln pT slopes; beta_1 is fixed in the main fit through the normalisation coupling N[kb] / F_ref[kb](beta_1)",
            covariance="cov_stat = bootstrap correlation x max(var_boot, var_Laplace) per parameter; NO chi2 scale. cov_total = cov_stat + "
                       "shift shift^T (shift = sideband refit minus fit-yield fit). joint_*: the same construction for (beta_1, binned vector), "
                       "beta_1 bootstrap-correlated with s and beta_2, beta_3 (use this for propagation; binned_* alone treats beta_1 as fixed).",
            pinned_rule=R["sf_models"]["pinned_rule"], fits=S["fits"], beta=S["beta"], joint=S["joint"], joint_sat=S["joint_sat"]),
        beta_1=dict(label="isotropy fit added after the Stage 1 review; NOT pre-registered in Stage 1 (data seen); method frozen in v2",
                    method=R["beta_1_isotropy"], fit=b1["fit"], saturated=b1["sat"], sideband=b1["sb"], saturated_sideband=b1["sat_sb"],
                    nominal=b1["fit"]["beta1"], sd_total=b1["fit"]["sd_total"], sd_total_saturated=b1["sat"]["sd_total"],
                    sd_note="sd_total = hypot(max(bootstrap sd, Laplace error), sideband method shift)"),
        r_lt_4p4=dict(R["r_lt_4p4"], sigma=C.SIG_ABS, source=R["disclosure"].get("r_lt_4p4_source")),
        regions=V2["regions"],
        spatial_map=dict(R["spatial_map"], summary={k: v for k, v in S["spatial"].items() if k in ("1", "2", "3")},
                         summary_saturated={k: v for k, v in S["spatial_sat"].items() if k in ("1", "2", "3")},
                         run_block_shares=S["spatial"]["share_run"], index=V2["spatial_map"]["index"],
                         arrays="m_shrunk_nominal / p_shrunk_nominal (4, 192), m_samples_shrunk (B, 4, 192); sat_ prefix: saturated variant"),
        double_loss=dict(R["double_loss"], rho=S["rho"]["rho"], rho_total_sd=S["rho"]["total_sd"], rho_truncated_01=S["rho"]["truncated_01"],
                         rho_detail=S["rho"], rho_grid=S["rho_grid"],
                         pair_survival="P(both) / P_MC = rho min(S_a, S_b) + (1 - rho) S_a S_b (deviant.calib2.pair_factor)"),
        close_pair=dict(edges_dR=C1.DRE.tolist(), prescription="as v1: per-track factor envelope [min(R, sqrt R), max(R, sqrt R)]",
                        arrays="close_pair_R, close_pair_sd (4, n dR bins); sat_close_pair_*"),
        local_density=dict(R["local_density"], per_gap=S["local_density"]["per_gap"], per_gap_saturated=S["local_density_sat"]["per_gap"],
                           sparse_fallback_gaps=S["local_density"]["sparse_fallback_gaps"],
                           single_ratio_ref=S["local_density"]["single_ratio_ref"],
                           high_density_ks="n >= 8 measured directly up to the 10-12 bin; n >= 12 extrapolated with gamma + sparse nuisance",
                           preview=CI.get("density_v2p1")),
        low_power_ln_pt_diagnostic=dict(R["red_line_diagnostic"], data=S["red_line_diagnostic"],
                                        false_red_rate_null_closure=(CL.get("null") or {}).get("red_line_false_alarm"),
                                        false_red_rate_swap_closure=(CL.get("swap") or {}).get("red_line_false_alarm")),
        holdout=dict(definition=R["holdout_tasks"],
                     literal={k: {p: {q: v[p][q] for q in ("n", "rms", "mean", "cover68", "N_eff", "N_eff_eig", "rms_unit_68", "max_abs")}
                                  for p in ("model", "model_sat", "const", "none")} for k, v in S["tasks"].items() if k in ("inner", "pt", "logo_tasks")},
                     bootstrap=lean_tasks(S["tasks_bootstrap"]),
                     note="literal = pre-registered Stage 1A pulls (Laplace sigma_P, beta_1 fixed); bootstrap = pre-registered from v2.1 on "
                          "(bootstrap sd of each numerator, Hotelling T2). model_sat = saturated variant. Inner tasks cover ~11% of the tagger sensitivity."),
        mc_mc_closure=dict(definition=R["mc_mc_closure"], amendment=R21["mc_mc_closure"],
                           null=CL.get("null"), swap=CL.get("swap"), injection=CL.get("inj"), symmetric_beta=CL.get("symmetric_beta"),
                           downstream=dict(scenarios=CI.get("scenarios"), symmetric=sym, draws_sd={k: v["sd"] for k, v in CI.get("draws", {}).items()},
                                           replica_sd={kind: {lab: {q: float(np.std([r[f"{lab}_{q}"] for r in rows], ddof=1)) for q in QK}
                                                              for lab in ("full_nom", "full_sat", "no_slopes_nom")}
                                                       for kind, rows in CI.get("replicas", {}).items()},
                                           map_comparison_beta0=CI.get("map_comparison_beta0"), map_tau=CI.get("map_tau"),
                                           closure_bias_systematic={var: {q: sym[f"{var}_full"][q]["closure_bias_syst"] for q in QK}
                                                                    for var in ("nom", "sat") if f"{var}_full" in sym},
                                           note="closure_bias_systematic = |(Delta_null + Delta_swap) / 2| of the full interface: recorded for "
                                                "Stage 2B as a systematic, no correction applied")),
        changes_from_v2=ch,
        known_issues=[
            dict(issue="fit-yield parent peak width (v2 known issue 1): FIXED in v2.1",
                 detail="parent k per (gap, |eta| band, probe pT bin) with fallbacks (deviant.kpar21); pre-registered halving test "
                        "(every band x yield-bin median of (odd+even)/all in [0.97, 1.03]) passes all 9 rows on data, null and swap; "
                        "band-2 300-1000 median 0.787 -> 1.004 (data), 0.86 -> 0.993 (null). Band-2 recovery of all three task "
                        "classes passes in null, swap and inj (closure_v2p1.json band2_recovery)."),
            dict(issue="parent k at the frozen fit bound 2.0",
                 detail="data parents P|1|2|2, P|2|2|1, P|2|2|2, P|3|2|1 (|eta| > 1.6, probe pT bins 1-2) sit at the upper bound of "
                        "deviant.ks.fit_mass_scaled; 21 of 154 data main cells use one (null 7/150, swap 11/148). Bound not changed "
                        "(rules: no further retuning); the halving test passes regardless. Open for Stage 2B as a diagnostic."),
            dict(issue="odd-half normalisation in |eta| > 1.6",
                 detail="data normalisation bins in band 2 with 300-1000 candidates (3 bins): (odd+even)/all median 0.936 "
                        "[0.907, 0.955] (null 0.976, swap 1.004). Enters only the odd-event normalisation of the holdout tasks, "
                        "not the all-data interface fit."),
            dict(issue="pT holdout regions use the pT-integrated band parent P(g, e, -1)",
                 detail="halving medians in band 2: data 0.991, null 0.962, swap 1.028; worst data region 0.904 (gap 3, band 1, "
                        "|d0| < 1, yield 1085, k_all 1.98 vs k_odd 1.62)."),
            dict(issue="literal s-closure (bootstrap cov_stat) still above the chi2(57) reference at full rank",
                 detail="null 108.8/57, swap 159.2/57 with 80 replicas (rank 57). With n = 80 bootstrap replicas the inverse "
                        "sample covariance inflates the expectation to p(n-1)/(n-p-2) = 214; the finite-sample Hotelling F "
                        "reference gives p = 0.96 (null) and 0.74 (swap) - post hoc, not pre-registered. The D3 primary criterion "
                        "(Laplace correlation x max(var_boot, var_Laplace)) passes: null 55.1/57 (p 0.55), swap 53.1/57 (p 0.62). "
                        "inj: 20 replicas, rank 19, literal invalid (Stage 2B rule n_rep >= n_param + 10)."),
            dict(issue="ln pT slope extrapolation dominates the downstream uncertainty (v2 known issue, reduced, not removed)",
                 detail="full nominal interface on null / swap pseudo-data: S50 LGBM efficiency shift +9.5% / -10.8% (v2: +11.3% "
                        "/ -12.7%); symmetric mean -0.65%, half-difference 10.2% vs cov_total prediction 17.2% (z 0.59). "
                        "Saturated variant: +3.6% / -3.6%, symmetric +0.03%, half-difference 3.6% vs 7.2%. beta = 0 (no slopes): "
                        "symmetric -0.41%. Central choice stays nominal (D2)."),
            dict(issue="injection response attenuated",
                 detail="injected truth (1 + 0.05 ln(pT/2), gap 3 |d0| >= 2 cm x 0.95) moves S50 LGBM by +4.76%; inj minus "
                        "null on the same pseudo-data: nominal +2.0% (keep probability min(0.85 S, 1) clips 17% of tracks in inj vs "
                        "9% in null), saturated +1.2% (by construction: the saturated slope does not follow an unsaturated "
                        "injection above 4 GeV). Fitted slopes respond correctly (beta inj - null = +0.044, +0.045, +0.045)."),
            dict(issue="saturated pT-task calibration uses its own F_ref",
                 detail="model_sat pT holdout predictions use F_ref from the saturated reference pairs (fref(P4s, wm, beta_1 sat)) "
                        "and are therefore not numerically identical to the nominal pT-task calibration, contrary to the "
                        "parenthetical in configs/stage2a_v2p1_rules.json saturated_variant; disclosed, not changed."),
            dict(issue="ln pT red-line diagnostic has no power",
                 detail="RED on data and in 91% (null) / 90% (swap) / 95% (inj) of closure replicas; low-power diagnostic only."),
        ],
        validity_region=V2["validity_region"],
        not_preregistered=[
            "beta_1 from the isotropy fit (added after the Stage 1 review, data seen; method frozen in v2)",
            "6 mS = 40 (35 mS = 15) tracks whose 3D cell is occupied while the 2D cell sum is < 10: classified R3 (as v2)",
            "local density sparse term for a gap without a measured n >= 12 bin: largest sparse term of the other gaps (as v2)",
            "everything in configs/stage2a_v2p1_rules.json was written after the v2 results were seen (disclosure.v2p1)",
        ],
    )
    JS.write_text(jdump(J), encoding="utf-8")
    for p in (NZ, JS):
        freeze(p, "Stage 2A calibration interface v2.1 (read-only for Stage 2B/3)")
    print("npz", hz)
    print("json", sha256(JS))


if __name__ == "__main__":
    main()
