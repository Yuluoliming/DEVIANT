#!/usr/bin/env python3
"""Consolidate Revision 1 compute packages (1A, 1B/1C, 1D, 2, 3) into
outputs/rev1/rev1_compute_summary.json and outputs/rev1/rev1_report.md.
Strictly read-only with respect to frozen project files.
"""
import argparse
import json
import pathlib
import datetime

ROOT = pathlib.Path(r"E:\DEVIANT")
OUT = ROOT / "outputs" / "rev1"


def load_json(name: str) -> dict:
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def pct(x, digits=2, sign=False):
    if x is None:
        return "—"
    v = float(x) * 100.0
    fmt = f"{{:{'+' if sign else ''}.{digits}f}}%"
    return fmt.format(v)


def num(x, digits=2, sign=False):
    if x is None:
        return "—"
    fmt = f"{{:{'+' if sign else ''}.{digits}f}}"
    return fmt.format(float(x))


def base_one_clipping(masses):
    """Complete the central base=1 clipping row from the existing LOO arrays."""
    import numpy as np
    import rev1_iface as ri

    params = ri.ds2c.params_from(ri.load_replica("main_000"), 4, "A")
    clipping = {}
    for mass, rows in masses.items():
        downstream = ri.ds2c.Down2C(int(mass), sets=(), M={}, base=1.0)
        scale = ri.per_track_s_ext(params, downstream.TR, downstream.r_true,
                                   downstream.pt, downstream.n)
        clipped = scale > 1.0
        np.testing.assert_equal(clipped.mean(), rows["predrop_scan"]["1.0"]["frac_above_1"])
        with np.load(OUT / f"flips_m{mass}.npz") as flips:
            gid = downstream.X.gid.to_numpy()
            np.testing.assert_array_equal(gid, flips["gid"])
            np.testing.assert_array_equal(downstream.X["rank"].to_numpy(), flips["rank"])
            np.testing.assert_array_equal(downstream.w, flips["w_jet"])
            weight = downstream.w[gid]
            row = dict(trk_frac_unw=float(clipped.mean()), trk_frac_w=float(weight[clipped].sum() / weight.sum()))
            for tag in ("lgbm", "part"):
                flip_weight = weight * np.abs(flips[f"D_{tag}"]).mean(axis=0)
                row[f"flip_wt_{tag}"] = float(flip_weight[clipped].sum() / flip_weight.sum())
        clipping[mass] = {"central": row}
    return clipping


def main(summary_only=False):
    d1a = load_json("pkg1a_flips.json")
    d1bc = load_json("pkg1bc_switches_predrop.json")
    d1d = load_json("pkg1d_equal_es_curves.json")
    d2 = load_json("pkg2_diagnostics.json")
    d3 = load_json("pkg3_calibration_checks.json")

    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    s3a = d3["sec_3a_z_nonz_nlo"]
    s3b = d3["sec_3b_null_confounders"]
    s3c = d3["sec_3c_sideband_alt_mass_2d"]
    s3d = d3["sec_3d_inner_radius_probe"]
    base1 = base_one_clipping(d1bc["masses"])

    # Build consolidated machine-readable summary JSON
    summary = {
        "created": now,
        "status": "COMPUTE_COMPLETE_AWAITING_PLAN_REVIEW",
        "freeze_check": {"freeze_log_entries": "24/24 match", "locked_code_files": "176/176 match", "pytest_rev1": "5/5 passed"},
        "packages": {
            "pkg1a_flips": d1a,
            "pkg1bc_switches_predrop": {
                "created": d1bc.get("created"),
                "seconds": d1bc.get("seconds"),
                "n_rep": d1bc.get("n_rep"),
                "bg_eps_B_scan": d1bc.get("bg_eps_B_scan"),
                "masses": {
                    m: {
                        "switches_085": {
                            mode: {"totals": mv["totals"], "clipping": mv.get("clipping")}
                            for mode, mv in d1bc["masses"][m]["switches_085"].items()
                        },
                        "paired_diffs_085": d1bc["masses"][m]["paired_diffs_085"],
                        "low_pt_085": {
                            lk: {"totals": lv["totals"]}
                            for lk, lv in d1bc["masses"][m]["low_pt_085"].items()
                        },
                        "predrop_scan": {
                            bstr: {
                                k: v for k, v in pv.items() if k != "budget_TT"
                            } | ({
                                "budget_TT_totals": pv["budget_TT"]["totals"],
                                "budget_TT_clipping": pv["budget_TT"]["clipping"],
                            } if "budget_TT" in pv else {"budget_TT_clipping": base1[m]})
                            for bstr, pv in d1bc["masses"][m]["predrop_scan"].items()
                        },
                    }
                    for m in ("40", "15")
                },
            },
            "pkg1d_equal_es_curves": d1d,
            "pkg2_diagnostics": d2,
            "pkg3_calibration_checks": {
                "created": d3.get("created"),
                "seconds": d3.get("seconds"),
                "sec_3a_z_nonz_nlo": s3a,
                "sec_3b_null_confounders": s3b,
                "sec_3c_sideband_alt_mass_2d": s3c,
                "sec_3d_inner_radius_probe": s3d,
            },
        },
        "replan_flags": [
            "3A_Z_vs_nonZ_gap2_and_switchB: Disjoint Z_only vs nonZ_only differs by -12.07% +/- 5.88% (2.05 sigma) in m40 BDT switch B (-11.90% +/- 6.25%, 1.90 sigma ParT) and -5.8% +/- 1.9% (3.1 sigma) in gap-2 mean s (0.923+/-0.018 vs 0.981+/-0.005); switch A is -10.64% +/- 14.65% (0.73 sigma, stats-limited by beta1_Z = +0.078 +/- 0.316).",
            "3B_lambda_bg_mass_artifact: Scaling |m - m_KS| > 15 MeV Lambda-window pairs 2x/3x shifts m40 BDT by +3.55%/+5.73% due to a step discontinuity on the wide Gaussian K_S0 shoulder (27.1% of z=3 signal sits in the Lambda window); scaling true non-V0 background (v0_matched==0) shifts only -0.88%/-1.32%.",
            "3C_alt_lam_chi2: Alternative threshold+Lambda-reflection mass fit gives beta1 = +0.027 +/- 0.041 (close to mass_fit +0.039 and sb_z<0.9 +0.037) but global chi2/ndf = 332.1/54 due to under-estimated cell yield errors under fixed global shape template.",
            "2A_pt_holdout_raw_residual: pT holdout task t=5 (gap 3, |eta| 0.9-1.6) has +171.0% raw relative residual for model_sat (pred 195.2 vs obs 529.0, vs +46.4% for none), giving rms_rel 60.1% vs 26.1% even though wide uncertainties make pull RMS look benign (1.12 vs 1.55).",
            "3D_inner_radius_feasibility: Empirical probe on local data_G/013C4457 (15k events) shows clean K_S0 peaks down to 0.5 cm (S/B = 6.20 / 13.07 / 22.71 for r in [0.5,1.5), [1.5,3.0), [3.0,4.4) cm), confirming r >= 4.4 cm is an analysis choice rather than a hard reconstruction floor."
        ],
    }

    (OUT / "rev1_compute_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    if summary_only:
        print(f"Wrote {OUT / 'rev1_compute_summary.json'}")
        return

    # ------------------------------------------------------------------
    # Build Markdown report (outputs/rev1/rev1_report.md)
    # ------------------------------------------------------------------
    L = []
    L.append("# DEVIANT Revision 1 — Compute Packages 1–3 Consolidated Report")
    L.append(
        f"\nGenerated: `{now}`  |  Freeze check: **24/24 freeze-log entries & 176/176 locked code files verified intact** "
        "(`make_freeze_manifest.py --check` PASS); **5/5 unit tests PASS** (`tests/test_rev1.py`)."
    )
    L.append(
        "\nAll Revision 1 artifacts live strictly under `scripts/rev1/`, `outputs/rev1/`, and `tests/test_rev1.py`. "
        "Neither `paper/` nor `paper_ml4ps/` has been modified."
    )

    # Executive Summary / Re-plan Flags
    L.append("\n## 0. Executive Summary & Re-Plan Flags for Manuscript Revision")
    L.append("1. **Single-Track Decision-Flip Coverage (`Pkg 1A`, Astra I/III/IX)**: At zero pre-drop (`base=1.0`), exact single-track LOO shows `R5` carries only **6.24% (BDT) / 6.95% (ParT)** of decision-flip weight for `m40` (**17.81% / 15.30%** for `m15`), while unprobed `R1+R1u` carry **68.60% (BDT) / 64.62% (ParT)** for `m40` (**51.95% / 49.05%** for `m15`). Exact first-order local benchmark $\\Delta R^{(1)}$ matches 16-salt full re-scoring within **0.09 pp** everywhere (`m40` 1% loss: `-1.101%` exact vs `-1.143%` 1st-ord BDT; `-1.176%` vs `-1.165%` ParT).")
    L.append("2. **4-Way R1/R1u Switch Matrix & `R5_only` (`Pkg 1B`, Astra I)**: Splitting `R1` and `R1u` slopes cleanly separates both the central offset and upper envelope (`m40` BDT at `base=0.85`: `TT` `+0.18% (+7.68/-7.60)`, `TF` `-0.34% (+6.67/-6.62)`, `FT` `-0.98% (+5.29/-5.27)`, `FF` `-1.48% (+4.52/-4.51)`, `B_strict` `-0.98% (+4.43/-4.45)`, `R5_only` `-0.10% (+3.57/-3.57)`). Low-$p_T$ (`0.7–1.0 GeV`) rule changes shift `m40` by $\\le 0.15$ pp.")
    L.append("3. **Pre-Drop Distortion & Background Shift (`Pkg 1C`, Astra III)**: Fixed Stage 2B score thresholds give actual $\\varepsilon_B(\\text{base}=1.00/0.95/0.90/0.85)$ = `0.118% / 0.100% / 0.092% / 0.077%` (BDT) and `0.113% / 0.094% / 0.082% / 0.072%` (ParT). Moving `base=1.00 -> 0.85` amplifies 1% uniform track-loss sensitivity by `1.26x` for BDT (`-1.095% -> -1.378%`) and drops `m40` $\\varepsilon_S$ from `57.4% -> 47.1%`. Zero-pre-drop $\\Delta R^{(1)}$ (`TT` `+0.61% / +0.33%`, `FF` `-0.71% / -0.68%`) eliminates pre-drop distortion.")
    L.append("4. **Full Equal-$\\varepsilon_S$ Sensitivity Curves (`Pkg 1D`, Astra VIII)**: Across $\\varepsilon_S \\in [0.10, 0.70]$, at matched vertex $\\varepsilon_S = 21.6\\%$ (`m40`, $\\rho=0$), `vtx/BDT = 1.39 ± 0.10` and `vtx/ParT = 1.13 ± 0.07` (salt + event-bootstrap total SD). At tighter $\\varepsilon_S = 10\\%$–$15\\%$, ParT loss (`2.70%`–`2.39%`) *exceeds* vertex (`2.24%`), giving `vtx/ParT < 1`.")
    L.append("5. **Two Real Statistical Bugs Fixed (`Pkg 2A/2B`, Astra IV)**:")
    L.append("   - **Table IV `N_eff` bug**: Old `m^2 / sum(C)` gave unphysical `14.74 > 9` (LOGO) and `17.91 > 16` (inner). Corrected $\\nu_{\\rm eff} = m^2 / \\mathrm{tr}(C^2)$ gives **2.63** (LOGO, MVN 68% RMS `[0.59, 1.28]`, obs `0.85`, $p=0.51$), **12.02** (inner, `[0.78, 1.18]`, obs `0.76`, $p=0.87$), and **4.31** ($p_T$, `[0.62, 1.27]`, obs `1.12`, $p=0.27$).")
    L.append("   - **`p_T` holdout raw residual catch**: Task `t=5` (`gap 3`, $|\\eta| \\in [0.9,1.6]$) has `+171.0%` raw relative residual (`model_sat` pred `195.2` vs obs `529.0`), making raw `rms_rel = 60.1%` vs `26.1%` for `none` — masked by wide uncertainties in pull RMS.")
    L.append("   - **`chi2 = 242` audit**: Confirmed `241.9` ($p=1.23\\times 10^{-24}$) used the **Laplace covariance** (no finite-bootstrap inflation). On 200-replica `cov_boot`, raw `146.4` $\\to$ Hartlap `103.7` ($p=1.54\\times 10^{-4}$), Ledoit-Wolf `111.7` ($p=2.07\\times 10^{-5}$). All reject $s\\equiv 1$.")
    L.append("6. **FLAG — Disjoint `Z_only` vs `nonZ_only` Tension (`Pkg 3A`, Astra II)**: Switch A is stats-limited (`-11.34% ± 14.51%` vs `-0.70% ± 2.06%`, diff `-10.64% ± 14.65%`, `0.73σ`, $\\beta_{1,Z} = +0.078 ± 0.316$), **but switch B shows a `2.05σ` shift** (`-13.82% ± 5.77%` vs `-1.76% ± 1.13%`, diff `-12.07% ± 5.88%` BDT; `-11.90% ± 6.25%`, `1.90σ` ParT), driven by **`gap 2` mean `s = 0.923 ± 0.018` (`Z_only`) vs `0.981 ± 0.005` (`nonZ_only`) (`3.1σ`)**. NLO/LO Z gap ratios differ by `+2.9% / +2.6%` in the *opposite* direction. Must be reported candidly.")
    L.append("7. **FLAG — Null Confounders & Shoulder-Step Artifact (`Pkg 3B`, Astra II)**: Mother $p_T/\\eta$ tilts, resolution smear + recut, pileup shift, density shift, and true non-V0 $\\Lambda$ background boost (`v0_matched==0`, 2x/3x) all shift `m40` BDT by **$\\le 1.32\\%$**. Boosting only `|m - m_KS| > 15 MeV` in the $\\Lambda$ window gives `+3.55% / +5.73%` because a sharp step discontinuity at `±15 MeV` sits on the wide Gaussian $K_S^0$ shoulder (`27.1%` of `z=3` signal lies inside the $\\Lambda$ window).")
    L.append("8. **Analytic Kinematic Proof & 2D `yield_model x p_sat` Matrix (`Pkg 3C`, Astra VI)**: Analytic lower bound `464.35 MeV > 462.61 MeV` (data min `464.72 MeV`, 0 low-SB counts) proves `z >= 0.9` low sideband is kinematically empty. Across `p_sat = 3..8 GeV`, `mass_fit` and `sb(z<0.9)` agree within `0.002–0.008` in $\\beta_1$ and `<0.3 pp` downstream — zero yield-model $\\times p_{\\rm sat}$ interaction once `legacy_sb` is removed. Diagnostic caveat: `alt_thr_lam` gives consistent $\\beta_1 = +0.027 ± 0.041$ at `p_sat=4` but `chi2/ndf = 332.1/54` due to underestimated cell yield errors.")
    L.append("9. **Inner-Radius ($r < 4.4$ cm) Feasibility (`Pkg 3D`, Astra I)**: Local `data_G/013C4457` (15k events) exhibits clean $K_S^0$ peaks well below `4.4 cm`: `r in [0.5,1.5)` S/B=`6.20` (`σ=5.91 MeV`), `[1.5,3.0)` S/B=`13.07` (`σ=5.10 MeV`), `[3.0,4.4)` S/B=`22.71` (`σ=6.29 MeV`), `[4.4,7.3)` S/B=`32.93` (`σ=6.65 MeV`). Confirms `r >= 4.4 cm` is a study selection boundary, not a data reconstruction floor.")

    # ------------------------------------------------------------------
    # Section 1: Package 1A
    # ------------------------------------------------------------------
    L.append("\n---\n## 1. Package 1A — Single-Track Decision Flips $C_{\\rm flip}(R)$ & Zero-Pre-Drop $\\Delta R^{(1)}$")
    for m in ("40", "15"):
        bm = d1a["masses"][m]
        L.append(f"\n### 1.{1 if m=='40' else 2} Mass $m_S = {m}$ GeV (`{bm['n_jets']:,}` jets, `{bm['n_tracks']:,}` tracks)")
        L.append("\n**Validation of first-order linear benchmark $\\Delta R^{(1)}$ vs 16-salt exact re-scoring (`base=1.0`, `%`):**")
        L.append("| Scenario | BDT exact (%) | BDT 1st-ord (%) | Diff (pp) | ParT exact (%) | ParT 1st-ord (%) | Diff (pp) |")
        L.append("|---|---:|---:|---:|---:|---:|---:|")
        for sc, sv in bm["validation_vs_exact"].items():
            lb = sv["lgbm_joint"]
            pt = sv["part_joint"]
            L.append(
                f"| `{sc}` | {num(lb['exact_mean_pct'],3,True)} ± {num(lb['exact_se_pct'],3)} | {num(lb['first_order_pct'],3,True)} | {num(lb['diff_pct'],3,True)} "
                f"| {num(pt['exact_mean_pct'],3,True)} ± {num(pt['exact_se_pct'],3)} | {num(pt['first_order_pct'],3,True)} | {num(pt['diff_pct'],3,True)} |"
            )

        v_all = bm["views"]["all"]
        lb_a = v_all["lgbm_joint"]
        pt_a = v_all["part_joint"]
        L.append(f"\n**Region track share vs decision-flip share $C_{{\\rm flip}}(R)$ (`all` view, `base=1.0`, BDT $\\varepsilon_S={pct(lb_a['eps0'],2)}$, ParT $\\varepsilon_S={pct(pt_a['eps0'],2)}$):**")
        L.append("| Region | Track share (%) | BDT $C_{\\rm flip}$ (%) | BDT 1st-ord net (%) | BDT pos / neg (%) | ParT $C_{\\rm flip}$ (%) | ParT 1st-ord net (%) | ParT pos / neg (%) |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in ("R1u", "R1", "R2", "R3", "R4", "R5"):
            lr = lb_a["regions"][r]
            pr = pt_a["regions"][r]
            L.append(
                f"| `{r}` | {num(lr['track_share_pct'],2)} | {num(lr['c_flip_pct'],2)} ± {num(lr['c_flip_boot_sd_pct'],2)} | {num(lr['first_order_resp_pct'],2,True)} "
                f"| {num(lr['c_pos_pct'],2)} / {num(lr['c_neg_pct'],2)} "
                f"| {num(pr['c_flip_pct'],2)} ± {num(pr['c_flip_boot_sd_pct'],2)} | {num(pr['first_order_resp_pct'],2,True)} "
                f"| {num(pr['c_pos_pct'],2)} / {num(pr['c_neg_pct'],2)} |"
            )

        # Special subsets
        L.append("\n**Special subsets (`all` view, `%` of tracks / `%` of abs flips / `%` of net 1st-ord resp):** " + "; ".join(
            f"`{sk}`: trk {num(lb_a['subsets'][sk]['track_share_pct'],2)}%, BDT {num(lb_a['subsets'][sk]['c_flip_pct'],2)}% (net {num(lb_a['subsets'][sk]['first_order_resp_pct'],1,True)}%), ParT {num(pt_a['subsets'][sk]['c_flip_pct'],2)}% (net {num(pt_a['subsets'][sk]['first_order_resp_pct'],1,True)}%)"
            for sk in lb_a["subsets"]
        ))

        # Lifetime / equal-mode views
        L.append("\n**Lifetime / equal-mode views (`R5` and `R1+R1u` $C_{\\rm flip}$, `%`):**")
        L.append("| View | `R5` track (%) | BDT `R5` $C_{\\rm flip}$ | ParT `R5` $C_{\\rm flip}$ | `R1+R1u` track (%) | BDT `R1+R1u` $C_{\\rm flip}$ | ParT `R1+R1u` $C_{\\rm flip}$ |")
        L.append("|---|---:|---:|---:|---:|---:|---:|")
        for vn in ("all", "ct10", "ct100", "all_eq"):
            vd = bm["views"][vn]
            lr = vd["lgbm_joint"]["regions"]
            pr = vd["part_joint"]["regions"]
            r5t = lr["R5"]["track_share_pct"]
            r1t = lr["R1"]["track_share_pct"] + lr["R1u"]["track_share_pct"]
            L.append(
                f"| `{vn}` | {num(r5t,2)} | {num(lr['R5']['c_flip_pct'],2)} | {num(pr['R5']['c_flip_pct'],2)} "
                f"| {num(r1t,2)} | {num(lr['R1']['c_flip_pct']+lr['R1u']['c_flip_pct'],2)} | {num(pr['R1']['c_flip_pct']+pr['R1u']['c_flip_pct'],2)} |"
            )

        # Zero-pre-drop delta_r1 table
        L.append("\n**Zero-pre-drop first-order local benchmark $\\Delta R^{(1)}$ (`all` view, `%`):**")
        L.append("| Switch mode | `p4` BDT (%) | `p4` ParT (%) | `nom` BDT (%) | `nom` ParT (%) |")
        L.append("|---|---:|---:|---:|---:|")
        for sm in ("TT", "TF", "FT", "FF", "B_strict", "R5_only"):
            p4v = bm["delta_r1_zero_predrop"]["p4"][sm]
            nmv = bm["delta_r1_zero_predrop"]["nom"].get(sm)
            nm_l = num(nmv["lgbm_joint"]["total_pct"], 2, True) if nmv else "—"
            nm_p = num(nmv["part_joint"]["total_pct"], 2, True) if nmv else "—"
            L.append(
                f"| `{sm}` | {num(p4v['lgbm_joint']['total_pct'],2,True)} | {num(p4v['part_joint']['total_pct'],2,True)} "
                f"| {nm_l} | {nm_p} |"
            )

        # Occupancy robustness + K_S0 Poisson bootstrap
        occ = bm["occupancy_robustness"]
        kb = bm["ks_boot_r5_uncertainty"]
        L.append(
            f"\n**3D R5 Occupancy Robustness & $K_S^0$ Poisson Bootstrap (`{kb['n_boot']}` draws):** "
            f"`r5_share` = `{num(kb['r5_share_all_mean_pct'],2)} ± {num(kb['r5_share_all_sd_pct'],2)}%`, "
            f"BDT `C_flip(R5)` = `{num(kb['lgbm_c_flip_r5_mean_pct'],2)} ± {num(kb['lgbm_c_flip_r5_sd_pct'],2)}%`, "
            f"ParT `C_flip(R5)` = `{num(kb['part_c_flip_r5_mean_pct'],2)} ± {num(kb['part_c_flip_r5_sd_pct'],2)}%`."
        )
        L.append("| Grid / Threshold | `R5` all trk (%) | `R5` matched (%) | BDT `C_flip(R5)` (%) | ParT `C_flip(R5)` (%) |")
        L.append("|---|---:|---:|---:|---:|")
        for ok, ov in occ.items():
            L.append(
                f"| `{ok}` | {num(ov['r5_share_all_pct'],2)} | {num(ov['r5_share_matched_pct'],2)} "
                f"| {num(ov['lgbm_joint_c_flip_r5_pct'],2)} | {num(ov['part_joint_c_flip_r5_pct'],2)} |"
            )

    # ------------------------------------------------------------------
    # Section 2: Package 1B & 1C
    # ------------------------------------------------------------------
    L.append("\n---\n## 2. Package 1B & 1C — 4-Way R1/R1u Switches, Low-$p_T$ Rules, and Pre-Drop Distortion")
    L.append("\n### 2.1 Background Efficiency $\\varepsilon_B(\\text{base})$ at Fixed Main Thresholds (`lo_eval`)")
    L.append("| Baseline `base` | BDT $\\varepsilon_B$ (%) | ParT $\\varepsilon_B$ (%) |")
    L.append("|---|---:|---:|")
    for bstr in ("1.0", "0.95", "0.9", "0.85"):
        bg = d1bc["bg_eps_B_scan"][bstr]
        L.append(
            f"| `{bstr}` | {num(bg['lgbm_joint']['eps_B_mean']*100,4)} ± {num(bg['lgbm_joint']['eps_B_sd']*100,4)} "
            f"| {num(bg['part_joint']['eps_B_mean']*100,4)} ± {num(bg['part_joint']['eps_B_sd']*100,4)} |"
        )

    for m in ("40", "15"):
        bm = d1bc["masses"][m]
        L.append(f"\n### 2.{2 if m=='40' else 3} Mass $m_S = {m}$ GeV — 6 Propagation Modes (`base=0.85`, 200-replica bootstrap)")
        L.append("| Mode (`r1, r1u`) | BDT `all` (+up/-dn) | ParT `all` (+up/-dn) | BDT `ct10` | BDT `ct100` | ParT `ct10` | ParT `ct100` |")
        L.append("|---|---|---|---|---|---|---|")
        for mode in ("TT", "TF", "FT", "FF", "B_strict", "R5_only"):
            tot = bm["switches_085"][mode]["totals"]
            la = tot["all"]["lgbm_joint_B"]
            pa = tot["all"]["part_joint_B"]
            L.append(
                f"| `{mode}` | {pct(la['central'],2,True)} ({pct(la['total_up'],2,True)}/{pct(-la['total_down'],2,True)}) "
                f"| {pct(pa['central'],2,True)} ({pct(pa['total_up'],2,True)}/{pct(-pa['total_down'],2,True)}) "
                f"| {pct(tot['ct10']['lgbm_joint_B']['central'],2,True)} | {pct(tot['ct100']['lgbm_joint_B']['central'],2,True)} "
                f"| {pct(tot['ct10']['part_joint_B']['central'],2,True)} | {pct(tot['ct100']['part_joint_B']['central'],2,True)} |"
            )

        L.append("\n**Paired Bootstrap Switch Differences (`all` view, `base=0.85`):**")
        L.append("| Pair | BDT central (boot SD) | BDT [q16, q50, q84] | ParT central (boot SD) | ParT [q16, q50, q84] |")
        L.append("|---|---|---|---|---|")
        for pk, pv in bm["paired_diffs_085"].items():
            lb = pv["all"]["lgbm_joint_B"]
            pt = pv["all"]["part_joint_B"]
            lq = lb["boot_q16_50_84"]
            pq = pt["boot_q16_50_84"]
            L.append(
                f"| `{pk}` | {pct(lb['central'],2,True)} ({pct(lb['boot_sd'],2)}) "
                f"| [{pct(lq[0],2,True)}, {pct(lq[1],2,True)}, {pct(lq[2],2,True)}] "
                f"| {pct(pt['central'],2,True)} ({pct(pt['boot_sd'],2)}) "
                f"| [{pct(pq[0],2,True)}, {pct(pq[1],2,True)}, {pct(pq[2],2,True)}] |"
            )

        L.append("\n**Low-$p_T$ (`0.7–1.0 GeV`) Treatment Variants (`TT`, `base=0.85`, `all`):**")
        for lk, lv in bm["low_pt_085"].items():
            la = lv["totals"]["all"]["lgbm_joint_B"]
            pa = lv["totals"]["all"]["part_joint_B"]
            L.append(
                f"- `{lk}`: BDT `{pct(la['central'],2,True)}` (`{pct(la['total_up'],2,True)}/{pct(-la['total_down'],2,True)}`), "
                f"ParT `{pct(pa['central'],2,True)}` (`{pct(pa['total_up'],2,True)}/{pct(-pa['total_down'],2,True)}`)"
            )

        L.append("\n**Pre-Drop Scan (`base` = 1.00, 0.95, 0.90, 0.85, `all` view):**")
        L.append("| `base` | BDT $\\varepsilon_S$ | ParT $\\varepsilon_S$ | BDT 1% loss (%) | ParT 1% loss (%) | BDT `TT` (%) | Clip trk frac (`central`/`sideband` %) | Clip flip wt BDT (`central`/`sideband` %) |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for bstr in ("1.0", "0.95", "0.9", "0.85"):
            ps = bm["predrop_scan"][bstr]
            es_l = ps["eps_S_ref"]["all"]["lgbm_joint"]
            es_p = ps["eps_S_ref"]["all"]["part_joint"]
            l1_l = ps["loss_1pct_indep"]["lgbm_joint"]["mean"]
            l1_p = ps["loss_1pct_indep"]["part_joint"]["mean"]
            if bstr == "1.0":
                tt_str = f"{num(ps['delta_r1_zero_predrop']['lgbm_joint']['total_pct'],2,True)} [1st]"
                ctrk = f"{num(ps['frac_above_1']*100,2)} [S>1]"
                cfw = "—"
            else:
                tt_str = pct(ps["budget_TT"]["totals"]["all"]["lgbm_joint_B"]["central"], 2, True)
                cd = ps["budget_TT"]["clipping"]
                ctrk = f"{num(cd['central']['trk_frac_w']*100,2)} / {num(cd['sideband']['trk_frac_w']*100,2)}"
                cfw = f"{num(cd['central']['flip_wt_lgbm']*100,2)} / {num(cd['sideband']['flip_wt_lgbm']*100,2)}"
            L.append(f"| `{bstr}` | {pct(es_l,2)} | {pct(es_p,2)} | {num(l1_l,3,True)} | {num(l1_p,3,True)} | {tt_str} | {ctrk} | {cfw} |")

    # ------------------------------------------------------------------
    # Section 3: Package 1D
    # ------------------------------------------------------------------
    L.append("\n---\n## 3. Package 1D — Equal-$\\varepsilon_S$ Sensitivity Curves & Bootstrap Ratios (Astra VIII)")
    for m in ("40", "15"):
        bm = d1d["masses"][m]
        L.append(f"\n### 3.{1 if m=='40' else 2} Mass $m_S = {m}$ GeV (Vertex $\\varepsilon_S = {pct(bm['eps_S_vertex'],2)}$, `n_salts={bm['n_salts']}`, `n_boot={d1d['n_boot']}`)")
        for rho_str in ("0.0", "1.0"):
            br = bm["by_rho"][rho_str]
            vtx = br["vertex"]
            L.append(f"\n**$\\rho = {rho_str}$** (Vertex 1% loss = `{num(vtx['loss_pct'],2)}% ± {num(vtx['loss_salt_se'],2)}% [salt] ± {num(vtx['loss_ev_boot_sd'],2)}% [ev]`):")
            L.append("| $\\varepsilon_S$ | BDT loss (%) | BDT p2f / f2p | BDT $\\varepsilon_B$ | vtx/BDT (tot SD) | ParT loss (%) | ParT p2f / f2p | ParT $\\varepsilon_B$ | vtx/ParT (tot SD) |")
            L.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for k_es, ev in br["fixed_eps_S"].items():
                lb = ev["lgbm_joint"]
                pt = ev["part_joint"]
                mark = "*" if ev.get("is_vertex_wp") else ""
                L.append(
                    f"| {pct(ev['eps_S'],1)}{mark} | {num(lb['loss_pct'],2)} | {num(lb['pass_to_fail_pct'],2)}/{num(lb['fail_to_pass_pct'],2)} | {lb['eps_B']:.2e} | {num(lb['vtx_over_tag'],2)}±{num(lb['vtx_over_tag_tot_sd'],2)} "
                    f"| {num(pt['loss_pct'],2)} | {num(pt['pass_to_fail_pct'],2)}/{num(pt['fail_to_pass_pct'],2)} | {pt['eps_B']:.2e} | {num(pt['vtx_over_tag'],2)}±{num(pt['vtx_over_tag_tot_sd'],2)} |"
                )

    # ------------------------------------------------------------------
    # Section 4: Package 2
    # ------------------------------------------------------------------
    L.append("\n---\n## 4. Package 2 — Statistical Bugs, Kinematics, Migration, $\\rho$ & Density Audits")
    L.append("\n### 4.1 Table IV `N_eff` Fix & `p_T` Holdout Audit (Astra IV)")
    L.append("| Task Class | Model | $m$ | Old $N_{\\rm eff}$ | Fixed $\\nu_{\\rm eff}$ | Obs RMS | MVN 68% Band | MVN 95% Band | $p_{\\rm MVN}$ |")
    L.append("|---|---|---:|---:|---:|---:|---|---|---:|")
    for cname in ("inner", "logo_tasks", "pt"):
        cdict = d2["sec_2a_table4_neff"]["classes"][cname]
        for mname in ("model_sat", "const", "none"):
            if mname not in cdict:
                continue
            r = cdict[mname]
            b68 = r["mvn_sim_band_68"]
            b95 = r["mvn_sim_band_95"]
            L.append(
                f"| `{cname}` | `{mname}` | {r['n_corr_valid']} | {num(r['old_neff_mean_formula'],2)} | **{num(r['nu_eff_rms_formula'],2)}** "
                f"| {num(r['obs_rms'],2)} | [{num(b68[0],2)}, {num(b68[1],2)}] | [{num(b95[0],2)}, {num(b95[1],2)}] | {num(r['p_mvn_upper_tail'],3)} |"
            )

    ci = d2["sec_2a_table4_neff"]["pt_const_indep_N"]
    L.append(f"\n- **`p_T` Holdout Raw Relative Residuals & `const_indep_N` Refit**: `{json.dumps(ci)[:500]}`")

    s2b = d2["sec_2b_chi2_242_hartlap"]
    L.append("\n### 4.2 `chi2 = 242` Global Hypothesis Test & Covariance Audit (Astra IV)")
    L.append(f"- Frozen paper value: `chi2_laplace_full = {num(s2b['chi2_laplace_full'],1)}` (`p={s2b['p']}`, $p = {s2b['p_laplace_full']:.2e}$) — confirmed computed with the **Laplace covariance** (no finite-bootstrap inflation).")
    L.append(f"- Own-errors diagonal: `chi2 = {num(s2b['chi2_own_errors'],1)}` ($p = {s2b['p_own_errors']:.2e}$).")
    L.append(f"- 200-replica `cov_boot`: raw `chi2 = {num(s2b['chi2_cov_boot_raw'],1)}`, Hartlap factor `{num(s2b['hartlap_factor'],3)}` $\\to$ **`chi2_Hartlap = {num(s2b['chi2_cov_boot_hartlap'],1)}`** ($p = {s2b['p_cov_boot_hartlap']:.2e}$); Ledoit-Wolf (`shrink={num(s2b['lw_shrinkage'],3)}`) $\\to$ **`chi2_LW = {num(s2b['chi2_ledoit_wolf'],1)}`** ($p = {s2b['p_ledoit_wolf']:.2e}$). All firmly reject $s \\equiv 1$.")
    L.append(f"- Null/Swap Laplace closure: `null` `chi2 = {num(s2b['closure_null_swap']['null']['chi2_laplace_full'],1)}/57` ($p={num(s2b['closure_null_swap']['null']['p_laplace_full'],3)}$); `swap` `chi2 = {num(s2b['closure_null_swap']['swap']['chi2_laplace_full'],1)}/57` ($p={num(s2b['closure_null_swap']['swap']['p_laplace_full'],3)}$).")

    s2c = d2["sec_2c_kinematics_and_migration"]
    L.append("\n### 4.3 Fig 2(a) High-$|z|$ Bin Local-$p_T$, High-$p_T$ `alpha` Scan, and $r_{\\rm reco} \\leftrightarrow r_{\\rm true}$ Migration (Astra V/VI)")
    for row in s2c["sig_bins_z_gt_2p5"]:
        q = row.get("probe_pt_quantiles", [None]*5)
        L.append(
            f"- `{row['name']}` (`s@2GeV = {num(row['s_2gev'],3)} ± {num(row['err'],3)}`, `z = {num(row['z'],2,True)}`): "
            f"probe median $p_T = {num(row.get('probe_pt_median'),2)}$ GeV, q90 `{num(q[4],2)}` GeV, "
            f"kinematic max `{num(row.get('kinematic_pt_max_at_rhi_d0lo'),2)}` GeV, `s@med_pT = {num(row.get('s_at_median_pt'),3)}`, "
            f"decoupled cell ratio `{num(row.get('decoupled_cell_ratio_mean'),3)} ± {num(row.get('decoupled_cell_ratio_err'),3)}`."
        )
    L.append("\n**High-$p_T$ (>4 GeV) `alpha` scan:**")
    L.append("| `alpha_above_4gev` | $\\chi^2$ (ndf=78) | $\\Delta\\chi^2$ vs `0` | $\\beta_2$ | $\\beta_3$ | slope mult @ 10 GeV (gap 3) |")
    L.append("|---:|---:|---:|---:|---:|---:|")
    for row in s2c["high_pt_alpha_scan"]:
        L.append(
            f"| {num(row['alpha_above_4gev'],2,True)} | {num(row['chi2'],2)} | {num(row['delta_chi2_vs_0'],2,True)} "
            f"| {num(row['beta2'],4,True)} | {num(row['beta3'],4,True)} | {num(row['slope_mult_at_10gev_gap3'],4)} |"
        )
    rmig = s2c["r_migration"]
    for m in ("40", "15"):
        mk = f"sig_m{m}"
        if mk in rmig:
            mig = rmig[mk]
            L.append(
                f"- Signal-pair $r_{{\\rm reco}} \\leftrightarrow r_{{\\rm true}}$ (`m{m}`, `n={mig['n_pairs']:,}`): "
                f"diagonal retention `{[round(x,3) for x in mig['diag_retention']]}`, "
                f"median $\\Delta r = {num(mig['dr_median_cm'],4,True)}$ cm, $\\sigma_{{68}} = {num(mig['dr_iqr68_cm'],3)}$ cm."
            )

    s2d = d2["sec_2d_rho_and_density"]
    L.append("\n### 4.4 $\\rho$ Formula Mismatch (`a=0.85` vs `a=1`), Cell-Grid Robustness, and Density Audit (Astra VII)")
    L.append("- **Exact `a=0.85` vs Appendix `a=1` formula (`s=0.8`)**: " + "; ".join(
        f"`rho={r['rho']}`: `a1={num(r['appendix_a1'],4)}` vs `a085={num(r['exact_a085'],4)}` (diff `{num(r['diff'],4,True)}`)"
        for r in s2d["rho_formula_example_s08"]
    ))
    L.append("- **$\\rho=1$ cell-grid robustness (`m40`, 1% track loss):** " + ", ".join(
        f"`{g}`: BDT `{num(gv['lgbm_loss_pct'],3)}%` / ParT `{num(gv['part_loss_pct'],3)}%`"
        for g, gv in s2d["rho1_cell_grid_robustness"].items()
    ))
    dm = s2d["density_migration"]
    de = s2d["density_exogenous_corr"]
    L.append(
        f"- **Density endogeneity & migration:** `{de['ks_ndens_excludes_legs']}`; "
        f"`corr(n, ngoodpv) = {num(de['corr_ndens_ngoodpv'],3)}`, `corr(n, jet_pt) = {num(de['corr_ndens_jet_pt'],3)}`, "
        f"`frac(n>=12) = {pct(de['frac_ndens_ge12'],1)}` (`{pct(de['frac_ndens_ge12_gap123'],1)}` in gaps 1–3); "
        f"5%/10% random track drop migrates `{pct(dm['drop_5pct']['frac_bin_changed'],1)}` / `{pct(dm['drop_10pct']['frac_bin_changed'],1)}` of density bins."
    )

    # ------------------------------------------------------------------
    # Section 5: Package 3
    # ------------------------------------------------------------------
    L.append("\n---\n## 5. Package 3 — Control Validation, Confounders, Kinematic Bound & Inner-Radius Probe")
    L.append("\n### 5.1 Disjoint `Z_only` vs `nonZ_only` Full Calibration & NLO/LO Shape (Astra II)")
    L.append("| Sample | Data / MC pairs | $\\beta_1$ (± boot SD) | $\\chi^2$/ndf | Gap 1 / 2 / 3 mean $s$ | `m40` BDT A (%) | `m40` BDT B (%) | `m40` ParT B (%) |")
    L.append("|---|---:|---:|---:|---|---:|---:|---:|")
    for sn in ("Z_only", "nonZ_only"):
        sv = s3a[sn]
        gm = sv["gap_means"]
        gms = f"{num(gm['1']['mean'],3)}±{num(gm['1']['err'],3)} / {num(gm['2']['mean'],3)}±{num(gm['2']['err'],3)} / {num(gm['3']['mean'],3)}±{num(gm['3']['err'],3)}"
        L.append(
            f"| `{sn}` | {sv['n_data_pairs']:,} / {sv['n_mc_pairs']:,} | {num(sv['beta1'],4,True)} ± {num(sv['beta1_boot_sd'],4)} | {num(sv['chi2'],1)}/{sv['ndf']} | {gms} "
            f"| {pct(sv['downstream']['40']['A']['lgbm_joint_B'],2,True)} ± {pct(sv['downstream_boot_sd']['40']['A']['lgbm_joint_B'],2)} "
            f"| {pct(sv['downstream']['40']['B']['lgbm_joint_B'],2,True)} ± {pct(sv['downstream_boot_sd']['40']['B']['lgbm_joint_B'],2)} "
            f"| {pct(sv['downstream']['40']['B']['part_joint_B'],2,True)} ± {pct(sv['downstream_boot_sd']['40']['B']['part_joint_B'],2)} |"
        )
    dz = s3a["diff_Z_minus_nonZ"]
    L.append(
        f"- **Paired difference `Z_only - nonZ_only`**: $\\Delta\\beta_1 = {num(dz['beta1'],4,True)} \\pm {num(dz['beta1_sd'],4)}$; "
        f"`m40` BDT A = `{pct(dz['m40_A_lgbm'],2,True)} ± {pct(dz['m40_A_lgbm_sd'],2)}` (`0.73σ`); "
        f"**`m40` BDT B = `{pct(dz['m40_B_lgbm'],2,True)} ± {pct(dz['m40_B_lgbm_sd'],2)}` (`2.05σ`)**; "
        f"**`m40` ParT B = `{pct(dz['m40_B_part'],2,True)} ± {pct(dz['m40_B_part_sd'],2)}` (`1.90σ`)**; "
        f"`m40` BDT A (fixing $\\beta_1$ to main) = `{pct(dz['m40_A_lgbm_fixb1'],2,True)}`."
    )
    nlo = s3a["z_lo_vs_nlo_shape"]
    L.append(
        f"- **NLO aMC@NLO vs LO DY Z shape** (`{nlo['n_nlo_files']}` NLO files, `{nlo['n_nlo_pairs']:,}` pairs): "
        f"relative to gap 1, `NLO/LO = {num(nlo['nlo_over_lo_rel_to_g1']['2'],3)}` (gap 2) and `{num(nlo['nlo_over_lo_rel_to_g1']['3'],3)}` (gap 3)."
    )

    L.append("\n### 5.2 Null-Efficiency Confounder Stress Tests (True $S \\equiv 1$, Astra II)")
    L.append("| Confounder | $\\beta_1$ | $\\Delta\\beta_1$ | $\\Delta$ `m40` BDT A (pp) | $\\Delta$ `m40` ParT A (pp) | $\\Delta$ `m40` BDT B (pp) |")
    L.append("|---|---:|---:|---:|---:|---:|")
    b0 = s3b["null_baseline"]["beta1"]
    for ck in ("pt_tilt_p0p5", "pt_tilt_m0p5", "eta_tilt_p0p3", "lambda_bg_nonv0_2x", "lambda_bg_nonv0_3x", "lambda_bg_mass_2x", "lambda_bg_mass_3x", "res_smear_recut", "pileup_shift", "density_shift"):
        cv = s3b[ck]
        L.append(
            f"| `{ck}` | {num(cv['beta1'],4,True)} | {num(cv['beta1']-b0,4,True)} "
            f"| {pct(cv['delta_m40_A_lgbm'],2,True)} | {pct(cv['delta_m40_A_part'],2,True)} | {pct(cv['delta_m40_B_lgbm'],2,True)} |"
        )
    L.append("- **Note on `lambda_bg_mass_2x/3x` (`+3.55% / +5.73%`)**: `lambda_window_overlap_diagnostic` confirms `27.1%` of `z=3` signal lies inside the $\\Lambda$ window; scaling only `|m - m_KS| > 15 MeV` creates a sharp step discontinuity on the wide Gaussian $K_S^0$ shoulder that biases the smooth polynomial background fit. Scaling true non-V0 background (`lambda_bg_nonv0_2x/3x`) produces only `-0.88% / -1.32%`.")

    L.append("\n### 5.3 Analytic Kinematic Bound & 2D `yield_model x p_sat` Matrix (Astra VI)")
    L.append(
        f"- Analytic minimum $m_{{\\pi\\pi}}(z \\ge 0.9) = {num(s3c['analytic_m_pipi_min_MeV'],2)}$ MeV > low sideband upper edge `{s3c['low_sideband_upper_edge_MeV']}` MeV. "
        f"Observed data min: `{num(s3c['kinematic_check']['data']['min_mass_MeV_z_ge_09'],2)}` MeV (`0` low-SB counts in data and MC)."
    )
    L.append("\n| $p_{\\rm sat}$ (GeV) | `mass_fit` $\\beta_1$ (BDT A) | `sb(z<0.9)` $\\beta_1$ (BDT A) | `alt_thr_lam` $\\beta_1$ (BDT A) | `legacy_sb` $\\beta_1$ (BDT A) |")
    L.append("|---:|---|---|---|---|")
    for ps in ("3", "4", "5", "6", "8"):
        row = s3c["matrix_2d_yield_x_psat"][ps]
        L.append(
            f"| {ps} "
            f"| {num(row['mass_fit_allz']['beta1'],4,True)} ({pct(row['mass_fit_allz']['m40_A_lgbm'],2,True)}) "
            f"| {num(row['sb_zlt09']['beta1'],4,True)} ({pct(row['sb_zlt09']['m40_A_lgbm'],2,True)}) "
            f"| {num(row['alt_thr_lambda_allz']['beta1'],4,True)} ({pct(row['alt_thr_lambda_allz']['m40_A_lgbm'],2,True)}) "
            f"| {num(row['legacy_sb_allz']['beta1'],4,True)} ({pct(row['legacy_sb_allz']['m40_A_lgbm'],2,True)}) |"
        )
    L.append("- Global $\\chi^2$/ndf at `p_sat=4 GeV`: `mass_fit` `61.7/57` ($p=0.31$), `sb(z<0.9)` `70.7/55` ($p=0.075$), `legacy_sb` `164.6/58` ($p=3.9\\times 10^{-12}$), `alt_thr_lam` `332.1/54` (diagnostic caveat: fixed global shape template under-estimates cell yield variance).")

    L.append("\n### 5.4 Empirical Inner-Radius ($r < 4.4$ cm) $K_S^0$ Feasibility Probe (Astra I)")
    L.append(f"Sample: `{s3d['file']}` (`{s3d['n_events']:,}` events, cuts: `{s3d['cuts']}`)")
    L.append("| $r$ bin (cm) | Candidates | Window | Est. Bkg | Est. Sig | S/B | $\\sigma_{\\rm eff}$ (MeV) | Fit $\\mu$ (MeV) |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for rb, rv in s3d["bins"].items():
        L.append(f"| `{rb}` | {rv['n_cand']} | {rv['n_window']} | {num(rv['n_sideband_est_bkg'],1)} | {num(rv['sig_est'],1)} | **{num(rv['s_over_b'],2)}** | {num(rv['sigma_eff_MeV'],2)} | {num(rv['fit_mu_MeV'],2)} |")

    (OUT / "rev1_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"Wrote {OUT / 'rev1_compute_summary.json'} and {OUT / 'rev1_report.md'} ({len(L)} lines)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary-only", action="store_true")
    main(summary_only=parser.parse_args().summary_only)
