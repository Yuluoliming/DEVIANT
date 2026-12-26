"""Stage 1A calibration interface (read-only input of Stage 1B / 2 / 3).
Reads outputs/stage1/summary.json + summary_arrays.npz and writes
  outputs/stage1/calibration_interface.npz   arrays (SF tables, covariances, spatial-map posterior samples, close pair, density)
  outputs/stage1/calibration_interface.json  definitions, scalars, prescriptions, provenance, sha256 of the NPZ
then freezes both (configs/freeze_log.json).  Refuses to overwrite a frozen interface.
python scripts/stage1/export_interface.py"""
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from deviant import calib as C   # noqa: E402
from deviant.frozen import entry, freeze, guard_write, sha256   # noqa: E402

OUT = ROOT / "outputs" / "stage1"
JS, NZ = OUT / "calibration_interface.json", OUT / "calibration_interface.npz"
PROV = ["configs/stage1a_rules.json", "configs/ks_cuts_0b.json", "configs/pu_reweight_rule_stage1.json", "configs/pu_table_stage1_lo.json",
        "data/aux/golden_json/Cert_271036-284044_13TeV_Legacy2016_Collisions16_JSON.txt", "configs/manifests/gate0_closure.json"]


def main():
    for p in (JS, NZ):
        guard_write(p)
    S = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    A = np.load(OUT / "summary_arrays.npz", allow_pickle=False)
    arr = {}
    models = {}
    for n in ("binned", "ptbinned", "ramp"):
        f = S["fits"][n]
        x = A[f"{n}_x"]
        shift = A[f"{n}_x_sb"] - x
        scale = float(f["scale"])
        arr[f"{n}_names"] = A[f"{n}_names"]
        arr[f"{n}_x"] = x
        arr[f"{n}_cov_boot"] = A[f"{n}_cov_boot"]                   # bootstrap: data + MC statistics, normalisation, tails, G prior
        arr[f"{n}_cov_laplace"] = A[f"{n}_cov_laplace"]             # fit posterior (includes the ramp priors)
        arr[f"{n}_cov_stat"] = A[f"{n}_cov_rec"]                    # recommended: bootstrap correlations, max variance, x scale^2
        arr[f"{n}_method_shift"] = shift                            # sideband-subtraction yields minus fixed-tail fit yields
        arr[f"{n}_cov_total"] = A[f"{n}_cov_rec"] + np.outer(shift, shift)
        models[n] = dict(chi2=f["chi2"], ndf=f["ndf"], p_value=f["p_value"], chi2_scale_factor=scale,
                         n_laplace_dominated=f["n_laplace_dominated"],
                         chi2_sideband=f["chi2_sb"], ndf_sideband=f["ndf_sb"])
    arr["m_samples"] = A["m_samples"].astype(np.float32)           # (B, 4, 192): replica, gap (index 1-3), spatial cell
    arr["m_nominal"] = A["m_nominal"]
    R0 = pickle.loads((OUT / "replicas" / "main_000.pkl").read_bytes())
    arr["m_statvar_nominal"] = R0["spatial"]["m_statvar"]          # statistical variance of each nominal m (noise-bias term)
    arr["close_pair_R"], arr["close_pair_sd"] = A["dr_nominal"], A["dr_boot_sd"]
    arr["density_DR"], arr["density_DR_err"], arr["density_nmean"] = A["nd_nominal"], A["nd_err"], A["nd_nmean"]
    np.savez_compressed(NZ, **arr)
    hz = sha256(NZ)
    b, r = S["beta"], S["rho"]["export"]
    J = dict(
        name="DEVIANT Stage 1A K_S0 tracking calibration interface", version=1, created=time.strftime("%Y-%m-%d %H:%M:%S"),
        status="read-only for Stage 1B / 2 / 3; produced under configs/stage1a_rules.json (frozen before any Data/MC ratio was computed)",
        npz=dict(file=str(NZ.relative_to(ROOT)).replace("\\", "/"), sha256=hz, arrays={k: list(v.shape) for k, v in arr.items()}),
        provenance={p: (entry(ROOT / p) or {}).get("sha256") for p in PROV},
        samples=dict(data="30 DoubleMuon 2016 G/H files, golden JSON mask, all events (Z->mumu subset = cross-check)",
                     mc="LO DY 35670 sf_denom third (event % 3 == 0) only, generator weight x Stage 1 PU weight",
                     ks="frozen K_S0 cuts, legs pT > 1 GeV (pT > 0.7 GeV sample = ramp-crossing check only)",
                     bootstrap_replicas=S["n_replicas"]),
        cells=dict(gaps_cm=[[4.4, 7.3], [7.3, 10.2], [10.2, 25.5]], d0_edges_cm={str(g): C.D0E[g].tolist() for g in (1, 2, 3)},
                   abs_eta_edges=C.ETAE.tolist(), probe="leg with the larger |d0| (|dxy| at the beam spot)",
                   reference="gap 1, probe |d0| < 1.25 cm: S = 1 by definition (per K_S0 pT x |eta| normalisation)"),
        sf_model=dict(
            per_track="S(leg) = s[gap, d0 bin, |eta| band] x (1 + beta_gap ln(pT / 2 GeV)) (binned model; parameter order = binned_names)",
            ramp_alternative="S(leg) = A[gap, |eta|] x R(d0; c + delta w, w e^lns, D) / R(d0; c, w, D) x (1 + beta_gap ln(pT/2)); R = 1 - D / (1 + exp(-(d0 - c) / w))",
            ramp_shapes={str(g): dict(c=C.RAMP[g][0], w=C.RAMP[g][1], D=C.RAMP[g][2]) for g in (1, 2, 3)},
            pinned_rule="a free s whose (gap, d0 bin, |eta| band) holds the probe of no usable cell in a fit is pinned at 1 "
                        "(prior row, sd 1e-3): it is reached only through second legs and ran away (|s| ~ 1e4) in ~5% of bootstrap "
                        "replicas before this rule. Not pre-registered. A pinned value is NOT a measurement.",
            pinned_nominal=S["diagnostics"]["binned"]["pinned_nominal"],
            pinned_replica_counts=S["diagnostics"]["binned"]["pinned_replica_counts"],
            covariance="cov_total = cov_stat + shift shift^T. cov_stat: bootstrap correlation matrix with per-parameter variance "
                       "s^2 max(var_bootstrap, var_Laplace), s = max(1, sqrt(chi2/ndf)) (PDG-style scale). shift = sideband-yield refit minus "
                       "fit-yield fit (one fully correlated method nuisance). Not pre-registered: chosen after seeing chi2/ndf > 1 and "
                       "prior-dominated ramp parameters; cov_boot and cov_laplace are exported unchanged.",
            fits=models),
        ln_pt_slope_nuisance={str(g): dict(beta=b[str(g)]["nominal"], sigma=b[str(g)]["sd"], sigma_bootstrap=b[str(g)]["boot_sd"],
                                           sideband=b[str(g)]["sideband"],
                                           prescription="carried to large |d0| as N(beta, sigma); beta_1 = 0 (absorbed by the normalisation)")
                              for g in (2, 3)},
        red_line=dict(rule=S["red_line"]["verdict_rule"], verdict=S["red_line"]["verdict"], flag_gap=S["red_line"]["flag_gap"],
                      restricted_fit={k: S["red_line"]["restricted_fit"][k] for k in ("nominal", "boot_sd", "mad_sd", "q16", "q84")},
                      restricted_sideband={k: S["red_line"]["restricted_sb"][k] for k in ("nominal", "boot_sd", "mad_sd", "q16", "q84")},
                      allcells_fit={k: S["red_line"]["allcells_fit"][k] for k in ("nominal", "boot_sd", "q16", "q84")},
                      beta_equivalent=S["red_line"]["beta_equivalent"],
                      consequence_per_frozen_rule="RED -> conclusions restricted to the 3D-covered region (data-occupied (r, |d0|, pT) "
                                                  "cells of outputs/stage1/coverage_grids.npz, Fig 2) until the user decides otherwise",
                      power_note="the gap-2 ratio has a bootstrap 68% interval of about +-9% around +7.8%: the 5% test has little power",
                      note="ratios t[pT>4]/t[1-2 GeV] - 1 for gaps 1, 2, 3; gap 1 = closure (normalisation region)"),
        vertex_term=dict(G1=1.0, prior_relative_sd={"2": C.SIG_GREL[2], "3": C.SIG_GREL[3]}, sigma_k={str(k): C.SIG_G[k] for k in (1, 2, 3)},
                         note="G2, G3 ~ N(1, sd) sampled in every bootstrap replica (already inside cov_stat); bin 2 = the user's 3.3%",
                         remeasured_stage1=S["g_vertex"]["all_events"]["ratio"]),
        double_loss=dict(rho=r["rho"], rho_stat=r["stat"], rho_fake_envelope=r["fake_envelope"], rho_total_sd=r["total_sd"],
                         prescription="pair yields fix S1 S2 G (1 + correlated loss); the single-track SF in this file is for rho = 0; "
                                      "for correlated loss use ln S -> ln S x 2 / (2 - rho), rho a nuisance with this prior",
                         rho_q16_q84=[S["rho"]["per_gap"]["combined"]["rho_f"]["q16"], S["rho"]["per_gap"]["combined"]["rho_f"]["q84"]],
                         physical_range_note="rho is physical in [0, 1]; the measurement does not exclude either end at 1 sigma",
                         per_gap={k: v["rho_f"] for k, v in S["rho"]["per_gap"].items()}),
        spatial_map=dict(cells="per gap: signed K_S0 eta edges [-2.4,-1.6,-0.9,0,0.9,1.6,2.4] x 8 vertex-phi bins x run blocks "
                               "[278820,279700,280400,283410,284045); index = (seta * 8 + sphi) * 4 + run_block",
                         constraint="sum_c w_c m_k(c) = 1 in every (gap, |eta| band); m = sqrt(R2 share ratio)",
                         posterior="m_samples in the NPZ (all bootstrap replicas, whole map); per-pair factor m^2 (both legs)",
                         nominal_pair_factor="max(m_nominal^2 - m_statvar_nominal, 0): noise-bias corrected, as used in the joint S-m fit "
                                             "(not pre-registered); cells outside the cell-use rule have no m (factor 1)",
                         run_block_shares=S["spatial"]["share_run"],
                         summary={k: v for k, v in S["spatial"].items() if k in ("1", "2", "3")}),
        close_pair=dict(edges_dR=C.DRE.tolist(), reference=S["close_pair"]["reference"], per_gap=S["close_pair"]["per_gap"],
                        prescription="per-track factor envelope [min(R, sqrt R), max(R, sqrt R)] (one-track vs both-track interpretation)"),
        local_density=dict(edges=C.NDE.tolist(),
                           per_gap={k: dict(gamma=v["gamma"], gamma_sd=max(v["gamma_boot_sd"], v["gamma_fit_err"]), gamma_boot_sd=v["gamma_boot_sd"],
                                            gamma_fit_err=v["gamma_fit_err"], n_mean_gap=v["n_mean_gap"]) for k, v in S["local_density"]["per_gap"].items()},
                           sd_note="gamma_sd = max(bootstrap, fit error); gap 1 overlaps the reference region, so its bootstrap spread is a near-closure",
                           prescription="per-track factor exp(gamma_k (n - n_mean_k) / 2) inside S_k; does not enter rho"),
        holdout=dict(n_tasks=S["tasks"]["n"], pull_rms=S["tasks"]["pull_rms"], cover68=S["tasks"]["cover68"], N_eff=S["tasks"]["N_eff_sum"],
                     N_eff_eig=S["tasks"]["N_eff_eig"], gp=dict(rms_gp=S["gp"]["rms_gp"], rms_ramp=S["gp"]["rms_ramp"])),
        validity_region=dict(file="outputs/stage1/coverage_grids.npz", sha256=sha256(OUT / "coverage_grids.npz"),
                             definition="data-occupied (r, |d0|, pT) cells (>= 10 sideband-subtracted K_S0 legs, Step 0A grid); data K_S0 "
                                        "exist only at 4.4 <= r < 25.5 cm, so r < 4.4 cm is extrapolation by construction"),
        not_preregistered=[
            "binned s with no usable probe cell pinned at 1 (sf_model.pinned_rule)",
            "spatial map: the frozen cell-use rule (Y >= 30 data and MC, rel. error < 0.5) applied to map cells; m^2 - var noise-bias correction",
            "covariance recipe cov_stat (chi2 scale, max of bootstrap and Laplace variance)",
            "failed yield fits -> NaN (cell dropped); replicas with a NaN holdout numerator dropped from N_eff only",
            "close pair reference dR >= 0.3 (the dR >= 0.45 bin is empty with legs pT > 1 GeV)",
            "prior-dominated parameters compared with the posterior pull; ramp-model beta used in the cross-checks",
            "Z and pT > 0.7 GeV cross-checks with 100 replicas; York fit on points centred per (gap, |eta| band, run block)",
            "spatial S-m alternation stopped after 2 iterations (pair-factor mean and sd change < 0.1%)",
        ],
    )
    JS.write_text(json.dumps(J, indent=1, default=lambda v: v.item() if hasattr(v, "item") else (v.tolist() if hasattr(v, "tolist") else str(v))),
                  encoding="utf-8")
    for p in (NZ, JS):
        freeze(p, "Stage 1A calibration interface (read-only for Stage 1B/2/3)")
    print("npz", hz)
    print("json", sha256(JS))
    print(hashlib.sha256(JS.read_bytes()).hexdigest() == sha256(JS))


if __name__ == "__main__":
    main()
