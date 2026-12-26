"""Stage 2C calibration interface v2.2 (configs/stage2c_rules.json, frozen before any new file was read). Reads
outputs/stage2c/summary_v2p2.json + summary_v2p2_arrays.npz and the frozen v2.1 interface (for the v2.1 -> v2.2 table), writes
  outputs/stage2/calibration_interface_v2p2.npz / .json
then freezes both. v1, v2 and v2.1 interfaces are not touched. Refuses to overwrite.
DEVIANT_2C_DEV=1 writes to outputs/stage2c/dev/ without freezing (code shake-down only).
python scripts/stage2c/export_interface_v2p2.py"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "stage2c"))
import paths2c as PP   # noqa: E402
from deviant import calib as C1   # noqa: E402
from deviant import calib2 as C   # noqa: E402
from deviant.frozen import entry, freeze, guard_write, load_frozen, sha256, verify   # noqa: E402

OUT = PP.OUT if PP.DEV else ROOT / "outputs" / "stage2"
JS, NZ = OUT / "calibration_interface_v2p2.json", OUT / "calibration_interface_v2p2.npz"
PROV = ["configs/stage2c_rules.json", "configs/manifests/stage2c_dy_ks_extra.json", "configs/stage2a_v2p1_rules.json", "configs/stage2a_rules.json",
        "configs/ks_cuts_0b.json", "configs/pu_reweight_rule_stage1.json", "configs/pu_table_stage1_lo.json",
        "data/aux/golden_json/Cert_271036-284044_13TeV_Legacy2016_Collisions16_JSON.txt",
        "outputs/stage1/calibration_interface.json", "outputs/stage1/calibration_interface.npz",
        "outputs/stage2/calibration_interface_v2.json", "outputs/stage2/calibration_interface_v2.npz",
        "outputs/stage2/calibration_interface_v2p1.json", "outputs/stage2/calibration_interface_v2p1.npz"]
VARS = ("p4", "nom", "p3", "p5", "p6", "p8")


def jdump(o):
    return json.dumps(o, indent=1, ensure_ascii=False,
                      default=lambda v: v.item() if hasattr(v, "item") and np.ndim(v) == 0 else (v.tolist() if hasattr(v, "tolist") else str(v)))


def lean_tasks(T):
    return {c: {p: {k: v for k, v in d.items() if k not in ("rel_resid", "z_boot")} for p, d in T[c].items()} for c in T}


def main():
    if not PP.DEV:
        for p in (JS, NZ):
            guard_write(p)
        for p in ("configs/stage2c_rules.json", "configs/manifests/stage2c_dy_ks_extra.json", "outputs/stage2/calibration_interface_v2p1.json",
                  "outputs/stage2/calibration_interface_v2p1.npz", "outputs/stage2/calibration_interface_v2.json",
                  "outputs/stage1/calibration_interface.json"):
            verify(ROOT / p)
        R = load_frozen(ROOT / "configs" / "stage2c_rules.json")
    else:
        R = json.loads((ROOT / "configs" / "stage2c_rules.json").read_text(encoding="utf-8"))
    S = json.loads((PP.OUT / "summary_v2p2.json").read_text(encoding="utf-8"))
    A = np.load(PP.OUT / "summary_v2p2_arrays.npz", allow_pickle=False)
    V21 = json.loads((ROOT / "outputs" / "stage2" / "calibration_interface_v2p1.json").read_text(encoding="utf-8"))
    arr = {}
    for k in A.files:
        nm = k.split("_", 1)[0]
        if nm not in VARS:
            continue
        a = A[k]
        if a.dtype == np.float64 and a.ndim >= 3:
            a = a.astype(np.float32)
        arr[k] = a
    np.savez_compressed(NZ, **arr)
    hz = sha256(NZ)
    V = S["variants"]
    b21 = V21["beta_1"]
    ch = dict(
        templates=dict(v2p1="LO DY 60-file thirds {0,1} (347,331 K_S0 rows)", v2p2=S["templates"]),
        beta1_unbounded=dict(v2p1=[b21["fit"]["beta1"], b21["sd_total"]], v2p2=[V["nom"]["beta1"]["beta1"], V["nom"]["beta1"]["sd_total"]]),
        beta1_bounded_4GeV=dict(v2p1=[b21["saturated"]["beta1"], b21["sd_total_saturated"]], v2p2=[V["p4"]["beta1"]["beta1"], V["p4"]["beta1"]["sd_total"]]),
        beta={g: dict(v2p1_unbounded=[V21["sf_model"]["beta"][g]["nominal"], V21["sf_model"]["beta"][g]["total_sd"]],
                      v2p2_unbounded=[V["nom"]["beta"][g]["value"], V["nom"]["beta"][g]["sd_total"]],
                      v2p2_bounded=[V["p4"]["beta"][g]["value"], V["p4"]["beta"][g]["sd_total"]]) for g in ("2", "3")},
        main_model=dict(v2p1="unbounded ln(pT / 2 GeV) (D2)", v2p2="bounded ln(min(pT, 4 GeV) / 2 GeV), a physics choice made after the external "
                                                                  "Stage 2 review (disclosure.bounded_main_model)"),
        abs_scale=dict(v2p1="+-2.3% on matched tracks with r < 4.4 cm and on unmatched tracks only (bug)", v2p2="+-2.3% on every track"),
        task_rms={c: dict(v2p1={p: V21["holdout"]["literal"][c][p]["rms"] for p in ("model", "model_sat", "const", "none")},
                          v2p2={p: S["tasks"][c][p]["rms"] for p in ("model", "model_sat", "const", "none") if p in S["tasks"][c]})
                  for c in ("inner", "pt", "logo_tasks") if c in S.get("tasks", {})},
    )
    J = dict(
        name="DEVIANT Stage 2C K_S0 tracking calibration interface", version="2.2", created=time.strftime("%Y-%m-%d %H:%M:%S"),
        status="read-only for Stage 2C downstream / Stage 3; produced under configs/stage2c_rules.json (frozen before any new file was read). "
               "Supersedes v2.1 for new work; v1, v2 and v2.1 interfaces are unchanged.",
        disclosure=R["disclosure"], user_decisions=R["user_decisions_2026_12_17_stage2c"],
        npz=dict(file=str(NZ.relative_to(ROOT)).replace("\\", "/"), sha256=hz, arrays={k: list(v.shape) for k, v in arr.items()}),
        provenance={p: (entry(ROOT / p) or {}).get("sha256") for p in PROV},
        inputs=dict(ks_mc01=sha256(ROOT / "data" / "stage2" / "ks_mc01.parquet"),
                    ks_mc_new=sha256(PP.NEW) if PP.NEW.exists() else None,
                    ks_mc_new_meta=(json.loads((PP.NEW.parent / "ks_mc_new_meta.json").read_text(encoding="utf-8"))
                                    if (PP.NEW.parent / "ks_mc_new_meta.json").exists() else None)),
        samples=dict(data="30 DoubleMuon 2016 G/H files, golden JSON mask, all events (as v1-v2.1)",
                     mc=S["templates"] + "; generator weight x Stage 1 PU weight. The 60-file third 2 (eval) never enters the main calibration.",
                     ks="frozen K_S0 cuts (configs/ks_cuts_0b.json), legs pT > 1 GeV",
                     replicas=dict(main=S["n_main"], definition=R["calibration_v2p2"]["replicas"])),
        recipe_unchanged=R["user_decisions_2026_12_17_stage2c"].get("recipe_unchanged"),
        cells=V21["cells"], regions=V21["regions"], pre_drop_baseline=C.PRE_DROP,
        normalisation=dict(V21["normalisation"], fallback_bins=S["normalisation"].get("fallback_bins")),
        parent_k=dict(definition=V21["parent_k"]["definition"], parents_nominal=S["parents_k"], code="deviant.kpar21"),
        sf_model=dict(
            main="bounded p = 4 GeV: l = ln(min(pT, 4 GeV) / 2 GeV)",
            stress="unbounded l = ln(pT / 2 GeV) (the v2.1 'nominal'): stress-test variant only",
            scan="p in {3, 5, 6, 8} GeV, every one a complete own refit (b = 0..50)",
            per_track="deviant.iface2c.per_track_s(V2cParams(T, beta, m, dens, eps_abs, p, switch)): matched tracks, gap from truth r "
                      "(r < 7.3 -> 1, 7.3-10.2 -> 2, >= 10.2 -> 3): S = s[gap, |d0| bin, |eta| band] x (1 + beta_gap l_p) x m*_gap(cell) x "
                      "f_gap(n); unmatched: (1 + beta_1 l_p); x (1 + eps_abs) on EVERY track. switch 'A' (default, as v2.1): matched r < 4.4 cm "
                      "tracks use gap 1 with its slope; switch 'B': no pT slope on matched r < 4.4 cm tracks and S = 1 on unmatched tracks.",
            arrays="<v>_joint_{names,x,cov_stat,cov_total,shift,reps}, <v>_m_*, <v>_density_*, <v>_close_pair_*, <v>_rho<rho>_x for "
                   "v in p4 (main), nom (stress), p3, p5, p6, p8",
            covariance=V21["sf_model"]["covariance"],
            variants={nm: dict(beta1=V[nm]["beta1"], fit=V[nm]["fit"], fit_sb=V[nm].get("fit_sb"), beta=V[nm]["beta"], n_rep=V[nm]["n_rep"],
                               spatial=V[nm]["spatial"], sparse_sd=V[nm].get("sparse_sd"), gamma=V[nm].get("gamma")) for nm in V}),
        beta_1=dict(label="isotropy fit (added after the Stage 1 review; method frozen in v2)", split=S["beta1_split"],
                    template_sensitivity=S.get("template_sensitivity"),
                    note="split: sd over b = 201..250 (data-only Poisson weights) and b = 251..300 (template-only Poisson weights)"),
        abs_scale=dict(sigma=0.023, applies_to="every track (matched at any r and unmatched), fully correlated", source=R["disclosure"].get("absolute_scale")),
        spatial_map=dict(index=V21["spatial_map"]["index"], summary={nm: V[nm]["spatial"] for nm in ("p4", "nom")}),
        double_loss=dict(rho_grid=S["rho_grid"], pair_survival="P(both) / P_MC = rho min(S_a, S_b) + (1 - rho) S_a S_b (deviant.calib2.pair_factor)"),
        close_pair=dict(edges_dR=C1.DRE.tolist(), prescription="as v1-v2.1: per-track factor envelope [min(R, sqrt R), max(R, sqrt R)]"),
        holdout=dict(literal={k: v for k, v in S["tasks"].items()}, bootstrap=lean_tasks(S["tasks_bootstrap"]) if S.get("tasks_bootstrap") else None,
                     n_rep=S.get("tasks_n_rep"),
                     note="model_sat = bounded p = 4 GeV (the main model; key name kept from v2.1), model = unbounded ln pT (stress variant); "
                          "pT-task model RMS ~1.4 equals the no-calibration RMS (no information gain in the pT extrapolation tasks)"),
        mc_mc_closure=dict(definition=R["calibration_v2p2"]["closure"], null=S["closure"].get("null"), swap=S["closure"].get("swap"),
                           symmetric_beta=S["closure"].get("symmetric_beta")),
        changes_from_v2p1=ch,
        validity_region=V21["validity_region"],
        not_preregistered=[
            "bounded 4 GeV main model: physics choice made after the external Stage 2 review (disclosure.bounded_main_model)",
            "the two-of-three template-set numbers were seen before configs/stage2c_rules.json was written (disclosure.written_after)",
            "everything listed in configs/stage2a_v2p1_rules.json / stage2a_rules.json not_preregistered (unchanged)",
        ],
    )
    JS.write_text(jdump(J), encoding="utf-8")
    if not PP.DEV:
        for p in (NZ, JS):
            freeze(p, "Stage 2C calibration interface v2.2 (read-only for Stage 2C downstream / Stage 3)")
    print("npz", hz, len(arr), "arrays")
    print("json", sha256(JS))


if __name__ == "__main__":
    main()
