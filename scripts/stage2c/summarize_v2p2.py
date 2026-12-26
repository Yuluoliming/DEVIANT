"""Stage 2C v2p2 calibration summary (configs/stage2c_rules.json 'calibration_v2p2', frozen) of data/stage2c/replicas:
  main_000            b = 0 (variants nom, p3, p4, p5, p6, p8; sideband refits; rho grid for nom / p4; holdout tasks)
  main_001..200       data + template Poisson bootstrap (all variants for b <= 50, nom / p4 above; tasks for the replicas that have them)
  main_201..250 / 251..300   data-only / template-only Poisson (beta_1 split)
  null_000..040, swap_000..040   symmetric MC-MC closure (nom, p4)
Per variant: beta_1 (Laplace, bootstrap, sideband shift), joint (beta_1, binned) vector with cov_stat / cov_total (as v2.1), chi2,
beta_2, beta_3, maps (+ shrunk posterior samples), density (+ sparse term), close pair.  Helpers imported from the frozen v2 / v2.1
summaries.  python scripts/stage2c/summarize_v2p2.py  ->  outputs/stage2c/summary_v2p2.json, summary_v2p2_arrays.npz"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts" / "stage1", ROOT / "scripts" / "stage2"):
    sys.path.insert(0, str(p))
from deviant import calib2 as C        # noqa: E402
from deviant import iface2 as IF       # noqa: E402
import summarize_v2 as SV              # noqa: E402
sys.path.insert(0, str(ROOT / "scripts" / "stage2c"))
import paths2c as PP                   # noqa: E402

RD = PP.RD
OUT = PP.OUT
VARS = ("nom", "p3", "p4", "p5", "p6", "p8")
PREDS = ("model", "model_sat", "const", "none")      # 'model_sat' = the p = 4 bounded main model (v2.1 saturated views)


def load(kind, lo, hi):
    out = {}
    for b in range(lo, hi):
        p = RD / f"{kind}_{b:03d}.pkl"
        if p.exists():
            out[b] = pickle.loads(p.read_bytes())
    return out


def view(R, nm):
    return dict(R, spatial=R[f"spatial_{nm}"], drnd=R[f"drnd_{nm}"])


def joint_block(Rm, bs, nm):
    f0 = Rm[0]["fits"][nm]
    names = ["beta[1]"] + list(f0["names"])
    bs = [b for b in bs if nm in Rm[b]["fits"] and Rm[b]["fits"][nm]["ok"]]
    reps = np.array([np.r_[Rm[b]["iso"][nm]["beta1"], SV.pvec(Rm[b]["fits"][nm], f0["names"])] for b in bs])
    reps = reps[np.all(np.isfinite(reps), axis=1)]
    x = np.r_[Rm[0]["iso"][nm]["beta1"], f0["x"]]
    vl = np.r_[Rm[0]["iso"][nm]["beta1_err"] ** 2, np.diag(f0["cov"])]
    cov_b = np.cov(reps.T)
    vb = np.diag(cov_b)
    sd = np.sqrt(np.maximum(vb, vl))
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.nan_to_num(cov_b / np.sqrt(np.outer(vb, vb)))
    np.fill_diagonal(corr, 1.0)
    cov_stat = corr * np.outer(sd, sd)
    out = dict(names=names, x=x, cov_stat=cov_stat, cov_boot=cov_b, sd=sd, n_rep=len(reps), reps=reps)
    if f"{nm}_sb" in Rm[0]["fits"]:
        xs = np.r_[Rm[0]["iso"][f"{nm}_sb"]["beta1"], SV.pvec(Rm[0]["fits"][f"{nm}_sb"], f0["names"])]
        out["shift"] = np.nan_to_num(xs - x)
        out["cov_total"] = cov_stat + np.outer(out["shift"], out["shift"])
    return out


def density_block(Rm, bs, nm):
    R0 = view(Rm[0], nm)
    DR0, err0, nm0, yM0, _, _ = SV.dens(R0)
    bs = [b for b in bs if f"drnd_{nm}" in Rm[b]]
    reps = [SV.dens(view(Rm[b], nm)) for b in bs]
    DRr = np.array([x[0] for x in reps])
    gam0 = np.nan_to_num(SV.gammas(DR0, err0, nm0), nan=0.0)
    gamr = np.array([SV.gammas(x[0], x[1], x[2]) for x in reps])
    T0 = IF.density_table(DR0, yM0, nm0, gam0)
    with np.errstate(invalid="ignore", divide="ignore"):
        lnsd = np.nanstd(np.log(DRr), axis=0, ddof=1)
    sparse = np.zeros(4)
    for g in (1, 2, 3):
        i = [7, 8]
        ok = np.isfinite(lnsd[g, i]) & np.isfinite(yM0[g, i])
        sparse[g] = 0.5 * float(np.sum(yM0[g, i][ok] * lnsd[g, i][ok]) / np.sum(yM0[g, i][ok])) if ok.any() else np.nan
    for g in (1, 2, 3):
        if not np.isfinite(sparse[g]):
            sparse[g] = float(np.nanmax(sparse[1:]))
    return dict(DR=DR0, DR_err=err0, DR_boot=DRr, nmean=nm0, yM=yM0, gamma=gam0, gamma_reps=gamr, f=T0["f"], drbar=T0["drbar"],
                n_anchor=T0["n_anchor"], sparse_sd=sparse)


def spatial_block(Rm, bs, nm):
    R0 = view(Rm[0], nm)
    sp = R0["spatial"]
    bs = [b for b in bs if f"spatial_{nm}" in Rm[b]]
    A = dict(m_raw_nominal=sp["m_raw"], m_statvar_nominal=sp["m_statvar"], m_shrunk_nominal=sp["m_shrunk"], p_shrunk_nominal=sp["p_shrunk"],
             m_samples_shrunk=SV.shrunk_samples(R0, {b: view(Rm[b], nm) for b in bs}, bs),
             m_shrunk_reps=np.array([Rm[b][f"spatial_{nm}"]["m_shrunk"] for b in bs], np.float32),
             tau2_reps=np.array([Rm[b][f"spatial_{nm}"]["tau2"] for b in bs]))
    S = {}
    for g in (1, 2, 3):
        ok = np.isfinite(sp["m_raw"][g])
        S[g] = dict(cells=int(ok.sum()), raw_sd_across_cells=float(np.std(sp["m_raw"][g][ok])),
                    raw_median_stat_sd=float(np.median(np.sqrt(sp["m_statvar"][g][ok]))), tau=float(np.sqrt(sp["tau2"][g])),
                    shrunk_sd_across_cells=float(np.std(sp["m_shrunk"][g][ok])),
                    mean_shrinkage_B=float(np.mean(sp["tau2"][g] / (sp["tau2"][g] + sp["m_statvar"][g][ok]))))
    return S, A


def variant_summary(Rm, bs, nm):
    R0 = Rm[0]
    bsv = [b for b in bs if nm in Rm[b]["fits"]]
    iso0 = R0["iso"][nm]
    reps = np.array([Rm[b]["iso"][nm]["beta1"] for b in bsv])
    S = dict(n_rep=len(bsv))
    b1 = dict(beta1=iso0["beta1"], laplace_err=iso0["beta1_err"], boot_sd=float(np.std(reps, ddof=1)), boot_q16_50_84=np.quantile(reps, [.16, .5, .84]).tolist(),
              chi2=iso0["chi2"], ndf=iso0["ndf"])
    if f"{nm}_sb" in R0["iso"]:
        b1["sideband"] = R0["iso"][f"{nm}_sb"]["beta1"]
        b1["method_shift"] = b1["sideband"] - b1["beta1"]
        b1["sd_total"] = float(np.hypot(max(b1["boot_sd"], b1["laplace_err"]), b1["method_shift"]))
    S["beta1"] = b1
    f0 = R0["fits"][nm]
    S["fit"] = dict(chi2=f0["chi2"], ndf=f0["ndf"], p=float(stats.chi2.sf(f0["chi2"], f0["ndf"])))
    if f"{nm}_sb" in R0["fits"]:
        fs = R0["fits"][f"{nm}_sb"]
        S["fit_sb"] = dict(chi2=fs["chi2"], ndf=fs["ndf"], p=float(stats.chi2.sf(fs["chi2"], fs["ndf"])))
    jb = joint_block(Rm, bsv, nm)
    S["beta"] = {}
    for g in (2, 3):
        i = jb["names"].index(f"beta[{g}]")
        S["beta"][g] = dict(value=float(jb["x"][i]), sd_stat=float(jb["sd"][i]),
                            sd_total=float(np.sqrt(jb["cov_total"][i, i])) if "cov_total" in jb else None)
    if "cov_total" in jb:
        S["sd_total_beta1"] = float(np.sqrt(jb["cov_total"][0, 0]))
    A = {f"joint_{k}": jb[k] for k in ("x", "cov_stat", "cov_total", "shift", "reps") if k in jb}
    A["joint_names"] = np.array(jb["names"])
    Ssp, Asp = spatial_block(Rm, bsv, nm)
    S["spatial"] = Ssp
    A.update(Asp)
    A.update({f"density_{k}": v for k, v in density_block(Rm, bsv, nm).items()})
    A["close_pair_R"] = SV.dr_ratio(view(R0, nm))
    A["close_pair_sd"] = np.nanstd(np.array([SV.dr_ratio(view(Rm[b], nm)) for b in bsv]), axis=0, ddof=1)
    S["sparse_sd"] = A["density_sparse_sd"]
    S["gamma"] = A["density_gamma"]
    return S, A


def closure(kind, nm):
    Rm = load(kind, 0, 41)
    if 0 not in Rm or nm not in Rm[0]["fits"]:
        return None
    bs = sorted(b for b in Rm if b > 0)
    R0 = Rm[0]
    f = R0["fits"][nm]
    names = f["names"]
    o = dict(n_rep=len(bs), chi2=dict(fit=f"{f['chi2']:.1f}/{f['ndf']}", p_fit=float(stats.chi2.sf(f["chi2"], f["ndf"]))))
    b1 = R0["iso"][nm]
    reps = np.array([Rm[b]["iso"][nm]["beta1"] for b in bs]) if bs else np.array([])
    b1_sd = max(float(np.std(reps, ddof=1)) if len(reps) > 2 else 0.0, b1["beta1_err"])
    o["beta"] = {"1": dict(value=b1["beta1"], sd=b1_sd, pull=b1["beta1"] / b1_sd)}
    if len(bs) > 2:
        fb = SV.fit_block(Rm, bs, nm)
        x = np.asarray(f["x"])
        for g in (2, 3):
            i = names.index(f"beta[{g}]")
            o["beta"][str(g)] = dict(value=float(x[i]), sd=float(fb["sd"][i]), pull=float(x[i] / fb["sd"][i]))
        si = [i for i, n in enumerate(names) if n.startswith("s[") and n not in f["pinned"]]
        dev = x[si] - 1.0
        o["s_closure"] = dict(rms_pull=float(np.sqrt(np.mean((dev / fb["sd"][si]) ** 2))), mean_dev=float(np.mean(dev)), n=len(si),
                              pulls=(dev / fb["sd"][si]).tolist())
    return o


def main():
    Rm = load("main", 0, 301)
    assert 0 in Rm, "main_000 missing"
    bs = [b for b in range(1, 201) if b in Rm]
    S = dict(version="v2p2", n_main=len(bs), templates="LO thirds {0,1} of the 60 Gate 0 files + 180 new LO files (all events)")
    S["seconds_per_replica"] = float(np.median([Rm[b]["seconds"] for b in bs])) if bs else None
    S["normalisation"] = dict(fallback_bins=int(Rm[0]["N"][:, 4].sum()))
    S["parents_k"] = Rm[0]["kpar"]
    A = {}
    S["variants"] = {}
    for nm in VARS:
        if nm not in Rm[0]["fits"]:
            continue
        Sv, Av = variant_summary(Rm, bs, nm)
        S["variants"][nm] = Sv
        A.update({f"{nm}_{k}": v for k, v in Av.items()})
    # beta_1 split (data-only / template-only Poisson)
    sp = {}
    for nm in ("nom", "p4"):
        d = [Rm[b]["iso"][nm]["beta1"] for b in range(201, 251) if b in Rm]
        t = [Rm[b]["iso"][nm]["beta1"] for b in range(251, 301) if b in Rm]
        sp[nm] = dict(sd_data=float(np.std(d, ddof=1)) if len(d) > 2 else None, n_data=len(d),
                      sd_template=float(np.std(t, ddof=1)) if len(t) > 2 else None, n_template=len(t),
                      sd_both=S["variants"][nm]["beta1"]["boot_sd"])
    S["beta1_split"] = sp
    # rho grid
    S["rho_grid"] = {}
    for nm in ("nom", "p4"):
        for rho in (0.0, 0.2, 0.35, 0.5, 0.7, 1.0):
            k = f"{nm}_rho{rho}"
            if k in Rm[0]["fits"]:
                f = Rm[0]["fits"][k]
                A[f"{nm}_rho{rho}_x"] = np.asarray(f["x"])
                S["rho_grid"][k] = dict(chi2=f["chi2"], ndf=f["ndf"], beta={g: float(f["x"][f["names"].index(f"beta[{g}]")]) for g in (2, 3)})
    # holdout tasks: b = 0 literal pulls, bootstrap pulls over the replicas that carry tasks
    if "tasks" in Rm[0]:
        bt = [b for b in bs if "tasks" in Rm[b]]
        S["tasks"] = {cls: SV.task_summary(Rm, bt, cls, PREDS) for cls in ("inner", "pt", "logo_tasks")}
        S["tasks_bootstrap"] = SV.posthoc_tasks(Rm, bt, PREDS)
        S["tasks_n_rep"] = len(bt)
        T0 = Rm[0]["tasks"]
        S["tasks"].update(beta1_odd=T0["beta1_odd"], beta1_odd_sat=T0["beta1_odd_sat"])
    # closure
    S["closure"] = {k: {nm: closure(k, nm) for nm in ("nom", "p4")} for k in ("null", "swap")}
    sym = {}
    for nm in ("nom", "p4"):
        n_, s_ = S["closure"]["null"][nm], S["closure"]["swap"][nm]
        if n_ and s_:
            sym[nm] = {g: dict(null=n_["beta"][g]["value"], swap=s_["beta"][g]["value"], sym_mean=0.5 * (n_["beta"][g]["value"] + s_["beta"][g]["value"]),
                               half_diff=0.5 * (n_["beta"][g]["value"] - s_["beta"][g]["value"]),
                               sd_sym=0.5 * float(np.hypot(n_["beta"][g]["sd"], s_["beta"][g]["sd"]))) for g in n_["beta"] if g in s_["beta"]}
    S["closure"]["symmetric_beta"] = sym
    tt = ROOT / "outputs" / "stage2c" / "template_sensitivity.json"
    if tt.exists():
        S["template_sensitivity"] = json.loads(tt.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "summary_v2p2_arrays.npz", **{k: np.asarray(v) for k, v in A.items()})
    (OUT / "summary_v2p2.json").write_text(json.dumps(SV.jd(S), indent=1), encoding="utf-8")
    print(json.dumps(SV.jd({nm: dict(beta1=v["beta1"], fit=v["fit"]) for nm, v in S["variants"].items()}), indent=1))
    print(json.dumps(SV.jd(S["beta1_split"]), indent=1))


if __name__ == "__main__":
    main()
