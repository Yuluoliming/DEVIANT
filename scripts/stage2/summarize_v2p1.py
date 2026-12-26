"""Stage 2A v2.1 summary of outputs/stage2/replicas_v2p1/{main,null,swap,inj}_NNN.pkl (configs/stage2a_v2p1_rules.json).
Same quantities as scripts/stage2/summarize_v2.py (helpers imported from it), plus:
  saturated variant complete: own sideband refit / method shift, own map (+ posterior samples), own density / close pair,
                              'model_sat' holdout predictions
  joint (beta_1, binned) covariance per variant (beta_1 bootstrap-correlated with s, beta_2, beta_3)
  closures: primary s-closure chi2 with the full-rank Laplace correlation x max(var_boot, var_Laplace); literal bootstrap
            statistic with its rank; bootstrap pulls + Hotelling T2 (pre-registered); band-2 recovery criteria
python scripts/stage2/summarize_v2p1.py  ->  outputs/stage2/summary_v2p1.json, summary_v2p1_arrays.npz, closure_v2p1.json"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "stage1"))
sys.path.insert(0, str(ROOT / "scripts" / "stage2"))
from deviant import calib as C1   # noqa: E402
from deviant import calib2 as C   # noqa: E402
from deviant import iface2 as IF   # noqa: E402
from deviant.frozen import load_frozen   # noqa: E402
import summarize as S1   # noqa: E402
import summarize_v2 as SV   # noqa: E402

RULES21 = load_frozen(ROOT / "configs" / "stage2a_v2p1_rules.json")
RD = ROOT / "outputs" / "stage2" / "replicas_v2p1"
OUT = ROOT / "outputs" / "stage2"
PREDS = ("model", "model_sat", "const", "none")
VAR = dict(nom=dict(fit="binned", sb="binned_sb", iso="fit", iso_sb="sb", sp="spatial", dn="drnd"),
           sat=dict(fit="binned_sat", sb="binned_sat_sb", iso="sat", iso_sb="sat_sb", sp="spatial_sat", dn="drnd_sat"))
B2LIM = {int(k): v for k, v in RULES21["mc_mc_closure"]["tasks"]["band2_rms_limits"].items()}


def load(kind):
    out = {}
    for f in sorted(RD.glob(f"{kind}_*.pkl")):
        R = pickle.loads(f.read_bytes())
        out[R["replica"]] = R
    return out


def view(R, var):
    """replica dict with the variant's map / density under the v2 keys (for the v2 helpers)."""
    v = VAR[var]
    return dict(R, spatial=R[v["sp"]], drnd=R[v["dn"]])


def joint_block(Rm, bs, var):
    """(beta_1, binned vector) of one variant: x, cov_stat (bootstrap correlation x max(var_boot, var_Laplace)), shift, cov_total."""
    v = VAR[var]
    f0 = Rm[0]["fits"][v["fit"]]
    names = ["beta[1]"] + list(f0["names"])
    ok = [b for b in bs if Rm[b]["fits"][v["fit"]]["ok"]]
    reps = np.array([np.r_[Rm[b]["iso"][v["iso"]]["beta1"], SV.pvec(Rm[b]["fits"][v["fit"]], f0["names"])] for b in ok])
    reps = reps[np.all(np.isfinite(reps), axis=1)]
    x = np.r_[Rm[0]["iso"][v["iso"]]["beta1"], f0["x"]]
    vl = np.r_[Rm[0]["iso"][v["iso"]]["beta1_err"] ** 2, np.diag(f0["cov"])]
    cov_b = np.cov(reps.T)
    vb = np.diag(cov_b)
    sd = np.sqrt(np.maximum(vb, vl))
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.nan_to_num(cov_b / np.sqrt(np.outer(vb, vb)))
    np.fill_diagonal(corr, 1.0)
    cov_stat = corr * np.outer(sd, sd)
    out = dict(names=names, x=x, cov_stat=cov_stat, sd=sd, n_rep=len(reps))
    if v["sb"] in Rm[0]["fits"] and v["iso_sb"] in Rm[0]["iso"]:
        xs = np.r_[Rm[0]["iso"][v["iso_sb"]]["beta1"], SV.pvec(Rm[0]["fits"][v["sb"]], f0["names"])]
        out["shift"] = np.nan_to_num(xs - x)
        out["cov_total"] = cov_stat + np.outer(out["shift"], out["shift"])
    return out


def density_block(Rm, bs, var):
    R0 = view(Rm[0], var)
    DR0, err0, nm0, yM0, sing0, singe0 = SV.dens(R0)
    reps = [SV.dens(view(Rm[b], var)) for b in bs]
    DRr = np.array([x[0] for x in reps])
    gam0 = SV.gammas(DR0, err0, nm0)
    gamr = np.array([SV.gammas(x[0], x[1], x[2]) for x in reps])
    sing_r = np.array([x[4] for x in reps])
    T0 = IF.density_table(DR0, yM0, nm0, gam0)
    lnsd = np.nanstd(np.log(DRr), axis=0, ddof=1)
    sparse = np.zeros(4)
    for g in (1, 2, 3):
        i = [7, 8]
        okk = np.isfinite(lnsd[g, i]) & np.isfinite(yM0[g, i])
        sparse[g] = 0.5 * float(np.sum(yM0[g, i][okk] * lnsd[g, i][okk]) / np.sum(yM0[g, i][okk])) if okk.any() else np.nan
    fb = [g for g in (1, 2, 3) if not np.isfinite(sparse[g])]
    for g in fb:
        sparse[g] = float(np.nanmax(sparse[1:]))
    A = dict(DR=DR0, DR_err=err0, DR_boot=DRr, nmean=nm0, yM=yM0, gamma=gam0, gamma_reps=gamr, f=T0["f"], drbar=T0["drbar"],
             n_anchor=T0["n_anchor"], sparse_sd=sparse, single_ref=sing0, single_ref_err=singe0, single_ref_boot_sd=np.nanstd(sing_r, axis=0, ddof=1))
    S = dict(sparse_fallback_gaps=fb, per_gap={g: dict(gamma=float(gam0[g]), gamma_boot_sd=float(np.nanstd(gamr[:, g], ddof=1)), DR=DR0[g],
                                                         DR_boot_sd=np.nanstd(DRr[:, g], axis=0, ddof=1), n_mean_bin=nm0[g], f=T0["f"][g],
                                                         DRbar=float(T0["drbar"][g]), sparse_sd=float(sparse[g])) for g in (1, 2, 3)})
    return S, A


def spatial_block(Rm, bs, var):
    R0 = view(Rm[0], var)
    sp = R0["spatial"]
    A = dict(m_raw_nominal=sp["m_raw"], m_statvar_nominal=sp["m_statvar"], m_shrunk_nominal=sp["m_shrunk"], p_shrunk_nominal=sp["p_shrunk"],
             m_samples_shrunk=SV.shrunk_samples(R0, {b: view(Rm[b], var) for b in bs}, bs),
             tau2_reps=np.array([Rm[b][VAR[var]["sp"]]["tau2"] for b in bs]))
    S = {}
    for g in (1, 2, 3):
        ok = np.isfinite(sp["m_raw"][g])
        S[g] = dict(cells=int(ok.sum()), raw_sd_across_cells=float(np.std(sp["m_raw"][g][ok])),
                    raw_median_stat_sd=float(np.median(np.sqrt(sp["m_statvar"][g][ok]))), tau=float(np.sqrt(sp["tau2"][g])),
                    tau_boot_q16_q84=np.sqrt(np.quantile(A["tau2_reps"][:, g], [0.16, 0.84])).tolist(),
                    shrunk_sd_across_cells=float(np.std(sp["m_shrunk"][g][ok])), shrunk_min=float(np.min(sp["m_shrunk"][g])),
                    shrunk_max=float(np.max(sp["m_shrunk"][g])),
                    mean_shrinkage_B=float(np.mean(sp["tau2"][g] / (sp["tau2"][g] + sp["m_statvar"][g][ok]))))
    S["share_run"] = sp["share_run"]
    S["iterations"] = {k: sp[k] for k in ("iter0", "iter1") if k in sp}
    return S, A


def band2_check(post, n_rep):
    """pre-registered band-2 recovery: Hotelling p > 0.01 and band-2 bootstrap-pull RMS <= sqrt(chi2_0.975(k) / k)."""
    out = {}
    for cls, d in post.items():
        m = d["model"]
        k2 = m.get("n_eta2", 0)
        lim = B2LIM.get(min(max(k2, 1), 6)) if k2 else None
        ok_h = m["p_hotelling"] is not None and np.isfinite(m["p_hotelling"]) and m["p_hotelling"] > 0.01
        ok_r = m["rms_boot_eta2"] is not None and lim is not None and m["rms_boot_eta2"] <= lim
        out[cls] = dict(p_hotelling=m["p_hotelling"], rms_boot_eta2=m["rms_boot_eta2"], n_eta2=k2, limit=lim, hotelling_ok=bool(ok_h),
                        rms_ok=bool(ok_r), recovered=bool(ok_h and ok_r))
    out["all_recovered"] = all(v["recovered"] for k, v in out.items() if isinstance(v, dict))
    out["n_rep"] = n_rep
    return out


def posthoc(Rm, bs):
    P = SV.posthoc_tasks(Rm, bs, PREDS)
    for cls in P:
        eta = np.array([r.get("eta", -1) for r in Rm[0]["tasks"][cls]])
        for p in P[cls]:
            z = np.array(P[cls][p]["z_boot"], float)
            P[cls][p]["n_eta2"] = int(np.sum(np.isfinite(z) & (eta == 2)))
    return P


def main_summary():
    Rm = load("main")
    bs = sorted(b for b in Rm if b > 0)
    R0 = Rm[0]
    S, A = dict(n_replicas=len(bs), version="v2.1"), {}
    S["seconds_per_replica"] = float(np.median([Rm[b]["seconds"] for b in bs])) if bs else R0["seconds"]
    S["parents_k"] = R0["kpar"]
    S["normalisation"] = dict(fallback_bins=int(R0["N"][:, 4].sum()), N_fit=R0["N"][:, 0], N_fit_err=R0["N"][:, 1], N_sb=R0["N"][:, 2],
                              N_sb_err=R0["N"][:, 3])
    iso = {}
    for k in ("fit", "sat"):
        reps = np.array([Rm[b]["iso"][k]["beta1"] for b in bs])
        f0 = R0["iso"][k]
        iso[k] = dict(beta1=f0["beta1"], laplace_err=f0["beta1_err"], boot_sd=float(np.std(reps, ddof=1)), mad_sd=float(SV.mad_sd(reps)),
                      chi2=f0["chi2"], ndf=f0["ndf"], p=float(stats.chi2.sf(f0["chi2"], f0["ndf"])), n_cells=f0["n_cells"])
        A[f"beta1_{k}_reps"] = reps
    for k in ("sb", "sat_sb"):
        f0 = R0["iso"][k]
        iso[k] = dict(beta1=f0["beta1"], laplace_err=f0["beta1_err"], chi2=f0["chi2"], ndf=f0["ndf"], p=float(stats.chi2.sf(f0["chi2"], f0["ndf"])))
    for k, ksb in (("fit", "sb"), ("sat", "sat_sb")):
        iso[k]["method_shift"] = iso[ksb]["beta1"] - iso[k]["beta1"]
        iso[k]["sd_total"] = float(np.hypot(max(iso[k]["boot_sd"], iso[k]["laplace_err"]), iso[k]["method_shift"]))
    S["beta1"] = iso
    A["iso_cells"] = np.c_[R0["iso"]["fit"]["keys"], R0["iso"]["fit"]["r"], R0["iso"]["fit"]["e"], R0["iso"]["fit"]["use"]]
    F = {n: SV.fit_block(Rm, bs, n, sbn) for n, sbn in (("binned", "binned_sb"), ("binned_sat", "binned_sat_sb"), ("ramp", "ramp_sb"))}
    S["fits"] = {n: dict(chi2=f["chi2"], ndf=f["ndf"], p=f["p"], chi2_sb=f.get("chi2_sb"), ndf_sb=f.get("ndf_sb"), p_sb=f.get("p_sb"),
                         pinned=f["pinned"], n_ok=f["n_ok"], v1_style_scale=float(max(1.0, np.sqrt(f["chi2"] / f["ndf"]))))
                 for n, f in F.items()}
    crit = {}
    for var, n in (("nom", "binned"), ("sat", "binned_sat")):
        c = dict(fit_p=F[n]["p"], sb_p=F[n]["p_sb"], fit=f"{F[n]['chi2']:.1f}/{F[n]['ndf']}", sb=f"{F[n]['chi2_sb']:.1f}/{F[n]['ndf_sb']}")
        c["restored"] = bool(c["fit_p"] > 0.01 and c["sb_p"] > 0.01)
        crit[var] = c
    S["chi2_criterion"] = crit["nom"]
    S["chi2_criterion_sat"] = crit["sat"]
    nb = F["binned"]["names"]
    S["beta"] = {}
    for g in (2, 3):
        i = nb.index(f"beta[{g}]")
        S["beta"][g] = dict(nominal=float(F["binned"]["x"][i]), sd=float(F["binned"]["sd"][i]), boot_sd=float(F["binned"]["boot_sd"][i]),
                            sideband=float(F["binned"]["x_sb"][i]), total_sd=float(np.sqrt(F["binned"]["cov_total"][i, i])),
                            saturated=float(F["binned_sat"]["x"][i]), saturated_sd=float(F["binned_sat"]["sd"][i]),
                            saturated_sideband=float(F["binned_sat"]["x_sb"][i]), saturated_total_sd=float(np.sqrt(F["binned_sat"]["cov_total"][i, i])))
    for n, f in F.items():
        for k in ("x", "cov_stat", "cov_total", "cov_boot", "cov_laplace", "shift", "sd", "reps"):
            if k in f:
                A[f"{n}_{k}"] = f[k]
        A[f"{n}_names"] = np.array(f["names"])
    for var in ("nom", "sat"):
        jb = joint_block(Rm, bs, var)
        tag = "joint" if var == "nom" else "joint_sat"
        for k in ("x", "cov_stat", "cov_total", "shift"):
            A[f"{tag}_{k}"] = jb[k]
        A[f"{tag}_names"] = np.array(jb["names"])
        ct = jb["cov_total"]
        cor = {}
        for g in (2, 3):
            i = jb["names"].index(f"beta[{g}]")
            cor[f"corr_total_beta1_beta{g}"] = float(ct[0, i] / np.sqrt(ct[0, 0] * ct[i, i]))
        S[tag] = dict(names=jb["names"], n_rep=jb["n_rep"], sd_total_beta1=float(np.sqrt(ct[0, 0])), **cor)
    S["rho_grid"] = {}
    for rho in (0.0, 0.2, 0.35, 0.5, 0.7, 1.0):
        f = R0["fits"][f"binned_rho{rho}"]
        A[f"binned_rho{rho}_x"] = f["x"]
        A[f"binned_rho{rho}_laplace_sd"] = np.sqrt(np.diag(f["cov"]))
        S["rho_grid"][str(rho)] = dict(chi2=f["chi2"], ndf=f["ndf"], beta={g: float(f["x"][f["names"].index(f"beta[{g}]")]) for g in (2, 3)})
    for var in ("nom", "sat"):
        Ssp, Asp = spatial_block(Rm, bs, var)
        S["spatial" if var == "nom" else "spatial_sat"] = Ssp
        A.update({(k if var == "nom" else f"sat_{k}"): v for k, v in Asp.items()})
    S["rho"] = SV.rho_block(Rm, bs, S1.r1_table())
    for var in ("nom", "sat"):
        pre = "" if var == "nom" else "sat_"
        A[f"{pre}dr_nominal"] = SV.dr_ratio(view(R0, var))
        A[f"{pre}dr_boot_sd"] = np.nanstd(np.array([SV.dr_ratio(view(Rm[b], var)) for b in bs]), axis=0, ddof=1)
        Sd, Ad = density_block(Rm, bs, var)
        A.update({f"{pre}density_{k}": v for k, v in Ad.items()})
        S["local_density" if var == "nom" else "local_density_sat"] = dict(edges=C.NDE.tolist(), **Sd)
    S["local_density"]["single_ratio_ref"] = dict(values=A["density_single_ref"], boot_sd=A["density_single_ref_boot_sd"],
                                                  note="R2_ref(n) normalised to its K_S0-weighted mean: diagnostic only (production x efficiency)")
    red = {}
    for tag in ("fit", "sb"):
        nom = R0["red"][tag]["ratios"]
        reps = np.array([Rm[b]["red"][tag]["ratios"] for b in bs if Rm[b]["red"][tag]["ok"]])
        red[tag] = dict(nominal=nom, boot_sd=np.std(reps, axis=0, ddof=1), q16=np.quantile(reps, .16, axis=0), q84=np.quantile(reps, .84, axis=0))
    red["rule_outcome"] = "RED" if any(abs(red["fit"]["nominal"][g - 1]) > 0.05 for g in (2, 3)) else "GREEN"
    red["status"] = "low-power diagnostic only (Stage 2A rules); no consequence"
    S["red_line_diagnostic"] = red
    S["tasks"] = {cls: SV.task_summary(Rm, bs, cls, PREDS) for cls in ("inner", "pt", "logo_tasks")}
    S["tasks_bootstrap"] = posthoc(Rm, bs)
    T0 = R0["tasks"]
    S["tasks"].update(beta1_odd=T0["beta1_odd"], beta1_odd_sat=T0["beta1_odd_sat"], beta1_odd_lo=T0["beta1_odd_lo"],
                      pt_fit={k: dict(chi2=v["chi2"], ndf=v["ndf"]) for k, v in T0["pt_fit"].items() if isinstance(v, dict)},
                      logo_fits={g: dict(delta=v["delta"], lns=v["lns"], sdelta=v["sdelta"], slns=v["slns"], chi2=v["chi2"], ndf=v["ndf"])
                                 for g, v in T0["logo"].items()})
    np.savez_compressed(OUT / "summary_v2p1_arrays.npz", **A)
    (OUT / "summary_v2p1.json").write_text(json.dumps(SV.jd(S), indent=1), encoding="utf-8")
    return S, A


def s_closure(R0, fb, want, si):
    """primary: full-rank Laplace correlation x max(var_boot, var_Laplace); secondary: literal bootstrap cov_stat."""
    x = np.asarray(R0["x"]) if isinstance(R0, dict) and "x" in R0 else None
    dev = x[si] - want
    cl = fb["cov_laplace"][np.ix_(si, si)]
    lsd = np.sqrt(np.diag(cl))
    sd = fb["sd"][si]
    prim = cl / np.outer(lsd, lsd) * np.outer(sd, sd)
    chp = float(dev @ np.linalg.solve(prim, dev))
    cs = fb["cov_stat"][np.ix_(si, si)]
    ev = np.linalg.eigvalsh(cs)
    rank = int(np.sum(ev > ev.max() * 1e-10))
    chl = float(dev @ np.linalg.pinv(cs) @ dev)
    alt = {}
    for lab, c in (("laplace", cl), ("diagonal_max_var", np.diag(sd ** 2))):
        ch = float(dev @ np.linalg.solve(c, dev))
        alt[lab] = dict(chi2=ch, p=float(stats.chi2.sf(ch, len(si))))
    return dict(primary=dict(chi2=chp, n=len(si), p=float(stats.chi2.sf(chp, len(si))), cov="Laplace correlation x max(var_boot, var_Laplace)"),
                literal=dict(chi2=chl, rank=rank, n=len(si), p=float(stats.chi2.sf(chl, len(si))), valid=rank == len(si),
                             cov="bootstrap cov_stat (pseudo-inverse)"),
                others=alt, mean_dev=float(np.mean(dev)), rms_pull=float(np.sqrt(np.mean((dev / sd) ** 2))))


def closure_summary(kind):
    Rm = load(kind)
    if 0 not in Rm:
        return None
    bs = sorted(b for b in Rm if b > 0)
    R0 = Rm[0]
    out = dict(kind=kind, n_replicas=len(bs), version="v2.1")
    truth_beta = 0.05 if kind == "inj" else 0.0
    d0e = C1.D0E[3]
    for var in ("nom", "sat"):
        v = VAR[var]
        f = R0["fits"][v["fit"]]
        fs = R0["fits"][v["sb"]]
        names = f["names"]
        o = dict(chi2=dict(fit=f"{f['chi2']:.1f}/{f['ndf']}", p_fit=float(stats.chi2.sf(f["chi2"], f["ndf"])),
                           sb=f"{fs['chi2']:.1f}/{fs['ndf']}", p_sb=float(stats.chi2.sf(fs["chi2"], fs["ndf"]))))
        fb = SV.fit_block(Rm, bs, v["fit"], v["sb"])
        x = np.asarray(f["x"])

        def want(n):
            if kind != "inj":
                return 1.0
            g, b_, _ = (int(t) for t in n[2:-1].split(","))
            return 0.95 if (g == 3 and d0e[b_] >= 2.0) else 1.0
        si = [i for i, n in enumerate(names) if n.startswith("s[") and n not in f["pinned"]]
        o["s_closure"] = s_closure(dict(x=x), fb, np.array([want(names[i]) for i in si]), si)
        b1 = R0["iso"][v["iso"]]
        b1_sd = max(float(np.std([Rm[b]["iso"][v["iso"]]["beta1"] for b in bs], ddof=1)), b1["beta1_err"])
        o["beta"] = {"1": dict(value=b1["beta1"], sd=b1_sd, pull=(b1["beta1"] - truth_beta) / b1_sd,
                               boot_mean=float(np.mean([Rm[b]["iso"][v["iso"]]["beta1"] for b in bs])))}
        for g in (2, 3):
            i = names.index(f"beta[{g}]")
            o["beta"][str(g)] = dict(value=float(x[i]), sd=float(fb["sd"][i]), pull=float((x[i] - truth_beta) / fb["sd"][i]))
        if kind == "inj":
            big = [i for i in si if want(names[i]) < 1]
            wt = 1 / fb["sd"][big] ** 2
            o["s_gap3_far"] = dict(mean=float(np.sum(wt * x[big]) / wt.sum()), sd=float(1 / np.sqrt(wt.sum())), truth=0.95)
        sp = R0[v["sp"]]
        o["map"] = {g: dict(raw_sd=float(np.nanstd(sp["m_raw"][g])), raw_median_stat_sd=float(np.nanmedian(np.sqrt(sp["m_statvar"][g]))),
                            tau=float(np.sqrt(sp["tau2"][g])), shrunk_sd=float(np.std(sp["m_shrunk"][g][np.isfinite(sp["m_raw"][g])])),
                            tau_replicas_median=float(np.median([np.sqrt(Rm[b][v["sp"]]["tau2"][g]) for b in bs])))
                    for g in (1, 2, 3)}
        o["criteria"] = dict(chi2_fit=o["chi2"]["p_fit"] > 0.01, chi2_sb=o["chi2"]["p_sb"] > 0.01, s=o["s_closure"]["primary"]["p"] > 0.01,
                             s_literal=(o["s_closure"]["literal"]["p"] > 0.01) if o["s_closure"]["literal"]["valid"] else None,
                             beta=all(abs(q["pull"]) < 2 for q in o["beta"].values()))
        jb = joint_block(Rm, bs, var)
        o["joint"] = dict(names=jb["names"], x=jb["x"], cov_total=jb["cov_total"], cov_stat=jb["cov_stat"], shift=jb["shift"], n_rep=jb["n_rep"])
        out[var] = o
    out["criteria"] = out["nom"]["criteria"]
    reds = np.array([Rm[b]["red"]["fit"]["ratios"] for b in [0] + bs])
    flag = np.any(np.abs(reds[:, 1:]) > 0.05, axis=1)
    out["red_line_false_alarm"] = dict(n=int(len(flag)), red_fraction=float(flag.mean()), nominal=R0["red"]["fit"]["ratios"],
                                       sd=np.std(reds, axis=0, ddof=1))
    out["tasks"] = {cls: {p: dict(rms=float(np.sqrt(np.nanmean(np.array([r[f"{p}_pull"] for r in R0["tasks"][cls]]) ** 2))))
                          for p in PREDS} for cls in ("inner", "pt", "logo_tasks")}
    out["tasks_bootstrap"] = posthoc(Rm, bs)
    out["band2_recovery"] = band2_check(out["tasks_bootstrap"], len(bs))
    out["beta1_odd"], out["beta1_odd_sat"] = R0["tasks"]["beta1_odd"], R0["tasks"]["beta1_odd_sat"]
    return out


def symmetric_beta(clo):
    """null + swap: symmetric mean and antisymmetric half difference of beta_1, beta_2, beta_3 (parameter level)."""
    if not (clo.get("null") and clo.get("swap")):
        return None
    out = {}
    for var in ("nom", "sat"):
        o = {}
        for g in ("1", "2", "3"):
            n, s = clo["null"][var]["beta"][g], clo["swap"][var]["beta"][g]
            sig = float(np.sqrt((n["sd"] ** 2 + s["sd"] ** 2) / 2))
            o[g] = dict(null=n["value"], swap=s["value"], sym_mean=0.5 * (n["value"] + s["value"]), half_diff=0.5 * (n["value"] - s["value"]),
                        sd_pred=sig, z_half_diff=0.5 * (n["value"] - s["value"]) / sig, sd_sym_conservative=0.5 * float(np.hypot(n["sd"], s["sd"])))
        out[var] = o
    return out


if __name__ == "__main__":
    S, A = main_summary() if (RD / "main_000.pkl").exists() and "--closure-only" not in sys.argv else (None, None)
    clo = {k: closure_summary(k) for k in ("null", "swap", "inj")}
    clo["symmetric_beta"] = symmetric_beta(clo)
    (OUT / "closure_v2p1.json").write_text(json.dumps(SV.jd(clo), indent=1), encoding="utf-8")
    if S:
        print(json.dumps(SV.jd(dict(chi2=S["chi2_criterion"], chi2_sat=S["chi2_criterion_sat"], beta1=S["beta1"]["fit"], beta=S["beta"])), indent=1))
    print(json.dumps(SV.jd({k: (dict(nom=v["nom"]["criteria"], sat=v["sat"]["criteria"], band2=v["band2_recovery"]) if v and "nom" in v else v)
                            for k, v in clo.items() if k != "symmetric_beta"}), indent=1))
