"""Stage 2A summary of the v2 replicas (outputs/stage2/replicas_v2/{main,null,inj}_NNN.pkl).
main: normalisation, chi2 criterion, beta_1 (isotropy), binned / saturated / ramp fits with bootstrap covariances (no chi2
      scale), method shift, rho-grid exact refits, raw + shrunk spatial map and its posterior samples, rho re-measured,
      close pair, local density (new bins), red-line diagnostic, three holdout task classes with baselines.
null / inj: the closure criteria (chi2, s - 1, beta pulls, map spread, false-RED rate, task pulls).
python scripts/stage2/summarize_v2.py  ->  outputs/stage2/summary_v2.json, summary_v2_arrays.npz, closure_v2.json"""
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
import summarize as S1   # noqa: E402  (Stage 1A helpers: R1 table, York rho fit, slope fit)

RD = ROOT / "outputs" / "stage2" / "replicas_v2"
OUT = ROOT / "outputs" / "stage2"
BAND = C.band_of_cell()


def load(kind):
    out = {}
    for f in sorted(RD.glob(f"{kind}_*.pkl")):
        R = pickle.loads(f.read_bytes())
        out[R["replica"]] = R
    return out


def jd(o):
    return json.loads(json.dumps(o, default=lambda v: v.tolist() if isinstance(v, np.ndarray) else (v.item() if hasattr(v, "item") else str(v))))


def mad_sd(a, axis=0):
    a = np.asarray(a, float)
    return 1.4826 * np.median(np.abs(a - np.median(a, axis=axis)), axis=axis)


def pvec(f, names):
    d = dict(zip(f["names"], f["x"]))
    return np.array([d.get(n, np.nan) for n in names])


def fit_block(Rm, bs, name, sb_name=None):
    """nominal x, Laplace and bootstrap covariances, cov_stat (bootstrap correlations x max(var_boot, var_Laplace), no
    chi2 scale), method shift, chi2 / p."""
    f0 = Rm[0]["fits"][name]
    names = f0["names"]
    ok = [b for b in bs if Rm[b]["fits"][name]["ok"]]
    reps = np.array([pvec(Rm[b]["fits"][name], names) for b in ok])
    reps = reps[np.all(np.isfinite(reps), axis=1)]
    cov_b = np.cov(reps.T)
    vb, vl = np.diag(cov_b), np.diag(f0["cov"])
    sd = np.sqrt(np.maximum(vb, vl))
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.nan_to_num(cov_b / np.sqrt(np.outer(vb, vb)))
    np.fill_diagonal(corr, 1.0)
    cov_stat = corr * np.outer(sd, sd)
    out = dict(names=names, x=np.asarray(f0["x"]), cov_laplace=np.asarray(f0["cov"]), cov_boot=cov_b, cov_stat=cov_stat, sd=sd,
               boot_sd=np.sqrt(vb), laplace_sd=np.sqrt(vl), chi2=f0["chi2"], ndf=f0["ndf"], p=float(stats.chi2.sf(f0["chi2"], f0["ndf"])),
               n_ok=len(ok), pinned=f0["pinned"], reps=reps)
    if sb_name and sb_name in Rm[0]["fits"]:
        fs = Rm[0]["fits"][sb_name]
        out.update(x_sb=pvec(fs, names), chi2_sb=fs["chi2"], ndf_sb=fs["ndf"], p_sb=float(stats.chi2.sf(fs["chi2"], fs["ndf"])))
        out["shift"] = np.nan_to_num(out["x_sb"] - out["x"])
        out["cov_total"] = cov_stat + np.outer(out["shift"], out["shift"])
    return out


def task_summary(Rm, bs, cls, preds=("model", "const", "none")):
    rows0 = Rm[0]["tasks"][cls]
    out = {}
    for p in preds:
        pulls = np.array([r[f"{p}_pull"] for r in rows0], float)
        ok = np.isfinite(pulls)
        nums = np.array([[r[f"{p}_num"] for r in Rm[b]["tasks"][cls]] for b in bs], float)
        keep = np.all(np.isfinite(nums), axis=0) & ok
        n = int(keep.sum())
        good = np.all(np.isfinite(nums[:, keep]), axis=1)
        C_ = np.corrcoef(nums[good][:, keep].T) if n > 1 else np.ones((1, 1))
        lam = np.clip(np.linalg.eigvalsh(C_), 0, None)
        neff = float(n ** 2 / np.sum(C_)) if n else 0.0
        neig = float(lam.sum() ** 2 / np.sum(lam ** 2)) if n else 0.0
        rms = float(np.sqrt(np.mean(pulls[ok] ** 2)))
        lo, hi = (np.sqrt(stats.chi2.ppf([0.16, 0.84], max(neff, 1)) / max(neff, 1))).tolist()
        out[p] = dict(n=int(ok.sum()), rms=rms, mean=float(np.mean(pulls[ok])), cover68=float(np.mean(np.abs(pulls[ok]) < 1)),
                      N_eff=neff, N_eff_eig=neig, rms_unit_68=[lo, hi], pulls=pulls.tolist(),
                      max_abs=float(np.max(np.abs(pulls[ok]))))
    out["rows"] = [{k: v for k, v in r.items() if not k.endswith(("_q", "_scale"))} for r in rows0]
    return out


def posthoc_tasks(Rm, bs, preds=("model", "const", "none")):
    """NOT pre-registered (added after the MC-MC closure): pulls with the bootstrap sd of the numerator (all statistical
    sources incl. beta_1 and the normalisation) and a correlated test T2 = num' C_boot^-1 num over the tasks whose numerator
    is finite in every replica (Hotelling F p-value); the |eta| band 2 tasks are also shown apart."""
    out = {}
    for cls in ("inner", "pt", "logo_tasks"):
        rows0 = Rm[0]["tasks"][cls]
        eta = np.array([r.get("eta", -1) for r in rows0])
        out[cls] = {}
        for p in preds:
            num0 = np.array([r[f"{p}_num"] for r in rows0], float)
            nums = np.array([[r[f"{p}_num"] for r in Rm[b]["tasks"][cls]] for b in bs], float)
            sdb = np.nanstd(nums, axis=0, ddof=1)
            z = num0 / sdb
            ok = np.isfinite(num0) & np.all(np.isfinite(nums), axis=0)
            n, k = len(bs), int(ok.sum())
            T2, pF = np.nan, np.nan
            if k and n > k + 1:
                T2 = float(num0[ok] @ np.linalg.solve(np.cov(nums[:, ok].T), num0[ok]))
                pF = float(stats.f.sf(T2 * (n - k) / ((n - 1) * k), k, n - k))
            fin = np.isfinite(z)
            out[cls][p] = dict(rms_boot=float(np.sqrt(np.mean(z[fin] ** 2))), mean_boot=float(np.mean(z[fin])), n=int(fin.sum()),
                               rms_boot_eta2=float(np.sqrt(np.mean(z[fin & (eta == 2)] ** 2))) if np.any(fin & (eta == 2)) else None,
                               rms_boot_eta01=float(np.sqrt(np.mean(z[fin & (eta != 2)] ** 2))) if np.any(fin & (eta != 2)) else None,
                               T2=T2, k_T2=k, n_rep=n, p_hotelling=pF,
                               rel_resid=(num0 / np.array([r[f"{p}_P"] for r in rows0], float)).tolist(), z_boot=z.tolist())
    return out


def dens(R):
    d, dr_ = R["drnd"]["nd"], R["drnd"]["nd_ref"]
    nb = len(C.NDE) - 1
    rref = dict(zip(dr_["keys"] % 1000, zip(dr_["r"], dr_["e"], dr_["yD"], dr_["yM"])))
    DR, err, nmean, yM = (np.full((4, nb), np.nan) for _ in range(4))
    for k, r, e, yD, yM_, nm in zip(d["keys"], d["r"], d["e"], d["yD"], d["yM"], d["nmean"]):
        g, i = k // 1000, k % 1000
        if i not in rref:
            continue
        r2, e2, yD2, yM2 = rref[i]
        if min(yD, yM_, yD2, yM2) < 30 or not (e > 0 and e2 > 0):
            continue
        DR[g, i], err[g, i], nmean[g, i], yM[g, i] = r / r2, r / r2 * np.hypot(e / r, e2 / r2), nm, yM_
    single = np.full(nb, np.nan)
    single_e = np.full(nb, np.nan)
    single_y = np.zeros(nb)
    for k, r, e, yD, yM_ in zip(dr_["keys"], dr_["r"], dr_["e"], dr_["yD"], dr_["yM"]):
        if min(yD, yM_) >= 30:
            single[k % 1000], single_e[k % 1000], single_y[k % 1000] = r, e, yM_
    ok = np.isfinite(single)
    sbar = np.sum(single_y[ok] * single[ok]) / np.sum(single_y[ok])
    return DR, err, nmean, yM, single / sbar, single_e / sbar


def gammas(DR, err, nmean):
    g_ = np.zeros(4)
    for g in (1, 2, 3):
        ok = np.isfinite(DR[g]) & (DR[g] > 0)
        g_[g] = S1.lsq_slope(nmean[g][ok], np.log(DR[g][ok]), err[g][ok] / DR[g][ok])[0] if ok.sum() >= 3 else np.nan
    return g_


def dr_ratio(R):
    d = R["drnd"]["dr"]
    k, r, e, yD, yM = d["keys"], d["r"], d["e"], d["yD"], d["yM"]
    with np.errstate(invalid="ignore", divide="ignore"):
        use = (yD >= 30) & (yM >= 30) & np.isfinite(r) & (e > 0) & (e / np.abs(r) < 0.5)
    out = np.full((4, len(C1.DRE) - 1), np.nan)
    for g in (1, 2, 3):
        sel = (k // 1000 == g) & use
        bins = k[sel] % 1000
        ref = sel.copy()
        ref[sel] = C1.DRE[bins] >= 0.3 - 1e-9
        rref = yD[ref].sum() / (yD[ref] / r[ref]).sum()
        out[g, bins] = r[sel] / rref
    return out


def shrunk_samples(R0, Rm, bs, seed0=20261216):
    sp = R0["spatial"]
    out = np.ones((len(bs), 4, C1.NSC), np.float32)
    for t, b in enumerate(bs):
        rng = np.random.default_rng(seed0 + b)
        for g in (1, 2, 3):
            t2 = float(Rm[b]["spatial"]["tau2"][g])
            ms, p, _, _ = C.eb_shrink(sp["m_raw"][g], sp["m_statvar"][g], BAND, sp["wshare"][g], tau2=t2)
            m = ms + np.sqrt(p) * rng.normal(size=C1.NSC)
            ok = np.isfinite(sp["m_raw"][g])
            for bnd in range(C1.NE):
                s = ok & (BAND == bnd)
                if s.any():
                    ws = sp["wshare"][g][s] / sp["wshare"][g][s].sum()
                    m[s] /= np.sum(ws * m[s])
            out[t, g] = m
    return out


def rho_block(Rm, bs, T):
    R0 = Rm[0]
    b0, sb0, _ = S1.rho_fit(R0["spatial"]["m_raw"], R0["spatial"]["m_statvar"], T, (1, 2, 3))
    breps = np.array([S1.rho_fit(Rm[b]["spatial"]["m_raw"], Rm[b]["spatial"]["m_statvar"], T, (1, 2, 3), np.random.default_rng(b))[0] for b in bs])
    f = T["f_data"]
    res = dict(slope=b0, slope_york_err=sb0, slope_boot_sd=float(np.std(breps, ddof=1)))
    vals = []
    for fl, ff in (("f0", 0.0), ("f", f), ("2f", 2 * f)):
        rr = 2 - breps * (1 - ff)
        res[f"rho_{fl}"] = dict(nominal=float(2 - b0 * (1 - ff)), boot_sd=float(np.std(rr, ddof=1)), q16=float(np.quantile(rr, .16)),
                                q84=float(np.quantile(rr, .84)))
        vals.append(res[f"rho_{fl}"]["nominal"])
    mu, sd = res["rho_f"]["nominal"], float(np.hypot(res["rho_f"]["boot_sd"], (max(vals) - min(vals)) / 2))
    tn = stats.truncnorm((0 - mu) / sd, (1 - mu) / sd, loc=mu, scale=sd)
    res.update(rho=mu, total_sd=sd, fake_envelope=[min(vals), max(vals)],
               truncated_01=dict(mean=float(tn.mean()), median=float(tn.median()), q16=float(tn.ppf(0.16)), q84=float(tn.ppf(0.84))))
    return res


def main_summary():
    Rm = load("main")
    bs = sorted(b for b in Rm if b > 0)
    R0 = Rm[0]
    S, A = dict(n_replicas=len(bs)), {}
    S["seconds_per_replica"] = float(np.median([Rm[b]["seconds"] for b in bs])) if bs else R0["seconds"]
    S["normalisation"] = dict(fallback_bins=int(R0["N"][:, 4].sum()), N_fit=R0["N"][:, 0], N_fit_err=R0["N"][:, 1], N_sb=R0["N"][:, 2],
                              N_sb_err=R0["N"][:, 3])
    # beta_1
    iso = {}
    for k in ("fit", "sat"):
        reps = np.array([Rm[b]["iso"][k]["beta1"] for b in bs])
        f0 = R0["iso"][k]
        iso[k] = dict(beta1=f0["beta1"], laplace_err=f0["beta1_err"], boot_sd=float(np.std(reps, ddof=1)), mad_sd=float(mad_sd(reps)),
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
    # fits
    F = {}
    for name, sbn in (("binned", "binned_sb"), ("binned_sat", None), ("ramp", "ramp_sb")):
        F[name] = fit_block(Rm, bs, name, sbn)
    # the saturated model has no own sideband refit: it carries the binned method shift (same parameter names)
    fs = F["binned_sat"]
    assert fs["names"] == F["binned"]["names"]
    fs["shift"] = F["binned"]["shift"].copy()
    fs["x_sb"] = fs["x"] + fs["shift"]
    fs["cov_total"] = fs["cov_stat"] + np.outer(fs["shift"], fs["shift"])
    fs.update(chi2_sb=None, ndf_sb=None, p_sb=None)
    S["fits"] = {n: dict(chi2=f["chi2"], ndf=f["ndf"], p=f["p"], chi2_sb=f.get("chi2_sb"), ndf_sb=f.get("ndf_sb"), p_sb=f.get("p_sb"),
                         pinned=f["pinned"], n_ok=f["n_ok"], v1_style_scale=float(max(1.0, np.sqrt(f["chi2"] / f["ndf"]))))
                 for n, f in F.items()}
    crit = dict(fit_p=F["binned"]["p"], sb_p=F["binned"]["p_sb"],
                fit=f"{F['binned']['chi2']:.1f}/{F['binned']['ndf']}", sb=f"{F['binned']['chi2_sb']:.1f}/{F['binned']['ndf_sb']}")
    crit["restored"] = bool(crit["fit_p"] > 0.01 and crit["sb_p"] > 0.01)
    S["chi2_criterion"] = crit
    nb = F["binned"]["names"]
    S["beta"] = {g: dict(nominal=float(F["binned"]["x"][nb.index(f"beta[{g}]")]), sd=float(F["binned"]["sd"][nb.index(f"beta[{g}]")]),
                         boot_sd=float(F["binned"]["boot_sd"][nb.index(f"beta[{g}]")]), sideband=float(F["binned"]["x_sb"][nb.index(f"beta[{g}]")]),
                         saturated=float(F["binned_sat"]["x"][nb.index(f"beta[{g}]")]), saturated_sd=float(F["binned_sat"]["sd"][nb.index(f"beta[{g}]")]),
                         total_sd=float(np.sqrt(F["binned"]["cov_total"][nb.index(f"beta[{g}]"), nb.index(f"beta[{g}]")])))
                 for g in (2, 3)}
    for n, f in F.items():
        for k in ("x", "cov_stat", "cov_total", "cov_boot", "cov_laplace", "shift", "sd", "reps"):
            if k in f:
                A[f"{n}_{k}"] = f[k]
        A[f"{n}_names"] = np.array(f["names"])
    # rho grid (exact pair factor)
    S["rho_grid"] = {}
    for rho in (0.0, 0.2, 0.35, 0.5, 0.7, 1.0):
        f = R0["fits"][f"binned_rho{rho}"]
        A[f"binned_rho{rho}_x"] = f["x"]
        A[f"binned_rho{rho}_laplace_sd"] = np.sqrt(np.diag(f["cov"]))
        S["rho_grid"][str(rho)] = dict(chi2=f["chi2"], ndf=f["ndf"], beta={g: float(f["x"][f["names"].index(f"beta[{g}]")]) for g in (2, 3)})
    # spatial map
    sp = R0["spatial"]
    A["m_raw_nominal"], A["m_statvar_nominal"], A["m_shrunk_nominal"], A["p_shrunk_nominal"] = sp["m_raw"], sp["m_statvar"], sp["m_shrunk"], sp["p_shrunk"]
    A["m_raw_samples"] = np.array([Rm[b]["spatial"]["m_raw"] for b in bs], np.float32)
    A["m_samples_shrunk"] = shrunk_samples(R0, Rm, bs)
    A["tau2_reps"] = np.array([Rm[b]["spatial"]["tau2"] for b in bs])
    S["spatial"] = {}
    for g in (1, 2, 3):
        ok = np.isfinite(sp["m_raw"][g])
        raw_sd = float(np.std(sp["m_raw"][g][ok]))
        S["spatial"][g] = dict(cells=int(ok.sum()), raw_sd_across_cells=raw_sd, raw_median_stat_sd=float(np.median(np.sqrt(sp["m_statvar"][g][ok]))),
                               tau=float(np.sqrt(sp["tau2"][g])), tau_boot_q16_q84=np.sqrt(np.quantile(A["tau2_reps"][:, g], [0.16, 0.84])).tolist(),
                               shrunk_sd_across_cells=float(np.std(sp["m_shrunk"][g][ok])), shrunk_min=float(np.min(sp["m_shrunk"][g])),
                               shrunk_max=float(np.max(sp["m_shrunk"][g])), mean_shrinkage_B=float(np.mean(sp["tau2"][g] / (sp["tau2"][g] + sp["m_statvar"][g][ok]))))
    S["spatial"]["share_run"] = sp["share_run"]
    S["spatial"]["iterations"] = {k: sp[k] for k in ("iter0", "iter1")}
    # rho (York, raw v2 map)
    S["rho"] = rho_block(Rm, bs, S1.r1_table())
    # close pair
    dr0 = dr_ratio(R0)
    drsd = np.nanstd(np.array([dr_ratio(Rm[b]) for b in bs]), axis=0, ddof=1)
    A["dr_nominal"], A["dr_boot_sd"] = dr0, drsd
    # density
    DR0, err0, nm0, yM0, sing0, singe0 = dens(R0)
    reps = [dens(Rm[b]) for b in bs]
    DRr = np.array([x[0] for x in reps])
    gam0 = gammas(DR0, err0, nm0)
    gamr = np.array([gammas(x[0], x[1], x[2]) for x in reps])
    sing_r = np.array([x[4] for x in reps])
    T0 = IF.density_table(DR0, yM0, nm0, gam0)
    lnsd = np.nanstd(np.log(DRr), axis=0, ddof=1)
    sparse = np.zeros(4)
    for g in (1, 2, 3):
        i = [7, 8]
        okk = np.isfinite(lnsd[g, i]) & np.isfinite(yM0[g, i])
        sparse[g] = 0.5 * float(np.sum(yM0[g, i][okk] * lnsd[g, i][okk]) / np.sum(yM0[g, i][okk])) if okk.any() else np.nan
    sparse_fallback = [g for g in (1, 2, 3) if not np.isfinite(sparse[g])]
    for g in sparse_fallback:        # no measured n >= 12 bin in this gap (not covered by the frozen rules): largest other gap
        sparse[g] = float(np.nanmax(sparse[1:]))
    A.update(density_DR=DR0, density_DR_err=err0, density_DR_boot=DRr, density_nmean=nm0, density_yM=yM0, density_gamma=gam0,
             density_gamma_reps=gamr, density_f=T0["f"], density_drbar=T0["drbar"], density_n_anchor=T0["n_anchor"], density_sparse_sd=sparse,
             density_single_ref=sing0, density_single_ref_err=singe0, density_single_ref_boot_sd=np.nanstd(sing_r, axis=0, ddof=1))
    S["local_density"] = dict(edges=C.NDE.tolist(), sparse_fallback_gaps=sparse_fallback,
                              sparse_fallback_rule="gap without a measured n >= 12 bin: largest sparse term of the other gaps (not pre-registered)",
                              per_gap={g: dict(gamma=float(gam0[g]), gamma_boot_sd=float(np.nanstd(gamr[:, g], ddof=1)),
                                                                      DR=DR0[g], DR_boot_sd=np.nanstd(DRr[:, g], axis=0, ddof=1), n_mean_bin=nm0[g],
                                                                      f=T0["f"][g], DRbar=float(T0["drbar"][g]), sparse_sd=float(sparse[g]))
                                                             for g in (1, 2, 3)},
                              single_ratio_ref=dict(values=sing0, boot_sd=np.nanstd(sing_r, axis=0, ddof=1),
                                                    note="R2_ref(n) normalised to its K_S0-weighted mean: diagnostic only (production x efficiency)"))
    # red-line diagnostic
    red = {}
    for tag in ("fit", "sb"):
        nom = R0["red"][tag]["ratios"]
        reps = np.array([Rm[b]["red"][tag]["ratios"] for b in bs if Rm[b]["red"][tag]["ok"]])
        red[tag] = dict(nominal=nom, boot_sd=np.std(reps, axis=0, ddof=1), q16=np.quantile(reps, .16, axis=0), q84=np.quantile(reps, .84, axis=0))
    red["rule_outcome"] = "RED" if any(abs(red["fit"]["nominal"][g - 1]) > 0.05 for g in (2, 3)) else "GREEN"
    red["status"] = "low-power diagnostic only (Stage 2A rules); no consequence"
    S["red_line_diagnostic"] = red
    # tasks
    S["tasks"] = {cls: task_summary(Rm, bs, cls) for cls in ("inner", "pt", "logo_tasks")}
    S["tasks_posthoc"] = posthoc_tasks(Rm, bs)
    S["tasks"]["beta1_odd"] = R0["tasks"]["beta1_odd"]
    S["tasks"]["beta1_odd_lo"] = R0["tasks"]["beta1_odd_lo"]
    S["tasks"]["pt_fit"] = {k: dict(chi2=v["chi2"], ndf=v["ndf"]) for k, v in R0["tasks"]["pt_fit"].items() if isinstance(v, dict)}
    S["tasks"]["logo_fits"] = {g: dict(delta=v["delta"], lns=v["lns"], sdelta=v["sdelta"], slns=v["slns"], chi2=v["chi2"], ndf=v["ndf"])
                               for g, v in R0["tasks"]["logo"].items()}
    np.savez_compressed(OUT / "summary_v2_arrays.npz", **A)
    (OUT / "summary_v2.json").write_text(json.dumps(jd(S), indent=1), encoding="utf-8")
    return S, A


def closure_summary(kind):
    Rm = load(kind)
    if 0 not in Rm:
        return None
    bs = sorted(b for b in Rm if b > 0)
    R0 = Rm[0]
    out = dict(kind=kind, n_replicas=len(bs))
    truth_beta = 0.05 if kind == "inj" else 0.0
    f = R0["fits"]["binned"]
    names = f["names"]
    out["chi2"] = dict(fit=f"{f['chi2']:.1f}/{f['ndf']}", p_fit=float(stats.chi2.sf(f["chi2"], f["ndf"])))
    fs = R0["fits"]["binned_sb"]
    out["chi2"].update(sb=f"{fs['chi2']:.1f}/{fs['ndf']}", p_sb=float(stats.chi2.sf(fs["chi2"], fs["ndf"])))
    fb = fit_block(Rm, bs, "binned", "binned_sb") if len(bs) >= 5 else None
    cov = fb["cov_stat"] if fb else f["cov"]
    sd = np.sqrt(np.diag(cov))
    x = np.asarray(f["x"])
    d0e = C1.D0E[3]

    def want(n):
        if kind != "inj":
            return 1.0
        g, b, _ = (int(v) for v in n[2:-1].split(","))
        return 0.95 if (g == 3 and d0e[b] >= 2.0) else 1.0
    si = [i for i, n in enumerate(names) if n.startswith("s[") and n not in f["pinned"]]
    dev = x[si] - np.array([want(names[i]) for i in si])
    chi2s = float(dev @ np.linalg.pinv(cov[np.ix_(si, si)]) @ dev)
    out["s_closure"] = dict(chi2=chi2s, n=len(si), p=float(stats.chi2.sf(chi2s, len(si))), mean_dev=float(np.mean(dev)),
                            mean_pull=float(np.mean(dev / sd[si])), rms_pull=float(np.sqrt(np.mean((dev / sd[si]) ** 2))),
                            cov="bootstrap cov_stat" if fb else "Laplace (too few replicas)")
    # NOT pre-registered: the bootstrap correlation of 57 s from n_rep < 58 replicas has rank <= n_rep - 1, so the literal chi2
    # (pseudo-inverse) is not a chi2 with 57 dof; full-rank alternatives
    ev = np.linalg.eigvalsh(cov[np.ix_(si, si)])
    alt = {}
    if fb:
        cl = fb["cov_laplace"][np.ix_(si, si)]
        lsd = np.sqrt(np.diag(cl))
        for lab, c in (("laplace", cl), ("laplace_corr_x_max_var", cl / np.outer(lsd, lsd) * np.outer(sd[si], sd[si])),
                       ("diagonal_max_var", np.diag(sd[si] ** 2))):
            ch = float(dev @ np.linalg.solve(c, dev))
            alt[lab] = dict(chi2=ch, p=float(stats.chi2.sf(ch, len(si))))
    out["s_closure"]["posthoc"] = dict(rank_cov_stat=int(np.sum(ev > ev.max() * 1e-10)), n_rep=len(bs), alternatives=alt,
                                       note="not pre-registered; literal chi2 ill-defined when n_rep - 1 < number of s")
    b1 = R0["iso"]["fit"]
    b1_sd = float(np.std([Rm[b]["iso"]["fit"]["beta1"] for b in bs], ddof=1)) if len(bs) >= 5 else b1["beta1_err"]
    out["beta"] = {"1": dict(value=b1["beta1"], sd=max(b1_sd, b1["beta1_err"]), pull=(b1["beta1"] - truth_beta) / max(b1_sd, b1["beta1_err"]))}
    for g in (2, 3):
        i = names.index(f"beta[{g}]")
        out["beta"][str(g)] = dict(value=float(x[i]), sd=float(sd[i]), pull=float((x[i] - truth_beta) / sd[i]))
    if kind == "inj":
        big = [i for i in si if want(names[i]) < 1]
        wt = 1 / sd[big] ** 2
        out["s_gap3_far"] = dict(mean=float(np.sum(wt * x[big]) / wt.sum()), sd=float(1 / np.sqrt(wt.sum())), truth=0.95)
    sp = R0["spatial"]
    out["map"] = {g: dict(raw_sd=float(np.nanstd(sp["m_raw"][g])), raw_median_stat_sd=float(np.nanmedian(np.sqrt(sp["m_statvar"][g]))),
                          tau=float(np.sqrt(sp["tau2"][g])), shrunk_sd=float(np.std(sp["m_shrunk"][g][np.isfinite(sp["m_raw"][g])])),
                          tau_replicas_median=float(np.median([np.sqrt(Rm[b]["spatial"]["tau2"][g]) for b in bs])) if bs else None)
                  for g in (1, 2, 3)}
    reds = np.array([Rm[b]["red"]["fit"]["ratios"] for b in [0] + bs])
    flag = np.any(np.abs(reds[:, 1:]) > 0.05, axis=1)
    out["red_line_false_alarm"] = dict(n=int(len(flag)), red_fraction=float(flag.mean()), nominal=R0["red"]["fit"]["ratios"],
                                       sd=np.std(reds, axis=0, ddof=1) if len(reds) > 2 else None)
    out["tasks"] = {cls: {p: dict(rms=float(np.sqrt(np.nanmean(np.array([r[f"{p}_pull"] for r in R0["tasks"][cls]]) ** 2))))
                          for p in ("model", "const", "none")} for cls in ("inner", "pt", "logo_tasks")}
    out["criteria"] = dict(chi2_fit=out["chi2"]["p_fit"] > 0.01, chi2_sb=out["chi2"]["p_sb"] > 0.01, s=out["s_closure"]["p"] > 0.01,
                           beta=all(abs(v["pull"]) < 2 for v in out["beta"].values()))
    if len(bs) >= 5:
        out["tasks_posthoc"] = posthoc_tasks(Rm, bs)
    out["beta1_odd"] = R0["tasks"]["beta1_odd"]
    out["beta1_boot_mean"] = float(np.mean([Rm[b]["iso"]["fit"]["beta1"] for b in bs])) if bs else None
    return out


if __name__ == "__main__":
    S, A = main_summary() if (RD / "main_000.pkl").exists() and "--closure-only" not in sys.argv else (None, None)
    clo = {k: closure_summary(k) for k in ("null", "inj", "swap")}
    (OUT / "closure_v2.json").write_text(json.dumps(jd(clo), indent=1), encoding="utf-8")
    if S:
        print(json.dumps(jd(dict(chi2=S["chi2_criterion"], beta1=S["beta1"]["fit"], beta=S["beta"])), indent=1))
    print(json.dumps(jd({k: (v["criteria"] if v else None) for k, v in clo.items()}), indent=1))
