"""Stage 1A summary of the bootstrap replicas (outputs/stage1/replicas/{main,z,sel07}_NNN.pkl).

Refits done here (per replica, same cells / pair weights / G as the replica itself):
  * red line, rule-literal: pT-binned model restricted to the small-|d0| cells of configs/stage1a_rules.json "red_line"
    (probe |d0| < 0.5 cm gaps 1-2, < 1.0 cm gap 3), fit and sideband yields, with the replica's spatial M2;
  * nominal sideband fits with the spatial M2 (the replica's own *_sb fits precede the spatial step, M2 = 1);
  * main fits with M2 = 1 for replicas 0-100 (like-for-like partner of the Z and pT > 0.7 replicas, which have no map).
Then: bootstrap covariances, beta (ln pT slope), ramp, spatial-map posterior, rho (York, fake envelope), close-pair envelope,
local density slope, holdout pulls / RMS / coverage / N_eff, GP comparison, Z and pT > 0.7 paired comparisons.
python scripts/stage1/summarize.py [--procs N]  ->  outputs/stage1/summary.json, outputs/stage1/summary_arrays.npz"""
import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "stage1"))
import calibrate as K   # noqa: E402
from deviant import calib as C   # noqa: E402

RD = ROOT / "outputs" / "stage1" / "replicas"
OUT = ROOT / "outputs" / "stage1"
SMALL = {1: 0.5, 2: 0.5, 3: 1.0}
NPAIR = 100           # replicas 0..NPAIR used for the Z / pT > 0.7 paired comparisons
RAMP_TASKS = (0, 1, 2, 3, 4, 5, 12, 13, 14)     # test region contains the MC ramp centre (1.59 cm gaps 1-2, 3.96 cm gap 3)


def load(kind, maxrep=10 ** 9):
    out = {}
    for f in sorted(RD.glob(f"{kind}_*.pkl")):
        if int(f.stem.split("_")[1]) > maxrep:
            continue
        R = pickle.loads(f.read_bytes())
        out[R["replica"]] = R
    return out


def set_M2(P, M, sp):
    P.M2 = np.ones(len(P.gap))
    if sp is None:
        return
    mmap, mvar, share_run = sp["m"], sp["m_statvar"], sp["share_run"]
    seta_i, sphi_i = M.seta.to_numpy()[P.idx], M.sphi.to_numpy()[P.idx]
    for g in (1, 2, 3):
        sel = P.gap == g
        cells = ((seta_i[sel] * C.NPHI + sphi_i[sel]) * 4)[:, None] + np.arange(4)[None, :]
        m2 = np.nan_to_num(np.maximum(mmap[g][cells] ** 2 - mvar[g][cells], 0.0), nan=1.0)
        P.M2[sel] = m2 @ share_run


def small_mask(keys):
    gk, dbk, _, _ = C.unkey(keys)
    return np.array([C.D0E[int(g)][int(d) + 1] <= SMALL[int(g)] + 1e-9 for g, d in zip(gk, dbk)])


def fit_lite(f, names):
    return dict(x=np.asarray(f["x"]), ok=bool(f["ok"]), chi2=float(f["chi2"]), ndf=int(f["ndf"]), names=names,
                cov=np.asarray(f["cov"]))


def refit(job):
    kind, b = job
    X = K.setup(kind)
    R = pickle.loads((RD / f"{kind}_{b:03d}.pkl").read_bytes())
    M, P = X["M"], X["P4"]
    wm = M.wpu.to_numpy() * C.poisson_w(M.fcode.to_numpy(), M.ev.to_numpy(), b, 2)
    cl = R["cells"]
    nu, _, idx, w = K.nu_of(P, cl["keys"], wm, R["N"])
    assert np.allclose(nu, cl["nu"], equal_nan=True), "pair weights do not reproduce the replica"
    G, small = R["G"], small_mask(cl["keys"])
    out = dict(kind=kind, replica=b)
    rl = C.BinnedModel(pt_binned=True, d0max=SMALL)
    variants = [("M2", R.get("spatial"))] if kind == "main" else [("M2one", None)]
    if kind == "main" and b <= NPAIR:
        variants.append(("M2one", None))
    for tagM, sp in variants:
        set_M2(P, M, sp)
        for tag, (r, e, use) in (("fit", (cl["r"], cl["e"], cl["use"])), ("sb", (cl["r_sb"], cl["e_sb"], cl["use_sb"]))):
            out[f"red_{tag}_{tagM}"] = fit_lite(C.fit_cells(rl, P, w, idx, r, e, use & small, G=G), rl.names())
        if kind == "main" and tagM == "M2" and b == 0:
            for name, mdl in (("binned", C.BinnedModel()), ("ptbinned", C.BinnedModel(pt_binned=True)), ("ramp", C.RampModel())):
                out[f"{name}_sb_M2"] = fit_lite(C.fit_cells(mdl, P, w, idx, cl["r_sb"], cl["e_sb"], cl["use_sb"], G=G,
                                                            x0=R["fits"][name]["x"]), mdl.names())
        if kind == "main" and tagM == "M2one":
            for name, mdl in (("binned", C.BinnedModel()), ("ptbinned", C.BinnedModel(pt_binned=True)), ("ramp", C.RampModel())):
                out[f"{name}_M2one"] = fit_lite(C.fit_cells(mdl, P, w, idx, cl["r"], cl["e"], cl["use"], G=G,
                                                            x0=R["fits"][name]["x"]), mdl.names())
    P.M2 = np.ones(len(P.gap))
    return out


def run_refits(procs, maxrep=10 ** 9):
    cache = OUT / "_refits.pkl"
    have = pickle.loads(cache.read_bytes()) if cache.exists() else {}
    jobs = [(k, b) for k in ("main", "z") for b in sorted(int(p.stem.split("_")[1]) for p in RD.glob(f"{k}_*.pkl"))
            if (k, b) not in have and b <= maxrep]
    t0 = time.time()
    for kind in ("main", "z"):
        js = [j for j in jobs if j[0] == kind]
        if not js:
            continue
        with ProcessPoolExecutor(procs) as ex:
            for o in ex.map(refit, js, chunksize=4):
                have[(o["kind"], o["replica"])] = o
        cache.write_bytes(pickle.dumps(have))
        print(f"{time.time() - t0:6.0f}s refits {kind}: {len(js)}", flush=True)
    return have


# ------------------------------------------------------------------------------------------------ helpers
def pvec(f, names):
    d = dict(zip(f["names"] if "names" in f else names, f["x"]))
    return np.array([d.get(n, np.nan) for n in names])


def boot(nom, reps):
    reps = np.asarray(reps, float)
    ok = np.all(np.isfinite(reps), axis=1) if reps.ndim == 2 else np.isfinite(reps)
    reps = reps[ok]
    out = dict(nominal=nom, n_replicas=int(ok.sum()), boot_mean=reps.mean(0), boot_sd=reps.std(0, ddof=1),
               q16=np.quantile(reps, 0.16, axis=0), q84=np.quantile(reps, 0.84, axis=0), mad_sd=mad_sd(reps))
    return out, reps


def mad_sd(a, axis=0):
    """robust spread: 1.4826 x median absolute deviation (= sd for a Gaussian)"""
    a = np.asarray(a, float)
    return 1.4826 * np.median(np.abs(a - np.median(a, axis=axis)), axis=axis)


def red_ratios(f):
    x = dict(zip(f["names"], f["x"]))
    return np.array([x[f"t[{g},2]"] / x[f"t[{g},0]"] - 1 for g in (1, 2, 3)])


def lsq_slope(x, y, s):
    w = 1 / s ** 2
    A = np.c_[np.ones_like(x), x]
    cov = np.linalg.inv(A.T @ (A * w[:, None]))
    return (cov @ (A.T @ (w * y)))[1], np.sqrt(cov[1, 1])


# ------------------------------------------------------------------------------------------------ rho
def r1_table():
    z = np.load(OUT / "r1_counts.npz")
    fj = json.loads((OUT / "r1_counts.json").read_text())
    sD, vD, sM, vM = z["data_s"], z["data_v"], z["mc_s"], z["mc_v"]
    cell = np.arange(C.NSC)
    rb, sc = cell % 4, cell // 4
    seta = sc // C.NPHI
    band = K.band_of_seta(seta)
    lnR1, sx = np.full(C.NSC, np.nan), np.full(C.NSC, np.nan)
    mc_cell = sc * 4               # MC has no runs: block 0 holds everything
    for bnd in range(C.NE):
        mb = band == bnd
        totM = sM[mc_cell[mb & (rb == 0)]].sum()
        for r in range(4):
            s = mb & (rb == r)
            shD = sD[s] / sD[s].sum()
            shM = sM[mc_cell[s]] / totM
            lnR1[s] = np.log(shD / shM)
            sx[s] = np.sqrt(vD[s] / sD[s] ** 2 + vM[mc_cell[s]] / sM[mc_cell[s]] ** 2)
    return dict(lnR1=lnR1, sx=sx, band=band, rb=rb, f_data=fj["data"]["fake_fraction"], f_mc=fj["mc"]["fake_fraction"])


def rho_fit(m, mvar, T, gaps, rng=None):
    xs, ys, sxs, sys_ = [], [], [], []
    for g in gaps:
        y = 2 * np.log(m[g])
        sy = np.sqrt(np.maximum(mvar[g], 1e-12)) * 2 / m[g]
        x = T["lnR1"] + (rng.normal(size=C.NSC) * T["sx"] if rng is not None else 0)
        ok = np.isfinite(y) & np.isfinite(x) & (m[g] > 0) & np.isfinite(sy) & (sy > 0) & np.isfinite(T["sx"]) & (T["sx"] > 0)
        for bnd in range(C.NE):
            for r in range(4):
                s = ok & (T["band"] == bnd) & (T["rb"] == r)
                if s.sum() < 3:
                    continue
                wy = 1 / sy[s] ** 2
                xs.append(x[s] - np.sum(wy * x[s]) / wy.sum())
                ys.append(y[s] - np.sum(wy * y[s]) / wy.sum())
                sxs.append(T["sx"][s])
                sys_.append(sy[s])
    x, y, sx, sy = (np.concatenate(a) for a in (xs, ys, sxs, sys_))
    b, _, sb = C.york(x, y, sx, sy)
    return b, sb, dict(x=x, y=y, sx=sx, sy=sy)


# ------------------------------------------------------------------------------------------------ main
def main():
    procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 10
    maxrep = int(sys.argv[sys.argv.index("--maxrep") + 1]) if "--maxrep" in sys.argv else 10 ** 9
    t0 = time.time()
    RF = run_refits(procs, maxrep)
    Rm = load("main", maxrep)
    Rz, R7 = load("z", maxrep), load("sel07", maxrep)
    bs = sorted(b for b in Rm if b > 0)
    R0 = Rm[0]
    S, A = {}, {}
    S["n_replicas"] = dict(main=len(bs), z=len([b for b in Rz if b > 0]), sel07=len([b for b in R7 if b > 0]))
    S["fit_ok_fraction"] = {n: float(np.mean([Rm[b]["fits"][n]["ok"] for b in bs])) for n in ("binned", "ptbinned", "ramp")}
    S["fit_ok_fraction"].update({f"red_{t}": float(np.mean([RF[("main", b)][f"red_{t}_M2"]["ok"] for b in bs])) for t in ("fit", "sb")})
    S["fit_ok_fraction"]["z"] = {n: float(np.mean([Rz[b]["fits"][n]["ok"] for b in Rz if b > 0])) for n in ("binned", "ptbinned", "ramp")} if Rz else None
    S["fit_ok_fraction"]["sel07"] = {n: float(np.mean([R7[b]["fits"][n]["ok"] for b in R7 if b > 0])) for n in ("binned", "ptbinned", "ramp")} if R7 else None

    # ---------------- replica health (pathological replicas must be visible, not hidden in a covariance)
    S["diagnostics"] = {}
    for n in ("binned", "ptbinned", "ramp"):
        c0 = R0["fits"][n]["chi2"]
        ch = np.array([Rm[b]["fits"][n]["chi2"] for b in bs])
        S["diagnostics"][n] = dict(chi2_nominal=float(c0), chi2_median=float(np.median(ch)), chi2_max=float(ch.max()),
                                   n_chi2_gt_3x_nominal=int(np.sum(ch > 3 * c0)), worst_replicas=[int(bs[i]) for i in np.argsort(ch)[-3:]])
    for n in ("binned", "ptbinned"):
        pins = [Rm[b]["fits"][n].get("pinned", []) for b in bs]
        cnt = {}
        for pl in pins:
            for q in pl:
                cnt[q] = cnt.get(q, 0) + 1
        S["diagnostics"][n]["pinned_nominal"] = R0["fits"][n].get("pinned", [])
        S["diagnostics"][n]["pinned_replica_counts"] = cnt
    mmax = np.array([np.nanmax(Rm[b]["spatial"]["m"][1:]) for b in bs])
    S["diagnostics"]["spatial_m_max"] = dict(median=float(np.median(mmax)), max=float(mmax.max()), n_gt_2=int(np.sum(mmax > 2)))

    # ---------------- nominal fits, chi2, bootstrap covariance, method shift
    fits = {}
    for n in ("binned", "ptbinned", "ramp"):
        names = R0["model_names"][n]
        f0 = R0["fits"][n]
        bs_ok = [b for b in bs if Rm[b]["fits"][n]["ok"]]        # non-converged refits (max_nfev) excluded and counted
        reps = np.array([pvec(dict(names=names, x=Rm[b]["fits"][n]["x"]), names) for b in bs_ok])
        B, reps = boot(np.asarray(f0["x"]), reps)
        cov_b = np.cov(reps.T)
        sb = RF[("main", 0)][f"{n}_sb_M2"]
        chi2, ndf = float(f0["chi2"]), int(f0["ndf"])
        fits[n] = dict(names=names, x=np.asarray(f0["x"]), cov_boot=cov_b, cov_laplace=np.asarray(f0["cov"]),
                       chi2=chi2, ndf=ndf, p_value=float(stats.chi2.sf(chi2, ndf)), scale=float(max(1.0, np.sqrt(chi2 / ndf))),
                       x_sb=pvec(sb, names), chi2_sb=sb["chi2"], ndf_sb=sb["ndf"], p_value_sb=float(stats.chi2.sf(sb["chi2"], sb["ndf"])),
                       boot_mean=B["boot_mean"], boot_sd=B["boot_sd"], laplace_sd=np.sqrt(np.diag(f0["cov"])))
        fits[n]["method_shift"] = fits[n]["x_sb"] - fits[n]["x"]
        # recommended statistical covariance (post-hoc rule, documented in the report): bootstrap correlations, variance =
        # max(bootstrap, Laplace posterior) x chi2 scale^2 -- the Laplace width matters only where the prior dominates
        # (bootstrap refits of a prior-dominated parameter are pulled back to the prior mean and understate its width)
        vb, vl = np.diag(cov_b), np.diag(np.asarray(f0["cov"]))
        sd_rec = fits[n]["scale"] * np.sqrt(np.maximum(vb, vl))
        corr = cov_b / np.sqrt(np.outer(vb, vb))
        fits[n]["cov_rec"] = corr * np.outer(sd_rec, sd_rec)
        fits[n]["sd_rec"] = sd_rec
        fits[n]["n_laplace_dominated"] = int(np.sum(vl > vb))
        A[f"{n}_reps"] = reps
    S["fits"] = {n: {k: v for k, v in f.items() if k not in ("cov_boot", "cov_laplace", "cov_rec")} for n, f in fits.items()}

    # ---------------- beta (ln pT slope nuisance)
    nb = fits["binned"]["names"]
    S["beta"] = {g: dict(nominal=float(fits["binned"]["x"][nb.index(f"beta[{g}]")]),
                         boot_sd=float(fits["binned"]["boot_sd"][nb.index(f"beta[{g}]")]),
                         sd=float(fits["binned"]["sd_rec"][nb.index(f"beta[{g}]")]),
                         sideband=float(fits["binned"]["x_sb"][nb.index(f"beta[{g}]")]),
                         ramp_model=float(fits["ramp"]["x"][fits["ramp"]["names"].index(f"beta[{g}]")]),
                         ramp_model_sd=float(fits["ramp"]["boot_sd"][fits["ramp"]["names"].index(f"beta[{g}]")])) for g in (2, 3)}

    # ---------------- red line
    red = {}
    for tag in ("fit", "sb"):
        nom = red_ratios(RF[("main", 0)][f"red_{tag}_M2"])
        bs_ok = [b for b in bs if RF[("main", b)][f"red_{tag}_M2"]["ok"]]
        B, reps = boot(nom, np.array([red_ratios(RF[("main", b)][f"red_{tag}_M2"]) for b in bs_ok]))
        f0 = RF[("main", 0)][f"red_{tag}_M2"]
        red[f"restricted_{tag}"] = dict(B, chi2=f0["chi2"], ndf=f0["ndf"], ok=f0["ok"],
                                        p_abs_gt_5pct=np.mean(np.abs(reps) > 0.05, axis=0),
                                        t=dict(zip(f0["names"][-6:], np.asarray(f0["x"][-6:]))))
        A[f"red_restricted_{tag}"] = reps
        names = R0["model_names"]["ptbinned"]
        f_all = R0["fits"]["ptbinned"] if tag == "fit" else RF[("main", 0)]["ptbinned_sb_M2"]
        nom = red_ratios(dict(names=names, x=f_all["x"]))
        reps_all = (np.array([red_ratios(dict(names=names, x=Rm[b]["fits"]["ptbinned"]["x"])) for b in bs if Rm[b]["fits"]["ptbinned"]["ok"]])
                    if tag == "fit" else None)
        red[f"allcells_{tag}"] = boot(nom, reps_all)[0] if reps_all is not None else dict(nominal=nom)
    nominal_fit = red["restricted_fit"]["nominal"]
    red["verdict_rule"] = "RED if |t[>4]/t[1-2] - 1| > 0.05 in gap 2 or 3 (restricted small-|d0| fit, primary yields)"
    red["flag_gap"] = {g: bool(abs(nominal_fit[g - 1]) > 0.05) for g in (2, 3)}
    red["verdict"] = "RED" if any(red["flag_gap"].values()) else "GREEN"
    red["beta_equivalent"] = {g: S["beta"][g]["nominal"] * np.log(6.0 / 1.5) for g in (2, 3)}  # beta x ln(<pT>4> / <1-2>)
    S["red_line"] = red

    # ---------------- ramp
    nr = fits["ramp"]["names"]
    S["ramp"] = {}
    for g in (1, 2, 3):
        c, w, D = C.RAMP[g]
        i, j = nr.index(f"delta[{g}]"), nr.index(f"lns[{g}]")
        x, sd, sb_, sl = fits["ramp"]["x"], fits["ramp"]["sd_rec"], fits["ramp"]["boot_sd"], fits["ramp"]["laplace_sd"]
        S["ramp"][g] = dict(delta=float(x[i]), delta_sd=float(sd[i]), lns=float(x[j]), lns_sd=float(sd[j]),
                            delta_sd_boot=float(sb_[i]), delta_sd_laplace=float(sl[i]), lns_sd_boot=float(sb_[j]), lns_sd_laplace=float(sl[j]),
                            prior_dominated=bool(sl[i] > 0.5 * 3.0 or sl[j] > 0.5 * 1.0),
                            centre_mc=c, width_mc=w, centre_data=float(c + x[i] * w), centre_data_sd=float(sd[i] * w),
                            width_data=float(w * np.exp(x[j])), prior=(3.0, 1.0),
                            logo_prior=R0["tasks"]["priors"].get(g), logo_fit=R0["tasks"]["logo"].get(g))

    # ---------------- spatial map posterior
    mm = np.array([Rm[b]["spatial"]["m"] for b in bs])            # (B, 4, 192)
    msd = np.nanstd(mm, axis=0, ddof=1)
    m0 = R0["spatial"]["m"]
    A["m_samples"], A["m_nominal"], A["m_boot_sd"] = mm, m0, msd
    S["spatial"] = {}
    for g in (1, 2, 3):
        ok = np.isfinite(m0[g]) & (msd[g] > 0)
        chi2 = float(np.sum(((m0[g][ok] - 1) / msd[g][ok]) ** 2))
        ndf = int(ok.sum() - C.NE)
        S["spatial"][g] = dict(cells=int(ok.sum()), m_sd_across_cells=float(np.nanstd(m0[g])), median_boot_sd=float(np.nanmedian(msd[g])),
                               chi2_vs_flat=chi2, ndf=ndf, p_flat=float(stats.chi2.sf(chi2, ndf)),
                               intrinsic_sd=float(np.sqrt(max(0.0, np.nanvar(m0[g][ok]) - np.nanmean(msd[g][ok] ** 2)))),
                               min=float(np.nanmin(m0[g])), max=float(np.nanmax(m0[g])))
    S["spatial"]["share_run"] = R0["spatial"]["share_run"].tolist()
    S["spatial"]["M2_iterations"] = {k: R0["spatial"][k] for k in ("iter0", "iter1")}

    # ---------------- rho
    T = r1_table()
    S["rho"] = dict(R1_lnR1_sd_across_cells=float(np.nanstd(T["lnR1"])), R1_median_err=float(np.nanmedian(T["sx"])),
                    fake_fraction_data=T["f_data"], fake_fraction_mc=T["f_mc"], per_gap={})
    for label, gaps in (("1", (1,)), ("2", (2,)), ("3", (3,)), ("combined", (1, 2, 3))):
        b0, sb0, pts = rho_fit(m0, R0["spatial"]["m_statvar"], T, gaps)
        breps = np.array([rho_fit(Rm[b]["spatial"]["m"], Rm[b]["spatial"]["m_statvar"], T, gaps, np.random.default_rng(b))[0] for b in bs])
        f = T["f_data"]
        res = dict(slope=b0, slope_york_err=sb0, slope_boot_sd=float(np.std(breps, ddof=1)), slope_mad_sd=float(mad_sd(breps)),
                   slope_q16=float(np.quantile(breps, .16)), slope_q84=float(np.quantile(breps, .84)), n_points=int(len(pts["x"])))
        for fl, ff in (("f0", 0.0), ("f", f), ("2f", 2 * f)):
            rr = 2 - breps * (1 - ff)
            res[f"rho_{fl}"] = dict(nominal=float(2 - b0 * (1 - ff)), boot_sd=float(np.std(rr, ddof=1)), mad_sd=float(mad_sd(rr)),
                                    q16=float(np.quantile(rr, .16)), q84=float(np.quantile(rr, .84)))
        S["rho"]["per_gap"][label] = res
        if label == "combined":
            A["rho_points_x"], A["rho_points_y"], A["rho_points_sy"] = pts["x"], pts["y"], pts["sy"]
            A["rho_slope_reps"] = breps
    rc = S["rho"]["per_gap"]["combined"]
    vals = [rc[k]["nominal"] for k in ("rho_f0", "rho_f", "rho_2f")]
    S["rho"]["export"] = dict(rho=rc["rho_f"]["nominal"], stat=rc["rho_f"]["boot_sd"],
                              fake_envelope=[min(vals), max(vals)], total_sd=float(np.hypot(rc["rho_f"]["boot_sd"], (max(vals) - min(vals)) / 2)))

    # ---------------- close pair
    def dr_ratio(R):
        d = R["drnd"]["dr"]
        k, r, e, yD, yM = d["keys"], d["r"], d["e"], d["yD"], d["yM"]
        with np.errstate(invalid="ignore", divide="ignore"):
            use = (yD >= 30) & (yM >= 30) & np.isfinite(r) & (e > 0) & (e / np.abs(r) < 0.5)
        out = np.full((4, len(C.DRE) - 1), np.nan)
        for g in (1, 2, 3):
            sel = (k // 1000 == g) & use
            bins = k[sel] % 1000
            ref = sel.copy()
            ref[sel] = C.DRE[bins] >= 0.3 - 1e-9
            rref = yD[ref].sum() / (yD[ref] / r[ref]).sum()
            out[g, bins] = r[sel] / rref
        return out
    dr0 = dr_ratio(R0)
    drr = np.array([dr_ratio(Rm[b]) for b in bs])
    drsd = np.nanstd(drr, axis=0, ddof=1)
    A["dr_nominal"], A["dr_boot_sd"] = dr0, drsd
    S["close_pair"] = dict(edges=C.DRE.tolist(), reference="dR >= 0.3 (the dR >= 0.45 bin is empty with legs pT > 1 GeV)", per_gap={})
    for g in (1, 2, 3):
        rows = []
        for i in range(len(C.DRE) - 1):
            R_, s_ = dr0[g, i], drsd[g, i]
            if not np.isfinite(R_):
                continue
            fa, fb = R_, np.sqrt(R_)
            rows.append(dict(bin=[float(C.DRE[i]), float(C.DRE[i + 1])], R=float(R_), sd=float(s_),
                             per_track_A=float(fa), per_track_B=float(fb), envelope=[float(min(fa, fb)), float(max(fa, fb))],
                             envelope_with_stat=[float(min(fa, fb) - s_), float(max(fa, fb) + s_)]))
        S["close_pair"]["per_gap"][g] = rows

    # ---------------- local density
    def dens(R):
        d, dr_ = R["drnd"]["nd"], R["drnd"]["nd_ref"]
        rref = dict(zip(dr_["keys"] % 1000, zip(dr_["r"], dr_["e"], dr_["yD"], dr_["yM"])))
        out = np.full((4, len(C.NDE) - 1), np.nan)
        err = np.full_like(out, np.nan)
        nmean = np.full_like(out, np.nan)
        for k, r, e, yD, yM, nm in zip(d["keys"], d["r"], d["e"], d["yD"], d["yM"], d["nmean"]):
            g, i = k // 1000, k % 1000
            if i not in rref:
                continue
            r2, e2, yD2, yM2 = rref[i]
            if min(yD, yM, yD2, yM2) < 30 or not (e > 0 and e2 > 0):
                continue
            out[g, i] = r / r2
            err[g, i] = out[g, i] * np.hypot(e / r, e2 / r2)
            nmean[g, i] = nm
        return out, err, nmean
    nd0, nde0, nmean0 = dens(R0)
    S["local_density"] = dict(edges=C.NDE.tolist(), per_gap={})
    gam_reps = {g: [] for g in (1, 2, 3)}
    for b in bs:
        o, e, nm = dens(Rm[b])
        for g in (1, 2, 3):
            ok = np.isfinite(o[g]) & (o[g] > 0)
            gam_reps[g].append(lsq_slope(nm[g][ok], np.log(o[g][ok]), e[g][ok] / o[g][ok])[0] if ok.sum() >= 3 else np.nan)
    for g in (1, 2, 3):
        ok = np.isfinite(nd0[g]) & (nd0[g] > 0)
        gam, gerr = lsq_slope(nmean0[g][ok], np.log(nd0[g][ok]), nde0[g][ok] / nd0[g][ok])
        yM = R0["drnd"]["nd"]["yM"][(R0["drnd"]["nd"]["keys"] // 1000) == g]
        nmg = R0["drnd"]["nd"]["nmean"][(R0["drnd"]["nd"]["keys"] // 1000) == g]
        S["local_density"]["per_gap"][g] = dict(gamma=float(gam), gamma_fit_err=float(gerr), gamma_boot_sd=float(np.nanstd(gam_reps[g], ddof=1)),
                                                DR=nd0[g].tolist(), DR_err=nde0[g].tolist(), n_mean_bin=nmean0[g].tolist(),
                                                n_mean_gap=float(np.sum(yM * nmg) / np.sum(yM)))
    A["nd_nominal"], A["nd_err"], A["nd_nmean"] = nd0, nde0, nmean0

    # ---------------- holdout tasks
    tr = pd.DataFrame(R0["tasks"]["results"])
    nums_all = np.array([[t["num"] for t in Rm[b]["tasks"]["results"]] for b in bs])
    okn = np.all(np.isfinite(nums_all), axis=1)          # a failed (zero/undefined-error) test-region yield fit drops the replica
    nums = nums_all[okn]
    Cn = np.corrcoef(nums.T)
    lam = np.linalg.eigvalsh(Cn)
    N = len(tr)
    den = np.sqrt(tr.yE_err ** 2 + tr.P_err ** 2)
    S["tasks"] = dict(n=N, table=tr.drop(columns=["q"], errors="ignore").to_dict(orient="list"),
                      pull_rms=float(np.sqrt(np.mean(tr.pull ** 2))), pull_mean=float(tr.pull.mean()),
                      cover68=float(np.mean(np.abs(tr.pull) < 1)), cover95=float(np.mean(np.abs(tr.pull) < 2)),
                      pull_rms_sb=float(np.sqrt(np.mean(tr.pull_sb ** 2))), cover68_sb=float(np.mean(np.abs(tr.pull_sb) < 1)),
                      N_eff_sum=float(N ** 2 / Cn.sum()), N_eff_eig=float(lam.sum() ** 2 / np.sum(lam ** 2)),
                      N_eff_replicas_used=int(okn.sum()), N_eff_replicas_dropped=int((~okn).sum()),
                      boot_sd_num_over_den=(nums.std(0, ddof=1) / den.to_numpy()).tolist(),
                      c_eo=R0["tasks"]["c_eo"], ks_vs_normal=float(stats.kstest(tr.pull, "norm").pvalue))
    neff = S["tasks"]["N_eff_sum"]
    S["tasks"]["rms_expected_68"] = [float(np.sqrt(stats.chi2.ppf(.16, neff) / neff)), float(np.sqrt(stats.chi2.ppf(.84, neff) / neff))]
    S["tasks"]["rms_expected_68_N18"] = [float(np.sqrt(stats.chi2.ppf(.16, N) / N)), float(np.sqrt(stats.chi2.ppf(.84, N) / N))]
    rp = tr.pull.to_numpy()
    S["tasks"]["ramp_tasks"] = dict(ids=list(RAMP_TASKS), pull_rms=float(np.sqrt(np.mean(rp[list(RAMP_TASKS)] ** 2))),
                                    other_rms=float(np.sqrt(np.mean(np.delete(rp, list(RAMP_TASKS)) ** 2))))
    cp = pd.DataFrame(R0["tasks"]["cell_pulls"])
    S["tasks"]["cell_pulls"] = dict(n=len(cp), rms=float(np.sqrt(np.mean(cp.pull ** 2))), cover68=float(np.mean(np.abs(cp.pull) < 1)))
    gp = pd.DataFrame(R0["tasks"]["gp"])
    sub = gp.task.isin(RAMP_TASKS)
    S["gp"] = dict(table=gp.drop(columns=["kernel"], errors="ignore").to_dict(orient="list"),
                   kernels=gp.kernel.astype(str).tolist() if "kernel" in gp else None,
                   rms_gp=float(np.sqrt(np.mean(gp.pull_gp ** 2))), rms_ramp=float(np.sqrt(np.mean(gp.pull_ramp_log ** 2))),
                   cover68_gp=float(np.mean(np.abs(gp.pull_gp) < 1)), cover68_ramp=float(np.mean(np.abs(gp.pull_ramp_log) < 1)),
                   rms_gp_ramp_tasks=float(np.sqrt(np.mean(gp.pull_gp[sub] ** 2))), rms_ramp_ramp_tasks=float(np.sqrt(np.mean(gp.pull_ramp_log[sub] ** 2))),
                   rms_gp_other=float(np.sqrt(np.mean(gp.pull_gp[~sub] ** 2))), rms_ramp_other=float(np.sqrt(np.mean(gp.pull_ramp_log[~sub] ** 2))),
                   gp_sd_median=float(gp.gp_sd.median()), ramp_sd_median=float(gp.ramp_sd.median()))
    A["task_pulls"], A["task_pulls_sb"], A["task_num_reps"], A["task_corr"] = rp, tr.pull_sb.to_numpy(), nums, Cn
    A["cell_pulls"] = cp.pull.to_numpy()

    # ---------------- Z and pT > 0.7 paired comparisons (M2 = 1 on both sides)
    def keyq(f_b, f_r, red_f):
        xb = dict(zip(f_b["names"], f_b["x"]))
        xr = dict(zip(f_r["names"], f_r["x"]))
        # beta from the ramp model: in the small Z sample the binned model is ill-conditioned (s[2,0,1-2] only constrained by
        # second legs run away and drag beta_2); xb kept for the record only
        q = {"beta[2]": xr["beta[2]"], "beta[3]": xr["beta[3]"]}
        _ = xb
        for g in (1, 2, 3):
            q[f"delta[{g}]"], q[f"lns[{g}]"] = xr[f"delta[{g}]"], xr[f"lns[{g}]"]
        for g in (2, 3):
            for e in range(C.NE):
                q[f"A[{g},{e}]"] = xr[f"A[{g},{e}]"]
        if red_f is not None:
            for g, v in zip((1, 2, 3), red_ratios(red_f)):
                q[f"red[{g}]"] = v
        return q

    def main_q(b):
        o = RF[("main", b)]
        return keyq(o["binned_M2one"], o["ramp_M2one"], o["red_fit_M2one"])

    def other_q(Rk, kind, b):
        Rb = Rk[b]
        f = {n: dict(names=Rb["model_names"][n], x=Rb["fits"][n]["x"]) for n in ("binned", "ramp")}
        return keyq(f["binned"], f["ramp"], RF[(kind, b)]["red_fit_M2one"] if kind == "z" else None)

    def lap_sd(f, name):
        names = list(f["names"])
        return float(np.sqrt(np.asarray(f["cov"])[names.index(name), names.index(name)])) if name in names else np.nan

    def lap_main(k):
        o = RF[("main", 0)]
        return lap_sd(o["ramp_M2one"], k) if k.startswith(("delta", "lns", "A[", "beta")) else np.nan

    def lap_other(Rk, k):
        n = "ramp" if k.startswith(("delta", "lns", "A[", "beta")) else None
        return lap_sd(dict(names=Rk[0]["model_names"][n], cov=Rk[0]["fits"][n]["cov"]), k) if n else np.nan
    S["cross_checks"] = {}
    for kind, Rk in (("z", Rz), ("sel07", R7)):
        if 0 not in Rk:
            S["cross_checks"][kind] = "replicas missing"
            continue
        bb = sorted(b for b in Rk if 0 < b <= NPAIR and ("main", b) in RF and "binned_M2one" in RF[("main", b)])
        q0m, q0k = main_q(0), other_q(Rk, kind, 0)
        rows = {}
        for k in q0k:
            dm = np.array([other_q(Rk, kind, b)[k] - main_q(b)[k] for b in bb])
            sd = float(np.std(dm, ddof=1))
            lm, lo = lap_main(k), lap_other(Rk, k)
            bm = float(np.std([main_q(b)[k] for b in bb], ddof=1))
            prior_dom = bool(np.isfinite(lm) and lm > 1.5 * bm)
            post = float(np.hypot(lm, lo)) if np.isfinite(lm) and np.isfinite(lo) else np.nan
            d0 = float(q0k[k] - q0m[k])
            pull_paired = d0 / sd if sd > 0 else None
            rows[k] = dict(all=float(q0m[k]), other=float(q0k[k]), diff=d0, diff_sd_paired=sd, pull_paired=pull_paired,
                           laplace_sd_all=lm, laplace_sd_other=lo, prior_dominated_in_all=prior_dom,
                           pull_posterior=float(d0 / post) if np.isfinite(post) else None,
                           pull=(float(d0 / post) if prior_dom and np.isfinite(post) else pull_paired),
                           other_sd=float(np.std([other_q(Rk, kind, b)[k] for b in bb], ddof=1)))
        pulls = np.array([v["pull"] for v in rows.values() if v["pull"] is not None])
        fb = {n: Rk[0]["fits"][n] for n in ("binned", "ptbinned", "ramp")}
        S["cross_checks"][kind] = dict(n_pairs=len(bb), quantities=rows, chi2_diag=float(np.sum(pulls ** 2)), ndf=int(len(pulls)),
                                       p_diag=float(stats.chi2.sf(np.sum(pulls ** 2), len(pulls))), max_abs_pull=float(np.max(np.abs(pulls))),
                                       fits={n: dict(chi2=float(f["chi2"]), ndf=int(f["ndf"]), ok=bool(f["ok"])) for n, f in fb.items()},
                                       main_M2one_fits={n: dict(chi2=RF[("main", 0)][f"{n}_M2one"]["chi2"], ndf=RF[("main", 0)][f"{n}_M2one"]["ndf"])
                                                        for n in ("binned", "ptbinned", "ramp")})
        if kind == "z":
            for tag in ("fit", "sb"):
                nom = red_ratios(RF[("z", 0)][f"red_{tag}_M2one"])
                reps = np.array([red_ratios(RF[("z", b)][f"red_{tag}_M2one"]) for b in sorted(Rz) if b > 0])
                S["cross_checks"]["z"][f"red_restricted_{tag}"] = boot(nom, reps)[0]
    # ---------------- g(r), coverage
    S["g_vertex"] = json.loads((OUT / "g_vertex.json").read_text())
    S["seconds"] = time.time() - t0
    for n, f in fits.items():
        A[f"{n}_x"], A[f"{n}_cov_boot"], A[f"{n}_cov_laplace"], A[f"{n}_x_sb"] = f["x"], f["cov_boot"], f["cov_laplace"], f["x_sb"]
        A[f"{n}_cov_rec"] = f["cov_rec"]
        A[f"{n}_names"] = np.array(f["names"])
    A["cells_keys"], A["cells_r"], A["cells_e"], A["cells_use"] = R0["cells"]["keys"], R0["cells"]["r"], R0["cells"]["e"], R0["cells"]["use"]
    A["cells_r_sb"], A["cells_e_sb"] = R0["cells"]["r_sb"], R0["cells"]["e_sb"]
    np.savez(OUT / "summary_arrays.npz", **A)
    (OUT / "summary.json").write_text(C.dumps(S))
    print(json.dumps(dict(red=S["red_line"]["verdict"], red_fit=S["red_line"]["restricted_fit"]["nominal"].tolist(),
                          red_sd=S["red_line"]["restricted_fit"]["boot_sd"].tolist(), rho=S["rho"]["export"],
                          tasks_rms=S["tasks"]["pull_rms"], neff=S["tasks"]["N_eff_sum"]), default=float, indent=1))


if __name__ == "__main__":
    main()
