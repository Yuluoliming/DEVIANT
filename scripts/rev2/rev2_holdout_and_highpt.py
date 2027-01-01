"""Same-support holdout diagnostics and an independently profiled high-pT slope."""
from rev2_common import ROOT, R1, OUT, read, save
import numpy as np
from scipy.optimize import least_squares, brentq
import rev1_iface as RI
import calibrate_v2p2 as CV2
from deviant import calib as C1, calib2 as C2

MODELS = ("model_sat", "model", "const", "none")
CLASSES = ("inner", "pt", "logo_tasks")


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def reference(corr, observed, rng, *, rotate):
    m = len(corr)
    eigen, basis = np.linalg.eigh(corr)
    z = rng.standard_normal((100000, m))
    roots = np.sqrt(np.maximum(eigen, 0))
    draw = rms_draw(z @ (basis * roots).T if rotate else z * roots)
    return dict(nu_eff=float(m*m / np.sum(corr**2)), obs_rms=observed,
                mvn68=np.quantile(draw, [.16, .84]).tolist(), mvn95=np.quantile(draw, [.025, .975]).tolist(),
                p_upper=float(np.mean(draw >= observed)), n_tasks=m)


def rms_draw(matrix):
    return np.sqrt(np.mean(matrix**2, axis=1))


def holdout(R0):
    stored = [RI.load_replica(f"main_{i:03}") for i in range(1, 201)]
    replicas = [r["tasks"] for r in stored if r and "tasks" in r]
    assert len(replicas) == 50
    rng = np.random.default_rng(20261226)
    central = R0["tasks"]
    table = {}
    for group in CLASSES:
        rows = central[group]
        table[group] = {}
        arrays = {p: np.array([[row[p+"_num"] for row in rep[group]] for rep in replicas]) for p in MODELS}
        pulled = {p: np.array([row[p+"_pull"] for row in rows]) for p in MODELS}
        # Consume the reviewed RNG stream for every model on its own support.
        for tag in MODELS:
            ns, r = arrays[tag], pulled[tag]
            ok = np.isfinite(r) & np.isfinite(ns).all(axis=0)
            result = reference(np.corrcoef(ns[:, ok].T), rms(r[ok]), rng, rotate=True)
            result["kept_tasks"] = np.flatnonzero(ok).tolist()
            result["failed_by_task"] = (~np.isfinite(ns)).sum(axis=0).tolist()
            table[group][tag] = result
            if tag == "model_sat":
                complete = ns[np.isfinite(ns).all(axis=1)]
                full = reference(np.corrcoef(complete.T), rms(r), np.random.default_rng(20261226), rotate=False)
                full["n_complete_replicas"] = len(complete)
                result["all_tasks_complete_replicas"] = full
                result["common_model_rms"] = {p: rms(v[ok]) for p, v in pulled.items()}
                common = {}
                for p in MODELS:
                    ns_common = arrays[p][:, ok]
                    keep_replicas = np.isfinite(ns_common).all(axis=1)
                    common[p] = (dict(nu_eff=result["nu_eff"], obs_rms=result["obs_rms"],
                                      mvn68=result["mvn68"], mvn95=result["mvn95"], p_upper=result["p_upper"],
                                      n_tasks=result["n_tasks"]) if p == tag else
                                 reference(np.corrcoef(ns_common[keep_replicas].T), rms(pulled[p][ok]),
                                           np.random.default_rng(20261226), rotate=False))
                    common[p]["n_complete_replicas"] = int(keep_replicas.sum())
                result["common_support_reference"] = common
                result["failure_breakdown"] = dict(
                    invalid_observed_yield=int(sum(not np.isfinite(u["yE"]) for rep in replicas for u in rep[group])),
                    invalid_bounded_prediction=int(sum(not np.isfinite(u[tag+"_P"]) for rep in replicas for u in rep[group])),
                    invalid_residual=int((~np.isfinite(ns)).sum()),
                    replicas_with_missing_residual=len(ns)-len(complete))
    rows = []
    for row in central["pt"]:
        y = row["yE"]
        values = {k: row[k] for k in ("task", "gap", "eta", "d0split", "yE", "yE_err")}
        for tag in MODELS:
            p = row[tag+"_P"]
            values[tag] = dict(pred=p, pred_sd=row[tag+"_P_err"], pull=row[tag+"_pull"],
                               relative_pred=(y-p)/p if p else None, relative_obs=(y-p)/y if y else None)
        rows.append(values)
    summaries = {}
    for tag in ("model_sat", "none"):
        for metric in ("relative_pred", "relative_obs"):
            v = np.array([np.nan if row[tag][metric] is None else row[tag][metric] for row in rows])
            mask = np.isfinite(v)
            summaries.setdefault(tag, {})[metric] = dict(
                rms_pct=100*rms(v[mask]), rms_without_task5_pct=100*rms(v[mask & (np.arange(len(v)) != 5)]),
                median_abs_pct=float(100*np.median(abs(v[mask]))), n_finite=int(mask.sum()),
                task5_squared_share_pct=float(100*v[5]**2/np.nansum(v**2)))
    old = read(R1 / "pkg2_diagnostics.json")["sec_2a_table4_neff"]["pt_const_indep_N"]["summary"]["const_indep_N"]
    return dict(classes=table, n_replica=len(replicas), n_mvn=100000, pt_tasks=rows, pt_residuals=summaries,
                const_posthoc_reference_rescaling=dict(old, description="Revision 1 post-hoc reference rescaling of the existing predictions."))


def main_pairs(R):
    M = CV2.prep_mc(CV2.templates("main"))
    P = C2.PairSet2(M, C1.main_cell(M))
    weights = M.wpu.to_numpy()
    sp = R["spatial_p4"]
    location = (M.seta.to_numpy()[P.idx]*C1.NPHI + M.sphi.to_numpy()[P.idx])*4
    g = P.gap
    columns = location[:, None] + np.arange(4)
    P.M2 = ((sp["m_shrunk"]**2 + sp["p_shrunk"])[g[:, None], columns] @ sp["share_run"])
    return P, weights


def profile(R):
    P, wm = main_pairs(R)
    fit = R["fits"]["p4"]
    beta1 = R["iso"]["p4"]["beta1"]
    model = C2.BinnedModel2(beta1=beta1)
    c = R["cells_yields"]
    idx = P.remap(c["keys"])
    raw_w = wm[P.idx] * P.sbw
    use = R["cells"]["p4"]["use"]
    active = np.flatnonzero(use)
    off = np.array([0, model.off[1], model.off[2], model.off[3]])
    a, b = (off[P.gap] + v["db"]*C1.NE + v["eb"] for v in (P.leg["a"], P.leg["b"]))
    pa, pb = (v["lpt"] for v in (P.leg["a"], P.leg["b"]))
    la, lb = np.minimum(pa, np.log(2)), np.minimum(pb, np.log(2))
    ha, hb = np.maximum(pa-np.log(2), 0), np.maximum(pb-np.log(2), 0)
    terms = (np.ones(len(a)), la+lb, la*lb, ha+hb, la*hb+lb*ha, ha*hb)
    ref = P.ref
    ref_den = np.bincount(P.kb[ref], weights=raw_w[ref], minlength=C2.NKB)
    ref_moments = [np.bincount(P.kb[ref], weights=(raw_w*v)[ref], minlength=C2.NKB) for v in terms]
    np.testing.assert_allclose(
        (ref_moments[0]+beta1*ref_moments[1]+beta1**2*ref_moments[2])/ref_den, R["F_p4"], rtol=1e-10)
    keep = np.isin(idx, active) & (raw_w != 0)
    cell = np.searchsorted(active, idx[keep])
    key = ((cell*model.ns+a[keep])*model.ns+b[keep])*C2.NKB+P.kb[keep]
    unique, first, inverse = np.unique(key, return_index=True, return_inverse=True)
    inverse = inverse.ravel()
    g, ga, gb, kb, gc = (z[first] for z in (P.gap[keep], a[keep], b[keep], P.kb[keep], cell))
    W = raw_w[keep]*P.M2[keep]
    moments = [np.bincount(inverse, weights=W*v[keep], minlength=len(unique)) for v in terms]
    den = np.bincount(cell, weights=raw_w[keep])
    y = (c["yD"][:, 0] / c["yM"][:, 0])[active]
    e = y * np.hypot(c["yD"][active, 1]/c["yD"][active, 0], c["yM"][active, 1]/c["yM"][active, 0])
    model.set_pins(P, idx, active, raw_w)

    def residual(x, gamma):
        s, slopes = model.unpack(x)
        F = sum(k*v for k, v in zip((1, beta1, beta1**2, gamma, beta1*gamma, gamma**2), ref_moments))/ref_den
        beta = slopes[g]
        q = moments[0]+beta*moments[1]+beta**2*moments[2]+gamma*(moments[3]+beta*moments[4])+gamma**2*moments[5]
        pred = np.bincount(gc, weights=s[ga]*s[gb]*q*R["N"][kb, 0]/F[kb]) / den
        return np.r_[(y-pred)/e, model.prior_rows(x)]

    # Require positive leg slope factors on the observed high-pT support.
    max_h = float(max(ha.max(), hb.max()))
    lower = -.98 / max_h
    upper = 4.0
    optimum = least_squares(lambda z: residual(z[:-1], z[-1]), np.r_[fit["x"], 0.0],
                            bounds=(np.r_[np.full(len(fit["x"]), -np.inf), lower],
                                    np.r_[np.full(len(fit["x"]), np.inf), upper]),
                            x_scale="jac", max_nfev=500)
    if not optimum.success:
        raise RuntimeError(optimum.message)
    gamma = float(optimum.x[-1])
    minimum = float(optimum.fun @ optimum.fun)
    evaluated, slopes = {}, {}

    def curve(gamma):
        if gamma not in evaluated:
            f = least_squares(residual, optimum.x[:-1], args=(gamma,), x_scale="jac", max_nfev=500)
            if not f.success:
                raise RuntimeError(f.message)
            evaluated[gamma] = float(f.fun @ f.fun)
            slopes[gamma] = model.unpack(f.x)[1]
        return evaluated[gamma]

    def crossing(edge, level):
        if curve(edge)-minimum < level:
            return None
        return float(brentq(lambda v: curve(v)-minimum-level, min(edge, gamma), max(edge, gamma), xtol=1e-6))

    _, beta_hat = model.unpack(optimum.x[:-1])
    intervals = {}
    for level in (1, 4):
        lo, hi = crossing(lower, level), crossing(upper, level)
        for edge in (lo, hi):
            if edge is not None:
                curve(edge)
        intervals[str(level)] = dict(gamma=[lo, hi],
            additive_10GeV=[None if v is None else float(v*np.log(2.5)) for v in (lo, hi)],
            factor_10GeV_at_gamma_endpoints=[
                None if v is None else (1 + slopes[v][1:]*np.log(2) + v*np.log(2.5)).tolist()
                for v in (lo, hi)])
    for value in np.linspace(max(lower, gamma-.4), min(upper, gamma+.4), 19):
        curve(float(value))
    return dict(gamma_hat=gamma, chi2_profile_min=minimum, delta_chi2_zero=curve(0.)-minimum,
                gamma_search_range=[lower, upper], profile_intervals=intervals,
                factor_10GeV_at_best=[float(1+b*np.log(2)+gamma*np.log(2.5)) for b in beta_hat[1:]],
                beta=[float(v) for v in beta_hat[1:]],
                evaluated=[dict(gamma=x, delta_chi2=v-minimum) for x, v in sorted(evaluated.items())],
                note="Additive leg slope gamma*max(0,ln(pT/4 GeV)); p4 spatial map and reference beta1 held fixed. Per-kB reference pair factor recomputed for gamma. Profile includes unity pin constraints.")


def main():
    R = RI.load_replica("main_000")
    result = holdout(R)
    print("Holdout audit complete, profiling independent gamma", flush=True)
    result["high_pt_slope"] = profile(R)
    save(OUT / "rev2_holdout_highpt.json", result)


if __name__ == "__main__":
    main()
