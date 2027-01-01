"""Paired equal-efficiency loss and clipped two-leg correlation refits."""
import argparse
from rev2_common import ROOT, R1, OUT, read, save
from rev2_holdout_and_highpt import main_pairs, RI, C1, C2, CV2
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from deviant import s1b

TAGS = RI.DSB.JOINT
RHOS = (0., .2, .35, .5, .7, .85, 1.)


def paired(models):
    old = read(R1 / "pkg1d_equal_es_curves.json")["masses"]
    result = {}
    for mass in (40, 15):
        frozen = old[str(mass)]
        D = RI.ds2c.Down2C(mass, M=models, base=1.)
        w = D.w
        keys = ["recid", "run", "lumi", "event"] if "recid" in D.J else ["hkey", "run", "lumi", "event"]
        ids = pd.factorize(pd.MultiIndex.from_frame(D.J[keys]))[0]
        n_event = int(ids.max()+1)
        boot = np.random.default_rng(20261227+mass).poisson(1., size=(200, n_event))
        all_tracks = np.ones(D.TR.n, dtype=bool)
        ok0, scores0 = D.score_cached(all_tracks)
        vertex0 = RI.DSB.vertex_pass(D.J, D.X, D.P, all_tracks).astype(float)
        wp = {k: row for k, row in frozen["by_rho"]["0.0"]["fixed_eps_S"].items() if row["eps_S"] <= .7}
        targets = {k: row["eps_S"] for k, row in wp.items()}
        threshold = {(k, t): np.array([s1b.threshold_for(sc, w, ok0, target) for sc in scores0[t]])[:, None]
                     for k, target in targets.items() for t in TAGS}
        baselines = {key: np.mean((scores0[key[1]] > bound) & ok0, axis=0) for key, bound in threshold.items()}
        baselines[("vtx", "vertex")] = vertex0
        salt_count = frozen["n_salts"]
        response = {key: np.zeros((2, salt_count, n_event)) for key in baselines}
        for rho in (0, 1):
            groups = D.groups("cell") if rho else None
            for salt in range(salt_count):
                keep = RI.CO.keep(np.full(D.TR.n, .99), rho, groups, D.TR.track_keys, salt=salt)
                ok, scores = D.score_cached(keep)
                vtx = RI.DSB.vertex_pass(D.J, D.X, D.P, keep)
                for (wp_key, tag), p0 in baselines.items():
                    p = vtx if tag == "vertex" else np.mean((scores[tag] > threshold[wp_key, tag]) & ok, axis=0)
                    response[wp_key, tag][rho,salt] = np.bincount(ids, weights=w*(p0-p), minlength=n_event)
        rows = {}
        for (k, tag), arr in response.items():
            den = np.bincount(ids, weights=w*baselines[k, tag], minlength=n_event)
            boot_den = boot @ den
            assert min(boot_den) > 0

            def stats(delta):
                by_salt = 100*delta.sum(axis=1)/den.sum()
                ev = 100*(boot @ delta.mean(axis=0))/boot_den
                se = float(by_salt.std(ddof=1)/np.sqrt(salt_count))
                sd = float(ev.std(ddof=1))
                total = float(np.hypot(se, sd))
                return dict(mean_pct=float(by_salt.mean()), salt_se_pp=se, event_boot_sd_pp=sd, total_sd_pp=total)

            losses = [stats(a) for a in arr]
            for rho, row in enumerate(losses):
                ref = frozen["by_rho"][f"{rho:.1f}"]
                ref = ref["vertex"] if tag=="vertex" else ref["fixed_eps_S"][k][tag]
                np.testing.assert_allclose(row["mean_pct"], ref["loss_pct"], atol=1e-9)
            diff = stats(arr[1]-arr[0])
            diff["signed_sigma"] = diff["mean_pct"]/diff["total_sd_pp"] if diff["total_sd_pp"] else None
            rows.setdefault(k, {})[tag] = dict(rho0=losses[0], rho1=losses[1], paired_difference=diff)
        result[str(mass)] = dict(n_salts=salt_count, n_events=n_event, eps_S_vertex=frozen["eps_S_vertex"], points=rows)
        print(f"m{mass} paired efficiency scan complete", flush=True)
    return result


def rho_fit(R, model, P, wm, rho, x0, *, legacy=False):
    a = 1. if legacy else .85
    fit_rho = rho/(rho+(1-rho)*a)
    keys = R["cells_yields"]["keys"]
    cell_data = R["cells"]["p4"]
    use = cell_data["use"]
    active = np.flatnonzero(use)
    idx = P.remap(keys)
    w = (wm[P.idx]*P.sbw*R["N"][P.kb,0]/R["F_p4"][P.kb])
    pin_count = model.set_pins(P, idx, active, w)
    keep = np.isin(idx, active) & (w != 0)
    c = np.searchsorted(active, idx[keep])
    w = (w[keep]*P.M2[keep]) / np.bincount(c,weights=w[keep])[c]
    y, e = (cell_data[key][active] for key in ("r","e"))
    gap = P.gap[keep]
    sc = np.r_[0, [model.off[g] for g in (1, 2, 3)]]
    leg = [(sc[gap]+v["db"][keep]*C1.NE+v["eb"][keep], v["lpt"][keep]) for v in P.leg.values()]
    n_s = int((~model.sfixed).sum())
    parameter = np.full(model.ns, -1)
    parameter[~model.sfixed] = np.arange(n_s)
    pin_idx = parameter[model.pinned]
    n_fit = model.nfree
    lshape = len(active)*n_fit
    d0 = n_s + gap - 2
    free_beta = gap >= 2
    d_legs = [(parameter[i] >= 0, parameter[i]) for i, _ in leg]
    jac_pin = np.eye(n_fit)[pin_idx]/C1.PIN_SIGMA

    def evaluate(x, jac=False):
        s, beta = model.unpack(x)
        i, l = zip(*leg)
        slopes = [1 + beta[gap]*v for v in l]
        sf = [s[j]*k for j, k in zip(i, slopes)]
        lo, hi = sf if legacy else [np.clip(v, 0, 1/a) for v in sf]
        if not jac:
            q = fit_rho*np.minimum(lo,hi)+(1-fit_rho)*lo*hi
            observed = (y - np.bincount(c, weights=w*q))/e
            return np.r_[observed, (x[pin_idx]-1)/C1.PIN_SIGMA]
        tie = .5*(lo==hi)
        parts = []
        for side, (leg_bin, ln, slope, val, other, mask) in enumerate(zip(
                i, l, slopes, (lo, hi), (hi, lo), d_legs)):
            deriv = (-w/e[c])*(fit_rho*((val<other)+tie)+(1-fit_rho)*other)
            if not legacy:
                deriv *= (sf[side]>0) & (sf[side]<1/a)
            m, par = mask
            parts.append(np.bincount(c[m]*n_fit+par[m],weights=(deriv*slope)[m],minlength=lshape))
            m = free_beta
            parts.append(np.bincount(c[m]*n_fit+d0[m],weights=(deriv*s[leg_bin]*ln)[m],minlength=lshape))
        return np.vstack((sum(parts).reshape(len(active), n_fit), jac_pin))

    f = least_squares(evaluate, x0, jac=lambda x:evaluate(x, True), x_scale="jac", max_nfev=400)
    if not f.success:
        raise RuntimeError(f"rho={rho}: {f.message}")
    sf = np.asarray(model.leg_sf(P, f.x))
    return dict(x=f.x, rho_fit=fit_rho, ndf=int(len(active)-n_fit+pin_count),
                chi2=float(f.fun[:len(active)]@f.fun[:len(active)]),
                n_used_pairs_upper_clipped=int(np.any(a*sf[:,keep]>1,axis=0).sum()))


def refits(models):
    R = RI.load_replica("main_000")
    P, wm = main_pairs(R)
    P = CV2.cap_view(P, 4)
    # cap_view resets M2. Restore the exact spatial correction of the frozen p4 fits.
    M2, _ = main_pairs(R) if False else (None, None)
    D = RI.ds2c.Down2C(40, M=models, base=.85)
    out = {}
    for rho in RHOS:
        key = f"p4_rho{rho}"
        frozen = R["fits"][key] if key in R["fits"] else None
        model = C2.BinnedModel2(beta1=R["iso"]["p4"]["beta1"])
        if frozen is None:
            # The added rho=.85 point has no stored legacy result.
            frozen = rho_fit(R, model, P, wm, rho, R["fits"]["p4_rho1.0"]["x"], legacy=True)
            frozen["names"] = model.names()
        f = rho_fit(R, model, P, wm, rho, frozen["x"])
        replica = dict(R, fits=dict(R["fits"], **{key:frozen}, rho_rev2=dict(frozen,x=f.pop("x"))))
        curves = {}
        for sw in ("A","B"):
            before, after = [D.delta(D.st(RI.ds2c.params_from(replica, 4, sw,fit=k)), rho,"cell")["all"]
                             for k in (key,"rho_rev2")]
            curves[sw] = {t:dict(frozen=float(before[t]), exact=float(after[t]),
                                 delta_pp=100*float(after[t]-before[t])) for t in ("lgbm_joint_B","part_joint_B")}
        out[str(rho)] = dict(f, downstream=curves, legacy_from_frozen=key in R["fits"])
        print(f"rho={rho}: exact two-leg refit and propagation complete",flush=True)
    envelope = {}
    for sw in ("A","B"):
        envelope[sw] = {}
        for q in ("lgbm_joint_B","part_joint_B"):
            values = {}
            for kind in ("frozen","exact"):
                v = [row["downstream"][sw][q][kind] for row in out.values() if row["legacy_from_frozen"]]
                values[kind+"_pp"] = 100*max(abs(y-v[0]) for y in v[1:])
            v = [row["downstream"][sw][q]["exact"] for row in out.values()]
            full = 100*max(abs(y-v[0]) for y in v[1:])
            envelope[sw][q] = dict(values, exact_seven_point_pp=full,
                                   delta_pp=values["exact_pp"]-values["frozen_pp"])
    return dict(grid=out,rho_envelope=envelope,base=.85)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", choices=("paired","refit"))
    args = ap.parse_args()
    models = RI.DSB.load_models(TAGS)
    path = OUT / "rev2_rho_eqes.json"
    result = read(path) if path.exists() and args.only else {}
    if args.only != "refit":
        result["paired"] = paired(models)
        save(path,result)
    if args.only != "paired":
        result["rho_refits"] = refits(models)
        save(path,result)


if __name__ == "__main__":
    main()
