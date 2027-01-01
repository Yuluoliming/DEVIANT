"""Disjoint data and template calibration with a matched-count sparsity control."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import pickle

from rev2_common import OUT, R1, read, save
from diag_3a_z_gap2 import P, RI, TAGS, fit_record, switch_b
import numpy as np
from scipy.optimize import least_squares

WORK = OUT / "z_fit_cache"
SAMPLE_FILES = tuple(WORK / f"{kind}_{tag}.parquet" for kind in ("Z","nonZ") for tag in ("D","M"))


def compressed_fit(model, pairs, w, idx, r, e, use, G=None, x0=None, rho=0.0):
    """Evaluate the independent pair product with exact grouped log-pT moments."""
    C1, C2 = P.C1, P.C2
    assert type(model) is C2.BinnedModel2 and rho == 0
    cells = np.flatnonzero(use)
    n_pin = model.set_pins(pairs, idx, cells, w)
    x0 = model.x0() if x0 is None else np.array(x0, copy=True)
    x0[:model.ns - model.sfixed.sum()][model.pinned[~model.sfixed]] = 1
    sel = np.isin(idx, cells) & (w != 0)
    offset = np.array([0, model.off[1], model.off[2], model.off[3]])
    gap = pairs.gap[sel]
    a, b = (offset[gap] + leg["db"][sel] * C1.NE + leg["eb"][sel]
            for leg in (pairs.leg["a"], pairs.leg["b"]))
    la, lb = (pairs.leg[leg]["lpt"][sel] for leg in ("a", "b"))
    c = np.searchsorted(cells, idx[sel])
    code = (c * model.ns + a) * model.ns + b
    unique, first, inverse = np.unique(code, return_inverse=True, return_index=True)
    inverse = inverse.ravel()
    wa = w[sel]
    den = np.bincount(c, weights=wa, minlength=len(cells))
    wm = wa * pairs.M2[sel] * (1 if G is None else G[gap])
    moments = [np.bincount(inverse, weights=wm * factor, minlength=len(unique))
               for factor in (1, la + lb, la * lb)]
    ga, gb, gg, gc = (v[first] for v in (a, b, gap, c))

    def residual(x):
        s, beta = model.unpack(x)
        z = beta[gg]
        terms = s[ga] * s[gb] * (moments[0] + z * (moments[1] + z * moments[2]))
        pred = np.bincount(gc, weights=terms, minlength=len(cells)) / den
        return np.r_[(r[cells] - pred) / e[cells], model.prior_rows(x)]

    fit = least_squares(residual, x0, method="trf", x_scale="jac", max_nfev=400)
    return dict(x=fit.x, cov=np.linalg.pinv(fit.jac.T @ fit.jac), chi2=float(fit.fun[:len(cells)] @ fit.fun[:len(cells)]),
                ndf=int(len(cells) - model.nfree + n_pin), ok=bool(fit.success),
                pinned=[name for name, pin in zip(model.names(), model.pinned[~model.sfixed]) if pin])


def prepare():
    D, M, _, _ = P.CV2C.samples("main")
    z_d, z_m = D.z_pass.astype(bool), M.z_pass.astype(bool)
    sizes = {}
    for name, d, m in (("Z", D[z_d], M[z_m]), ("nonZ", D[~z_d], M[~z_m])):
        d.to_parquet(WORK / f"{name}_D.parquet", index=False)
        m.to_parquet(WORK / f"{name}_M.parquet", index=False)
        sizes[name] = [len(d), len(m)]
    save(WORK / "sizes.json", sizes)
    return sizes


def run_fit(kind, index, sizes):
    if kind == "sparse":
        pd = P.pd
        frames = [pd.read_parquet(WORK / f"nonZ_{tag}.parquet") for tag in ("D", "M")]
        rng = np.random.default_rng(20261227 + index)
        frames = [f.iloc[np.sort(rng.choice(len(f), n, replace=False))].reset_index(drop=True)
                  for f, n in zip(frames, sizes["Z"])]
        P._init_single_ctx(*frames)
        args = (0, kind, False, 0, 0, (4,), False)
    else:
        source = [str(WORK / f"{kind}_{tag}.parquet") for tag in ("D", "M")]
        args = (index, *source, kind, False, 100 if kind == "Z" else 500, 0, (4,))
    P.C2.fit_cells2 = compressed_fit  # worker-local only
    return P._single_worker(args) if kind == "sparse" else P._worker_from_paths(args)


def propagate(replica, D, ablate, include_a):
    out = {}
    for switch in ("A", "B") if include_a else ("B",):
        prm = P.ds2c.params_from(replica, 4, switch)
        s = RI.per_track_s_ext(prm, D.TR, D.r_true, D.pt, D.n)
        out[switch] = pick(D.delta(s))
    if ablate:
        out["components_B"] = switch_b(replica, D, None)
    else:
        prm = replace(prm, T=np.ones_like(prm.T), beta=np.zeros_like(prm.beta), m=None)
        s = RI.per_track_s_ext(prm, D.TR, D.r_true, D.pt, D.n)
        out["f_only"] = pick(D.delta(s))
    out["gap_means"] = P.gap_means(replica)
    out["ndf"] = replica["fits"]["p4"]["ndf"]
    out["n_pinned"] = len(replica["fits"]["p4"]["pinned"])
    return out


def pick(result):
    return {t: float(result["all"][t]) for t in TAGS}


def stats(values, threshold=None):
    result = dict(mean=float(np.mean(values)), sd=float(np.std(values, ddof=1)),
                  q16_q50_q84=np.quantile(values, [.16, .50, .84]).tolist())
    if threshold is not None:
        result.update(threshold_abs=threshold, n_exceed=int(np.count_nonzero(np.abs(values) > threshold)),
                      frequency=float(np.mean(np.abs(values) > threshold)), n=len(values))
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    jobs = [("Z",0),("nonZ",0),("sparse",0)]
    jobs += [(k, i) for i in range(1, 21) for k in ("nonZ","Z","sparse")]
    jobs += [("sparse",i) for i in range(21,25)]
    sizes_path = WORK / "sizes.json"
    missing = any(not (WORK/f"{k}_{i:02}.pkl").exists() for k,i in jobs)
    sizes = prepare() if not sizes_path.exists() or (missing and not all(p.exists() for p in SAMPLE_FILES)) else read(sizes_path)
    D = P.ds2c.Down2C(40, sets=P.DSB.JOINT, base=0.85)
    reduced = {}

    def consume(k, i, replica):
        central = k != "sparse" and i == 0
        if not replica["fits"]["p4"]["ok"]:
            print(f"Optimizer status for {k} {i}: max evaluations reached", flush=True)
        reduced[k, i] = propagate(replica, D, central, k != "sparse")
        reduced[k, i]["fit_ok"] = replica["fits"]["p4"]["ok"]
        if central:
            reduced[k, i]["fit"] = fit_record(replica)
        print(f"{k} {i:02} propagated ({len(reduced)}/{len(jobs)})", flush=True)

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = {}
        for k, i in jobs:
            checkpoint = WORK / f"{k}_{i:02}.pkl"
            if checkpoint.exists():
                consume(k, i, pickle.loads(checkpoint.read_bytes()))
            else:
                pending[pool.submit(run_fit, k, i, sizes)] = k, i, checkpoint
        failed = []
        for future in as_completed(pending):
            k, i, checkpoint = pending[future]
            try:
                replica = future.result()
            except Exception as exc:
                failed.append((k,i,str(exc)))
                print(f"Fit error for {k} {i}: {exc}",flush=True)
                continue
            temp = checkpoint.with_suffix(".tmp")
            temp.write_bytes(pickle.dumps(replica))
            temp.replace(checkpoint)
            consume(k, i, replica)
        if failed:
            raise RuntimeError(f"Incomplete calibration fits: {failed}")
    z, nz = (reduced[k, 0] for k in ("Z", "nonZ"))
    reference = read(R1 / "pkg3a.json")["Z_only"]
    for sw in ("A", "B"):
        np.testing.assert_allclose(list(z[sw].values()), list(reference["downstream"]["40"][sw].values()), atol=1e-9)
    diffs = {}
    for sw in ("A", "B"):
        diffs[sw] = {}
        for t in TAGS:
            values = [reduced["Z", i][sw][t] - reduced["nonZ", i][sw][t] for i in range(1, 21)]
            delta = z[sw][t] - nz[sw][t]
            summary = stats(values)
            diffs[sw][t] = dict(central=delta, **summary, signed_sigma=delta / summary["sd"])
    rows = [reduced["sparse", i] for i in range(25)]
    sparse = {}
    for mode, ref, threshold in (("B", nz["B"], .1207), ("f_only", nz["components_B"]["f_only"], .1162)):
        sparse[mode] = {t: dict(absolute=stats([r[mode][t] for r in rows], threshold),
                               minus_full_nonZ=stats([r[mode][t] - ref[t] for r in rows], threshold))
                        for t in TAGS}
    sparse["gap2_s_minus_full_nonZ"] = stats([r["gap_means"]["2"]["mean"] - nz["gap_means"]["2"]["mean"] for r in rows])
    save(OUT / "rev2_z_control.json", dict(
        candidate_counts=sizes, n_boot=20, n_downsample=25, Z_only=z, nonZ_only=nz,
        note="Candidate-level sampling without replacement separately in data and MC. Kinematic composition is that of the non-Z parent.",
        Z_minus_nonZ=diffs, components_Z_minus_nonZ={
            component: {t: z["components_B"][component][t] - nz["components_B"][component][t] for t in TAGS}
            for component in z["components_B"]},
        downsample=sparse, downsample_draws=rows,
        bootstrap_draws={k: {str(i): reduced[k, i] for i in range(1, 21)} for k in ("Z", "nonZ")}))
    for p in SAMPLE_FILES:
        p.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
