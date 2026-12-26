"""Read-only central-fit diagnosis of the Package 3A gap-2 and switch-B shifts."""
from __future__ import annotations

import json
from dataclasses import replace

import numpy as np

import pkg3_calibration_checks as P

RI, C1, C2, K21, CV = P.RI, P.C1, P.C2, P.K21, P.CV
TAGS = ("lgbm_joint_B", "part_joint_B")
METHODS = {"mass_fit": ("y", "y_err"), "sideband": ("sb", "sb_err")}


def fit_record(replica):
    fit = replica["fits"]["p4"]
    model = C2.BinnedModel2(beta1=replica["iso"]["p4"]["beta1"])
    n_pinned = len(fit["pinned"])
    n_active = model.nfree - n_pinned
    pinned, gap2 = {}, {}
    for i, name in enumerate(fit["names"]):
        if not name.startswith("s["):
            continue
        gap, db, eb = map(int, name[2:-1].split(","))
        value = float(fit["x"][i])
        if gap == 2:
            gap2[name] = dict(value=value, laplace_sd=float(np.sqrt(fit["cov"][i, i])),
                              pinned=name in fit["pinned"])
        if name in fit["pinned"]:
            pinned[name] = dict(gap=gap, d0_bin=db, abs_eta_bin=eb,
                                d0_edges_cm=C1.D0E[gap][db:db + 2].tolist(),
                                abs_eta_edges=C1.ETAE[eb:eb + 2].tolist(), value=value)
    return dict(ndf=fit["ndf"], chi2=fit["chi2"], n_pinned=n_pinned,
                n_active_parameters=n_active, n_usable_cells=fit["ndf"] + n_active,
                pinned=pinned, gap_means=P.gap_means(replica), gap2_parameters=gap2)


def common_gap2(records):
    common = sorted(set.intersection(*[
        {name for name, x in row["gap2_parameters"].items() if not x["pinned"]}
        for row in records.values()
    ]))
    # Use the same non-Z inverse-variance weights in both samples to remove
    # differences in bin coverage and in how the two fits weight those bins.
    weight = np.asarray([records["nonZ_only"]["gap2_parameters"][name]["laplace_sd"] ** -2
                         for name in common])
    weight /= weight.sum()
    return dict(names=common, n_common=len(common),
                **{label: float(weight @ [row["gap2_parameters"][name]["value"] for name in common])
                   for label, row in records.items()})


def switch_b(replica, downstream, regions):
    params = P.ds2c.params_from(replica, 4, "B")
    unity = np.ones_like(params.T)
    zero = np.zeros_like(params.beta)
    neutral = dict(T=unity, beta=zero, m=None, dens=None)
    track_gap = downstream.TR.gap
    s_gap2 = unity.copy()
    s_gap2[2] = params.T[2]
    cases = {
        "full": params,
        "s_only": replace(params, **(neutral | {"T": params.T})),
        "m_only": replace(params, **(neutral | {"m": params.m})),
        "f_only": replace(params, **(neutral | {"dens": params.dens})),
        "slope_only": replace(params, **(neutral | {"beta": params.beta})),
        "gap2_s_only": replace(params, **(neutral | {"T": s_gap2})),
        "full_without_gap2_s": replace(params, T=np.where(
            np.arange(len(unity))[:, None, None] == 2, unity, params.T)),
    }
    result = {}
    for name, case in cases.items():
        scale = RI.per_track_s_ext(case, downstream.TR, downstream.r_true, downstream.pt,
                                  downstream.n, reg=regions)
        delta = downstream.delta(scale, 0.0, "cell")["all"]
        result[name] = {tag: float(delta[tag]) for tag in TAGS}
    # Keep other gaps neutral while retaining all terms of switch B in gap 2.
    scale = RI.per_track_s_ext(params, downstream.TR, downstream.r_true, downstream.pt,
                              downstream.n, reg=regions)
    delta = downstream.delta(np.where(track_gap == 2, scale, 1.0), 0.0, "cell")["all"]
    result["gap2_full_only"] = {tag: float(delta[tag]) for tag in TAGS}
    result["gap2_s_removal_effect"] = {
        tag: result["full"][tag] - result["full_without_gap2_s"][tag] for tag in TAGS
    }
    return result


def yield_checks(data, mc):
    """Raw Data/PU-weighted MC yields and common-spectrum standardized ratios."""
    wm = mc.wpu.to_numpy()
    tails = C1.tails_from(mc, wm)
    frames = {"data": data, "mc": mc}
    weights = {"data": data.wdat.to_numpy(), "mc": wm}
    parents = {k: K21.parent_k21(frame, weights[k], tails, k == "mc")
               for k, frame in frames.items()}

    def yields(sample, region, mask):
        frame = frames[sample]
        gap = 2 if region == "gap2" else 1
        parent = ("R", -1) if region == "gap1_ref" else ("P", gap, -1, -1)
        selected = frame.ref.to_numpy() if region == "gap1_ref" else frame.gap.to_numpy() == gap
        selected = selected & mask
        return C1.one_yield(frame.mass.to_numpy()[selected], weights[sample][selected], tails[gap],
                            K21.kget(parents[sample], parent), sample == "mc")

    def compare(masks, reference="gap1_ref"):
        rows = {region: {k: yields(k, region, masks[k]) for k in frames}
                for region in (reference, "gap2")}
        ratios = {}
        for method, (value, error) in METHODS.items():
            per_gap = {}
            for region, samples in rows.items():
                d, m = samples["data"], samples["mc"]
                ratio = d[value] / m[value]
                sd = ratio * np.hypot(d[error] / d[value], m[error] / m[value])
                per_gap[region] = dict(data_yield=d[value], data_sd=d[error], mc_yield=m[value],
                                       mc_sd=m[error], data_mc=ratio, data_mc_sd=sd)
            a, b = per_gap[reference], per_gap["gap2"]
            ratio = b["data_mc"] / a["data_mc"]
            sd = ratio * np.hypot(a["data_mc_sd"] / a["data_mc"], b["data_mc_sd"] / b["data_mc"])
            ratios[method] = dict(per_gap, gap2_over_gap1=ratio, gap2_over_gap1_sd=sd)
        return ratios

    all_pairs = {k: np.ones(len(frame), dtype=bool) for k, frame in frames.items()}
    raw = compare(all_pairs)
    # Broad bins keep sufficient signal in the smallest joint strata.
    variables = {"ngoodpv": [0, 20, np.inf], "pt": [0, 4, 8, np.inf]}
    splits = {"n_pv": ("ngoodpv",), "ks_pt": ("pt",), "joint": ("ngoodpv", "pt")}
    diagnostics = {}
    for label, columns in splits.items():
        shape = tuple(len(variables[col]) - 1 for col in columns)
        strata = []
        for bins in np.ndindex(shape):
            masks = {k: mask.copy() for k, mask in all_pairs.items()}
            edges = {}
            for col, index in zip(columns, bins):
                lo, hi = variables[col][index:index + 2]
                edges[col] = [lo, hi if np.isfinite(hi) else None]
                for k, frame in frames.items():
                    masks[k] &= (frame[col].to_numpy() >= lo) & (frame[col].to_numpy() < hi)
            strata.append(dict(edges=edges, yields=compare(masks)))
        standardized = {}
        for method in METHODS:
            rows = [entry["yields"][method] for entry in strata]
            w = np.asarray([row["gap1_ref"]["data_yield"] for row in rows])
            w /= w.sum()
            means, error = {}, {}
            for region in ("gap1_ref", "gap2"):
                means[region] = float(w @ [row[region]["data_mc"] for row in rows])
                error[region] = float(np.linalg.norm(w * [row[region]["data_mc_sd"] for row in rows]))
            ratio = means["gap2"] / means["gap1_ref"]
            standardized[method] = dict(
                weights=w.tolist(), gap2_over_gap1=ratio,
                gap2_over_gap1_sd=ratio * float(np.hypot(*(error[k] / means[k] for k in means))),
                change_from_raw=ratio - raw[method]["gap2_over_gap1"],
            )
        diagnostics[label] = dict(strata=strata, standardized=standardized)
    return dict(
        definitions={
            "reference": "Frozen gap-1 reference selection, max probe/partner |d0| < 1.25 cm.",
            "mc_weights": "Frozen PU weights. Raw ratios precede bin-dependent fit normalization and angular correction.",
            "sideband": "Legacy sideband subtractor used alongside the 3A mass fit. The two yields share candidates.",
            "standardization": "Average the stratum Data/MC ratios in both gaps with the same gap-1 reference data signal-yield weights, then divide.",
            "errors": "First-order yield-error propagation treating regions and strata as independent and standardization weights as fixed. No event bootstrap.",
        },
        raw=raw, raw_gap1_inclusive=compare(all_pairs, reference="gap1_all"),
        spectrum_checks=diagnostics,
    )


def main():
    cache = json.loads((P.OUT / "pkg3a.json").read_text(encoding="utf-8"))
    data, mc, _, _ = P.CV2C.samples("main")
    z_data, z_mc = data.z_pass.astype(bool), mc.z_pass.astype(bool)
    samples = {"Z_only": (data[z_data], mc[z_mc]), "nonZ_only": (data[~z_data], mc)}
    model = P.DSB.load_models(P.DSB.JOINT)
    downstream = P.ds2c.Down2C(40, sets=P.DSB.JOINT, M=model, base=0.85)
    regions = RI.get_regions(downstream)
    result = dict(
        fit_definition="Package 3A central p4; nonZ_only uses non-Z data and the inclusive LO MC template.",
        pin_definition="A tight unity prior applied to a free s without a usable probe cell. Gap-1 reference cells fixed by construction are excluded.",
        switch_definition="m40/all, base=0.85, rho=0, salt=0. Components use the same masks and thresholds. Relative shifts are non-additive.",
        fits={}, switch_b_m40={},
    )
    for label, (d, m) in samples.items():
        print(f"Replaying {label} central fit", flush=True)
        fit, _ = P.run_single_calib_on_dfs(d, m, label, n_boot=0)
        summary = fit_record(fit)
        shifts = switch_b(fit, downstream, regions)
        if summary["ndf"] != cache[label]["ndf"]:
            raise RuntimeError(f"{label}: ndf differs from Package 3A")
        for tag in TAGS:
            np.testing.assert_allclose(shifts["full"][tag], cache[label]["downstream"]["40"]["B"][tag], atol=1e-9)
        result["fits"][label] = summary
        result["switch_b_m40"][label] = shifts
    result["common_gap2"] = common_gap2(result["fits"])
    z = result["fits"]["Z_only"]["gap_means"]["2"]
    nz = result["fits"]["nonZ_only"]["gap_means"]["2"]
    result["gap2_mean_difference_sigma"] = (z["mean"] - nz["mean"]) / np.hypot(z["err"], nz["err"])
    print("Extracting raw Z yields and spectrum-stratified ratios", flush=True)
    result["z_yield_crosscheck"] = yield_checks(*samples["Z_only"])
    dest = P.OUT / "pkg3a_z_gap2_diag.json"
    dest.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {dest}", flush=True)


if __name__ == "__main__":
    main()
